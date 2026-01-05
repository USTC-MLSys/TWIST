import torch
import time
from dcllm import gemm_fwd,pylayernorm_fwd,gather_along_first_dim,pymha_varlen_fwd,_get_qkv_layout,reduce_scatter_along_first_dim,gemm_fwd_event
from dcllm.bda import bda_fwd,bda_bwd
from dcllm.swiglu import swiglu,swiglu_back
from dcllm.common import print_rank0
from dcllm import gemm_bwd,pylayernorm_bwd,gather_along_first_dim,pymha_varlen_bwd,_get_qkv_layout,reduce_scatter_along_first_dim
from dcllm.layernorm_column import dgrad_bwd,wgrad_bwd
import argparse
import torch.distributed as dist
import torch.distributed
from cofutils import cofnsys


def parse():
    parser = argparse.ArgumentParser(description='Arguments',
                                     allow_abbrev=False)
    parser.add_argument('--local-rank', type=int, default=None,
                        help='local rank passed from distributed launcher.')
    parser.add_argument('--stage',type=str,default="llama1.1_2gpus",
                            help='suit for different mb llama')
    parser.add_argument('--rs',action='store_true',
                            help='reduce scatter')
    parser.add_argument('--iteration',type=int, default=None,
                            help='iteration')
    args = parser.parse_args()

    # config: (num_layers, seq_len, hidden_size, ffn_hidden_size, num_attention_heads,micro_batch,gpus)
    configs = {
        "llama1.1_2gpus": (22, 2048, 2048, 5632, 32, 11, 2),
        "llama1.1_4gpus": (22, 2048, 2048, 5632, 32, 19, 4),
        "llama1.1_8gpus": (22, 2048, 2048, 5632, 32, 50, 8),
    }
    args.num_layers, args.seq_len, args.hidden_size, args.ffn_hidden_size, args.num_attention_heads,args.mb,args.gpus = configs[args.stage]
    return args

def initialize_overlap_data(args=None):
    hidden_tp = args.hidden_size//args.gpus
    qkv_tp = 3*args.hidden_size//args.gpus
    seq_sp = args.seq_len//args.gpus
    input = torch.randn(seq_sp,args.mb,args.hidden_size,dtype=torch.float16,device=f"cuda:{torch.cuda.current_device()}")
    ln_weight = torch.randn(args.hidden_size, dtype=torch.float16,device=f"cuda:{torch.cuda.current_device()}")
    column_weight = torch.randn(args.hidden_size, args.hidden_size, dtype= torch.float16, device=f"cuda:{torch.cuda.current_device()}")
    tmp = torch.randn(args.hidden_size, 8192, dtype= torch.float16, device=f"cuda:{torch.cuda.current_device()}")
    linear_weight = torch.randn(args.hidden_size,hidden_tp, dtype=torch.float16,
    device=f"cuda:{torch.cuda.current_device()}")
    ln_bias = torch.zeros(args.hidden_size, dtype=torch.float16,device=f"cuda:{torch.cuda.current_device()}")
    return input,ln_weight,column_weight,linear_weight,ln_bias,tmp

def main():
    args = parse()
    if not dist.is_initialized():
        dist.init_process_group(backend='nccl')
    device = torch.device(f"cuda:{args.local_rank}")
    torch.cuda.set_device(device)
    stream1 = torch.cuda.Stream()
    stream2 = torch.cuda.Stream()
    for i in range(10):
        if i==9:
            cofnsys.start()
        comm_overlap(args,stream1,stream2)
        time.sleep(0.05)
        comm_overlap_handle(args,stream1,stream2)
        if i==9:
            cofnsys.stop()

def comm_overlap(args,stream1,stream2):
    input,ln_weight,column_weight,linear_weight,ln_bias,tmp = initialize_overlap_data(args)
    # gemm_output, _ =gemm_fwd(args,input,column_weight,None,stream=stream1)
    # with torch.cuda.stream(stream1):
    output, handle = gather_along_first_dim(input,args.gpus,None,True,False)
    # if handle is not None:
    #     handle.wait()
    # with torch.cuda.stream(stream2):
    #     stream2.wait(stream1)
    gemm_output, _ =gemm_fwd(args,output,column_weight,None,stream=stream2)

def comm_overlap_handle(args,stream1,stream2):
    input,ln_weight,column_weight,linear_weight,ln_bias,tmp = initialize_overlap_data(args)
    # gemm_output, _ =gemm_fwd(args,input,column_weight,None)
    gemm_output, _ =gemm_fwd(args,input,tmp,None,stream=stream1)
    with torch.cuda.stream(stream1):
    # device = torch.device(f"cuda:{torch.cuda.current_device()}")
        output, handle = gather_along_first_dim(input,args.gpus,None,True,False)
    # current_stream = torch.cuda.current_stream(device)
    print(f"default :{torch.cuda.default_stream()}")
    # print(f"current_stream {current_stream}")
    print(stream1)
    print(stream2)
    # if handle is not None:
    #     handle.wait()
    with torch.cuda.stream(stream2):
        stream2.wait_stream(stream1)
    gemm_output, _ =gemm_fwd(args,output,column_weight,None,stream=stream2)
    # output,handle = reduce_scatter_along_first_dim(gemm_output,args.gpus,None,True,False)
    # if handle is not None:
        # handle.wait()
    # gemm_output,_ = gemm_fwd(args,output,column_weight,None)

def event(args):
    input,ln_weight,column_weight,linear_weight,ln_bias = initialize_overlap_data(args)
    input.view(-1,args.hidden_size)
    for _ in range(10):
        torch.cuda.synchronize()
        start =time.time()
        output ,gemm_time = gemm_fwd(args,input,column_weight,None,"TN",True,0,True)
        torch.cuda.synchronize()
        end = time.time()-start
        print_rank0(f"gemm_time_inter profile :{gemm_time} end:{end*1000}")
    for _ in range(10):
        torch.cuda.synchronize()
        start =time.time()
        output ,gemm_time = gemm_fwd(args,input,column_weight,None,"TN",False,0,True)
        torch.cuda.synchronize()
        end = time.time()-start
        print_rank0(f"gemm_time_inter not profile :{gemm_time} end:{end*1000}")
    
    for _ in range(10):
        torch.cuda.synchronize()
        start =time.time()
        output ,gemm_time = gemm_fwd_event(args,input,column_weight,None,"TN",True,0,True)
        torch.cuda.synchronize()
        end = time.time()-start
        print_rank0(f"gemm_time_inter event  profile :{gemm_time} end:{end*1000}")

    for _ in range(10):
        torch.cuda.synchronize()
        start =time.time()
        output ,gemm_time = gemm_fwd_event(args,input,column_weight,None,"TN",False,0,True)
        torch.cuda.synchronize()
        end = time.time()-start
        print_rank0(f"gemm_time_inter not event  profile :{gemm_time} end:{end*1000}")
def column_bwd(args,
           ln_out:torch.Tensor,
           weight:torch.Tensor,
           grad_output:torch.Tensor,
           main_grad:torch.Tensor = None):
    #ln_out_total = [bs//tp,h] ->[bs,h]
    ln_out_total,_ = gather_along_first_dim(
                    ln_out, args.gpus, async_op=True)
    #dgrad = [bs,2*ffn//tp]*[h,2*ffn//tp]^T = [bs,h]
    dgrad,dgrad_time = dgrad_bwd(args,grad_output,weight,None,is_matmul=True)
    wgrad,wgrad_time = wgrad_bwd(args,grad_output,ln_out_total,None,is_matmul=True)
    return dgrad,wgrad
if __name__ == "__main__":
    main()