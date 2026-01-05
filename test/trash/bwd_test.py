import torch
import time
from dcllm import gemm_bwd,pylayernorm_bwd,gather_along_first_dim,pymha_varlen_bwd,_get_qkv_layout,reduce_scatter_along_first_dim
from dcllm.bda import bda_bwd
from dcllm.swiglu import swiglu_back
from dcllm.common import print_rank0
from dcllm.layernorm_column import dgrad_bwd,wgrad_bwd
import argparse
import torch.distributed as dist
import torch.distributed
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

def initialize_attn_data(args=None):
    hidden_tp = args.hidden_size//args.gpus
    qkv_tp = 3*args.hidden_size//args.gpus
    
    ln_weight = torch.randn(args.hidden_size, dtype=torch.float16,device=f"cuda:{torch.cuda.current_device()}")
    column_weight = torch.randn(qkv_tp, args.hidden_size, dtype= torch.float16, device=f"cuda:{torch.cuda.current_device()}")
    linear_weight = torch.randn(args.hidden_size,hidden_tp, dtype=torch.float16,device=f"cuda:{torch.cuda.current_device()}")
    ln_bias = torch.zeros(args.hidden_size, dtype=torch.float16,device=f"cuda:{torch.cuda.current_device()}")
    return ln_weight,column_weight,linear_weight,ln_bias

def initialize_mlp_data(args=None):
    seq_sp = args.seq_len//args.gpus
    input = torch.randn(seq_sp,args.mb,args.hidden_size,dtype=torch.float16,device=f"cuda:{torch.cuda.current_device()}")
    ffn_tp = args.ffn_hidden_size//args.gpus
    ln_weight = torch.randn(args.hidden_size, dtype=torch.float16,device=f"cuda:{torch.cuda.current_device()}")
    column_weight = torch.randn(2*ffn_tp, args.hidden_size, dtype= torch.float16, device=f"cuda:{torch.cuda.current_device()}")
    linear_weight = torch.randn(args.hidden_size,ffn_tp, dtype=torch.float16,device=f"cuda:{torch.cuda.current_device()}")
    ln_bias = torch.zeros(args.hidden_size, dtype=torch.float16,device=f"cuda:{torch.cuda.current_device()}")
    return input,ln_weight,column_weight,linear_weight,ln_bias


def linear_bwd(args,
           input:torch.Tensor,
           weight:torch.Tensor,
           grad_output:torch.Tensor,
           main_grad:torch.Tensor=None):
    #grad_output:[s//tp,b,h]
    grad_output = grad_output.contiguous()
    #grad_output:[s//tp,b,h]->[bs//tp,h]
    grad_output_mat = grad_output.view((-1, grad_output.shape[-1]))
    #grad_output:[bs//tp,h]->[bs,h]
    torch.cuda.synchronize()
    start = time.time()
    grad_output_mat, _ = gather_along_first_dim(grad_output_mat, args.gpus)
    torch.cuda.synchronize()
    gather = time.time()-start
    #dgrad = [bs,h]*[h,ffn//tp] if weight ==[h,ffn//tp] else [bs,h]*[h,hd//tp]
    dgrad,wgrad,dgrad_time,wgrad_time = gemm_bwd(args,grad_output_mat,weight,input,None,None)
    #dgrad [bs,ffn//tp]->[s,b,ffn//tp]
    dgrad = dgrad.view(input.shape)
    return dgrad,wgrad,dgrad_time,wgrad_time,gather

def column_bwd(args,
           ln_input:torch.Tensor,
           ln_out:torch.Tensor,
           ln_rsigma:torch.Tensor,
           ln_mu:torch.Tensor,
           ln_weight:torch.Tensor,
           weight:torch.Tensor,
           grad_output:torch.Tensor,
           main_grad:torch.Tensor = None):
    torch.cuda.synchronize()
    start = time.time()
    #ln_out_total = [bs//tp,h] ->[bs,h]
    ln_out_total, handle = gather_along_first_dim(
                    ln_out, args.gpus, async_op=True)
    #dgrad = [bs,2*ffn//tp]*[h,2*ffn//tp]^T = [bs,h]
    dgrad,dgrad_time = dgrad_bwd(args,grad_output,weight,None)
    if handle is not None:
        handle.wait()
        gather_time = 1000*(time.time()-start)
    torch.cuda.synchronize()
    start = time.time()
    #[bs,h] ->[bs//tp,h]
    dgrad,handle = reduce_scatter_along_first_dim(dgrad,args.gpus,async_op=True)
    wgrad,wgrad_time = wgrad_bwd(args,grad_output,ln_out_total,None)
    if handle is not None:
        handle.wait()
        reduce_scatter_time = 1000*(time.time()-start)
    #[bs//tp,h]->[bs//tp,h]
    dgrad = dgrad.view(input.shape)
    dgrad, dgamma, dbeta,ln_bwd_time = pylayernorm_bwd(dgrad,input,ln_input,ln_mu,ln_rsigma,ln_weight,0,False,None,True)
    #[bs//tp,h]->[s//tp,b,h]
    dgrad = dgrad.view(-1,args.mb,dgrad.shape[-1])
    return dgrad,dgamma,dbeta,wgrad,dgrad_time,wgrad_time,gather_time,reduce_scatter_time,ln_bwd_time
def mlp_bwd(args,
            grad_output:torch.Tensor,
            mask:torch.Tensor,
            linear_weight:torch.Tensor,
            linear_input:torch.Tensor,
            ln_input:torch.Tensor,
            ln_out:torch.Tensor,
            ln_rsigma:torch.Tensor,
            ln_mu:torch.Tensor,
            ln_weight:torch.Tensor,
            swiglu_input:torch.Tensor,
            column_weight:torch.Tensor,
            ):
    #mask.size()==grad_output.size()
    dgrad_residual, dgrad_input, bda_time = bda_bwd(grad_output,mask,profiling=True)
    linear_dgrad,linear_wgrad,linear_dgrad_time,linear_wgrad_time,linear_gather_time = linear(args,linear_input,linear_weight,dgrad_input)
    #[s,b,ffn//tp]->[bs,ffn//tp]
    linear_dgrad=linear_dgrad.view(-1,linear_dgrad.shape[-1])
    #swiglu_dgrad = [bs,2*ffn//tp]
    swiglu_dgrad,swiglu_time=swiglu_back(linear_dgrad,swiglu_input,profiling=True)
    #[s//tp,b,h]
    column_dgrad,dgamma,dbeta,column_wgrad,column_dgrad_time,column_wgrad_time,column_gather_time,column_reduce_scatter_time,ln_bwd_time = column(args,ln_input,ln_out,ln_rsigma,ln_mu,ln_weight,column_weight,swiglu_dgrad,None)
    print_rank0(f"bda_time:{bda_time},linear_dgrad_time:{linear_dgrad_time},linear_wgrad_time:{linear_wgrad_time},linear_gather_time:{linear_gather_time},swiglu_time:{swiglu_time},column_dgrad_time:{column_dgrad_time},column_wgrad_time:{column_wgrad_time},column_gather_time:{column_gather_time},column_reduce_scatter_time:{column_reduce_scatter_time},ln_bwd_time:{ln_bwd_time}")
    return column_dgrad

def self_attn_bwd(args,
              rng_state,
              attn_output:torch.Tensor,
              grad_output:torch.Tensor,
              q:torch.Tensor,
              k:torch.Tensor,
              v:torch.Tensor,
              softmax_lse:torch.Tensor,
              cu_seqlens_q:torch.Tensor,
              cu_seqlens_k:torch.Tensor,
              ):
    
    new_tensor_shape = grad_output.size()[:-1] + (
            args.num_attn_head//args.gpus,
            (args.hidden_size//args.num_attn_head))
    #[bs,h//tp] ->[bs,nh//tp,hn]
    grad_output = grad_output.view(*new_tensor_shape).contiguous()
    dq,dk,dv,_,attn_bwd_time = pymha_varlen_bwd(grad_output
                                                        ,q
                                                        ,k
                                                        ,v
                                                        ,attn_output
                                                        ,softmax_lse
                                                        ,cu_seqlens_q
                                                        ,cu_seqlens_k
                                                        ,args.seq_len
                                                        ,args.seq_len
                                                        ,0.1
                                                        ,0.125
                                                        ,True
                                                        ,rng_state
                                                        ,False
                                                        ,0
                                                        ,True)
    dq = dq[..., : grad_output.shape[-1]]
    dk = dk[..., : grad_output.shape[-1]]
    dv = dv[..., : grad_output.shape[-1]]
    #mixed_dqkv = [bs,hn//tp,3hn]
    mixed_dqkv = torch.cat((dq, dk, dv), dim=2)
    #[bs,3h//tp]
    dgrad_output = mixed_dqkv.view(mixed_dqkv.shape[0],-1)
    return dgrad_output,attn_bwd_time

def self_attn_bwd(args,
            grad_output:torch.Tensor,
            mask:torch.Tensor,
            linear_weight:torch.Tensor,
            linear_input:torch.Tensor,
            ln_input:torch.Tensor,
            ln_out:torch.Tensor,
            ln_rsigma:torch.Tensor,
            ln_mu:torch.Tensor,
            ln_weight:torch.Tensor,
            swiglu_input:torch.Tensor,
            column_weight:torch.Tensor,
            rng_state,
            q,
            k,
            v,
            softmax_lse,
            cu_seqlens_k,
            cu_seqlens_q):
    #mask.size()==grad_output.size()
    #grad_output = [s//tp,b,h]
    dgrad_residual, dgrad_input, bda_time = bda_bwd(grad_output,mask,profiling=True)
    linear_dgrad,linear_wgrad,linear_dgrad_time,linear_wgrad_time,linear_gather_time = linear_bwd(args,linear_input,linear_weight,dgrad_input)
    #[s,b,h//tp]->[bs,h//tp]
    linear_dgrad=linear_dgrad.view(-1,linear_dgrad.shape[-1])
    attn_output,attn_time=self_attn_bwd(args,rng_state,attn_output,linear_dgrad,q,k,v,softmax_lse,cu_seqlens_k,cu_seqlens_q)
    column_dgrad,dgamma,dbeta,column_wgrad,column_dgrad_time,column_wgrad_time,column_gather_time,column_reduce_scatter_time,ln_bwd_time = column(args,ln_input,ln_out,ln_rsigma,ln_mu,ln_weight,column_weight,attn_output,None)
    print_rank0(f"bda_time:{bda_time},linear_dgrad_time:{linear_dgrad_time},linear_wgrad_time:{linear_wgrad_time},linear_gather_time:{linear_gather_time},attn_time:{attn_time},column_dgrad_time:{column_dgrad_time},column_wgrad_time:{column_wgrad_time},column_gather_time:{column_gather_time},column_reduce_scatter_time:{column_reduce_scatter_time},ln_bwd_time:{ln_bwd_time}")
    return column_dgrad

def main():
    args = parse()
    if not dist.is_initialized():
        dist.init_process_group(backend='nccl')
    device = torch.device(f"cuda:{args.local_rank}")
    torch.cuda.set_device(device)
    input,attn_ln_weight,attn_column_weight,attn_linear_weight,attn_ln_bias = initialize_attn_data(args)
    mlp_ln_weight,mlp_column_weight,mlp_linear_weight,mlp_ln_bias = initialize_mlp_data(args)
    for _ in range(10):
        output = mlp_bwd(args,input,attn_ln_weight,attn_column_weight,attn_linear_weight,attn_ln_bias,args.num_attention_heads)
        output = self_attn_bwd(args,output,mlp_column_weight,mlp_ln_weight,mlp_linear_weight,mlp_ln_bias)
    if torch.distributed.get_rank()==0:
         print(f"output.size():{output.size()}")
if __name__ == "__main__":
    main()