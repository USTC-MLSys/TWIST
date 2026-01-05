import torch
import torch.distributed as dist
from dcllm.loss import *
from dcllm.template_launch import *
from dcllm.parallel_state import *
from dcllm import gemm_fwd,pylayernorm_fwd,gather_along_first_dim,pymha_varlen_fwd,_get_qkv_layout,reduce_scatter_along_first_dim
from dcllm import gemm_bwd,pylayernorm_bwd,gather_along_first_dim,pymha_varlen_bwd,_get_qkv_layout,reduce_scatter_along_first_dim
from dcllm.layernorm_column import dgrad_bwd,wgrad_bwd
from dcllm.common import print_rank0
import argparse
import time


def parse():
    parser = argparse.ArgumentParser(description='Arguments',
                                     allow_abbrev=False)

    parser.add_argument('--local-rank', type=int, default=None,
                        help='local rank passed from distributed launcher.')
    parser.add_argument('--stage',type=str,default="llama1.1_2gpus",
                            help='suit for different mb llama')
    parser.add_argument('--iteration',type=int, default=None,
                            help='iteration')
    args = parser.parse_args()

    # config: (vocab_size, num_layers, seq_len, hidden_size, ffn_hidden_size, num_attention_heads,micro_batch,gpus)
    configs = {
        "llama1.1_2gpus": (32000,22, 2048, 2048, 5632, 32, 11, 2),
        "llama1.1_4gpus": (32000,22, 2048, 2048, 5632, 32, 19, 4),
        "llama1.1_8gpus": (32000,22, 2048, 2048, 5632, 32, 50, 8),
    }
    args.vocab_size,args.num_layers, args.seq_len, args.hidden_size, args.ffn_hidden_size, args.num_attention_heads,args.mb,args.gpus = configs[args.stage]
    
    return args


def initialize_post_process_data(args):
    mbs = args.mb
    seq_len =args.seq_len
    hidden_size = args.hidden_size

    vocab_size = args.vocab_size
    tp_size = args.tp_size
    sp_size = args.sp_size
    tp_vocab_size = vocab_size//tp_size
    sp_seq_len = seq_len//sp_size
    
    ln_weight = torch.randn(hidden_size, dtype=torch.float16, device=torch.cuda.current_device())
    ln_bias = torch.randn(hidden_size,dtype=torch.float16,device=torch.cuda.current_device())
    
    tf_output = torch.randn(sp_seq_len,mbs,hidden_size,device=torch.cuda.current_device(),dtype=torch.float16)
    tp_vocab_weight = torch.randn(tp_vocab_size,hidden_size,device=torch.cuda.current_device(),dtype=torch.float16)

    target = torch.randint(0,vocab_size,(seq_len,mbs),device=torch.cuda.current_device(),dtype=torch.int64)
    loss_mask = torch.randint(0,2,(seq_len,mbs),device=torch.cuda.current_device(),dtype=torch.int64)

    args.loss_scale = 10000
    return tf_output,ln_weight,ln_bias,tp_vocab_weight,target,loss_mask


def layernorm_column(
        args,
        input:torch.Tensor,
        ln_weight:torch.Tensor,
        ln_bias:torch.Tensor,
        gemm_weight:torch.Tensor):
    #input [s//sp,b,h] inputmat[bs//sp,h] pylayernorm->[bs//sp,h]
    in_features = ln_weight.numel()
    inputmat = input.view((-1, in_features))
    ln_out, mu,rsigma, ln_time = pylayernorm_fwd(inputmat,ln_weight,ln_bias,1e-05,0,False,None,True)

    torch.cuda.synchronize()
    start = time.time()
    ln_out_total,_ = gather_along_first_dim(ln_out,get_tensor_model_parallel_world_size(),comm_group=get_tensor_model_parallel_group())
    torch.cuda.synchronize()
    end = time.time()
    allgather_time = (end-start)*1000

    output,gemm_time = gemm_fwd(args,ln_out_total,gemm_weight,None,"TN",True,0,is_matmul=True)

    output = output.view(-1, *input.shape[1:-1], output.shape[-1]) 
    return output,mu,rsigma,ln_out,ln_time,gemm_time,allgather_time,inputmat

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

    print_rank0(f"bwd dgrad              grad_output.size():{grad_output.size()} weight:{weight.size()}")
    dgrad,dgrad_time = dgrad_bwd(args,grad_output,weight,None,is_matmul=True)
    if handle is not None:
        handle.wait()
        gather_time = 1000*(time.time()-start)
    torch.cuda.synchronize()
    start = time.time()

    dgrad,handle = reduce_scatter_along_first_dim(dgrad,args.gpus,async_op=True)
    print_rank0(f"bwd wgrad              grad_output.size():{grad_output.size()} ln_out_total:{ln_out_total.size()}")
    
    grad_output_wgrad = grad_output.view((-1, grad_output.shape[-1]))
    wgrad,wgrad_time = wgrad_bwd(args,grad_output_wgrad,ln_out_total,None,is_matmul=True)
    if handle is not None:
        handle.wait()
        reduce_scatter_time = 1000*(time.time()-start)

    dgrad = dgrad.view(ln_input.shape)
    dgrad, dgamma, dbeta,ln_bwd_time = pylayernorm_bwd(dgrad,ln_input,ln_mu,ln_rsigma,ln_weight,0,False,None,True)

    dgrad = dgrad.view(-1,args.mb,dgrad.shape[-1])
    return dgrad,dgamma,dbeta,wgrad,dgrad_time,wgrad_time,gather_time,reduce_scatter_time,ln_bwd_time


def post_process(args,
                 input: torch.Tensor,
                 ln_weight: torch.Tensor,
                 ln_bias: torch.Tensor,
                 embedding_weight: torch.Tensor,
                 targets : torch.Tensor,
                 loss_mask: torch.Tensor,
                 ):
    
    logits,mu,rsigma,ln_out,ln_time,gemm_time,ag_time,ln_input =layernorm_column(args,input,ln_weight,ln_bias,embedding_weight)
    inputs_cel_dict={}
    inputs_cel_dict["vocab_parallel_logits"] = logits
    inputs_cel_dict["target"] = targets
    context_cel,cel_time= template_fwd(cross_entropy_fwd,inputs_cel_dict,None,True)
    tensor_loss = context_cel[1]["loss"]
    tensor_loss.requires_grad_(True)
    inputs_scalar_dict={}
    inputs_scalar_dict["loss_mask"] = loss_mask
    inputs_scalar_dict["output_tensor"] = tensor_loss
    inputs_scalar_dict["num_microbatch"] = args.mb
    inputs_scalar_dict["loss_scale"] = args.loss_scale
    context_scalar,scalar_time =template_fwd(mask_scale_loss_fwd,inputs_scalar_dict,None,True)
    scalar_loss = context_scalar[1]["loss"]
    return scalar_loss,context_scalar,context_cel,mu,rsigma,ln_out,ln_input


def post_procrss_bwd(
                     args,
                     scalar_context,
                     cel_context,
                     ln_weight: torch.Tensor,
                     column_weight: torch.Tensor,
                     ln_mu: torch.Tensor,
                     ln_sigma: torch.Tensor,
                     ln_out: torch.Tensor,
                     ln_input: torch.Tensor
):

    grad_loss,loss_bwd_time = template_bwd(mask_scale_loss_bwd,scalar_context,None,None,True)
    grad_logits,loss_logits_bwd_time = template_bwd(cross_entropy_bwd,cel_context,grad_loss,None,True)
    column_dgrad,dgamma,dbeta,column_wgrad,column_dgrad_time,column_wgrad_time,column_gather_time,column_reduce_scatter_time,ln_bwd_time = \
    column_bwd(args,ln_input,ln_out,ln_sigma,ln_mu,ln_weight,column_weight,grad_logits,None)
    #* transpose from [s//sp,b,h] to [b,s//sp,h]
    column_dgrad = column_dgrad.transpose(0,1).contiguous()
    print("The shape of post process output grad is ", column_dgrad.shape)
    return column_dgrad,dgamma,dbeta,column_wgrad

def main():
    args = parse()
    if not dist.is_initialized():
        dist.init_process_group(backend='nccl')
    world_size = dist.get_world_size()
    rank_range= range(0,world_size)
    group = dist.new_group(ranks=rank_range)
    set_tensor_model_parallel_group(group)
    tp_rank= get_tensor_model_parallel_rank()
    args.tp_rank = tp_rank
    args.tp_size = get_tensor_model_parallel_world_size()
    args.sp_size = args.tp_size
    torch.cuda.set_device(tp_rank)

    tf_output,ln_weight,ln_bias,tp_vocab_weight,target,loss_mask = initialize_post_process_data(args)
    final_loss,context_scalar,contex_cel,ln_mu,ln_rsigma,ln_out,ln_input = post_process(args,tf_output,ln_weight,ln_bias,tp_vocab_weight,target,loss_mask)
    tf_grad,_,_,_ = post_procrss_bwd(args,context_scalar,contex_cel,ln_weight,tp_vocab_weight,ln_mu,ln_rsigma,ln_out,ln_input)



if __name__ == "__main__":
    main()



'''
    vocab_size = 50432
    mbs = 5
    seq_len = 2048
    
    split_vocab_size = int(vocab_size/world_size)
    randn_logits = torch.randn(mbs,seq_len,split_vocab_size,device=torch.cuda.current_device(),dtype=torch.float16)
    target = torch.randint(0,50432,(mbs,seq_len),device=torch.cuda.current_device(),dtype=torch.int64)

    inputs_dict={}
    inputs_dict["vocab_parallel_logits"] = randn_logits
    inputs_dict["target"] = target

    context, _ =template_fwd(cross_entropy_fwd,inputs_dict,None,False)

    loss_output = context[1]["loss"]
    loss_output.requires_grad_(True)
    loss_mask = torch.randint(0,2,(mbs,seq_len),device=torch.cuda.current_device(),dtype=torch.int64)
    inputs_dict={}
    inputs_dict["loss_mask"] = loss_mask
    inputs_dict["output_tensor"] = loss_output
    inputs_dict["num_microbatch"] = 1
    inputs_dict["loss_scale"] = 10000
    context_scalar,_ =template_fwd(mask_scale_loss_fwd,inputs_dict,None,False)
    scalar_loss = context_scalar[1]["loss"]
    print("The output value of masked and scale loss is: ",scalar_loss)


    grad_loss,_ = template_bwd(mask_scale_loss_bwd,context_scalar,None,None,False)
    print("The gradient size of the loss is: ",grad_loss.shape)


    grad,_ = template_bwd(cross_entropy_bwd, context,grad_loss,None,False)
    print("The size of the input grad: ", grad.shape)



'''

















