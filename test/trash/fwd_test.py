import torch
import time
from dcllm import gemm_fwd,pylayernorm_fwd,gather_along_first_dim,pymha_varlen_fwd,_get_qkv_layout,reduce_scatter_along_first_dim
from dcllm.bda import bda_fwd,bda_bwd
from dcllm.swiglu import swiglu,swiglu_back
from dcllm.common import print_rank0
from dcllm import gemm_bwd,pylayernorm_bwd,gather_along_first_dim,pymha_varlen_bwd,_get_qkv_layout,reduce_scatter_along_first_dim
from dcllm.layernorm_column import dgrad_bwd,wgrad_bwd
import argparse
import torch.distributed as dist
import torch.distributed
from cofutils import cofnsys,coftimer,cofcsv
time_dict = {}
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
        "llama1.1_2gpus": (22,  8192,8192, 11008, 64, 5, 2),
        "llama1.1_4gpus": (22,  8192,8192, 11008, 64, 5, 4),
        "llama1.1_8gpus": (22,  8192,8192, 11008, 64, 5, 8),
    }
    args.num_layers, args.seq_len, args.hidden_size, args.ffn_hidden_size, args.num_attention_heads,args.mb,args.gpus = configs[args.stage]
    return args
def initialize_attn_data(args=None):
    hidden_tp = args.hidden_size//args.gpus
    qkv_tp = 3*args.hidden_size//args.gpus
    seq_sp = args.seq_len//args.gpus
    input = torch.randn(args.mb,seq_sp,args.hidden_size,dtype=torch.float16,device=f"cuda:{torch.cuda.current_device()}")
    grad_output =   torch.randn(args.mb,seq_sp,args.hidden_size,dtype=torch.float16,device=f"cuda:{torch.cuda.current_device()}")
    ln_weight = torch.randn(args.hidden_size, dtype=torch.float16,device=f"cuda:{torch.cuda.current_device()}")
    column_weight = torch.randn(qkv_tp, args.hidden_size, dtype= torch.float16, device=f"cuda:{torch.cuda.current_device()}")
    linear_weight = torch.randn(args.hidden_size,hidden_tp, dtype=torch.float16,device=f"cuda:{torch.cuda.current_device()}")
    ln_bias = torch.zeros(args.hidden_size, dtype=torch.float16,device=f"cuda:{torch.cuda.current_device()}")
    cu_seqlens_q = torch.arange(0,int((args.mb+1)*args.seq_len),step=args.seq_len, device=f"cuda:{torch.cuda.current_device()}", dtype=torch.int32)
    cu_seqlens_k = torch.arange(0,int((args.mb+1)*args.seq_len),step=args.seq_len, device=f"cuda:{torch.cuda.current_device()}", dtype=torch.int32)
    return input,ln_weight,column_weight,linear_weight,ln_bias,grad_output,cu_seqlens_q,cu_seqlens_k

def initialize_mlp_data(args=None):
    ffn_tp = args.ffn_hidden_size//args.gpus
    ln_weight = torch.randn(args.hidden_size, dtype=torch.float16,device=f"cuda:{torch.cuda.current_device()}")
    column_weight = torch.randn(2*ffn_tp, args.hidden_size, dtype= torch.float16, device=f"cuda:{torch.cuda.current_device()}")
    linear_weight = torch.randn(args.hidden_size,ffn_tp, dtype=torch.float16,device=f"cuda:{torch.cuda.current_device()}")
    ln_bias = torch.zeros(args.hidden_size, dtype=torch.float16,device=f"cuda:{torch.cuda.current_device()}")
    # grad_output =  torch.randn(args.,args.hidden_size, dtype=torch.float16,device=f"cuda:{torch.cuda.current_device()}")
    return ln_weight,column_weight,linear_weight,ln_bias

#这里的input已经是sp,sp在embedding就切
def layernorm_column(
        args,
        input:torch.Tensor,
        ln_weight:torch.Tensor,
        ln_bias:torch.Tensor,
        weight:torch.Tensor,
        profile:bool = False):
    #input [b,s//sp,h] inputmat[bs//sp,h] pylayernorm->[bs//sp,h]
    in_features = ln_weight.numel()
    inputmat = input.view((-1, in_features))
    ln_out, mu,rsigma, ln_time = pylayernorm_fwd(inputmat,ln_weight,ln_bias,1e-05,0,False,None,profiling=profile)
    #第二个参数是handle,无异步 [bs,h]
    ln_time = ln_time*1000
    if profile:
        torch.cuda.synchronize()
        start = time.time()
    ln_out_total,_ = gather_along_first_dim(ln_out,args.gpus)
    if profile:
        torch.cuda.synchronize()
        end = time.time()
        allgather_time = (end-start)*1000
    else:
        allgather_time = 0
    #output [bs,3*h//tp]
    output,gemm_time = gemm_fwd(args,ln_out_total,weight,None,"TN",profile,0,is_matmul=True)
    #[bs,3*h//tp]->[b,s,3*h//tp]
    output = output.view(input.shape[0], -1, output.shape[-1])
    # torch.cuda.synchronize()
    # now =time.time()
    # all_end = now-all_start
    # print_rank0(f"all_end:{all_end*1000}")
    return output,mu,rsigma,ln_out,ln_time,gemm_time,allgather_time,inputmat

def split_qkv(args,
              qkv:torch.Tensor,
              num_attn_head:int):
        # torch.cuda.synchronize()
        # start =time.time()
        new_tensor_shape = qkv.size()[:-1] + (
            num_attn_head//args.gpus,
            (args.hidden_size//num_attn_head)*3)
        #[b,s,3*h//tp]->[b,s,nh//tp,3*h//nh]
        mixed_qkv = qkv.view(*new_tensor_shape)
        split_arg_list = [
            args.hidden_size//num_attn_head,
            args.hidden_size//num_attn_head,
            args.hidden_size//num_attn_head
        ]
        #[b,s,nh//tp,3*h//nh]->3*[b, s, nh//tp, hn] hn==head hidden
        (query, key, value) = torch.split(mixed_qkv, split_arg_list, dim=3,)
        torch.cuda.synchronize()
        # end_time = time.time()-start
        # print_rank0(f"qkv_split :{end_time*1000}")
        return query,key,value
def attn(args,
         qkv:torch.Tensor,
         num_attn_head:int,
         cu_seqlens_q:torch.Tensor,
         cu_seqlens_k:torch.Tensor,
         profile:bool=False
         ):
    #->[b,s,nh//tp,hn]
    if profile:
        torch.cuda.synchronize()
        start =time.time()
    q,k,v = split_qkv(args,qkv,num_attn_head)
    
    # torch.cuda.synchronize()
    # start =time.time()
    # query, key, value = [x.transpose(0, 1).contiguous() for x in (query, key, value)]
    # qkv_layout,q,k,v = _get_qkv_layout(query,key,value,"bshd")
    query_layer, key_layer, value_layer = [x.contiguous()
                for x in (q, k, v)]
    if profile:
        torch.cuda.synchronize()
        ew_time =(time.time() - start)*1000
    else:
        ew_time = 0
    
    # torch.cuda.synchronize()
    
    #[b,s,nh//tp,hn]->[bs,nh//tp,hn]
    query_layer, key_layer, value_layer = [
                    x.view(x.shape[0] * x.shape[1], *x.shape[2:])
                    for x in [query_layer, key_layer, value_layer]
                ]
    # end_time = time.time()-start
    # print_rank0(f"qkv transpose:{end_time*1000}")
    attn_output, q_padded,k_padded,v_padded,out_padded,softmax_lse, p, rng_state,attn_time = pymha_varlen_fwd(
                    query_layer,
                    key_layer,
                    value_layer,
                    cu_seqlens_q,
                    cu_seqlens_k,
                    args.seq_len,
                    args.seq_len,
                    0.1,
                    0.125,
                    True,
                    False,
                    0,
                    profile
                )
    
    #[bs,nh//tp,hd]->[bs,h//tp]
    output = attn_output.view(args.mb,args.seq_len, -1).contiguous()
    return output,attn_time,q_padded,k_padded,v_padded,out_padded,softmax_lse, p, rng_state,cu_seqlens_q,cu_seqlens_k,ew_time
def linear(args,
           input:torch.Tensor,
           weight:torch.Tensor,
           profile:bool=False):
    in_features = weight.shape[-1]
    #input [b,s,h//tp]->[bs,h//tp]
    # print_rank0(f"input:{input.size()}")
    inputmat = input.view((-1, in_features))
    #[bs,h//tp]*[h,h//tp]^T->[bs,h]
    output,gemm_time = gemm_fwd(args,inputmat,weight,None,"TN",profile,0,is_matmul=True)
    #[bs,h]->[bs//tp,h]
    if profile:
        torch.cuda.synchronize()
        start = time.time()
    # print_rank0(f"output:{output.size()}")
    out, _ = reduce_scatter_along_first_dim(output, args.gpus)
    if profile:
        torch.cuda.synchronize()
        end = time.time()
        reduce_scatter_time = (end-start)*1000
    else:
        reduce_scatter_time = 0
    
    #[bs//tp,h]->[b,s//tp,h]
    output = out.view(input.shape[0], -1, out.shape[-1])
    return output,gemm_time,reduce_scatter_time,inputmat
def self_attn(
        args,
        input:torch.Tensor,
        ln_weight:torch.Tensor,
        column_weight:torch.Tensor,
        linear_weight:torch.Tensor,
        ln_bias:torch.Tensor,
        num_attn_head:int,
        cu_seqlens_q:torch.Tensor,
        cu_seqlens_k:torch.Tensor,
        profile:bool=False):
    global time_dict
    # torch.cuda.synchronize()
    # start = time.time()
    residual = input
    # ln_bias = torch.zeros(args.hidden_size, dtype=torch.float16,device=f"cuda:{torch.cuda.current_device()}") 
    output,mu,rsigma,ln_out,ln_time,gemm_time,ag_time,ln_input = layernorm_column(args,input,ln_weight,ln_bias,column_weight,profile=profile)
    output,attn_time,q,k,v,out_padded,softmax_lse, p, rng_stat,cu_seqlens_q,cu_seqlens_k,ew_time = attn(args,output,num_attn_head,cu_seqlens_q,cu_seqlens_k,profile=profile)
    output,linear_gemm_time,rs_time,linear_input = linear(args,output,linear_weight,profile=profile)
    bda_detach = output
    residual_detach = residual
    output, mask, elapsed_time = bda_fwd(bda_detach, residual_detach,None,profiling=profile)
    if profile:
        print_rank0(f"self attn ln_time:{ln_time},ag_time:{ag_time},gemm_time:{gemm_time},ew_time:{ew_time},attn_time:{attn_time},linear_gemm_time:{linear_gemm_time},rs_time:{rs_time},bda_time:{elapsed_time} mask:{mask.size()}")
    if "ln_attn" in time_dict:
        time_dict["ln_attn"] += ln_time
        time_dict["allgather_attn"] += ag_time
        time_dict["gemm_attn_c"] += gemm_time
        time_dict["ew_time_attn"] += ew_time 
        time_dict["fl_attn"] += attn_time.item()
        time_dict["gemm_attn_l"] += linear_gemm_time
        time_dict["reduce_scatter_attn"] += rs_time
        time_dict["bda_attn"] += elapsed_time
    else:
        time_dict["ln_attn"] = ln_time
        time_dict["allgather_attn"] = ag_time
        time_dict["gemm_attn_c"] = gemm_time
        time_dict["ew_time_attn"] = ew_time 
        # print_rank0(f"attn_time:{attn_time}")
        time_dict["fl_attn"] = attn_time.item()
        
        time_dict["gemm_attn_l"] = linear_gemm_time
        time_dict["reduce_scatter_attn"] = rs_time
        time_dict["bda_attn"] = elapsed_time
    # end_time = time.time()-start
    # print_rank0(f"attn end_time:{end_time*1000}")
    return output,mu,rsigma,ln_out,q,k,v,out_padded,softmax_lse,p,rng_stat,mask,ln_input,linear_input,cu_seqlens_q,cu_seqlens_k

def mlp(args,
            input:torch.Tensor,
            column_weight:torch.Tensor,
            ln_weight:torch.Tensor,
            linear_weight:torch.Tensor,
            ln_bias:torch.Tensor,
            profile:bool=False):
        global time_dict
        # torch.cuda.synchronize()
        # start = time.time()
        residual=input
        # print_rank0(f"mlp input:{input.size()}")
        #[b,s//tp,h] ->[b,s,2*ffn//tp]

        # torch.cuda.synchronize()
        # la_start = time.time()
        layernorm_column_output,mu,rsigma,ln_out,ln_time,gemm_time,ag_time,ln_input = layernorm_column(args,input,ln_weight,ln_bias,column_weight,profile=profile)
        # torch.cuda.synchronize()
        # la_end = time.time()-la_start
        #[b,s,2*ffn//tp]->[b,s,ffn//tp]
        swiglu_output,swiglu_time = swiglu(layernorm_column_output,profiling=profile)
        # print_rank0(f"mlp layernorm_column_output:{layernorm_column_output.size()} swiglu_output:{swiglu_output.size()}")
        #[b,s,ffn//tp]->[b,s//tp,h]
        # torch.cuda.synchronize()
        # li_start = time.time()
        linear_output,linear_time,rs_time,linear_input = linear(args,swiglu_output,linear_weight,profile=profile)
        # torch.cuda.synchronize()
        # li_end = time.time()-li_start
        bda_detach = linear_output
        residual_detach = residual
        # print_rank0(f"bda_detach:{bda_detach.size()},residual:{residual.size()}")
        bda_output, mask, elapsed_time = bda_fwd(bda_detach, residual_detach,None,True)
        if profile:
            print_rank0(f"mlp layernorm:{ln_time},ag_time:{ag_time}, gemm:{gemm_time},swiglu:{swiglu_time},linear:{linear_time},rs_time:{rs_time},bda:{elapsed_time}")
        if "ln_mlp" in time_dict:
            time_dict["ln_mlp"] += ln_time
            time_dict["allgather_mlp"] += ag_time
            time_dict["gemm_mlp_c"] += gemm_time
            time_dict["swiglu_mlp"] += swiglu_time
            time_dict["gemm_mlp_l"] += linear_time
            time_dict["reduce_scatter_mlp"] += rs_time
            time_dict["bda_mlp"] += elapsed_time
        else:
            time_dict["ln_mlp"] = ln_time
            time_dict["allgather_mlp"] = ag_time
            time_dict["gemm_mlp_c"] = gemm_time
            time_dict["swiglu_mlp"] = swiglu_time
            time_dict["gemm_mlp_l"] = linear_time
            time_dict["reduce_scatter_mlp"] = rs_time
            time_dict["bda_mlp"] = elapsed_time
        # torch.cuda.synchronize()
        # end_time = time.time()-start
        # print_rank0(f"mlp end_time:{end_time*1000} ")
        return bda_output,mu,rsigma,mask,layernorm_column_output,ln_out,ln_input,linear_input


def linear_bwd(args,
           input:torch.Tensor,
           weight:torch.Tensor,
           grad_output:torch.Tensor,
           main_grad:torch.Tensor=None,
           profile:bool=True):
    #grad_output:[b,s//tp,h]
    grad_output = grad_output.contiguous()
    #grad_output:[b,s//tp,h]->[bs//tp,h]
    grad_output_mat = grad_output.view((-1, grad_output.shape[-1]))
    #grad_output:[bs//tp,h]->[bs,h]
    if profile:
        torch.cuda.synchronize()
        start = time.time()
    print_rank0(f"grad_output_mat:{grad_output_mat.size()}") 
    grad_output_mat, _ = gather_along_first_dim(grad_output_mat, args.gpus)
    if profile:
        torch.cuda.synchronize()
        gather = 1000*(time.time()-start)
    else:
        gather =0
    #dgrad = [bs,h]*[h,ffn//tp] if weight ==[h,ffn//tp] else [bs,h]*[h,hd//tp]
    dgrad,wgrad,dgrad_time,wgrad_time = gemm_bwd(args,grad_output_mat,weight,input,None,None,is_matmul=True,profiling=profile)
    #dgrad [bs,ffn//tp]->[b,s,ffn//tp]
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
           main_grad:torch.Tensor = None,
           profile:bool = True):
    if profile:
        torch.cuda.synchronize()
        start = time.time()
    #ln_out_total = [bs//tp,h] ->[bs,h]
    print_rank0(f"ln_out:{ln_out.size()}")
    ln_out_total, handle = gather_along_first_dim(
                    ln_out, args.gpus, async_op=True)
    #dgrad = [bs,2*ffn//tp]*[h,2*ffn//tp]^T = [bs,h]
    # print_rank0(f"bwd dgrad              grad_output.size():{grad_output.size()} weight:{weight.size()}")
    dgrad,dgrad_time = dgrad_bwd(args,grad_output,weight,None,is_matmul=True)
    if handle is not None:
        torch.cuda.synchronize()
        if profile:
            gather_time = 1000*(time.time()-start)
        else:
            gather_time = 0
    if profile:
        torch.cuda.synchronize()
        start = time.time()
    #[bs,h] ->[bs//tp,h]
    dgrad,handle = reduce_scatter_along_first_dim(dgrad,args.gpus,async_op=True)
    print_rank0(f"bwd wgrad              grad_output.size():{grad_output.size()} ln_out_total:{ln_out_total.size()}")
    wgrad,wgrad_time = wgrad_bwd(args,grad_output,ln_out_total,None,is_matmul=True)
    if handle is not None:
        torch.cuda.synchronize()
        if profile:
            reduce_scatter_time = 1000*(time.time()-start)
        else:
            reduce_scatter_time = 0
    #[bs//tp,h]->[bs//tp,h]
    dgrad = dgrad.view(ln_input.shape)
    dgrad, dgamma, dbeta,ln_bwd_time = pylayernorm_bwd(dgrad,ln_input,ln_mu,ln_rsigma,ln_weight,0,False,None,profile)
    #[bs//tp,h]->[b,s//tp,h]
    ln_bwd_time = ln_bwd_time*1000
    dgrad = dgrad.view(args.mb,-1,dgrad.shape[-1])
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
            profile:bool = False
            ):
    global time_dict
    #mask.size()==grad_output.size()
    dgrad_residual, dgrad_input, bda_time = bda_bwd(grad_output,mask,profiling=profile)
    linear_dgrad,linear_wgrad,linear_dgrad_time,linear_wgrad_time,linear_gather_time = linear_bwd(args,linear_input,linear_weight,dgrad_input,profile=profile)
    #[b,s,ffn//tp]->[bs,ffn//tp]
    linear_dgrad=linear_dgrad.view(-1,linear_dgrad.shape[-1])
    #swiglu_dgrad = [bs,2*ffn//tp]
    
    swiglu_input = swiglu_input.view(-1,swiglu_input.shape[-1])
    # print_rank0(f"linear_dgrad:{linear_dgrad.size()} swiglu_input:{swiglu_input.size()}")
    swiglu_dgrad,swiglu_time=swiglu_back(linear_dgrad,swiglu_input,profiling=profile)
    #[b,s//tp,h]
    column_dgrad,dgamma,dbeta,column_wgrad,column_dgrad_time,column_wgrad_time,column_gather_time,column_reduce_scatter_time,ln_bwd_time = column_bwd(args,ln_input,ln_out,ln_rsigma,ln_mu,ln_weight,column_weight,swiglu_dgrad,None,profile=profile)
    if profile:
        print_rank0(f"mlp_bda_time:{bda_time},mlp_linear_dgrad_time:{linear_dgrad_time},mlp_linear_wgrad_time:{linear_wgrad_time},mlp_linear_gather_time:{linear_gather_time},mlp_swiglu_time:{swiglu_time},mlp_column_dgrad_time:{column_dgrad_time},mlp_column_wgrad_time:{column_wgrad_time},mlp_column_gather_time:{column_gather_time},mlp_column_reduce_scatter_time:{column_reduce_scatter_time},mlp_ln_bwd_time:{ln_bwd_time}")
    if "bda_mlp_bwd" in time_dict:
        time_dict["bda_mlp_bwd"] += bda_time
        time_dict["gemm_dgrad_mlp_l"] += linear_dgrad_time
        time_dict["gemm_wgrad_mlp_l"] += linear_wgrad_time
        time_dict["allgather_mlp_bwd"] += linear_gather_time
        time_dict["swiglu_bwd"] += swiglu_time
        time_dict["gemm_dgrad_mlp_c"] += column_dgrad_time
        time_dict["gemm_wgrad_mlp_c"] += column_wgrad_time
        time_dict["allgather_mlp_c_bwd"] += column_gather_time
        time_dict["reduce_scatter_mlp_c_bwd"] += column_reduce_scatter_time
        time_dict["ln_mlp_bwd"] += ln_bwd_time    
    else:
        time_dict["bda_mlp_bwd"] = bda_time
        time_dict["gemm_dgrad_mlp_l"] = linear_dgrad_time
        time_dict["gemm_wgrad_mlp_l"] = linear_wgrad_time
        time_dict["allgather_mlp_bwd"] = linear_gather_time
        time_dict["swiglu_bwd"] = swiglu_time
        time_dict["gemm_dgrad_mlp_c"] = column_dgrad_time
        time_dict["gemm_wgrad_mlp_c"] = column_wgrad_time
        time_dict["allgather_mlp_c_bwd"] = column_gather_time
        time_dict["reduce_scatter_mlp_c_bwd"] = column_reduce_scatter_time
        time_dict["ln_mlp_bwd"] = ln_bwd_time
    return column_dgrad

def attn_bwd(args,
              rng_state,
              attn_output:torch.Tensor,
              grad_output:torch.Tensor,
              q:torch.Tensor,
              k:torch.Tensor,
              v:torch.Tensor,
              softmax_lse:torch.Tensor,
              cu_seqlens_q:torch.Tensor,
              cu_seqlens_k:torch.Tensor,
              profile:bool = False
              ):
    global time_dict
    if profile:
        torch.cuda.synchronize()
        start = time.time()    
    new_tensor_shape = grad_output.size()[:-1] + (
            args.num_attention_heads//args.gpus,
            (args.hidden_size//args.num_attention_heads))
    #[bs,h//tp] ->[bs,nh//tp,hn]
    grad_output = grad_output.view(*new_tensor_shape).contiguous()
    if profile:
        torch.cuda.synchronize()
        attn_ew = (time.time()-start)*1000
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
    return dgrad_output,attn_bwd_time,attn_ew

def self_attn_bwd(args,
                rng_state,
                grad_output:torch.Tensor,
                mask:torch.Tensor,
                linear_weight:torch.Tensor,
                linear_input:torch.Tensor,
                ln_input:torch.Tensor,
                ln_out:torch.Tensor,
                ln_rsigma:torch.Tensor,
                ln_mu:torch.Tensor,
                ln_weight:torch.Tensor,
                column_weight:torch.Tensor,
                q,
                k,
                v,
                attn_output,
                softmax_lse,
                cu_seqlens_k,
                cu_seqlens_q,
                profile:bool = False):
    #mask.size()==grad_output.size()
    #grad_output = [b,s//tp,h]
    dgrad_residual, dgrad_input, bda_time = bda_bwd(grad_output,mask,profiling=profile)
    linear_dgrad,linear_wgrad,linear_dgrad_time,linear_wgrad_time,linear_gather_time = linear_bwd(args,linear_input,linear_weight,dgrad_input,profile=profile)
    #[s,b,h//tp]->[bs,h//tp]
    linear_dgrad=linear_dgrad.view(-1,linear_dgrad.shape[-1])
    attn_dgrad,attn_time,attn_ew_bwd=attn_bwd(args,rng_state,attn_output,linear_dgrad,q,k,v,softmax_lse,cu_seqlens_k,cu_seqlens_q,profile=profile)
    column_dgrad,dgamma,dbeta,column_wgrad,column_dgrad_time,column_wgrad_time,column_gather_time,column_reduce_scatter_time,ln_bwd_time = column_bwd(args,ln_input,ln_out,ln_rsigma,ln_mu,ln_weight,column_weight,attn_dgrad,None,profile=profile)
    if profile:
        print_rank0(f"self_attn_bwd: attn_bda_time:{bda_time},attn_linear_dgrad_time:{linear_dgrad_time},attn_linear_wgrad_time:{linear_wgrad_time},attn_linear_gather_time:{linear_gather_time},attn_attn_time:{attn_time},attn_column_dgrad_time:{column_dgrad_time},ew_time:{attn_ew_bwd},attn_column_wgrad_time:{column_wgrad_time},attn_column_gather_time:{column_gather_time},attn_column_reduce_scatter_time:{column_reduce_scatter_time},attn_ln_bwd_time:{ln_bwd_time}")
    if "bda_attn_bwd" in time_dict:
        print_rank0(f"sssssssssssssssssssssssssss")
        time_dict["bda_attn_bwd"] += bda_time
        time_dict["gemm_dgrad_attn_l"] += linear_dgrad_time
        time_dict["gemm_wgrad_attn_l"] += linear_wgrad_time
        time_dict["allgather_attn_bwd"] += linear_gather_time
        time_dict["attn_ew_bwd"] +=attn_ew_bwd
        time_dict["attn_bwd"] += attn_time.item()
        time_dict["gemm_dgrad_attn_c"] += column_dgrad_time
        time_dict["gemm_wgrad_attn_c"] += column_wgrad_time
        time_dict["allgather_attn_c_bwd"] += column_gather_time
        time_dict["reduce_scatter_attn_c_bwd"] += column_reduce_scatter_time
        time_dict["ln_attn_bwd"] += ln_bwd_time       
    else:
        time_dict["bda_attn_bwd"] = bda_time
        time_dict["gemm_dgrad_attn_l"] = linear_dgrad_time
        time_dict["gemm_wgrad_attn_l"] = linear_wgrad_time
        time_dict["allgather_attn_bwd"] = linear_gather_time
        time_dict["attn_ew_bwd"] =attn_ew_bwd
        time_dict["attn_bwd"] = attn_time.item()
        time_dict["gemm_dgrad_attn_c"] = column_dgrad_time
        time_dict["gemm_wgrad_attn_c"] = column_wgrad_time
        time_dict["allgather_attn_c_bwd"] = column_gather_time
        time_dict["reduce_scatter_attn_c_bwd"] = column_reduce_scatter_time
        time_dict["ln_attn_bwd"] = ln_bwd_time     
    return column_dgrad

def main():
    global time_dict
    args = parse()
    if not dist.is_initialized():
        dist.init_process_group(backend='nccl')
    device = torch.device(f"cuda:{args.local_rank}")
    torch.cuda.set_device(device)
    input,attn_ln_weight,attn_column_weight,attn_linear_weight,attn_ln_bias,grad_output,cu_seqlens_q,cu_seqlens_k = initialize_attn_data(args)
    mlp_ln_weight,mlp_column_weight,mlp_linear_weight,mlp_ln_bias = initialize_mlp_data(args)
    
    for i in range(10):
        if i ==9:
            cofnsys.start()
        # torch.cuda.synchronize()
        # start = time.time()
        if i ==1:
            time_dict={}
        attn_output,attn_mu,attn_rsigma,attn_ln_out,q,k,v,out_padded,softmax_lse,p,rng_stat,attn_mask,attn_ln_input,attn_linear_input,cu_seqlens_q,cu_seqlens_k = self_attn(args,input,attn_ln_weight,attn_column_weight,attn_linear_weight,attn_ln_bias,args.num_attention_heads,cu_seqlens_q,cu_seqlens_k,True)
        mlp_output,mlp_mu,mlp_rsigma,mask,layernorm_column_output,mlp_ln_out,mlp_ln_input,mlp_linear_input = mlp(args,attn_output,mlp_column_weight,mlp_ln_weight,mlp_linear_weight,mlp_ln_bias,True)
        # torch.cuda.synchronize()
        # fwd_time = time.time()-start
        # start = time.time()
        mlp_output_dgrad = mlp_bwd(args,grad_output,mask,mlp_linear_weight,mlp_linear_input ,mlp_ln_input,mlp_ln_out,mlp_rsigma,mlp_mu,mlp_ln_weight,layernorm_column_output,mlp_column_weight,True)
        attn_output_dgrad = self_attn_bwd(args,rng_stat,mlp_output_dgrad,attn_mask,attn_linear_weight,attn_linear_input,attn_ln_input,attn_ln_out,attn_rsigma,attn_mu,attn_ln_weight,attn_column_weight,q,k,v,out_padded,softmax_lse,cu_seqlens_q,cu_seqlens_k,True)   
        # torch.cuda.synchronize()
        # bwd_time = time.time()-start
        # print_rank0(f"fwd_time:{fwd_time*1000},bwd_time:{bwd_time*1000}")
        # if i==9:
            # cofnsys.stop()
        if i==9:
            all_time = 0
            comm_time=0
            for key in time_dict:
                time_dict[key] = time_dict[key] / 9
                all_time+=time_dict[key]
            comm_time+=time_dict["reduce_scatter_attn"]+time_dict["allgather_attn"]+time_dict["allgather_mlp"]+time_dict["reduce_scatter_mlp"]+time_dict["allgather_attn_bwd"]+time_dict["allgather_mlp_bwd"]
            
            print_rank0(time_dict)
            test_csv = cofcsv("dcllm_ops")
            test_csv.write(time_dict)
            cofcsv.save(root_dir="/data/haiqwa/jhe/DCLLM/")
            print_rank0(f"comm ratio ={comm_time/all_time}")
            cofnsys.stop()
    # if torch.distributed.get_rank()==0:
    #      print(f"output.size():{attn_output_dgrad.size()}")
if __name__ == "__main__":
    main()