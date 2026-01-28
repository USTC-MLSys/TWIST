import sys
sys.path.insert(0,'/data/haiqwa/jhe/DCLLM')
from dcllm.swiglu import  swiglu_back
import torch
import torch.distributed
from dcllm.benchmark import benchmark_ms, benchmark_ms_ops
from dhellam._Clib import pygemm
from dcllm.layernorm import pylayernorm_fwd, pylayernorm_bwd
from dcllm.swiglu import swiglu
from dhellam._Clib import pymha_varlen_fwd, pymha_varlen_bwd
from dcllm.bda import bda_fwd, bda_bwd
from dcllm.common import print_rank0
from dcllm import reduce_scatter_along_first_dim,gather_along_first_dim,pymha_varlen_fwd
from torch import matmul
from collections import defaultdict
import csv
from dcllm.megatron import initialize_dcllm_megatron
import os
from cofutils import cofnsys
args = initialize_dcllm_megatron("/data/haiqwa/gpt/gpt/code/Megatron-LM-Core-v0.5.0")

op_names_table = {
    'allgather_attn': 0,
    'allgather_attn_bwd': 1,
    'allgather_mlp': 2,
    'allgather_mlp_bwd': 3,
    'reduce_scatter_attn': 4,
    'reduce_scatter_mlp': 5,
    'gemm_dgrad_attn_c_allgather_attn_c_bwd': 6,
    'gemm_dgrad_mlp_c_allgather_mlp_c_bwd': 7,
    'gemm_wgrad_attn_c_reduce_scatter_attn_c_bwd': 8,
    'gemm_wgrad_mlp_c_reduce_scatter_mlp_c_bwd': 9,
    'attn_bwd': 10,
    'fl_attn': 11,
    'bda_attn': 12,
    'bda_mlp': 13,
    'bda_attn_bwd': 14,
    'bda_mlp_bwd': 15,
    'gemm_attn_c': 16,
    'gemm_attn_l': 17,
    'gemm_dgrad_attn_l': 18,
    'gemm_dgrad_mlp_l': 19,
    'gemm_mlp_c': 20,
    'gemm_mlp_l': 21,
    'gemm_wgrad_attn_l': 22,
    'gemm_wgrad_mlp_l': 23,
    'ln_attn': 24,
    'ln_mlp': 25,
    'ln_attn_bwd': 26,
    'ln_mlp_bwd': 27,
    'swiglu_bwd': 28,
    'swiglu_mlp': 29
}


B = args.micro_batch_size
S = args.seq_length
H = args.hidden_size
A = args.num_attention_heads
TP = args.tensor_model_parallel_size
FFN = args.ffn_hidden_size
print_rank0(f"dcllm config B:{B} S:{S} H:{H},TP:{TP},FFN:{FFN}")
def bda_bwd_(b,s,h,a,tp,ffn):
    input = torch.randn(b*s//tp,h,dtype=torch.float16,device=f"cuda:{torch.cuda.current_device()}")
    mask = torch.randn(b*s//tp,h,dtype=torch.float16,device=f"cuda:{torch.cuda.current_device()}")
    return [
        input,
        mask
    ], bda_bwd

def bda_(b,s,h,a,tp,ffn):
    input = torch.randn(b*s//tp,h,dtype=torch.float16,device=f"cuda:{torch.cuda.current_device()}")
    residual = torch.randn(b*s//tp,h,dtype=torch.float16,device=f"cuda:{torch.cuda.current_device()}")
    return [
        input,
        residual
    ], bda_fwd

def attn_bwd(out,dout,cu_seqlens_k,cu_seqlens_q,softmax_lse,rng_state,q,k,v,b,s,h,a,tp):
        grad_output = out
        new_tensor_shape = grad_output.size()[:-1] + (
            a//tp,
            (h//a))
        #[bs,h//tp] ->[bs,nh//tp,hn]
        grad_output = grad_output.view(*new_tensor_shape).contiguous()
        dq,dk,dv,*_= pymha_varlen_bwd(grad_output
                                                            ,q
                                                            ,k
                                                            ,v
                                                            ,dout
                                                            ,softmax_lse
                                                            ,cu_seqlens_q
                                                            ,cu_seqlens_k
                                                            ,s
                                                            ,s
                                                            ,0.1
                                                            ,0.125
                                                            ,True
                                                            ,rng_state
                                                            ,False
                                                            ,0
                                                            ,False)
        dq = dq[..., : grad_output.shape[-1]]
        dk = dk[..., : grad_output.shape[-1]]
        dv = dv[..., : grad_output.shape[-1]]
        #mixed_dqkv = [bs,hn//tp,3hn]
        mixed_dqkv = torch.cat((dq, dk, dv), dim=2)
        #[bs,3h//tp]
        dgrad_output = mixed_dqkv.view(mixed_dqkv.shape[0],-1)
        return dgrad_output,False

def fa_bwd(b,s,h,a,tp,ffn):
    q =    torch.randn(b*s, a//tp, h//a, dtype=torch.float16,device=f"cuda:{torch.cuda.current_device()}")
    k =    torch.randn(b*s, a//tp, h//a, dtype=torch.float16,device=f"cuda:{torch.cuda.current_device()}")
    v =    torch.randn(b*s, a//tp, h//a, dtype=torch.float16,device=f"cuda:{torch.cuda.current_device()}")
    dout = torch.randn(b*s, a//tp, h//a, dtype=torch.float16,device=f"cuda:{torch.cuda.current_device()}")
    out =  torch.randn(b*s, h//tp, dtype=torch.float16,device=f"cuda:{torch.cuda.current_device()}")
    cu_seqlens_k = torch.tensor(list(range(0,b*s+1,s)), device=f"cuda:{torch.cuda.current_device()}", dtype=torch.int32)
    cu_seqlens_q = torch.tensor(list(range(0,b*s+1,s)), device=f"cuda:{torch.cuda.current_device()}", dtype=torch.int32)
    softmax_lse = torch.randn(b, a//tp, s, dtype=torch.float32,device=f"cuda:{torch.cuda.current_device()}")
    rng_state = torch.tensor([813829799034691,           72172], device=f"cuda:{torch.cuda.current_device()}")
    return [out,dout,cu_seqlens_k,cu_seqlens_q,softmax_lse,rng_state,q,k,v,b,s,h,a,tp], attn_bwd

def attn(qkv,cu_seqlens_q,cu_seqlens_kv,b,s,h,a,tp):
        new_tensor_shape = qkv.size()[:-1] + (
            a//tp,
            (h//a)*3)
        #[bs,3*h//tp]->[bs,nh//tp,3*h//nh]
        # print_rank0(f"qkv:{qkv.size()}")
        mixed_qkv = qkv.view(*new_tensor_shape)
        split_arg_list = [
            h//a,
            h//a,
            h//a
        ]
        #[bs,nh//tp,3*h//nh]->3*[bs, nh//tp, hn] hn==head hidden
        (query, key, value) = torch.split(mixed_qkv, split_arg_list, dim=2,)
        q, k, v = [x.contiguous()
                for x in (query, key, value)]
        attn_output, q_padded,k_padded,v_padded,out_padded,softmax_lse, p, rng_state = pymha_varlen_fwd(
                    q,
                    k,
                    v,
                    cu_seqlens_q,
                    cu_seqlens_kv,
                    s,
                    s,
                    0.1,
                    0.125,
                    True,
                    False,
                    0,
                    False
                )
        output = attn_output.view(b,s, -1).contiguous()
        return output,False

def fa_(b,s,h,a,tp,ffn):
    qkv = torch.randn(b*s,3*h//tp, dtype=torch.float16,device=f"cuda:{torch.cuda.current_device()}")
    cu_seqlens_k = torch.tensor(list(range(0,b*s+1,s)), device=f"cuda:{torch.cuda.current_device()}", dtype=torch.int32)
    cu_seqlens_q = torch.tensor(list(range(0,b*s+1,s)), device=f"cuda:{torch.cuda.current_device()}", dtype=torch.int32)
    return [
        qkv,
        cu_seqlens_q,
        cu_seqlens_k,
        b
        ,s
        ,h
        ,a
        ,tp
    ],attn

def swiglu_bwd(b,s,h,a,tp,ffn):
    dgrad = torch.randn(b*s,2*h//tp,dtype=torch.float16,device=f"cuda:{torch.cuda.current_device()}")
    input = torch.randn(b*s,4*h//tp,dtype=torch.float16,device=f"cuda:{torch.cuda.current_device()}")

    return [
        dgrad,
        input
    ], swiglu_back

def swiglu_(b,s,h,a,tp,ffn):
    input = torch.randn(b*s,4*h//tp,dtype=torch.float16,device=f"cuda:{torch.cuda.current_device()}")
    return [input,], swiglu

def ln_bwd(b,s,h,a,tp,ffn):
    input = torch.randn(b*s//tp,h, dtype=torch.float16, device=f"cuda:{torch.cuda.current_device()}")
    doutput= torch.randn(b*s//tp,h, dtype=torch.float16, device=f"cuda:{torch.cuda.current_device()}")
    weight = torch.randn(h, dtype=torch.float16,device=f"cuda:{torch.cuda.current_device()}")
    bias =torch.randn(h, dtype=torch.float16,device=f"cuda:{torch.cuda.current_device()}")
    mu= torch.randn(b*s//tp, dtype=torch.float32,device=f"cuda:{torch.cuda.current_device()}")
    rsigma= torch.randn(b*s//tp, dtype=torch.float32,device=f"cuda:{torch.cuda.current_device()}")
    return [
        doutput,
        input,
        mu,
        rsigma,
        weight,
        0,
        False,
        None,
        False
    ], pylayernorm_bwd

def ln_(b,s,h,a,tp,ffn):
    input = torch.randn(b*s//tp,h,dtype=torch.float16,device=f"cuda:{torch.cuda.current_device()}")
    weight = torch.randn(h,dtype=torch.float16,device=f"cuda:{torch.cuda.current_device()}")
    bias = torch.randn(h,dtype=torch.float16,device=f"cuda:{torch.cuda.current_device()}")
    input_args = [input,weight,bias,0.9,0,False,None,False]
    return input_args, pylayernorm_fwd

# def gemm_attn_c(b,s,h,a,tp,ffn):
#     def get_cublas_workspace_size_bytes() -> None:
#         """Return 32 MiB if using hopper, 4 MiB for all other architectures."""
#         if torch.cuda.get_device_properties(torch.cuda.current_device()).major >= 9:
#             return 33_554_432
#         return 4_194_304
#     def get_workspace() -> torch.Tensor:
#         """Returns workspace for cublas."""
#         _cublas_workspace = torch.empty(
#             get_cublas_workspace_size_bytes(), dtype=torch.uint8, device=f"cuda:{torch.cuda.current_device()}"
#         )
#         return _cublas_workspace
#     workspace = get_workspace()
#     input = torch.randn(b*s,h,dtype=torch.float16,device=f"cuda:{torch.cuda.current_device()}")
#     weight = torch.randn(h,3*h//tp,dtype=torch.float16,device=f"cuda:{torch.cuda.current_device()}")
#     output = torch.randn(b*s,3*h//tp,dtype=torch.float16,device=f"cuda:{torch.cuda.current_device()}")
#     return [weight,input,output,workspace,workspace.shape[0],False,False,False,0,False], pygemm

def gemm_attn_c(b,s,h,a,tp,ffn):
    input = torch.randn(b*s,h,dtype=torch.float16,device=f"cuda:{torch.cuda.current_device()}")
    weight = torch.randn(h,3*h//tp,dtype=torch.float16,device=f"cuda:{torch.cuda.current_device()}")
    # output = torch.randn(b*s,3*h//tp,dtype=torch.float16,device=f"cuda:{torch.cuda.current_device()}")
    return [input,weight], matmul

# def gemm_attn_c_wgrad(b,s,h,a,tp,ffn):
#     def get_cublas_workspace_size_bytes() -> None:
#         """Return 32 MiB if using hopper, 4 MiB for all other architectures."""
#         if torch.cuda.get_device_properties(torch.cuda.current_device()).major >= 9:
#             return 33_554_432
#         return 4_194_304
#     def get_workspace() -> torch.Tensor:
#         """Returns workspace for cublas."""
#         _cublas_workspace = torch.empty(
#             get_cublas_workspace_size_bytes(), dtype=torch.uint8, device=f"cuda:{torch.cuda.current_device()}"
#         )
#         return _cublas_workspace
#     workspace = get_workspace()
#     input = torch.randn(3*h//tp,b*s,dtype=torch.float16,device=f"cuda:{torch.cuda.current_device()}")
#     weight = torch.randn(b*s,h,dtype=torch.float16,device=f"cuda:{torch.cuda.current_device()}")
#     output = torch.randn(3*h//tp,h,dtype=torch.float16,device=f"cuda:{torch.cuda.current_device()}")
#     return [weight,input,output,workspace,workspace.shape[0],False,False,False,0,False], pygemm

def gemm_attn_c_wgrad(b,s,h,a,tp,ffn):
    input = torch.randn(b*s,3*h//tp,dtype=torch.float16,device=f"cuda:{torch.cuda.current_device()}")
    weight = torch.randn(b*s,h,dtype=torch.float16,device=f"cuda:{torch.cuda.current_device()}")
    input = torch.transpose(input,dim0=0,dim1=1)
    # print(f"input:{input.size()} weight:{weight.size()}")
    return [input,weight], matmul

def gemm_attn_c_dgrad(b,s,h,a,tp,ffn):
    input = torch.randn(b*s,3*h//tp,dtype=torch.float16,device=f"cuda:{torch.cuda.current_device()}")
    weight = torch.randn(3*h//tp,h,dtype=torch.float16,device=f"cuda:{torch.cuda.current_device()}")
    return [input,weight], matmul

def gemm_attn_l(b,s,h,a,tp,ffn):
    input = torch.randn(b*s,h//tp,dtype=torch.float16,device=f"cuda:{torch.cuda.current_device()}")
    weight = torch.randn(h//tp,h,dtype=torch.float16,device=f"cuda:{torch.cuda.current_device()}")
    
    return [input,weight], matmul

def gemm_attn_l_wgrad(b,s,h,a,tp,ffn):
    input = torch.randn(b*s,h,dtype=torch.float16,device=f"cuda:{torch.cuda.current_device()}")
    weight = torch.randn(b*s,h//tp,dtype=torch.float16,device=f"cuda:{torch.cuda.current_device()}")
    input = torch.transpose(input,dim0=0,dim1=1)
    return [input,weight], matmul

def gemm_attn_l_dgrad(b,s,h,a,tp,ffn):
    input = torch.randn(b*s,h,dtype=torch.float16,device=f"cuda:{torch.cuda.current_device()}")
    weight = torch.randn(h,h//tp,dtype=torch.float16,device=f"cuda:{torch.cuda.current_device()}")
    
    return [input,weight], matmul


def gemm_mlp_c(b,s,h,a,tp,ffn):
    input = torch.randn(b*s,h,dtype=torch.float16,device=f"cuda:{torch.cuda.current_device()}")
    weight = torch.randn(h,2*ffn//tp,dtype=torch.float16,device=f"cuda:{torch.cuda.current_device()}")
    return [input,weight], matmul

def gemm_mlp_c_wgrad(b,s,h,a,tp,ffn):
    input = torch.randn(b*s,2*ffn//tp,dtype=torch.float16,device=f"cuda:{torch.cuda.current_device()}")
    input = torch.transpose(input,dim0=0,dim1=1)
    weight = torch.randn(b*s,h,dtype=torch.float16,
    device=f"cuda:{torch.cuda.current_device()}")
    return [input,weight], matmul

def gemm_mlp_c_dgrad(b,s,h,a,tp,ffn):
    input = torch.randn(b*s,2*ffn//tp,dtype=torch.float16,device=f"cuda:{torch.cuda.current_device()}")
    weight = torch.randn(2*ffn//tp,h,dtype=torch.float16,device=f"cuda:{torch.cuda.current_device()}")
    output = torch.randn(b*s,h,dtype=torch.float16,device=f"cuda:{torch.cuda.current_device()}")
    return [input,weight], matmul

def gemm_mlp_l(b,s,h,a,tp,ffn):
    input = torch.randn(b*s,ffn//tp,dtype=torch.float16,device=f"cuda:{torch.cuda.current_device()}")
    weight = torch.randn(ffn//tp,h,dtype=torch.float16,device=f"cuda:{torch.cuda.current_device()}")
    output = torch.randn(b*s,h,dtype=torch.float16,device=f"cuda:{torch.cuda.current_device()}")
    print_rank0(f"input:{input.size()} weight:{weight.size()}")
    return [input,weight], matmul

def gemm_mlp_l_wgrad(b,s,h,a,tp,ffn):
    input = torch.randn(b*s,h,dtype=torch.float16,device=f"cuda:{torch.cuda.current_device()}")
    weight = torch.randn(b*s,ffn//tp,dtype=torch.float16,device="cuda")
    input = torch.transpose(input,dim0=0,dim1=1)
    
    output = torch.randn(h,ffn//tp,dtype=torch.float16,device=f"cuda:{torch.cuda.current_device()}")
    return [input,weight], matmul

def gemm_mlp_l_dgrad(b,s,h,a,tp,ffn):
    input = torch.randn(b*s,h,dtype=torch.float16,device=f"cuda:{torch.cuda.current_device()}")
    weight = torch.randn(h,ffn//tp,dtype=torch.float16,device=f"cuda:{torch.cuda.current_device()}")
    output = torch.randn(b*s,ffn//tp,dtype=torch.float16,device=f"cuda:{torch.cuda.current_device()}")
    return [input,weight], matmul

def reduce_scatter(b,s,h,a,tp,ffn):
    input = torch.randn(b*s,h,dtype=torch.float16,device=f"cuda:{torch.cuda.current_device()}")
    return [input,tp,None,True,False],reduce_scatter_along_first_dim

def allgather(b,s,h,a,tp,ffn):
    input = torch.randn(b*s//tp,h,dtype=torch.float16,device=f"cuda:{torch.cuda.current_device()}")
    return [input,tp,None,True,False],gather_along_first_dim


op_table_fwd = {
    "ln_attn":ln_,
    "allgather_attn":allgather,
    "gemm_attn_c":gemm_attn_c,
    "fl_attn":fa_,
    "gemm_attn_l":gemm_attn_l,
    "reduce_scatter_attn": reduce_scatter,
    "bda_attn":bda_,
    "ln_mlp":ln_,
    "allgather_mlp":allgather,
    "gemm_mlp_c":gemm_mlp_c,
    "swiglu_mlp":swiglu_,
    "gemm_mlp_l":gemm_mlp_l,
    "reduce_scatter_mlp": reduce_scatter,
    "bda_mlp":bda_,
}
op_table_bwd = {
    "bda_mlp_bwd":bda_bwd_,
    "allgather_mlp_bwd":allgather,
    "gemm_dgrad_mlp_l":gemm_mlp_l_dgrad,
    "gemm_wgrad_mlp_l":gemm_mlp_l_wgrad,
    "swiglu_bwd":swiglu_bwd,
    "gemm_dgrad_mlp_c":gemm_mlp_c_dgrad,
    "allgather_mlp_c_bwd":allgather,
    "gemm_wgrad_mlp_c":gemm_mlp_c_wgrad,
    "reduce_scatter_mlp_c_bwd":reduce_scatter,
    "ln_mlp_bwd":ln_bwd,
    "bda_attn_bwd":bda_bwd_,
    "allgather_attn_bwd":allgather,
    "gemm_dgrad_attn_l":gemm_attn_l_dgrad,
    "gemm_wgrad_attn_l":gemm_attn_l_wgrad,
    "attn_bwd":fa_bwd,
    "gemm_dgrad_attn_c":gemm_attn_c_dgrad,
    "allgather_attn_c_bwd":allgather,
    "gemm_wgrad_attn_c":gemm_attn_c_wgrad,
    "reduce_scatter_attn_c_bwd":reduce_scatter,
    "ln_attn_bwd":ln_bwd,
}
fwd_operators = [
    [],
]
bwd_operators = [
    ["gemm_wgrad_attn_c_reduce_scatter_attn_c_bwd"],
]

# fwd_operators = [
#     ["ln_attn"],  # ln_attn
#     ["allgather_attn"],   # allgather_attn
#     ["gemm_attn_c"],
#     ["fl_attn"],
#     ["gemm_attn_l"],
#     ["gemm_attn_c","fl_attn"],
#     ["fl_attn","gemm_attn_l"],
#     ["gemm_attn_c","fl_attn","gemm_attn_l"],
#     ["reduce_scatter_attn"],
#     ["bda_attn"],
#     ["ln_mlp"],
#     ["bda_attn","ln_mlp"],
#     ["allgather_mlp"],
#     ["gemm_mlp_c"],
#     ["swiglu_mlp"],
#     ["gemm_mlp_l"],
#     ["gemm_mlp_c","swiglu_mlp"],
#     ["swiglu_mlp","gemm_mlp_l"],
#     ["gemm_mlp_c","swiglu_mlp","gemm_mlp_l"],
#     ["reduce_scatter_mlp"],
#     ["bda_mlp"],
#     [],
# ]
# bwd_operators = [
#     ["bda_mlp_bwd"],
#     ["allgather_mlp_bwd"],
#     ["gemm_dgrad_mlp_l"],
#     ["gemm_wgrad_mlp_l"],
#     ["swiglu_bwd"],
#     ["gemm_dgrad_mlp_l", "gemm_wgrad_mlp_l"],
#     ["gemm_wgrad_mlp_l", "swiglu_bwd"],
#     ["gemm_dgrad_mlp_l", "gemm_wgrad_mlp_l", "swiglu_bwd"],
#     ["gemm_dgrad_mlp_c_allgather_mlp_c_bwd"],
#     ["gemm_wgrad_mlp_c_reduce_scatter_mlp_c_bwd"],
#     ["ln_mlp_bwd"],
#     ["bda_attn_bwd"],
#     ["ln_mlp_bwd","bda_attn_bwd"],
#     ["allgather_attn_bwd"],
#     ["gemm_dgrad_attn_l"],
#     ["gemm_wgrad_attn_l"],
#     ["attn_bwd"],
#     ["gemm_dgrad_attn_l","gemm_wgrad_attn_l"],
#     ["gemm_wgrad_attn_l","attn_bwd"],
#     ["gemm_dgrad_attn_l","gemm_wgrad_attn_l","attn_bwd"],
#     ["gemm_dgrad_attn_c_allgather_attn_c_bwd"],
#     ["gemm_wgrad_attn_c_reduce_scatter_attn_c_bwd"],
#     ["ln_attn_bwd"],
#     []
# ]


SPEEDUP=0
def test(fn1_array, fn2_array):
    global SPEEDUP
    s1 = torch.cuda.Stream()
    s2 = torch.cuda.Stream()
    fn1=[]
    fn2=[]
    fn3 =None
    print_rank0(f"fn1:{fn1_array} fn2:{fn2_array}")
    for fn1_op in fn1_array:
        if "reduce_scatter" not in fn1_op and "allgather" not in fn1_op:
            fn1.append(op_table_fwd[fn1_op])
        else:
            fn3 = op_table_fwd[fn1_op]
    for fn2_op in fn2_array:
        if fn2_op == "gemm_dgrad_attn_c_allgather_attn_c_bwd":
            fn2.append(op_table_bwd["gemm_dgrad_attn_c"])
            fn3 = op_table_bwd["allgather_attn_c_bwd"]
        elif fn2_op == "gemm_wgrad_attn_c_reduce_scatter_attn_c_bwd":
            fn2.append(op_table_bwd["gemm_wgrad_attn_c"])
            fn3 = op_table_bwd["reduce_scatter_attn_c_bwd"]
        elif fn2_op == "gemm_wgrad_mlp_c_reduce_scatter_mlp_c_bwd":
            fn2.append(op_table_bwd["gemm_wgrad_mlp_c"])
            fn3 = op_table_bwd["reduce_scatter_mlp_c_bwd"]
        elif fn2_op == "gemm_dgrad_mlp_c_allgather_mlp_c_bwd":
            fn2.append(op_table_bwd["gemm_dgrad_mlp_c"])
            fn3 = op_table_bwd["allgather_mlp_c_bwd"]
        elif "reduce_scatter" not in fn2_op and "allgather" not in fn2_op:
            fn2.append(op_table_bwd[fn2_op])
        else:
            fn3 = op_table_bwd[fn2_op]
    # print_rank0(f"TP:{TP}")
    # benchmark_ms_ops(1,s1,s2,fn1,fn2,fn3,B,S,H,A,TP,FFN)
    # benchmark_ms_ops(1,s1,s1,fn1,fn2,fn3,B,S,H,A,TP,FFN)
    # benchmark_ms_ops(1,s2,s2,fn1,fn2,fn3,B,S,H,A,TP,FFN)
    
    seq_time =  benchmark_ms_ops(50,s1,s1,fn1,fn2,fn3,B,S,H,A,TP,FFN)
    # print_rank0(f"para")
    cofnsys.start()
    para_time = benchmark_ms_ops(50,s1,s2,fn1,fn2,fn3,B,S,H,A,TP,FFN)
    cofnsys.stop()
    if para_time !=0:
        SPEEDUP = seq_time/para_time
    else:
        SPEEDUP = 0
    fn1_array_num = []
    fn2_array_num = []
    for fn1_arrary_op in fn1_array:
        fn1_array_num.append(op_names_table[fn1_arrary_op])
    
    for fn2_array_op in fn2_array:
        fn2_array_num.append(op_names_table[fn2_array_op])

    print_rank0(f"[{fn1_array},{fn2_array}] speedup: {SPEEDUP} seq_time:{seq_time} para_time:{para_time}")
    if torch.distributed.get_rank()==0:
        with open('/data/haiqwa/jhe/DCLLM/op_profile.txt','a') as fp:
            fp.write(f"[{fn1_array},{fn2_array}] speedup: {SPEEDUP} seq_time:{seq_time} para_time:{para_time}\n")
        with open('/data/haiqwa/jhe/DCLLM/op_profile_num.txt','a') as fp:
            fp.write(f"[{fn1_array_num},{fn2_array_num}] speedup: {SPEEDUP} seq_time:{seq_time} para_time:{para_time}\n")
    return para_time


result_table = defaultdict(lambda: {})
for fwd_ops in fwd_operators:
    for bwd_ops in bwd_operators:
        
        if len(fwd_ops)>0 and len(bwd_ops)>0:
            fwd_comm = False
            bwd_comm = False
            if "allgather" in fwd_ops[0] or "reduce_scatter" in fwd_ops[0]:
                fwd_comm =True
            if "allgather" in bwd_ops[0] or "reduce_scatter" in bwd_ops[0]:
                bwd_comm =True
            if fwd_comm and bwd_comm:
                continue
        time = test(fwd_ops,bwd_ops)
        # if torch.distributed.get_rank==0:
        #     result_table[str(fwd_ops), str(bwd_ops)] = time 
# if torch.distributed.get_rank()==0:
#     with open('op_profile.txt','w') as fp:
#         fp.write(str(result_table))


