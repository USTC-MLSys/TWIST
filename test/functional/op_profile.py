import sys
sys.path.insert(0,'/data/haiqwa/gpt/gpt/code/DCLLM')
import torch
import torch.distributed
from dcllm.benchmark import benchmark_ms
from dhellam._Clib import pygemm
from dcllm.layernorm import pylayernorm_fwd, pylayernorm_bwd
from dcllm.swiglu import swiglu, swiglu_back
from dhellam._Clib import pymha_varlen_fwd, pymha_varlen_bwd
from dcllm.bda import bda_fwd, bda_bwd
from dcllm.common import print_rank0
from collections import defaultdict
import csv
from dcllm.megatron import initialize_dcllm_megatron
import os
args = initialize_dcllm_megatron(os.getenv('MegaPath',None))


B = args.micro_batch_size
S = args.seq_length
H = args.hidden_size
A = args.num_attention_heads
TP = args.tensor_model_parallel_size

def bda_bwd_(b,s,h,a,tp):
    input = torch.randn(b*s//tp,h,dtype=torch.float16,device="cuda")
    mask = torch.randn(b*s//tp,h,dtype=torch.float16,device="cuda")
    return [
        input,
        mask
    ], bda_bwd

def bda_(b,s,h,a,tp):
    input = torch.randn(b*s//tp,h,dtype=torch.float16,device="cuda")
    residual = torch.randn(b*s//tp,h,dtype=torch.float16,device="cuda")
    return [
        input,
        residual
    ], bda_fwd

def fa_bwd(b,s,h,a,tp):
    q =    torch.randn(b*s, a//tp, h//a, dtype=torch.float16,device='cuda')
    k =    torch.randn(b*s, a//tp, h//a, dtype=torch.float16,device='cuda')
    v =    torch.randn(b*s, a//tp, h//a, dtype=torch.float16,device='cuda')
    dout = torch.randn(b*s, a//tp, h//a, dtype=torch.float16,device='cuda')
    out =  torch.randn(b*s, a//tp, h//a, dtype=torch.float16,device='cuda')
    cu_seqlens_k = torch.tensor(list(range(0,b*s+1,s)), device='cuda', dtype=torch.int32)
    cu_seqlens_q = torch.tensor(list(range(0,b*s+1,s)), device='cuda', dtype=torch.int32)
    softmax_lse = torch.randn(b, a//tp, s, dtype=torch.float32,device='cuda')
    rng_state = torch.tensor([813829799034691,           72172], device='cuda')
    return [
        dout,
        q,
        k,
        v,
        out,
        softmax_lse,
        cu_seqlens_q,
        cu_seqlens_k,
        10240,
        10240,
        0.1,
        0.01,
        True,
        rng_state,
        False,
        0,
        True
    ], pymha_varlen_bwd

def fa_(b,s,h,a,tp):
    q = torch.randn(b*s, a//tp, h//a, dtype=torch.float16,device='cuda')
    k = torch.randn(b*s, a//tp, h//a, dtype=torch.float16,device='cuda')
    v = torch.randn(b*s, a//tp, h//a, dtype=torch.float16,device='cuda')
    cu_seqlens_k = torch.tensor(list(range(0,b*s+1,s)), device='cuda', dtype=torch.int32)
    cu_seqlens_q = torch.tensor(list(range(0,b*s+1,s)), device='cuda', dtype=torch.int32)
    return [
        q,
        k,
        v,
        cu_seqlens_q,
        cu_seqlens_k,
        s,
        s,
        0.1,
        0.125,
        True,
        False,
        0,
        False], pymha_varlen_fwd

def swiglu_bwd(b,s,h,a,tp):
    dgrad = torch.randn(b*s,2*h//tp,dtype=torch.float16,device="cuda")
    input = torch.randn(b*s,4*h//tp,dtype=torch.float16,device="cuda")

    return [
        dgrad,
        input
    ], swiglu_back

def swiglu_(b,s,h,a,tp):
    input = torch.randn(b*s,4*h//tp,dtype=torch.float16,device="cuda")
    return [input,], swiglu

def ln_bwd(b,s,h,a,tp):
    input = torch.randn(b*s//tp,h, dtype=torch.float16, device='cuda')
    doutput= torch.randn(b*s//tp,h, dtype=torch.float16, device='cuda')
    weight = torch.randn(h, dtype=torch.float16,device="cuda")
    bias =torch.randn(h, dtype=torch.float16,device="cuda")
    mu= torch.randn(b*s//tp, dtype=torch.float32,device="cuda")
    rsigma= torch.randn(b*s//tp, dtype=torch.float32,device="cuda")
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

def ln_(b,s,h,a,tp):
    input = torch.randn(b*s//tp,h,dtype=torch.float16,device="cuda")
    weight = torch.randn(h,dtype=torch.float16,device="cuda")
    bias = torch.randn(h,dtype=torch.float16,device="cuda")
    input_args = [input,weight,bias,0.9,0,False,None,False]
    return input_args, pylayernorm_fwd

def gemm(b,s,h,a,tp):
    def get_cublas_workspace_size_bytes() -> None:
        """Return 32 MiB if using hopper, 4 MiB for all other architectures."""
        if torch.cuda.get_device_properties(torch.cuda.current_device()).major >= 9:
            return 33_554_432
        return 4_194_304
    def get_workspace() -> torch.Tensor:
        """Returns workspace for cublas."""
        _cublas_workspace = torch.empty(
            get_cublas_workspace_size_bytes(), dtype=torch.uint8, device="cuda"
        )
        return _cublas_workspace
    workspace = get_workspace()
    input = torch.randn(b*s,2*h//tp,dtype=torch.float16,device="cuda")
    weight = torch.randn(2*h//tp,h,dtype=torch.float16,device="cuda")
    output = torch.randn(b*s,h,dtype=torch.float16,device="cuda")
    return [weight,input,output,workspace,workspace.shape[0],False,False,False,0,False], pygemm

op_table_fwd = {
    "gemm": gemm,
    "bda": bda_,
    "ln": ln_,
    "swiglu": swiglu_,
    "fa": fa_,
}
op_table_bwd = {
    "gemm": gemm,
    "bda_bwd": bda_bwd_,
    "ln_bwd": ln_bwd,
    "swiglu_bwd": swiglu_bwd,
    "fa_bwd": fa_bwd
}

SPEEDUP=0
def test(fn1_str, fn2_str):
    global SPEEDUP
    s1 = torch.cuda.Stream()
    s2 = torch.cuda.Stream()
    fn1 = op_table_fwd[fn1_str]
    fn2 = op_table_bwd[fn2_str]
    benchmark_ms(             1,s1,s2,fn1,fn2,B,S,H,A,TP)
    benchmark_ms(             1,s1,s1,fn1,fn2,B,S,H,A,TP)
    benchmark_ms(             1,s2,s2,fn1,fn2,B,S,H,A,TP)
    torch.cuda.synchronize()
    seq_time =  benchmark_ms(50,s1,s1,fn1,fn2,B,S,H,A,TP)
    torch.cuda.synchronize()
    para_time = benchmark_ms(50,s1,s2,fn1,fn2,B,S,H,A,TP)
    SPEEDUP = seq_time/para_time
    print_rank0(f"[{fn1_str} - {fn2_str}] speedup: {seq_time/para_time}")
    return seq_time/para_time

keys_fwd = list(op_table_fwd.keys())
keys_bwd = list(op_table_bwd.keys())
result_table = defaultdict(lambda: {})

if torch.distributed.get_rank()==0:
    BLACK_LIST = []
    for i in range(len(keys_fwd)):
        for j in range(len(keys_bwd)):
            result_table[keys_fwd[i], keys_bwd[j]] = test(keys_fwd[i],keys_bwd[j])
            if SPEEDUP < 1.01:
                BLACK_LIST.append((keys_fwd[i], keys_bwd[j]))
    if torch.distributed.get_rank()==0:
        with open('black_list.txt','w') as fp:
            fp.write(str(BLACK_LIST))
    print_rank0(f"BLACK_LIST: ", BLACK_LIST)
torch.distributed.barrier()

# rows = sorted(set(key[0] for key in result_table))
# columns = sorted(set(key[1] for key in result_table))
# matrix = [[None] * (len(columns) + 1) for _ in range(len(rows) + 1)]
# matrix[0][0] = 'Operation'
# for index, column in enumerate(columns, start=1):
#     matrix[0][index] = column
# for i, row in enumerate(rows, start=1):
#     matrix[i][0] = row
#     for j, col in enumerate(columns, start=1):
#         matrix[i][j] = result_table.get((row, col), '')  # Default to empty if no data exists

# CSV file name
# file_name = 'output.csv'

# Write the matrix to a CSV file
# with open(file_name, mode='w', newline='') as file:
#     writer = csv.writer(file)
#     for row in matrix:
#         writer.writerow(row)