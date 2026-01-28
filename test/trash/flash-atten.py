from dhellam._Clib import pymha_varlen_fwd, pymha_varlen_bwd
import torch


def flops(batch, seqlen, headdim, nheads, causal, mode="fwd"):
    assert mode in ["fwd", "bwd", "fwd_bwd"]
    f = 4 * batch * seqlen**2 * nheads * headdim // (2 if causal else 1)
    return f if mode == "fwd" else (2.5 * f if mode == "bwd" else 3.5 * f)

mb=5
seq_len=2048
hidden_size = 2048
tp_size=1
num_head = 32
headdim=64

q= torch.randn(10240, 32, 64, dtype=torch.float16,device='cuda:0')
k = torch.randn(10240, 32, 64, dtype=torch.float16,device='cuda:0')
v = torch.randn(10240, 32, 64, dtype=torch.float16,device='cuda:0')
cu_seqlens_k = torch.tensor([0, 2048, 4096, 6144, 8192, 10240], device='cuda:0', dtype=torch.int32)
cu_seqlens_q = torch.tensor([0, 2048, 4096, 6144, 8192, 10240], device='cuda:0', dtype=torch.int32)

time_average=0
test_list=[]
time_warmup=0
warm_list=[]
warmup_iter =5
test_iter= 10
sm_count = 0
for i in range(warmup_iter):
    out, q, k, v, out_padded, softmax_lse, S_dmask, rng_state,return_time = pymha_varlen_fwd(
        q,
        k,
        v,
        cu_seqlens_q,
        cu_seqlens_k,
        2048,
        2048,
        0.1,
        0.125,
        True,
        False,
        sm_count,
        True)
    time_warmup+=float(return_time[0])
    warm_list.append(float(return_time[0]))

for i in range(test_iter):
    out, q, k, v, out_padded, softmax_lse, S_dmask, rng_state,return_time = pymha_varlen_fwd(
        q,
        k,
        v,
        cu_seqlens_q,
        cu_seqlens_k,
        2048,
        2048,
        0.1,
        0.125,
        True,
        False,
        sm_count,
        True)
    time_average+= float(return_time[0])
    test_list.append(float(return_time[0]))

time_average/=test_iter
time_warmup/=warmup_iter

print("Average time of warmup FA is ", time_warmup," time list is ", warm_list)
print("Average time of FA is ", time_average," time list is ", test_list)

TFLOPs = flops(mb,seq_len,headdim,num_head,True,"fwd")/(10**12)
elasped_time = float(time_average)/(10**3)
print("TFLOPs of FA is ", TFLOPs)
print("Elapsed time is ", elasped_time)
print("TFLOPS of FA is ", TFLOPs/elasped_time)



dout = torch.randn(10240, 32, 64, dtype=torch.float16,device='cuda:0')
for i in range(warmup_iter): 
    dq, dk, dv, softmax_d,bwd_time_tensor = pymha_varlen_bwd(dout,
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
                True)

bwd_time_average=0
for i in range(test_iter):
    dq, dk, dv, softmax_d,bwd_time_tensor = pymha_varlen_bwd(dout,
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
                5,
                True)
    bwd_time_average+=float(bwd_time_tensor[0])

bwd_time_average/=test_iter

TFLOPs = flops(mb,seq_len,headdim,num_head,True,"bwd")/(10**12)
elasped_time = float(bwd_time_average)/(10**3)
print("TFLOPs of FA bwd is ", TFLOPs)
print("Elapsed time bwd is ", elasped_time)
print("TFLOPS of FA bwd is ", TFLOPs/elasped_time)



# q = torch.randn(4096,32,128,dtype=torch.float16,device="cuda:0")
# k = torch.randn(4096,32,128,dtype=torch.float16,device="cuda:0")
# v = torch.randn(4096,32,128,dtype=torch.float16,device="cuda:0")
# out_ = torch.empty(4096,32,128,dtype=torch.float16,device="cuda:0")

# cu_seqlens_q = torch.tensor([0, 4096], device='cuda:0', dtype=torch.int32)
# cu_seqlens_k = torch.tensor([0, 4096], device='cuda:0', dtype=torch.int32)

# max_seqlen_q = 4096
# max_seqlen_k = 4096

# p_dropout = 0.1
# softmax_scale = 0.1

# causal = True

# window_size_left = -1
# window_size_right = 0

# return_softmax = False

# pymha_varlen_fwd(
#     q,
#     k,
#     v,
#     out_,
#     cu_seqlens_q,
#     cu_seqlens_k,
    
#     None,
#     None,

#     max_seqlen_q,
#     max_seqlen_k,

#     p_dropout,
#     softmax_scale,
#     False,
#     causal,

#     window_size_left,
#     window_size_right,

#     return_softmax,
#     None
# )
# print(out_)
