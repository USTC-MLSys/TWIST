from dhellam._Clib import pymha_varlen_fwd, pymha_varlen_bwd
import torch
torch.cuda.memory._record_memory_history(max_entries=100000)
def compute_qk(tp_size,seq,hidden,mb,num_attention_head):
    qk_macs = seq*seq*mb*hidden/tp_size
    return qk_macs*2,qk_macs

def compute_softmax(tp_size,seq,hidden,mb,num_attention_head):
    softmax_flops = 3*seq*seq*mb*num_attention_head/tp_size
    return softmax_flops

def compute_softmaxv(tp_size,seq,hidden,mb,num_attention_head):
    softmaxv_macs = seq*seq*mb*hidden/tp_size
    return 2*softmaxv_macs,softmaxv_macs

mb=5
seq_len=2048
hidden_size = 2048
tp_size=1
num_head = 32

q= torch.randn(mb*seq_len, 32, 64, dtype=torch.float16,device='cuda:0')
k = torch.randn(mb*seq_len, 32, 64, dtype=torch.float16,device='cuda:0')
v = torch.randn(mb*seq_len, 32, 64, dtype=torch.float16,device='cuda:0')
cu_seqlens_k = torch.tensor([0, 2048, 4096, 6144, 8192, 10240], device='cuda:0', dtype=torch.int32)
cu_seqlens_q = torch.tensor([0, 2048, 4096, 6144, 8192, 10240], device='cuda:0', dtype=torch.int32)
out, q, k, v, out_padded, softmax_lse, S_dmask, rng_state, time = pymha_varlen_fwd(
        q,
        k,
        v,
        cu_seqlens_q,
        cu_seqlens_k,
        2048,
        2048,
        0.1,
        0.125,
        False,
        False,
        0,
        True
)

TFLOPs = (compute_qk(tp_size,seq_len,hidden_size,mb,num_head)[0]+ compute_softmax(tp_size,seq_len,hidden_size,mb,num_head) +compute_softmaxv(tp_size,seq_len,hidden_size,mb,num_head)[0])/(10**12)
elasped_time = float(time[0])/(10**3)

print("TFLOPs of FA is ", TFLOPs)
print("Elapsed time is ", elasped_time)
print("TFLOPS of FA is ", TFLOPs/elasped_time)
dout = torch.randn_like(out)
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
                True,
                torch.cuda.Stream().cuda_stream)
torch.cuda.synchronize()
torch.cuda.memory._dump_snapshot(f"mem_use.pickle")
torch.cuda.memory._record_memory_history(enabled=None)
