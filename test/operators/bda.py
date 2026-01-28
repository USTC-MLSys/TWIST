# from dhellam._Clib import pybda
from dcllm.bda import bda_fwd, bda_bwd
from torch.nn.functional import dropout
import torch
torch.cuda.memory._record_memory_history(max_entries=100000)

input = torch.randn(8, 1024,1024,dtype=torch.float16,device="cuda:0")
dgrad = torch.randn(8, 1024,1024,dtype=torch.float16,device="cuda:0")
input_detach = input.detach()
residual = torch.randn(8, 1024,1024,dtype=torch.float16,device="cuda:0")
residual_detach = residual.detach()

output = bda_fwd(input_detach, residual_detach,None,True)
print(output)
mask = output[1]
output = torch.randn(8, 1024,1024,dtype=torch.float16,device="cuda:0")
with torch.cuda.stream(torch.cuda.Stream()):
    output = bda_bwd(dgrad, mask, output,None,True)
print(output)
torch.cuda.memory._dump_snapshot(f"mem_use.pickle")
torch.cuda.memory._record_memory_history(enabled=None)

