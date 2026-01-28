from dhellam._Clib import pygelu
from torch.nn.functional import gelu
import torch

m1 = torch.randn(1024,1024,dtype=torch.float16,device="cuda:0")
o1_dcllm = torch.empty(1024,1024,dtype=torch.float16,device="cuda:0")
o1_torch = gelu(m1,approximate ='tanh')
elapsed_time = pygelu(m1,o1_dcllm, False)

assert torch.allclose(o1_dcllm, o1_torch,atol=0.01), "diff from torch gelu result"


m1 = torch.randn(8192,8192,dtype=torch.float16,device="cuda:0")
o1_dcllm = torch.empty(8192,8192,dtype=torch.float16,device="cuda:0")
o1_torch = gelu(m1,approximate ='tanh')
elapsed_time = pygelu(m1,o1_dcllm, False)

torch.cuda.synchronize()
elapsed_time_list = list()
for _ in range(10):
    elapsed_time = pygelu(m1,o1_dcllm, True)
    elapsed_time_list.append(elapsed_time)
elapsed_time_list.sort()
elapsed_time_list = elapsed_time_list[2:8]
average_time = sum(elapsed_time_list)/len(elapsed_time_list)
print("dcllm gelu: ",average_time,"ms")

elapsed_time_list = list()
start_event = torch.cuda.Event(enable_timing=True)
end_event = torch.cuda.Event(enable_timing=True)
for _ in range(10):
    start_event.record()
    gelu(m1,approximate ='tanh')
    end_event.record()
    torch.cuda.synchronize()
    elapsed_time = start_event.elapsed_time(end_event)
    elapsed_time_list.append(elapsed_time)
elapsed_time_list.sort()
elapsed_time_list = elapsed_time_list[2:8]
average_time = sum(elapsed_time_list)/len(elapsed_time_list)
print("torch gelu: ",average_time,"ms")

