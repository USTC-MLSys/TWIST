import torch
from cofutils import cofmem
from torch import matmul
cofmem.set_writer('info')
# cofmem("before allocated m1,m2")
# m1 = torch.randn(1024,1024,1024,dtype=torch.float16,device='cuda:0')
# m2 = torch.randn(1024,1024,1024,dtype=torch.float16,device='cuda:0')
# cofmem("allocated m1,m2")
# m1,m2 = None,None
# cofmem("free m1,m2")
torch.cuda.memory._record_memory_history(max_entries=100000)
default_stream = torch.cuda.default_stream()
stream1 = torch.cuda.Stream()

for _ in range(3):
    with torch.cuda.stream(stream=default_stream):
        weight = torch.randn(1024,1024,1024,dtype=torch.float16,device='cuda:0')
        input = torch.randn(1024,1024,1024,dtype=torch.float16,device='cuda:0')
        buffer = torch.randn(1024,1024,1024,dtype=torch.float16,device='cuda:0')
        buffer = None
        
    with torch.cuda.stream(stream=stream1):
        with torch.cuda.stream(stream=default_stream):
            output = torch.randn(1024,1024,1024,dtype=torch.float16,device='cuda:0')
        matmul(input=input,other=weight,out=output)
        output = None
        weight = None
        input = None
    cofmem("allocated m1,m2 in other stream")
torch.cuda.memory._dump_snapshot(f"/data/haiqwa/jhe/mem/test_use.pickle")
# print_rank_0("> Andy: End Recording...")
torch.cuda.memory._record_memory_history(enabled=None)