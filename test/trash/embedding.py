import torch
from dcllm.benchmark import benchmark
embedding = torch.nn.Embedding(51200, 2048, dtype=torch.float16, device="cuda")

inputs = torch.randint(0,51200-1,(1,4096),device="cuda")
loss = embedding(inputs)
benchmark(1,embedding,inputs)
benchmark(1,torch.autograd.backward, loss, torch.rand_like(loss),retain_graph=True)
print(benchmark(10,embedding,inputs))
print(benchmark(10,torch.autograd.backward, loss, torch.rand_like(loss),retain_graph=True))