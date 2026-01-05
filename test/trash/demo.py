import torch
# add sys path
import sys
sys.path.insert(0,'/data/haiqwa/gpt/gpt/code/DCLLM/')
# import your lib
from dcllm.demo import DCLLM, DCTB_

x1 = torch.randn(1024,1024,dtype=torch.float16,device=f"cuda:{torch.cuda.current_device()}")
x2 = torch.randn(1024,1024,dtype=torch.float16,device=f"cuda:{torch.cuda.current_device()}")


demo = DCLLM(2).to(torch.float16).to(f"cuda:{torch.cuda.current_device()}")

loss = demo.forward(None,1,None,x2)
loss.backward()
# print(loss)
# torch.autograd.backward(loss[1])
print(DCTB_.GLOBAL_VARIABLES[1])
# loss.backward()
# loss = demo.forward(placeholder,x1,x2)
# cross_entropy = torch.nn.CrossEntropyLoss()
# re = cross_entropy(x2, x1)
# print(re)
# loss = x2.sum()
# print(loss)
# loss.backward(gradient=torch.zeros_like(loss))
# loss.backward()
# print(x2.grad)
# print(x2.grad.sum())