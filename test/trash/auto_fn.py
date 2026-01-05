import torch

a = torch.randn(4,4, requires_grad=True)
b = torch.randn(4,4, requires_grad=True)
c = torch.randn(4,4, requires_grad=True)
    
    

"""
    b     a    c
     \   / \  /
       +    *
       |    |
      re1  re2
"""
grad_fn_list = []
act_list = []
re = a*c
re = torch.matmul(re,(a+c))
re_grad = torch.randn_like(re)
torch.autograd.backward(re, grad_tensors=re_grad,inputs=[a,c])

print(a.grad)


act_list.append(re)
grad_fn_list.append(re.grad_fn)
re = a+b
re_grad = torch.randn_like(re)
print(re_grad)
torch.autograd.backward(re, grad_tensors=re_grad,inputs=[a,b])
print(a.grad)
act_list.append(re)
grad_fn_list.append(re.grad_fn)

# print(grad_fn_list)
# print(grad_fn_list[1](torch.randn_like(re)))
# print(grad_fn_list[0](torch.randn_like(re)))
# cannot free computation graph
# print(act_list)
# torch.autograd.backward(re,torch.randn_like(re),inputs=act_list[0])
# grad_loss = torch.randn_like(re)
# print(grad_loss)
# re.backward(grad_loss, inputs=[a,b])
# print(c.grad)
# print(a.grad)
# print(b.grad)
# print(act_list[0].grad)



