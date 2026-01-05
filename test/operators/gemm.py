import torch
from dcllm import gemm_fwd,gemm_bwd
from dcllm.megatron import initialize_dcllm_megatron

def initialize_data(args=None):
    hidden_tp = args.hidden_size//args.tensor_model_parallel_size
    qkv_tp = 3*args.hidden_size//args.tensor_model_parallel_size
    bs = args.micro_batch_size*args.seq_length
    bs_sp = args.micro_batch_size*args.seq_length//args.tensor_model_parallel_size
    input = torch.randn(bs, hidden_tp, dtype= torch.float16, device=f"cuda:{torch.cuda.current_device()}")
    weight = torch.randn(qkv_tp, hidden_tp, dtype= torch.float16, device=f"cuda:{torch.cuda.current_device()}")
    input_grad = torch.randn(bs, qkv_tp, dtype= torch.float16, device=f"cuda:{torch.cuda.current_device()}")
    return input,weight,input_grad
def main():
    args = initialize_dcllm_megatron('/data/haiqwa/gpt/gpt/code/Megatron-LM-Core-v0.5.0')
    device = torch.device(f"cuda:{args.local_rank}")
    torch.cuda.set_device(device)
    stream = torch.cuda.Stream(device)
    input,weight,input_grad = initialize_data(args=args)
    gemm_bwd(args,input_grad,weight,input,None,None,False,"NNNT",True,0,True)
    gemm_fwd(args,input,weight,None,"TN",True,0,True)
    stream.synchronize()
    with torch.cuda.stream(stream):
        gemm_fwd(args,input,weight,None,"TN",True,0,True)
    stream.synchronize()
    with torch.cuda.stream(stream):
        gemm_bwd(args,input_grad,weight,input,None,None,False,"NNNT",True,0,True)
    stream.synchronize()
    wgrad_output = gemm_bwd(args,input_grad,weight,input,None,None,False,"NNNT",True,0,True)
    iteration = 10
    for _ in range(iteration):
        wgrad_output = gemm_bwd(args,input_grad,weight,input,None,wgrad_output,True,"NNNT",True,0,True)
if __name__ == "__main__":
    main()