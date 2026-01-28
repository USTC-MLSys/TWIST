import torch
# from dcllm import gemm_fwd
from dhellam._Clib import pygemm as gemm
import argparse
import torch.distributed as dist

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

def parse():
    parser = argparse.ArgumentParser(description='Arguments',
                                     allow_abbrev=False)
    parser.add_argument('--local-rank', type=int, default=None,
                        help='local rank passed from distributed launcher.')
    parser.add_argument('--stage',type=str,default="llama1.1_2gpus",
                            help='suit for different mb llama')
    # parser.add_argument('--rs',action='store_true',
    #                         help='reduce scatter')
    # parser.add_argument('--iteration',type=int, default=None,
    #                         help='iteration')
    args = parser.parse_args()

    # config: (num_layers, seq_len, hidden_size, ffn_hidden_size, num_attention_heads,micro_batch,gpus)
    configs = {
        "llama1.1_1gpus": (22, 2048, 2048, 5632, 32, 5, 1),
        "llama1.1_2gpus": (22, 2048, 2048, 5632, 32, 11, 2),
        "llama1.1_4gpus": (22, 2048, 2048, 5632, 32, 20, 4),
        "llama1.1_8gpus": (22, 2048, 2048, 5632, 32, 50, 8),
    }
    args.num_layers, args.seq_len, args.hidden_size, args.ffn_hidden_size, args.num_attention_heads,args.mb,args.gpus = configs[args.stage]
    
    return args
def initialize_data(args=None):
    hidden_tp = args.hidden_size//args.gpus
    qkv_tp = 3*args.hidden_size//args.gpus
    bs = args.mb*args.seq_len
    bs_sp = args.mb*args.seq_len//args.gpus
    input = torch.randn(bs, hidden_tp, dtype= torch.float16, device=f"cuda:{torch.cuda.current_device()}")
    weight = torch.randn(hidden_tp, qkv_tp, dtype= torch.float16, device=f"cuda:{torch.cuda.current_device()}")
    output = torch.randn(bs, qkv_tp, dtype= torch.float16, device=f"cuda:{torch.cuda.current_device()}")
    return input,weight,output
def main():
    args = parse()
    # if not dist.is_initialized():
    #     dist.init_process_group(backend='nccl')
    device = torch.device(f"cuda")
    torch.cuda.set_device(device)
    stream = torch.cuda.Stream(device)
    # torch.cuda.default_stream(device).set_stream(stream)
    input,weight,output = initialize_data(args=args)
    with torch.cuda.stream(stream):
        elapsed_time = gemm(weight,input,output,workspace,workspace.shape[0],False,True,False,0,False)
    # gemm_fwd(args,input,weight,None,"NN",False,True,0)

if __name__ == "__main__":
    main()