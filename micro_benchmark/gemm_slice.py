from dhellam._Clib import pygemm as gemm
import torch
import unittest
import time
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
workspace_ = get_workspace()


def test_performance_benchmark(slice):
    M = 4096*24
    K = 2048
    N = 1408

    input = torch.randn(M,K,dtype=torch.float16,device="cuda:0")
    weight = torch.randn(K,N,dtype=torch.float16,device="cuda:0")
    output = torch.zeros(input.shape[0],weight.shape[1],dtype=torch.float16,device="cuda:0")
    elapsed_time_list = list()
    for _ in range(10):
        elapsed_time = 0
        for idx in range(slice):
            start_idx_gemm = idx*M//slice
            end_idx_gemm = ((idx+1)*M)//slice
            elapsed_time += gemm(weight,input[start_idx_gemm:end_idx_gemm,:],output[start_idx_gemm:end_idx_gemm,:],workspace,workspace.shape[0],False,False,False,0,True)
        elapsed_time_list.append(elapsed_time)
    elapsed_time_list.sort()
    elapsed_time_list = elapsed_time_list[2:8]
    average_time = sum(elapsed_time_list)/len(elapsed_time_list)
    tflops = 2*M*K*N
    print("")
    print("performance benchmark begine: ")
    print("average execution time: ",average_time,"ms")
    print(tflops*1e-12/(average_time*1e-3),"TFLOPS")


def test_performance_benchmark2(slice):
    M = 4096*24
    K = 2048
    N = 1408

    input = torch.randn(M,K,dtype=torch.float16,device="cuda:0")
    weight = torch.randn(K,N,dtype=torch.float16,device="cuda:0")
    output = torch.zeros(input.shape[0],weight.shape[1],dtype=torch.float16,device="cuda:0")
    input_1 = torch.randn(M,K,dtype=torch.float16,device="cuda:0")
    weight_1 = torch.randn(K,N,dtype=torch.float16,device="cuda:0")
    output_1 = torch.zeros(input_1.shape[0],weight_1.shape[1],dtype=torch.float16,device="cuda:0")
    stream1 = torch.cuda.Stream()
    stream2 = torch.cuda.Stream()


    gemm(weight_1,input_1,output_1,workspace_,workspace_.shape[0],False,False,False,0,False)
    gemm(weight,input,output,workspace,workspace.shape[0],False,False,False,0,False)
    elapsed_time = 0
    for _ in range(20):
        torch.cuda.synchronize()
        start = time.time()

        for idx in range(slice):
            start_idx_gemm = idx*M//slice
            end_idx_gemm = ((idx+1)*M)//slice
            with torch.cuda.stream(stream1):
                    gemm(weight_1,input_1[start_idx_gemm:end_idx_gemm,:],output_1[start_idx_gemm:end_idx_gemm,:],workspace_,workspace_.shape[0],False,False,False,0,False)
            with torch.cuda.stream(stream2):
                    gemm(weight,input[start_idx_gemm:end_idx_gemm,:],output[start_idx_gemm:end_idx_gemm,:],workspace,workspace.shape[0],False,False,False,0,False)

        torch.cuda.synchronize()
        end = time.time()
        elapsed_time+=(end-start)
    print(f"slice: {slice}, time cost: {elapsed_time*1000/20}ms")

