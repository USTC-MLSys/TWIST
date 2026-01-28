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


class TestAddFunction(unittest.TestCase):
    def test_demo(self):
        input = torch.randn(2,3,dtype=torch.float16,device="cuda:0")
        weight = torch.randn(3,4,dtype=torch.float16,device="cuda:0")
        output = torch.zeros(input.shape[0],weight.shape[1],dtype=torch.float16,device="cuda:0")
        elapsed_time = gemm(weight,input,output,workspace,workspace.shape[0],False,False,False,0,False)
        ground_truth = torch.nn.functional.linear(input,weight.t())
        self.assertTrue(torch.allclose(output, ground_truth, atol=1e-3))
    def test_gemm_tn(self):
        input = torch.randn(2,3,dtype=torch.float16,device="cuda:0")
        weight = torch.randn(4,3,dtype=torch.float16,device="cuda:0")
        output = torch.zeros(input.shape[0],weight.shape[0],dtype=torch.float16,device="cuda:0")
        elapsed_time = gemm(weight,input,output,workspace,workspace.shape[0],True,False,False,0,False)
        ground_truth = torch.nn.functional.linear(input,weight)
        self.assertTrue(torch.allclose(output, ground_truth, atol=1e-3))
    def test_gemm_nt(self):
        input = torch.randn(3,2,dtype=torch.float16,device="cuda:0")
        weight = torch.randn(3,4,dtype=torch.float16,device="cuda:0")
        output = torch.zeros(input.shape[1],weight.shape[1],dtype=torch.float16,device="cuda:0")
        elapsed_time = gemm(weight,input,output,workspace,workspace.shape[0],False,True,False,0,False)
        ground_truth = torch.nn.functional.linear(input.t(),weight.t())
        self.assertTrue(torch.allclose(output, ground_truth, atol=1e-3))

    def test_performance_benchmark(self):
        input = torch.randn(4096,4096,dtype=torch.float16,device="cuda:0")
        weight = torch.randn(4096,4096,dtype=torch.float16,device="cuda:0")
        output = torch.zeros(input.shape[0],weight.shape[1],dtype=torch.float16,device="cuda:0")
        elapsed_time_list = list()
        for _ in range(10):
            elapsed_time = gemm(weight,input,output,workspace,workspace.shape[0],False,False,False,0,True)
            elapsed_time_list.append(elapsed_time)
        elapsed_time_list.sort()
        elapsed_time_list = elapsed_time_list[2:8]
        average_time = sum(elapsed_time_list)/len(elapsed_time_list)
        tflops = 2*4096*4096*4096
        print("")
        print("performance benchmark begine: ")
        print("average execution time: ",average_time,"ms")
        print(tflops*1e-12/(average_time*1e-3),"TFLOPS")


if __name__ == '__main__':
    unittest.main()