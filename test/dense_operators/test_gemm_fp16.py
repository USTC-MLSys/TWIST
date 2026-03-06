import torch
from dhellam.operators.layernorm_column import gemm_fwd, gemm_bwd, dgrad_bwd, wgrad_bwd
from torch import matmul
import os

# 尝试导入 NVTX（用于 nsys 分析）
try:
    import torch.cuda.nvtx as nvtx
    NVTX_AVAILABLE = True
except:
    NVTX_AVAILABLE = False
    print("NVTX 不可用，将跳过 NVTX 标记")

try:
    from transformer_engine.pytorch.cpp_extensions import general_gemm
    from transformer_engine.pytorch.module.base import get_workspace

    def te_general_gemm_wrapper(
        A: torch.Tensor,
        B: torch.Tensor,
        out_dtype=None,
        layout: str = "TN",
        out=None,
        bias=None,
        grad: bool = False,
    ):
        return general_gemm(
            A, B,
            workspace=get_workspace(),
            out_dtype=out_dtype,
            quantization_params=None,
            gelu=None,
            gelu_in=None,
            accumulate=False,
            layout=layout,
            out=out,
            bias=bias,
            use_split_accumulator=False,
            grad=grad,
            ub=None,
            ub_type=None,
            extra_output=None,
            bulk_overlap=False,
        )
    te_general_gemm = te_general_gemm_wrapper
except (ImportError, ModuleNotFoundError):
    te_general_gemm = None
    print("Transformer Engine: 不可用（跳过 TE 对比测试）")

def compare_accuracy(output1, output2, name1, name2, reference=None):
    """详细的精度对比函数"""
    # 确保形状一致
    assert output1.shape == output2.shape, f"形状不匹配: {name1} {output1.shape} vs {name2} {output2.shape}"
    
    diff = output1 - output2
    abs_diff = diff.abs()
    
    # 基本统计
    max_diff = abs_diff.max().item()
    mean_diff = abs_diff.mean().item()
    std_diff = abs_diff.std().item()
    
    # 相对误差（相对于参考值或 output2）
    if reference is not None:
        rel_diff = abs_diff / (reference.abs() + 1e-8)
    else:
        rel_diff = abs_diff / (output2.abs() + 1e-8)
    max_rel_diff = rel_diff.max().item()
    mean_rel_diff = rel_diff.mean().item()
    
    # 误差分布统计
    total_elements = output1.numel()
    small_error = (abs_diff < 1e-3).sum().item() / total_elements * 100
    medium_error = ((abs_diff >= 1e-3) & (abs_diff < 1e-2)).sum().item() / total_elements * 100
    large_error = (abs_diff >= 1e-2).sum().item() / total_elements * 100
    
    return {
        'max_abs_error': max_diff,
        'mean_abs_error': mean_diff,
        'std_abs_error': std_diff,
        'max_rel_error': max_rel_diff,
        'mean_rel_error': mean_rel_diff,
        'small_error_pct': small_error,
        'medium_error_pct': medium_error,
        'large_error_pct': large_error,
    }

def initialize_data(hidden_size, tensor_model_parallel_size, micro_batch_size, seq_length):
    hidden_tp = hidden_size//tensor_model_parallel_size
    qkv_tp = 3*hidden_size//tensor_model_parallel_size
    bs = micro_batch_size*seq_length
    bs_sp = micro_batch_size*seq_length//tensor_model_parallel_size
    input = torch.randn(bs, hidden_tp, dtype= torch.float16, device=f"cuda:{torch.cuda.current_device()}")
    weight = torch.randn(qkv_tp, hidden_tp, dtype= torch.float16, device=f"cuda:{torch.cuda.current_device()}")
    input_grad = torch.randn(bs, qkv_tp, dtype= torch.float16, device=f"cuda:{torch.cuda.current_device()}")
    return input,weight,input_grad

def test_gemm_fwd_correctness(input, weight, layout="TN"):
    """测试 GEMM forward 的正确性和精度对比"""
    device = f"cuda:{torch.cuda.current_device()}"
    
    print(f"\n{'='*60}")
    print(f"精度对比测试 - Layout: {layout}")
    print(f"{'='*60}")
    print(f"Input shape: {input.shape}")
    print(f"Weight shape: {weight.shape}")

    # 使用 torch.float32 作为参考基准（更准确）
    input_fp32 = input.float()
    weight_fp32 = weight.float()
    
    # 计算 FP32 参考结果
    if layout == "TN":
        reference_fp32 = matmul(input_fp32, weight_fp32.t())
    elif layout == "NN":
        reference_fp32 = matmul(input_fp32, weight_fp32)
    elif layout == "NT":
        reference_fp32 = matmul(input_fp32.t(), weight_fp32)
    else:
        reference_fp32 = matmul(input_fp32.t(), weight_fp32.t())
    
    reference = reference_fp32.half()  # 转换为 FP16 用于对比

    # 1. 调用 dhellam gemm_fwd
    output_dhellam, _ = gemm_fwd(
        args=None,
        input=input,
        weight=weight,
        output=None,
        layout=layout,
        profiling=False,
        math_sm_count=0,
        is_matmul=False,
        stream=None
    )

    # 2. 调用 transformer engine gemm_fwd
    output_te = None
    if te_general_gemm is not None:
        try:
            result = te_general_gemm(
                A=weight,
                B=input,
                layout=layout,
                out_dtype=torch.float16,
            )
            output_te = result[0] if isinstance(result, (list, tuple)) else result
        except Exception as e:
            print(f"⚠ TE GEMM 调用失败: {e}")
            output_te = None

    # 3. 调用 pytorch matmul
    if layout == "TN":
        output_torch = matmul(input, weight.t())
    elif layout == "NN":
        output_torch = matmul(input, weight)
    elif layout == "NT":
        output_torch = matmul(input.t(), weight)
    else:
        output_torch = matmul(input.t(), weight.t())

    # 4. 精度对比
    print(f"\n--- 精度对比结果 ---")
    
    # dhellam vs torch
    stats_dhellam = compare_accuracy(output_dhellam, output_torch, "dhellam", "torch", reference)
    print(f"\n【dhellam vs torch】")
    print(f"  绝对误差:")
    print(f"    最大: {stats_dhellam['max_abs_error']:.6f}")
    print(f"    平均: {stats_dhellam['mean_abs_error']:.6f}")
    print(f"    标准差: {stats_dhellam['std_abs_error']:.6f}")
    print(f"  相对误差:")
    print(f"    最大: {stats_dhellam['max_rel_error']:.6f} ({stats_dhellam['max_rel_error']*100:.4f}%)")
    print(f"    平均: {stats_dhellam['mean_rel_error']:.6f} ({stats_dhellam['mean_rel_error']*100:.4f}%)")
    print(f"  误差分布:")
    print(f"    < 0.001: {stats_dhellam['small_error_pct']:.2f}%")
    print(f"    0.001-0.01: {stats_dhellam['medium_error_pct']:.2f}%")
    print(f"    >= 0.01: {stats_dhellam['large_error_pct']:.2f}%")
    
    # TE vs torch
    if output_te is not None:
        stats_te = compare_accuracy(output_te, output_torch, "te", "torch", reference)
        print(f"\n【TE vs torch】")
        print(f"  绝对误差:")
        print(f"    最大: {stats_te['max_abs_error']:.6f}")
        print(f"    平均: {stats_te['mean_abs_error']:.6f}")
        print(f"    标准差: {stats_te['std_abs_error']:.6f}")
        print(f"  相对误差:")
        print(f"    最大: {stats_te['max_rel_error']:.6f} ({stats_te['max_rel_error']*100:.4f}%)")
        print(f"    平均: {stats_te['mean_rel_error']:.6f} ({stats_te['mean_rel_error']*100:.4f}%)")
        print(f"  误差分布:")
        print(f"    < 0.001: {stats_te['small_error_pct']:.2f}%")
        print(f"    0.001-0.01: {stats_te['medium_error_pct']:.2f}%")
        print(f"    >= 0.01: {stats_te['large_error_pct']:.2f}%")
    
    # dhellam vs TE
    if output_te is not None:
        stats_dhellam_te = compare_accuracy(output_dhellam, output_te, "dhellam", "te", reference)
        print(f"\n【dhellam vs TE】")
        print(f"  绝对误差:")
        print(f"    最大: {stats_dhellam_te['max_abs_error']:.6f}")
        print(f"    平均: {stats_dhellam_te['mean_abs_error']:.6f}")
        print(f"    标准差: {stats_dhellam_te['std_abs_error']:.6f}")
        print(f"  相对误差:")
        print(f"    最大: {stats_dhellam_te['max_rel_error']:.6f} ({stats_dhellam_te['max_rel_error']*100:.4f}%)")
        print(f"    平均: {stats_dhellam_te['mean_rel_error']:.6f} ({stats_dhellam_te['mean_rel_error']*100:.4f}%)")
    
    # 5. 验证是否在可接受范围内（FP16 的典型误差范围）
    # FP16 的精度约为 3-4 位有效数字，相对误差通常在 0.1-1% 范围内
    atol = 0.1  # 绝对误差容限
    rtol = 0.01  # 相对误差容限（1%）
    
    dhellam_ok = torch.allclose(output_dhellam, output_torch, atol=atol, rtol=rtol)
    print(f"\n--- 正确性验证 ---")
    print(f"dhellam vs torch: {'✓ 通过' if dhellam_ok else '✗ 失败'}")
    if output_te is not None:
        te_ok = torch.allclose(output_te, output_torch, atol=atol, rtol=rtol)
        print(f"TE vs torch: {'✓ 通过' if te_ok else '✗ 失败'}")
        dhellam_te_ok = torch.allclose(output_dhellam, output_te, atol=atol, rtol=rtol)
        print(f"dhellam vs TE: {'✓ 通过' if dhellam_te_ok else '✗ 失败'}")
    
    if not dhellam_ok:
        print(f"⚠ dhellam 精度超出容限！最大误差: {stats_dhellam['max_abs_error']:.6f}")
    if output_te is not None and not te_ok:
        print(f"⚠ TE 精度超出容限！最大误差: {stats_te['max_abs_error']:.6f}")
    
    print(f"{'='*60}\n")
    
    return dhellam_ok and (output_te is None or te_ok)


def test_dgrad_bwd_correctness(input_grad, weight, layout="NN"):
    """测试 dgrad_bwd 的正确性"""
    device = f"cuda:{torch.cuda.current_device()}"
    
    print(f"\n{'='*60}")
    print(f"dgrad_bwd 精度对比测试 - Layout: {layout}")
    print(f"{'='*60}")
    print(f"Input grad shape: {input_grad.shape}")
    print(f"Weight shape: {weight.shape}")
    
    # 使用 torch.float32 作为参考基准
    input_grad_fp32 = input_grad.float()
    weight_fp32 = weight.float()
    
    # 计算 FP32 参考结果
    if layout == "TN":
        reference_fp32 = matmul(input_grad_fp32, weight_fp32.t())
    elif layout == "NN":
        reference_fp32 = matmul(input_grad_fp32, weight_fp32)
    elif layout == "NT":
        reference_fp32 = matmul(input_grad_fp32.t(), weight_fp32)
    else:
        reference_fp32 = matmul(input_grad_fp32.t(), weight_fp32.t())
    
    reference = reference_fp32.half()
    
    # 1. 调用 dhellam dgrad_bwd
    dgrad_output_dhellam, _ = dgrad_bwd(
        args=None,
        input_grad=input_grad,
        weight=weight,
        dgrad_output=None,
        layout=layout,
        profiling=False,
        math_sm_count=0,
        is_matmul=False,
        stream=None
    )
    
    # 2. 调用 pytorch matmul
    if layout == "TN":
        dgrad_output_torch = matmul(input_grad, weight.t())
    elif layout == "NN":
        dgrad_output_torch = matmul(input_grad, weight)
    elif layout == "NT":
        dgrad_output_torch = matmul(input_grad.t(), weight)
    else:
        dgrad_output_torch = matmul(input_grad.t(), weight.t())
    
    # 3. 精度对比
    stats = compare_accuracy(dgrad_output_dhellam, dgrad_output_torch, "dhellam", "torch", reference)
    print(f"\n【dhellam vs torch】")
    print(f"  绝对误差: 最大={stats['max_abs_error']:.6f}, 平均={stats['mean_abs_error']:.6f}")
    print(f"  相对误差: 最大={stats['max_rel_error']:.6f} ({stats['max_rel_error']*100:.4f}%)")
    
    # 4. 验证
    atol = 0.1
    rtol = 0.01
    ok = torch.allclose(dgrad_output_dhellam, dgrad_output_torch, atol=atol, rtol=rtol)
    print(f"  正确性: {'✓ 通过' if ok else '✗ 失败'}")
    print(f"{'='*60}\n")
    
    return ok

def test_wgrad_bwd_correctness(input_grad, input_data, layout="NT", grad_accumulate=False):
    """测试 wgrad_bwd 的正确性"""
    device = f"cuda:{torch.cuda.current_device()}"
    
    print(f"\n{'='*60}")
    print(f"wgrad_bwd 精度对比测试 - Layout: {layout}, Accumulate: {grad_accumulate}")
    print(f"{'='*60}")
    print(f"Input grad shape: {input_grad.shape}")
    print(f"Input data shape: {input_data.shape}")
    
    # 使用 torch.float32 作为参考基准
    input_grad_fp32 = input_grad.float()
    input_data_fp32 = input_data.float()
    
    # 计算 FP32 参考结果
    if layout == "TN":
        wgrad_fp32 = matmul(input_grad_fp32, input_data_fp32.t())
    elif layout == "NN":
        wgrad_fp32 = matmul(input_grad_fp32, input_data_fp32)
    elif layout == "NT":
        wgrad_fp32 = matmul(input_grad_fp32.t(), input_data_fp32)
    else:
        wgrad_fp32 = matmul(input_grad_fp32.t(), input_data_fp32.t())
    
    reference = wgrad_fp32.half()
    
    # 1. 调用 dhellam wgrad_bwd
    # 如果 accumulate=True，需要先初始化 wgrad_output 为零（因为 accumulate 会执行 output = output + result）
    wgrad_output_dhellam_init = None
    if grad_accumulate:
        # 计算输出形状
        wgrad_transa = layout[0] == "T"
        wgrad_transb = layout[1] == "T"
        wgrad_output_dhellam_init = torch.zeros(
            input_grad.shape[1] if wgrad_transb else input_grad.shape[0],
            input_data.shape[0] if wgrad_transa else input_data.shape[1],
            dtype=torch.float16,
            device=f"cuda:{torch.cuda.current_device()}",
        )
    
    wgrad_output_dhellam, _ = wgrad_bwd(
        args=None,
        input_grad=input_grad,
        input_data=input_data,
        wgrad_output=wgrad_output_dhellam_init,
        grad_accumulate=grad_accumulate,
        layout=layout,
        profiling=False,
        math_sm_count=0,
        is_matmul=False,
        stream=None
    )
    
    # 2. 调用 pytorch matmul
    # 如果 accumulate=True，参考结果应该是 0 + matmul_result = matmul_result
    # 如果 accumulate=False，参考结果就是 matmul_result
    # 所以两种情况下的参考结果是一样的
    if layout == "TN":
        wgrad_output_torch = matmul(input_grad, input_data.t())
    elif layout == "NN":
        wgrad_output_torch = matmul(input_grad, input_data)
    elif layout == "NT":
        wgrad_output_torch = matmul(input_grad.t(), input_data)
    else:
        wgrad_output_torch = matmul(input_grad.t(), input_data.t())
    
    # 3. 精度对比
    stats = compare_accuracy(wgrad_output_dhellam, wgrad_output_torch, "dhellam", "torch", reference)
    print(f"\n【dhellam vs torch】")
    print(f"  绝对误差: 最大={stats['max_abs_error']:.6f}, 平均={stats['mean_abs_error']:.6f}")
    print(f"  相对误差: 最大={stats['max_rel_error']:.6f} ({stats['max_rel_error']*100:.4f}%)")
    
    # 4. 验证
    atol = 0.1
    rtol = 0.01
    ok = torch.allclose(wgrad_output_dhellam, wgrad_output_torch, atol=atol, rtol=rtol)
    print(f"  正确性: {'✓ 通过' if ok else '✗ 失败'}")
    print(f"{'='*60}\n")
    
    return ok

def test_gemm_bwd_correctness(input_grad, weight, input_data, layout="NNNT", grad_accumulate=False):
    """测试 gemm_bwd 的正确性（同时测试 dgrad 和 wgrad）"""
    device = f"cuda:{torch.cuda.current_device()}"
    
    print(f"\n{'='*60}")
    print(f"gemm_bwd 精度对比测试 - Layout: {layout}, Accumulate: {grad_accumulate}")
    print(f"{'='*60}")
    print(f"Input grad shape: {input_grad.shape}")
    print(f"Weight shape: {weight.shape}")
    print(f"Input data shape: {input_data.shape}")
    
    # 解析 layout
    dgrad_layout = layout[0:2]
    wgrad_layout = layout[2:4]
    
    # 使用 torch.float32 作为参考基准
    input_grad_fp32 = input_grad.float()
    weight_fp32 = weight.float()
    input_data_fp32 = input_data.float()
    
    # 计算 FP32 参考结果
    # dgrad: input_grad @ weight
    if dgrad_layout == "TN":
        dgrad_fp32 = matmul(input_grad_fp32, weight_fp32.t())
    elif dgrad_layout == "NN":
        dgrad_fp32 = matmul(input_grad_fp32, weight_fp32)
    elif dgrad_layout == "NT":
        dgrad_fp32 = matmul(input_grad_fp32.t(), weight_fp32)
    else:
        dgrad_fp32 = matmul(input_grad_fp32.t(), weight_fp32.t())
    
    # wgrad: input_grad^T @ input_data
    if wgrad_layout == "TN":
        wgrad_fp32 = matmul(input_grad_fp32, input_data_fp32.t())
    elif wgrad_layout == "NN":
        wgrad_fp32 = matmul(input_grad_fp32, input_data_fp32)
    elif wgrad_layout == "NT":
        wgrad_fp32 = matmul(input_grad_fp32.t(), input_data_fp32)
    else:
        wgrad_fp32 = matmul(input_grad_fp32.t(), input_data_fp32.t())
    
    dgrad_reference = dgrad_fp32.half()
    wgrad_reference = wgrad_fp32.half()
    
    # 1. 调用 dhellam gemm_bwd
    # 如果 accumulate=True，需要先初始化 wgrad_output 为零
    wgrad_output_init = None
    if grad_accumulate:
        wgrad_transa = wgrad_layout[0] == "T"
        wgrad_transb = wgrad_layout[1] == "T"
        wgrad_output_init = torch.zeros(
            input_grad.shape[1] if wgrad_transb else input_grad.shape[0],
            input_data.shape[0] if wgrad_transa else input_data.shape[1],
            dtype=torch.float16,
            device=f"cuda:{torch.cuda.current_device()}",
        )
    
    dgrad_output_dhellam, wgrad_output_dhellam, dgrad_time, wgrad_time = gemm_bwd(
        args=None,
        input_grad=input_grad,
        weight=weight,
        input_data=input_data,
        dgrad_output=None,
        wgrad_output=wgrad_output_init,
        grad_accumulate=grad_accumulate,
        layout=layout,
        profiling=False,
        math_sm_count=0,
        is_matmul=False
    )
    
    # 2. 调用 pytorch matmul
    # dgrad
    if dgrad_layout == "TN":
        dgrad_output_torch = matmul(input_grad, weight.t())
    elif dgrad_layout == "NN":
        dgrad_output_torch = matmul(input_grad, weight)
    elif dgrad_layout == "NT":
        dgrad_output_torch = matmul(input_grad.t(), weight)
    else:
        dgrad_output_torch = matmul(input_grad.t(), weight.t())
    
    # wgrad
    if wgrad_layout == "TN":
        wgrad_output_torch = matmul(input_grad, input_data.t())
    elif wgrad_layout == "NN":
        wgrad_output_torch = matmul(input_grad, input_data)
    elif wgrad_layout == "NT":
        wgrad_output_torch = matmul(input_grad.t(), input_data)
    else:
        wgrad_output_torch = matmul(input_grad.t(), input_data.t())
    
    # 3. 精度对比
    dgrad_stats = compare_accuracy(dgrad_output_dhellam, dgrad_output_torch, "dhellam", "torch", dgrad_reference)
    wgrad_stats = compare_accuracy(wgrad_output_dhellam, wgrad_output_torch, "dhellam", "torch", wgrad_reference)
    
    print(f"\n【dgrad - dhellam vs torch】")
    print(f"  绝对误差: 最大={dgrad_stats['max_abs_error']:.6f}, 平均={dgrad_stats['mean_abs_error']:.6f}")
    print(f"  相对误差: 最大={dgrad_stats['max_rel_error']:.6f} ({dgrad_stats['max_rel_error']*100:.4f}%)")
    
    print(f"\n【wgrad - dhellam vs torch】")
    print(f"  绝对误差: 最大={wgrad_stats['max_abs_error']:.6f}, 平均={wgrad_stats['mean_abs_error']:.6f}")
    print(f"  相对误差: 最大={wgrad_stats['max_rel_error']:.6f} ({wgrad_stats['max_rel_error']*100:.4f}%)")
    
    # 4. 验证
    atol = 0.1
    rtol = 0.01
    dgrad_ok = torch.allclose(dgrad_output_dhellam, dgrad_output_torch, atol=atol, rtol=rtol)
    wgrad_ok = torch.allclose(wgrad_output_dhellam, wgrad_output_torch, atol=atol, rtol=rtol)
    
    print(f"\n--- 正确性验证 ---")
    print(f"dgrad: {'✓ 通过' if dgrad_ok else '✗ 失败'}")
    print(f"wgrad: {'✓ 通过' if wgrad_ok else '✗ 失败'}")
    print(f"{'='*60}\n")
    
    return dgrad_ok and wgrad_ok
    

    
    
def test_gemm_performance(input, weight):
    """测试gemm_performance"""
    device = f"cuda:{torch.cuda.current_device()}"
    
    # 检查是否在 nsys 分析模式下
    use_nvtx = NVTX_AVAILABLE and os.getenv('NSYS_PROFILE_ITERATIONS') is not None
    num_iterations = int(os.getenv('NSYS_PROFILE_ITERATIONS', 20))

    # 预热所有实现（包括 workspace）
    print("预热中...")
    if use_nvtx:
        nvtx.range_push("Warmup")
    for _ in range(5):
        _, _ = gemm_fwd(None, input, weight, None, "TN", False, 0, False, None)
    if te_general_gemm is not None:
        # 预热 TE 的 workspace
        try:
            from transformer_engine.pytorch.module.base import get_workspace
            workspace = get_workspace()  # 预热 workspace
            for _ in range(5):
                te_general_gemm(A=weight, B=input, layout="TN", out_dtype=torch.float16)
        except:
            pass
    for _ in range(5):
        _ = matmul(input, weight.t())
    torch.cuda.synchronize()
    if use_nvtx:
        nvtx.range_pop()
    print("预热完成")

    # 1. test dhellam gemm
    if use_nvtx:
        nvtx.range_push("dhellam_GEMM")
    elapsed_time_list = []
    for i in range(num_iterations):
        if use_nvtx:
            nvtx.range_push(f"dhellam_iter_{i}")
        _, elapsed_time = gemm_fwd(None, input, weight, None, "TN", True, 0, False, None)
        if use_nvtx:
            nvtx.range_pop()
        elapsed_time_list.append(elapsed_time)
    
    elapsed_time_list.sort()
    # 根据迭代次数调整去掉的样本数
    trim_count = min(4, num_iterations // 5)
    elapsed_time_list = elapsed_time_list[trim_count:-trim_count] if trim_count > 0 else elapsed_time_list
    avg_time_dhellam = sum(elapsed_time_list) / len(elapsed_time_list) if elapsed_time_list else 0
    if use_nvtx:
        nvtx.range_pop()

    # 2. test te gemm (复用 workspace，避免每次获取的开销)
    if te_general_gemm is not None:
        try:
            if use_nvtx:
                nvtx.range_push("TE_GEMM")
            from transformer_engine.pytorch.module.base import get_workspace
            workspace = get_workspace()  # 预先获取 workspace
            
            # 使用 Event 计时，避免同步开销
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            
            elapsed_time_list = []
            for i in range(num_iterations):
                if use_nvtx:
                    nvtx.range_push(f"TE_iter_{i}")
                start_event.record()
                result = te_general_gemm(
                    A=weight,
                    B=input,
                    layout="TN",
                    out_dtype=torch.float16,
                )
                end_event.record()
                torch.cuda.synchronize()
                elapsed_time = start_event.elapsed_time(end_event)
                if use_nvtx:
                    nvtx.range_pop()
                elapsed_time_list.append(elapsed_time)
            
            elapsed_time_list.sort()
            elapsed_time_list = elapsed_time_list[trim_count:-trim_count] if trim_count > 0 else elapsed_time_list
            avg_time_te = sum(elapsed_time_list) / len(elapsed_time_list) if elapsed_time_list else 0
            if use_nvtx:
                nvtx.range_pop()
        except Exception as e:
            print(f"TE 测试失败: {e}")
            avg_time_te = None
    else:
        avg_time_te = None

    # 3. test pytorch matmul (使用 Event 计时)
    if use_nvtx:
        nvtx.range_push("torch_matmul")
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)
    elapsed_time_list = []
    for i in range(num_iterations):
        if use_nvtx:
            nvtx.range_push(f"torch_iter_{i}")
        start_event.record()
        output = matmul(input, weight.t())
        end_event.record()
        torch.cuda.synchronize()
        elapsed_time = start_event.elapsed_time(end_event)
        if use_nvtx:
            nvtx.range_pop()
        elapsed_time_list.append(elapsed_time)
    elapsed_time_list.sort()
    elapsed_time_list = elapsed_time_list[trim_count:-trim_count] if trim_count > 0 else elapsed_time_list
    avg_time_torch = sum(elapsed_time_list) / len(elapsed_time_list) if elapsed_time_list else 0
    if use_nvtx:
        nvtx.range_pop()

    print(f"\n性能测试结果:")
    print(f"  dhellam: {avg_time_dhellam:.6f} ms")
    if avg_time_te is not None:
        print(f"  te: {avg_time_te:.6f} ms")
    print(f"  torch: {avg_time_torch:.6f} ms")
    
    if avg_time_te is not None:
        print(f"\n相对性能 (越大越好):")
        print(f"  dhellam vs te: {avg_time_te / avg_time_dhellam:.2f}x")    
        print(f"  dhellam vs torch: {avg_time_torch / avg_time_dhellam:.2f}x")    
        print(f"  te vs torch: {avg_time_torch / avg_time_te:.2f}x")
    
    flops = 2 * input.shape[0] * input.shape[1] * weight.shape[1]
    tflops_dhellam = (flops / 1e12) / (avg_time_dhellam / 1000)
    tflops_torch = (flops / 1e12) / (avg_time_torch / 1000)
    print(f"\nFLOPS: {flops:.2f}")
    print(f"  dhellam: {tflops_dhellam:.2f} TFLOPS")
    if avg_time_te is not None:
        tflops_te = (flops / 1e12) / (avg_time_te / 1000)
        print(f"  te: {tflops_te:.2f} TFLOPS")
    print(f"  torch: {tflops_torch:.2f} TFLOPS")

def test_gemm_gradient_accumulation():
    pass

def main():
    device = torch.cuda.current_device()

    print(f"使用设备: cuda:{device}")
    print(f"PyTorch 版本: {torch.__version__}")
    print(f"CUDA 版本: {torch.version.cuda}")
    if te_general_gemm is not None:
        print(f"Transformer Engine: 可用")
    else:
        print(f"Transformer Engine: 不可用（跳过 TE 对比测试）")
    
    # test data
    dtype = torch.float16
    batch_size = 4
    hidden_size = 8192
    output_size = 28672
    seq_length = 8192
    tensor_model_parallel_size = 8

    input, weight, input_grad = initialize_data(hidden_size, tensor_model_parallel_size, batch_size, seq_length)
    
    # 准备反向传播测试数据
    # input_data 是 forward 时的输入（用于 wgrad 计算）
    input_data = input.clone()
    # output_grad 是 forward 输出的梯度（用于 backward 计算）
    output_grad = torch.randn(input.shape[0], weight.shape[0], dtype=torch.float16, device=f"cuda:{torch.cuda.current_device()}")

    # ========== Forward 测试 ==========
    print("\n" + "="*60)
    print("开始 Forward GEMM 精度对比测试")
    print("="*60)
    test_gemm_fwd_correctness(input, weight, layout="TN")
    
    # ========== Backward 测试 ==========
    print("\n" + "="*60)
    print("开始 Backward GEMM 精度对比测试")
    print("="*60)
    
    # 测试 dgrad_bwd
    print("\n>>> 测试 dgrad_bwd")
    test_dgrad_bwd_correctness(input_grad, weight, layout="NN")
    
    # 测试 wgrad_bwd
    print("\n>>> 测试 wgrad_bwd")
    test_wgrad_bwd_correctness(input_grad, input_data, layout="NT", grad_accumulate=False)
    test_wgrad_bwd_correctness(input_grad, input_data, layout="NT", grad_accumulate=True)
    
    # 测试 gemm_bwd（同时测试 dgrad 和 wgrad）
    print("\n>>> 测试 gemm_bwd")
    test_gemm_bwd_correctness(input_grad, weight, input_data, layout="NNNT", grad_accumulate=False)
    test_gemm_bwd_correctness(input_grad, weight, input_data, layout="NNNT", grad_accumulate=True)
    
    # ========== 性能测试 ==========
    print("\n" + "="*60)
    print("开始性能测试")
    print("="*60)
    test_gemm_performance(input, weight)

if __name__ == "__main__":
    main()