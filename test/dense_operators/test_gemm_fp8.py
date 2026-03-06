import torch
from dhellam.operators.layernorm_column import gemm_fwd, gemm_fwd_event, gemm_bwd, dgrad_bwd, wgrad_bwd, reset_fp8_quantizer_manager
from torch import matmul
import os

# 尝试导入 NVTX（用于 nsys 分析）
try:
    import torch.cuda.nvtx as nvtx
    NVTX_AVAILABLE = True
except:
    NVTX_AVAILABLE = False
    print("NVTX 不可用，将跳过 NVTX 标记")

# 尝试导入 Transformer Engine FP8 相关模块
try:
    import transformer_engine as te
    from transformer_engine.pytorch.cpp_extensions import general_gemm
    from transformer_engine.pytorch.module.base import get_workspace
    from transformer_engine.pytorch.tensor import quantized_tensor
    from transformer_engine.common import recipe
    from transformer_engine.pytorch.fp8 import fp8_autocast, FP8GlobalStateManager
    TE_AVAILABLE = True
    print("Transformer Engine: 可用")
    
    # 创建全局 FP8 recipe（用于测试）
    FP8_RECIPE = recipe.DelayedScaling(
        margin=0,
        interval=1,
        fp8_format=recipe.Format.HYBRID,  # E4M3 for forward, E5M2 for backward
    )
    print(f"FP8 Recipe: {FP8_RECIPE}")
except (ImportError, ModuleNotFoundError) as e:
    TE_AVAILABLE = False
    te = None
    fp8_autocast = None
    FP8_RECIPE = None
    print(f"Transformer Engine: 不可用 - {e}")

def compare_accuracy(output1, output2, name1, name2, reference=None):
    """详细的精度对比函数"""
    # 确保形状一致
    assert output1.shape == output2.shape, f"形状不匹配: {name1} {output1.shape} vs {name2} {output2.shape}"
    
    # 转换为 FP32 进行精度对比（FP8 输出可能精度较低）
    output1_fp32 = output1.float() if output1.dtype != torch.float32 else output1
    output2_fp32 = output2.float() if output2.dtype != torch.float32 else output2
    
    diff = output1_fp32 - output2_fp32
    abs_diff = diff.abs()
    
    # 基本统计
    max_diff = abs_diff.max().item()
    mean_diff = abs_diff.mean().item()
    std_diff = abs_diff.std().item()
    
    # 相对误差（相对于参考值或 output2）
    if reference is not None:
        ref_fp32 = reference.float() if reference.dtype != torch.float32 else reference
        rel_diff = abs_diff / (ref_fp32.abs() + 1e-8)
    else:
        rel_diff = abs_diff / (output2_fp32.abs() + 1e-8)
    max_rel_diff = rel_diff.max().item()
    mean_rel_diff = rel_diff.mean().item()
    
    # 误差分布统计（FP8 的容差更大）
    total_elements = output1.numel()
    small_error = (abs_diff < 0.01).sum().item() / total_elements * 100  # FP8 容差更大
    medium_error = ((abs_diff >= 0.01) & (abs_diff < 0.1)).sum().item() / total_elements * 100
    large_error = (abs_diff >= 0.1).sum().item() / total_elements * 100
    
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
    """初始化测试数据（FP16，后续会转换为 FP8）"""
    hidden_tp = hidden_size//tensor_model_parallel_size
    qkv_tp = 3*hidden_size//tensor_model_parallel_size
    bs = micro_batch_size*seq_length
    bs_sp = micro_batch_size*seq_length//tensor_model_parallel_size
    input = torch.randn(bs, hidden_tp, dtype=torch.float16, device=f"cuda:{torch.cuda.current_device()}")
    weight = torch.randn(qkv_tp, hidden_tp, dtype=torch.float16, device=f"cuda:{torch.cuda.current_device()}")
    input_grad = torch.randn(bs, qkv_tp, dtype=torch.float16, device=f"cuda:{torch.cuda.current_device()}")
    return input, weight, input_grad

def test_gemm_fwd_correctness(input, weight, layout="TN", enable_fp8_quantization=True):
    """测试 FP8 GEMM forward 的正确性和精度对比（使用新的 enable_fp8_quantization 参数）"""
    device = f"cuda:{torch.cuda.current_device()}"
    
    print(f"\n{'='*60}")
    print(f"GEMM Forward 精度对比测试 - Layout: {layout}")
    print(f"使用 FP8 量化: {enable_fp8_quantization}")
    print(f"{'='*60}")
    print(f"Input shape: {input.shape}")
    print(f"Weight shape: {weight.shape}")

    # 重置 quantizer manager 以确保干净的测试环境
    reset_fp8_quantizer_manager()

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

    # 1. 调用 dhellam gemm_fwd with FP8 quantization
    output_dhellam_fp8 = None
    if enable_fp8_quantization:
        try:
            output_dhellam_fp8, _ = gemm_fwd(
                    args=None,
                    input=input,
                    weight=weight,
                    output=None,
                    layout=layout,
                    profiling=False,
                    math_sm_count=0,
                    is_matmul=False,
                    stream=None,
                    enable_fp8_quantization=True,  # 启用 FP8 量化
                )
            print("✓ dhellam FP8 GEMM (enable_fp8_quantization=True) 调用成功")
            if output_dhellam_fp8 is not None:
                print(f"  输出 dtype: {output_dhellam_fp8.dtype}, shape: {output_dhellam_fp8.shape}")
        except Exception as e:
            print(f"✗ dhellam FP8 GEMM 调用失败: {e}")
            import traceback
            traceback.print_exc()

    # 2. 调用 dhellam gemm_fwd with FP16 (不使用 FP8 量化)
    output_dhellam_fp16 = None
    try:
        output_dhellam_fp16, _ = gemm_fwd(
            args=None,
            input=input,
            weight=weight,
            output=None,
            layout=layout,
            profiling=False,
            math_sm_count=0,
            is_matmul=False,
            stream=None,
            enable_fp8_quantization=False,  # 禁用 FP8 量化，使用 FP16
        )
        print("✓ dhellam FP16 GEMM (enable_fp8_quantization=False) 调用成功")
        if output_dhellam_fp16 is not None:
            print(f"  输出 dtype: {output_dhellam_fp16.dtype}, shape: {output_dhellam_fp16.shape}")
    except Exception as e:
        print(f"✗ dhellam FP16 GEMM 调用失败: {e}")
        import traceback
        traceback.print_exc()

    # 3. 调用 pytorch matmul (FP16) 作为参考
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
    
    # FP16 vs torch (参考基准)
    if output_dhellam_fp16 is not None:
        stats_fp16 = compare_accuracy(output_dhellam_fp16, output_torch, "dhellam_fp16", "torch", reference)
        print(f"\n【dhellam FP16 vs torch FP16】")
        print(f"  绝对误差: 最大={stats_fp16['max_abs_error']:.6f}, 平均={stats_fp16['mean_abs_error']:.6f}")
        print(f"  相对误差: 最大={stats_fp16['max_rel_error']:.6f} ({stats_fp16['max_rel_error']*100:.4f}%)")
        atol_fp16 = 0.01
        rtol_fp16 = 0.01
        fp16_ok = torch.allclose(output_dhellam_fp16, output_torch, atol=atol_fp16, rtol=rtol_fp16)
        print(f"  正确性: {'✓ 通过' if fp16_ok else '✗ 失败'} (atol={atol_fp16}, rtol={rtol_fp16})")
    
    # FP8 vs torch
    if output_dhellam_fp8 is not None:
        stats_fp8 = compare_accuracy(output_dhellam_fp8, output_torch, "dhellam_fp8", "torch", reference)
        print(f"\n【dhellam FP8 vs torch FP16】")
        print(f"  绝对误差: 最大={stats_fp8['max_abs_error']:.6f}, 平均={stats_fp8['mean_abs_error']:.6f}")
        print(f"  相对误差: 最大={stats_fp8['max_rel_error']:.6f} ({stats_fp8['max_rel_error']*100:.4f}%)")
        print(f"  误差分布: <0.01={stats_fp8['small_error_pct']:.2f}%, 0.01-0.1={stats_fp8['medium_error_pct']:.2f}%, >=0.1={stats_fp8['large_error_pct']:.2f}%")
        atol_fp8 = 1.0
        rtol_fp8 = 0.1
        fp8_ok = torch.allclose(output_dhellam_fp8, output_torch, atol=atol_fp8, rtol=rtol_fp8)
        print(f"  正确性: {'✓ 通过' if fp8_ok else '✗ 失败'} (atol={atol_fp8}, rtol={rtol_fp8})")
    
    # FP8 vs FP16
    if output_dhellam_fp8 is not None and output_dhellam_fp16 is not None:
        stats_fp8_fp16 = compare_accuracy(output_dhellam_fp8, output_dhellam_fp16, "dhellam_fp8", "dhellam_fp16", reference)
        print(f"\n【dhellam FP8 vs dhellam FP16】")
        print(f"  绝对误差: 最大={stats_fp8_fp16['max_abs_error']:.6f}, 平均={stats_fp8_fp16['mean_abs_error']:.6f}")
        print(f"  相对误差: 最大={stats_fp8_fp16['max_rel_error']:.6f} ({stats_fp8_fp16['max_rel_error']*100:.4f}%)")
        print(f"  误差分布: <0.01={stats_fp8_fp16['small_error_pct']:.2f}%, 0.01-0.1={stats_fp8_fp16['medium_error_pct']:.2f}%, >=0.1={stats_fp8_fp16['large_error_pct']:.2f}%")
    
    print(f"{'='*60}\n")
    
    return (output_dhellam_fp8 is not None and fp8_ok) if output_dhellam_fp8 is not None else False

def test_dgrad_bwd_correctness(input_grad, weight, layout="NN", enable_fp8_quantization=True):
    """测试 FP8 dgrad_bwd 的正确性（与 FP16 对比）"""
    device = f"cuda:{torch.cuda.current_device()}"
    
    print(f"\n{'='*60}")
    print(f"dgrad_bwd 精度对比测试 - Layout: {layout}")
    print(f"使用 FP8 量化: {enable_fp8_quantization}")
    print(f"{'='*60}")
    print(f"Input grad shape: {input_grad.shape}")
    print(f"Weight shape: {weight.shape}")
    
    # 重置 quantizer manager
    reset_fp8_quantizer_manager()
    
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
    
    # 1. 调用 dhellam dgrad_bwd with FP8
    dgrad_output_fp8 = None
    if enable_fp8_quantization:
        try:
            dgrad_output_fp8, _ = dgrad_bwd(
                    args=None,
                    input_grad=input_grad,
                    weight=weight,
                    dgrad_output=None,
                    layout=layout,
                    profiling=False,
                    math_sm_count=0,
                    is_matmul=False,
                    stream=None,
                    enable_fp8_quantization=True,
            )
            print("✓ dhellam FP8 dgrad_bwd 调用成功")
        except Exception as e:
            print(f"✗ dhellam FP8 dgrad_bwd 调用失败: {e}")
            import traceback
            traceback.print_exc()
    
    # 2. 调用 dhellam dgrad_bwd with FP16
    dgrad_output_fp16 = None
    try:
        dgrad_output_fp16, _ = dgrad_bwd(
                args=None,
                input_grad=input_grad,
                weight=weight,
                dgrad_output=None,
                layout=layout,
                profiling=False,
                math_sm_count=0,
                is_matmul=False,
                stream=None,
                enable_fp8_quantization=False,
            )
        print("✓ dhellam FP16 dgrad_bwd 调用成功")
    except Exception as e:
        print(f"✗ dhellam FP16 dgrad_bwd 调用失败: {e}")
        import traceback
        traceback.print_exc()
    
    # # 3. 调用 pytorch matmul 作为参考
    if layout == "TN":
        dgrad_output_torch = matmul(input_grad, weight.t())
    elif layout == "NN":
        dgrad_output_torch = matmul(input_grad, weight)
    elif layout == "NT":
        dgrad_output_torch = matmul(input_grad.t(), weight)
    else:
        dgrad_output_torch = matmul(input_grad.t(), weight.t())
    
    # 4. 精度对比
    print(f"\n--- 精度对比结果 ---")
    
    if dgrad_output_fp16 is not None:
        stats_fp16 = compare_accuracy(dgrad_output_fp16, dgrad_output_torch, "dhellam_fp16", "torch", reference)
        print(f"\n【dhellam FP16 vs torch】")
        print(f"  绝对误差: 最大={stats_fp16['max_abs_error']:.6f}, 平均={stats_fp16['mean_abs_error']:.6f}")
        print(f"  相对误差: 最大={stats_fp16['max_rel_error']:.6f} ({stats_fp16['max_rel_error']*100:.4f}%)")
        atol_fp16 = 0.01
        rtol_fp16 = 0.01
        fp16_ok = torch.allclose(dgrad_output_fp16, dgrad_output_torch, atol=atol_fp16, rtol=rtol_fp16)
        print(f"  正确性: {'✓ 通过' if fp16_ok else '✗ 失败'}")
    
    if dgrad_output_fp8 is not None:
        stats_fp8 = compare_accuracy(dgrad_output_fp8, dgrad_output_torch, "dhellam_fp8", "torch", reference)
        print(f"\n【dhellam FP8 vs torch】")
        print(f"  绝对误差: 最大={stats_fp8['max_abs_error']:.6f}, 平均={stats_fp8['mean_abs_error']:.6f}")
        print(f"  相对误差: 最大={stats_fp8['max_rel_error']:.6f} ({stats_fp8['max_rel_error']*100:.4f}%)")
        atol_fp8 = 1.0
        rtol_fp8 = 0.1
        fp8_ok = torch.allclose(dgrad_output_fp8, dgrad_output_torch, atol=atol_fp8, rtol=rtol_fp8)
        print(f"  正确性: {'✓ 通过' if fp8_ok else '✗ 失败'}")
    
    if dgrad_output_fp8 is not None and dgrad_output_fp16 is not None:
        stats_fp8_fp16 = compare_accuracy(dgrad_output_fp8, dgrad_output_fp16, "dhellam_fp8", "dhellam_fp16", reference)
        print(f"\n【dhellam FP8 vs dhellam FP16】")
        print(f"  绝对误差: 最大={stats_fp8_fp16['max_abs_error']:.6f}, 平均={stats_fp8_fp16['mean_abs_error']:.6f}")
        print(f"  相对误差: 最大={stats_fp8_fp16['max_rel_error']:.6f} ({stats_fp8_fp16['max_rel_error']*100:.4f}%)")
    
    print(f"{'='*60}\n")
    
    return (dgrad_output_fp8 is not None and fp8_ok) if dgrad_output_fp8 is not None else False

def test_wgrad_bwd_correctness(input_grad, input_data, layout="NT", grad_accumulate=False, enable_fp8_quantization=True):
    """测试 FP8 wgrad_bwd 的正确性"""
    device = f"cuda:{torch.cuda.current_device()}"
    
    print(f"\n{'='*60}")
    print(f"wgrad_bwd 精度对比测试 - Layout: {layout}, Accumulate: {grad_accumulate}")
    print(f"使用 FP8 量化: {enable_fp8_quantization}")
    print(f"{'='*60}")
    print(f"Input grad shape: {input_grad.shape}")
    print(f"Input data shape: {input_data.shape}")
    
    # 重置 quantizer manager
    reset_fp8_quantizer_manager()
    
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
    
    # 准备初始输出
    wgrad_output_init = None
    if grad_accumulate:
        wgrad_transa = layout[0] == "T"
        wgrad_transb = layout[1] == "T"
        wgrad_output_init = torch.zeros(
            input_grad.shape[1] if wgrad_transb else input_grad.shape[0],
            input_data.shape[0] if wgrad_transa else input_data.shape[1],
            dtype=torch.float16,
            device=f"cuda:{torch.cuda.current_device()}",
        )
    
    # 1. 调用 dhellam wgrad_bwd with FP8
    wgrad_output_fp8 = None
    if enable_fp8_quantization:
        try:
            wgrad_output_fp8, _ = wgrad_bwd(
                    args=None,
                    input_grad=input_grad,
                    input_data=input_data,
                wgrad_output=wgrad_output_init.clone() if wgrad_output_init is not None else None,
                    grad_accumulate=grad_accumulate,
                    layout=layout,
                    profiling=False,
                    math_sm_count=0,
                    is_matmul=False,
                    stream=None,
                enable_fp8_quantization=True,
            )
            print("✓ dhellam FP8 wgrad_bwd 调用成功")
        except Exception as e:
            print(f"✗ dhellam FP8 wgrad_bwd 调用失败: {e}")
            import traceback
            traceback.print_exc()
    
    # 2. 调用 dhellam wgrad_bwd with FP16
    wgrad_output_fp16 = None
    try:
        wgrad_output_fp16, _ = wgrad_bwd(
                args=None,
                input_grad=input_grad,
                input_data=input_data,
            wgrad_output=wgrad_output_init.clone() if wgrad_output_init is not None else None,
                grad_accumulate=grad_accumulate,
                layout=layout,
                profiling=False,
                math_sm_count=0,
                is_matmul=False,
                stream=None,
            enable_fp8_quantization=False,
            )
        print("✓ dhellam FP16 wgrad_bwd 调用成功")
    except Exception as e:
        print(f"✗ dhellam FP16 wgrad_bwd 调用失败: {e}")
        import traceback
        traceback.print_exc()
    
    # 3. 调用 pytorch matmul 作为参考
    if layout == "TN":
        wgrad_output_torch = matmul(input_grad, input_data.t())
    elif layout == "NN":
        wgrad_output_torch = matmul(input_grad, input_data)
    elif layout == "NT":
        wgrad_output_torch = matmul(input_grad.t(), input_data)
    else:
        wgrad_output_torch = matmul(input_grad.t(), input_data.t())
    
    # 4. 精度对比
    print(f"\n--- 精度对比结果 ---")
    
    if wgrad_output_fp16 is not None:
        stats_fp16 = compare_accuracy(wgrad_output_fp16, wgrad_output_torch, "dhellam_fp16", "torch", reference)
        print(f"\n【dhellam FP16 vs torch】")
        print(f"  绝对误差: 最大={stats_fp16['max_abs_error']:.6f}, 平均={stats_fp16['mean_abs_error']:.6f}")
        print(f"  相对误差: 最大={stats_fp16['max_rel_error']:.6f} ({stats_fp16['max_rel_error']*100:.4f}%)")
        atol_fp16 = 0.01
        rtol_fp16 = 0.01
        fp16_ok = torch.allclose(wgrad_output_fp16, wgrad_output_torch, atol=atol_fp16, rtol=rtol_fp16)
        print(f"  正确性: {'✓ 通过' if fp16_ok else '✗ 失败'}")
    
    if wgrad_output_fp8 is not None:
        stats_fp8 = compare_accuracy(wgrad_output_fp8, wgrad_output_torch, "dhellam_fp8", "torch", reference)
        print(f"\n【dhellam FP8 vs torch】")
        print(f"  绝对误差: 最大={stats_fp8['max_abs_error']:.6f}, 平均={stats_fp8['mean_abs_error']:.6f}")
        print(f"  相对误差: 最大={stats_fp8['max_rel_error']:.6f} ({stats_fp8['max_rel_error']*100:.4f}%)")
        atol_fp8 = 1.0
        rtol_fp8 = 0.1
        fp8_ok = torch.allclose(wgrad_output_fp8, wgrad_output_torch, atol=atol_fp8, rtol=rtol_fp8)
        print(f"  正确性: {'✓ 通过' if fp8_ok else '✗ 失败'}")
    
    if wgrad_output_fp8 is not None and wgrad_output_fp16 is not None:
        stats_fp8_fp16 = compare_accuracy(wgrad_output_fp8, wgrad_output_fp16, "dhellam_fp8", "dhellam_fp16", reference)
        print(f"\n【dhellam FP8 vs dhellam FP16】")
        print(f"  绝对误差: 最大={stats_fp8_fp16['max_abs_error']:.6f}, 平均={stats_fp8_fp16['mean_abs_error']:.6f}")
        print(f"  相对误差: 最大={stats_fp8_fp16['max_rel_error']:.6f} ({stats_fp8_fp16['max_rel_error']*100:.4f}%)")
    
    print(f"{'='*60}\n")
    
    return (wgrad_output_fp8 is not None and fp8_ok) if wgrad_output_fp8 is not None else False

def test_gemm_bwd_correctness(input_grad, weight, input_data, layout="NNNT", grad_accumulate=False, enable_fp8_quantization=True):
    """测试 FP8 gemm_bwd 的正确性（同时测试 dgrad 和 wgrad）"""
    device = f"cuda:{torch.cuda.current_device()}"
    
    print(f"\n{'='*60}")
    print(f"gemm_bwd 精度对比测试 - Layout: {layout}, Accumulate: {grad_accumulate}")
    print(f"使用 FP8 量化: {enable_fp8_quantization}")
    print(f"{'='*60}")
    print(f"Input grad shape: {input_grad.shape}")
    print(f"Weight shape: {weight.shape}")
    print(f"Input data shape: {input_data.shape}")
    
    # 重置 quantizer manager
    reset_fp8_quantizer_manager()
    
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
    
    # 准备初始输出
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
    
    # 1. 调用 dhellam gemm_bwd with FP8
    dgrad_output_fp8 = None
    wgrad_output_fp8 = None
    if enable_fp8_quantization:
        try:
            dgrad_output_fp8, wgrad_output_fp8, dgrad_time, wgrad_time = gemm_bwd(
                    args=None,
                    input_grad=input_grad,
                    weight=weight,
                    input_data=input_data,
                    dgrad_output=None,
                wgrad_output=wgrad_output_init.clone() if wgrad_output_init is not None else None,
                    grad_accumulate=grad_accumulate,
                    layout=layout,
                    profiling=False,
                    math_sm_count=0,
                    is_matmul=False,
                enable_fp8_quantization=True,
            )
            print("✓ dhellam FP8 gemm_bwd 调用成功")
        except Exception as e:
            print(f"✗ dhellam FP8 gemm_bwd 调用失败: {e}")
            import traceback
            traceback.print_exc()
    
    # 2. 调用 dhellam gemm_bwd with FP16
    dgrad_output_fp16 = None
    wgrad_output_fp16 = None
    try:
        dgrad_output_fp16, wgrad_output_fp16, dgrad_time, wgrad_time = gemm_bwd(
                args=None,
                input_grad=input_grad,
                weight=weight,
                input_data=input_data,
                dgrad_output=None,
            wgrad_output=wgrad_output_init.clone() if wgrad_output_init is not None else None,
                grad_accumulate=grad_accumulate,
                layout=layout,
                profiling=False,
                math_sm_count=0,
                is_matmul=False,
            enable_fp8_quantization=False,
            )
        print("✓ dhellam FP16 gemm_bwd 调用成功")
    except Exception as e:
        print(f"✗ dhellam FP16 gemm_bwd 调用失败: {e}")
        import traceback
        traceback.print_exc()
    
    # 3. 调用 pytorch matmul 作为参考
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
    
    # 4. 精度对比
    print(f"\n--- 精度对比结果 ---")
    
    # FP16 vs torch
    if dgrad_output_fp16 is not None and wgrad_output_fp16 is not None:
        dgrad_stats_fp16 = compare_accuracy(dgrad_output_fp16, dgrad_output_torch, "dhellam_fp16", "torch", dgrad_reference)
        wgrad_stats_fp16 = compare_accuracy(wgrad_output_fp16, wgrad_output_torch, "dhellam_fp16", "torch", wgrad_reference)
        
        print(f"\n【dgrad - dhellam FP16 vs torch】")
        print(f"  绝对误差: 最大={dgrad_stats_fp16['max_abs_error']:.6f}, 平均={dgrad_stats_fp16['mean_abs_error']:.6f}")
        print(f"  相对误差: 最大={dgrad_stats_fp16['max_rel_error']:.6f} ({dgrad_stats_fp16['max_rel_error']*100:.4f}%)")
        
        print(f"\n【wgrad - dhellam FP16 vs torch】")
        print(f"  绝对误差: 最大={wgrad_stats_fp16['max_abs_error']:.6f}, 平均={wgrad_stats_fp16['mean_abs_error']:.6f}")
        print(f"  相对误差: 最大={wgrad_stats_fp16['max_rel_error']:.6f} ({wgrad_stats_fp16['max_rel_error']*100:.4f}%)")
        
        atol_fp16 = 0.01
        rtol_fp16 = 0.01
        dgrad_fp16_ok = torch.allclose(dgrad_output_fp16, dgrad_output_torch, atol=atol_fp16, rtol=rtol_fp16)
        wgrad_fp16_ok = torch.allclose(wgrad_output_fp16, wgrad_output_torch, atol=atol_fp16, rtol=rtol_fp16)
        print(f"  正确性: dgrad={'✓ 通过' if dgrad_fp16_ok else '✗ 失败'}, wgrad={'✓ 通过' if wgrad_fp16_ok else '✗ 失败'}")
    
    # FP8 vs torch
    if dgrad_output_fp8 is not None and wgrad_output_fp8 is not None:
        dgrad_stats_fp8 = compare_accuracy(dgrad_output_fp8, dgrad_output_torch, "dhellam_fp8", "torch", dgrad_reference)
        wgrad_stats_fp8 = compare_accuracy(wgrad_output_fp8, wgrad_output_torch, "dhellam_fp8", "torch", wgrad_reference)
        
        print(f"\n【dgrad - dhellam FP8 vs torch】")
        print(f"  绝对误差: 最大={dgrad_stats_fp8['max_abs_error']:.6f}, 平均={dgrad_stats_fp8['mean_abs_error']:.6f}")
        print(f"  相对误差: 最大={dgrad_stats_fp8['max_rel_error']:.6f} ({dgrad_stats_fp8['max_rel_error']*100:.4f}%)")
        
        print(f"\n【wgrad - dhellam FP8 vs torch】")
        print(f"  绝对误差: 最大={wgrad_stats_fp8['max_abs_error']:.6f}, 平均={wgrad_stats_fp8['mean_abs_error']:.6f}")
        print(f"  相对误差: 最大={wgrad_stats_fp8['max_rel_error']:.6f} ({wgrad_stats_fp8['max_rel_error']*100:.4f}%)")
        
        atol_fp8 = 1.0
        rtol_fp8 = 0.1
        dgrad_fp8_ok = torch.allclose(dgrad_output_fp8, dgrad_output_torch, atol=atol_fp8, rtol=rtol_fp8)
        wgrad_fp8_ok = torch.allclose(wgrad_output_fp8, wgrad_output_torch, atol=atol_fp8, rtol=rtol_fp8)
        print(f"  正确性: dgrad={'✓ 通过' if dgrad_fp8_ok else '✗ 失败'}, wgrad={'✓ 通过' if wgrad_fp8_ok else '✗ 失败'}")
    
    # FP8 vs FP16
    if dgrad_output_fp8 is not None and dgrad_output_fp16 is not None:
        dgrad_stats_fp8_fp16 = compare_accuracy(dgrad_output_fp8, dgrad_output_fp16, "dhellam_fp8", "dhellam_fp16", dgrad_reference)
        wgrad_stats_fp8_fp16 = compare_accuracy(wgrad_output_fp8, wgrad_output_fp16, "dhellam_fp8", "dhellam_fp16", wgrad_reference)
        
        print(f"\n【dgrad - dhellam FP8 vs dhellam FP16】")
        print(f"  绝对误差: 最大={dgrad_stats_fp8_fp16['max_abs_error']:.6f}, 平均={dgrad_stats_fp8_fp16['mean_abs_error']:.6f}")
        print(f"  相对误差: 最大={dgrad_stats_fp8_fp16['max_rel_error']:.6f} ({dgrad_stats_fp8_fp16['max_rel_error']*100:.4f}%)")
        
        print(f"\n【wgrad - dhellam FP8 vs dhellam FP16】")
        print(f"  绝对误差: 最大={wgrad_stats_fp8_fp16['max_abs_error']:.6f}, 平均={wgrad_stats_fp8_fp16['mean_abs_error']:.6f}")
        print(f"  相对误差: 最大={wgrad_stats_fp8_fp16['max_rel_error']:.6f} ({wgrad_stats_fp8_fp16['max_rel_error']*100:.4f}%)")
    
    print(f"{'='*60}\n")
    
    dgrad_ok = (dgrad_output_fp8 is not None and dgrad_fp8_ok) if dgrad_output_fp8 is not None else False
    wgrad_ok = (wgrad_output_fp8 is not None and wgrad_fp8_ok) if wgrad_output_fp8 is not None else False
    return dgrad_ok and wgrad_ok

def test_gemm_performance(input, weight, input_grad=None, input_data=None, enable_fp8_quantization=True):
    """测试 FP8 GEMM 性能（包括 forward 和 backward）"""
    device = f"cuda:{torch.cuda.current_device()}"
    
    # 检查是否在 nsys 分析模式下
    use_nvtx = NVTX_AVAILABLE and os.getenv('NSYS_PROFILE_ITERATIONS') is not None
    num_iterations = int(os.getenv('NSYS_PROFILE_ITERATIONS', 20))
    
    # 如果没有提供 backward 测试数据，使用 forward 的数据
    if input_grad is None:
        input_grad = torch.randn(input.shape[0], weight.shape[0], dtype=torch.float16, device=device)
    if input_data is None:
        input_data = input.clone()

    # 重置 quantizer manager
    reset_fp8_quantizer_manager()

    # 预热
    print("预热中...")
    if use_nvtx:
        nvtx.range_push("Warmup")
    for _ in range(5):
        try:
            _, _ = gemm_fwd(None, input, weight, None, "TN", False, 0, False, None, 
                          enable_fp8_quantization=False)
        except:
            pass
    if enable_fp8_quantization:
        for _ in range(5):
            try:
                _, _ = gemm_fwd(None, input, weight, None, "TN", False, 0, False, None, 
                                enable_fp8_quantization=True)
            except:
                pass
    for _ in range(5):
        _ = matmul(input, weight.t())
    torch.cuda.synchronize()
    if use_nvtx:
        nvtx.range_pop()
    print("预热完成")

    trim_count = min(4, num_iterations // 5)
    flops = 2 * input.shape[0] * input.shape[1] * weight.shape[1]

    # 1. test dhellam FP16 GEMM
    if use_nvtx:
        nvtx.range_push("dhellam_FP16_GEMM")
    elapsed_time_list = []
    for i in range(num_iterations):
        if use_nvtx:
            nvtx.range_push(f"dhellam_fp16_iter_{i}")
        try:
            _, elapsed_time = gemm_fwd(None, input, weight, None, "TN", True, 0, False, None, 
                                        enable_fp8_quantization=False)
            elapsed_time_list.append(elapsed_time)
        except Exception as e:
            print(f"迭代 {i} 失败: {e}")
    if use_nvtx:
        nvtx.range_pop()
    
    elapsed_time_list.sort()
    elapsed_time_list = elapsed_time_list[trim_count:-trim_count] if trim_count > 0 else elapsed_time_list
    avg_time_fp16 = sum(elapsed_time_list) / len(elapsed_time_list) if elapsed_time_list else 0
    if use_nvtx:
        nvtx.range_pop()

    # 2. test dhellam FP8 GEMM
    avg_time_fp8 = None
    if enable_fp8_quantization:
        if use_nvtx:
            nvtx.range_push("dhellam_FP8_GEMM")
        elapsed_time_list = []
        for i in range(num_iterations):
            if use_nvtx:
                nvtx.range_push(f"dhellam_fp8_iter_{i}")
            try:
                _, elapsed_time = gemm_fwd(None, input, weight, None, "TN", True, 0, False, None, 
                    enable_fp8_quantization=True)
                elapsed_time_list.append(elapsed_time)
            except Exception as e:
                print(f"迭代 {i} 失败: {e}")
            if use_nvtx:
                nvtx.range_pop()
        
        elapsed_time_list.sort()
        elapsed_time_list = elapsed_time_list[trim_count:-trim_count] if trim_count > 0 else elapsed_time_list
        avg_time_fp8 = sum(elapsed_time_list) / len(elapsed_time_list) if elapsed_time_list else 0
        if use_nvtx:
            nvtx.range_pop()

    # 3. test pytorch matmul (FP16)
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
    print(f"  dhellam FP16: {avg_time_fp16:.6f} ms")
    if avg_time_fp8 is not None:
        print(f"  dhellam FP8:  {avg_time_fp8:.6f} ms")
    print(f"  torch FP16:   {avg_time_torch:.6f} ms")
    
    if avg_time_fp8 is not None and avg_time_fp8 > 0 and avg_time_fp16 > 0:
        print(f"\n相对性能 (越大越好):")
        print(f"  dhellam FP8 vs dhellam FP16: {avg_time_fp16 / avg_time_fp8:.2f}x")    
        print(f"  dhellam FP8 vs torch FP16: {avg_time_torch / avg_time_fp8:.2f}x")    
        print(f"  dhellam FP16 vs torch FP16: {avg_time_torch / avg_time_fp16:.2f}x")
    elif avg_time_fp8 is not None and avg_time_fp8 == 0:
        print(f"\n警告: FP8 性能测试失败，所有迭代都返回 0 时间")
    
    print(f"\nFLOPS: {flops:.2f}")
    if avg_time_fp16 > 0:
        tflops_fp16 = (flops / 1e12) / (avg_time_fp16 / 1000)
        print(f"  dhellam FP16: {tflops_fp16:.2f} TFLOPS")
    if avg_time_fp8 is not None and avg_time_fp8 > 0:
        tflops_fp8 = (flops / 1e12) / (avg_time_fp8 / 1000)
        print(f"  dhellam FP8:  {tflops_fp8:.2f} TFLOPS")
    if avg_time_torch > 0:
        tflops_torch = (flops / 1e12) / (avg_time_torch / 1000)
        print(f"  torch FP16:   {tflops_torch:.2f} TFLOPS")
    
    # ========== Backward 性能测试 ==========
    print(f"\n{'='*60}")
    print("Backward GEMM 性能测试")
    print(f"{'='*60}")
    
    # 测试 dgrad_bwd
    print("\n>>> dgrad_bwd 性能测试")
    reset_fp8_quantizer_manager()
    
    # FP16 dgrad_bwd
    if use_nvtx:
        nvtx.range_push("dgrad_bwd_FP16")
    elapsed_time_list = []
    for i in range(num_iterations):
        try:
            _, elapsed_time = dgrad_bwd(
                None, input_grad, weight, None, "NN", True, 0, False, None,
                enable_fp8_quantization=False
            )
            elapsed_time_list.append(elapsed_time)
        except Exception as e:
            print(f"dgrad_bwd FP16 迭代 {i} 失败: {e}")
    elapsed_time_list.sort()
    elapsed_time_list = elapsed_time_list[trim_count:-trim_count] if trim_count > 0 else elapsed_time_list
    avg_dgrad_fp16 = sum(elapsed_time_list) / len(elapsed_time_list) if elapsed_time_list else 0
    if use_nvtx:
        nvtx.range_pop()
    
    # FP8 dgrad_bwd
    avg_dgrad_fp8 = None
    if enable_fp8_quantization:
        reset_fp8_quantizer_manager()
        if use_nvtx:
            nvtx.range_push("dgrad_bwd_FP8")
        elapsed_time_list = []
        for i in range(num_iterations):
            try:
                _, elapsed_time = dgrad_bwd(
                    None, input_grad, weight, None, "NN", True, 0, False, None,
                    enable_fp8_quantization=True
                )
                elapsed_time_list.append(elapsed_time)
            except Exception as e:
                print(f"dgrad_bwd FP8 迭代 {i} 失败: {e}")
        elapsed_time_list.sort()
        elapsed_time_list = elapsed_time_list[trim_count:-trim_count] if trim_count > 0 else elapsed_time_list
        avg_dgrad_fp8 = sum(elapsed_time_list) / len(elapsed_time_list) if elapsed_time_list else 0
        if use_nvtx:
            nvtx.range_pop()
    
    print(f"  dgrad_bwd FP16: {avg_dgrad_fp16:.6f} ms")
    if avg_dgrad_fp8 is not None:
        print(f"  dgrad_bwd FP8:  {avg_dgrad_fp8:.6f} ms")
        if avg_dgrad_fp8 > 0 and avg_dgrad_fp16 > 0:
            print(f"  加速比: {avg_dgrad_fp16 / avg_dgrad_fp8:.2f}x")
    
    # 测试 wgrad_bwd
    print("\n>>> wgrad_bwd 性能测试")
    reset_fp8_quantizer_manager()
    
    # FP16 wgrad_bwd
    if use_nvtx:
        nvtx.range_push("wgrad_bwd_FP16")
    elapsed_time_list = []
    for i in range(num_iterations):
        try:
            _, elapsed_time = wgrad_bwd(
                None, input_grad, input_data, None, False, "NT", True, 0, False, None,
                enable_fp8_quantization=False
            )
            elapsed_time_list.append(elapsed_time)
        except Exception as e:
            print(f"wgrad_bwd FP16 迭代 {i} 失败: {e}")
    elapsed_time_list.sort()
    elapsed_time_list = elapsed_time_list[trim_count:-trim_count] if trim_count > 0 else elapsed_time_list
    avg_wgrad_fp16 = sum(elapsed_time_list) / len(elapsed_time_list) if elapsed_time_list else 0
    if use_nvtx:
        nvtx.range_pop()
    
    # FP8 wgrad_bwd
    avg_wgrad_fp8 = None
    if enable_fp8_quantization:
        reset_fp8_quantizer_manager()
        if use_nvtx:
            nvtx.range_push("wgrad_bwd_FP8")
        elapsed_time_list = []
        for i in range(num_iterations):
            try:
                _, elapsed_time = wgrad_bwd(
                    None, input_grad, input_data, None, False, "NT", True, 0, False, None,
                    enable_fp8_quantization=True
                )
                elapsed_time_list.append(elapsed_time)
            except Exception as e:
                print(f"wgrad_bwd FP8 迭代 {i} 失败: {e}")
        elapsed_time_list.sort()
        elapsed_time_list = elapsed_time_list[trim_count:-trim_count] if trim_count > 0 else elapsed_time_list
        avg_wgrad_fp8 = sum(elapsed_time_list) / len(elapsed_time_list) if elapsed_time_list else 0
        if use_nvtx:
            nvtx.range_pop()
    
    print(f"  wgrad_bwd FP16: {avg_wgrad_fp16:.6f} ms")
    if avg_wgrad_fp8 is not None:
        print(f"  wgrad_bwd FP8:  {avg_wgrad_fp8:.6f} ms")
        if avg_wgrad_fp8 > 0 and avg_wgrad_fp16 > 0:
            print(f"  加速比: {avg_wgrad_fp16 / avg_wgrad_fp8:.2f}x")
    
    # 测试 gemm_bwd (同时测试 dgrad 和 wgrad)
    print("\n>>> gemm_bwd 性能测试")
    reset_fp8_quantizer_manager()
    
    # FP16 gemm_bwd
    if use_nvtx:
        nvtx.range_push("gemm_bwd_FP16")
    dgrad_times_fp16 = []
    wgrad_times_fp16 = []
    for i in range(num_iterations):
        try:
            _, _, dgrad_time, wgrad_time = gemm_bwd(
                None, input_grad, weight, input_data, None, None, False, "NNNT", True, 0, False,
                enable_fp8_quantization=False
            )
            dgrad_times_fp16.append(dgrad_time)
            wgrad_times_fp16.append(wgrad_time)
        except Exception as e:
            print(f"gemm_bwd FP16 迭代 {i} 失败: {e}")
    dgrad_times_fp16.sort()
    wgrad_times_fp16.sort()
    dgrad_times_fp16 = dgrad_times_fp16[trim_count:-trim_count] if trim_count > 0 else dgrad_times_fp16
    wgrad_times_fp16 = wgrad_times_fp16[trim_count:-trim_count] if trim_count > 0 else wgrad_times_fp16
    avg_gemm_dgrad_fp16 = sum(dgrad_times_fp16) / len(dgrad_times_fp16) if dgrad_times_fp16 else 0
    avg_gemm_wgrad_fp16 = sum(wgrad_times_fp16) / len(wgrad_times_fp16) if wgrad_times_fp16 else 0
    if use_nvtx:
        nvtx.range_pop()
    
    # FP8 gemm_bwd
    avg_gemm_dgrad_fp8 = None
    avg_gemm_wgrad_fp8 = None
    if enable_fp8_quantization:
        reset_fp8_quantizer_manager()
        if use_nvtx:
            nvtx.range_push("gemm_bwd_FP8")
        dgrad_times_fp8 = []
        wgrad_times_fp8 = []
        for i in range(num_iterations):
            try:
                _, _, dgrad_time, wgrad_time = gemm_bwd(
                    None, input_grad, weight, input_data, None, None, False, "NNNT", True, 0, False,
                    enable_fp8_quantization=True
                )
                dgrad_times_fp8.append(dgrad_time)
                wgrad_times_fp8.append(wgrad_time)
            except Exception as e:
                print(f"gemm_bwd FP8 迭代 {i} 失败: {e}")
        dgrad_times_fp8.sort()
        wgrad_times_fp8.sort()
        dgrad_times_fp8 = dgrad_times_fp8[trim_count:-trim_count] if trim_count > 0 else dgrad_times_fp8
        wgrad_times_fp8 = wgrad_times_fp8[trim_count:-trim_count] if trim_count > 0 else wgrad_times_fp8
        avg_gemm_dgrad_fp8 = sum(dgrad_times_fp8) / len(dgrad_times_fp8) if dgrad_times_fp8 else 0
        avg_gemm_wgrad_fp8 = sum(wgrad_times_fp8) / len(wgrad_times_fp8) if wgrad_times_fp8 else 0
        if use_nvtx:
            nvtx.range_pop()
    
    print(f"  gemm_bwd FP16 - dgrad: {avg_gemm_dgrad_fp16:.6f} ms, wgrad: {avg_gemm_wgrad_fp16:.6f} ms")
    if avg_gemm_dgrad_fp8 is not None and avg_gemm_wgrad_fp8 is not None:
        print(f"  gemm_bwd FP8  - dgrad: {avg_gemm_dgrad_fp8:.6f} ms, wgrad: {avg_gemm_wgrad_fp8:.6f} ms")
        if avg_gemm_dgrad_fp8 > 0 and avg_gemm_dgrad_fp16 > 0:
            print(f"  dgrad 加速比: {avg_gemm_dgrad_fp16 / avg_gemm_dgrad_fp8:.2f}x")
        if avg_gemm_wgrad_fp8 > 0 and avg_gemm_wgrad_fp16 > 0:
            print(f"  wgrad 加速比: {avg_gemm_wgrad_fp16 / avg_gemm_wgrad_fp8:.2f}x")

def main():
    device = torch.cuda.current_device()

    print(f"使用设备: cuda:{device}")
    print(f"PyTorch 版本: {torch.__version__}")
    print(f"CUDA 版本: {torch.version.cuda}")
    if TE_AVAILABLE:
        print(f"Transformer Engine: 可用")
    else:
        print(f"Transformer Engine: 不可用（跳过 TE 对比测试）")
    
    # 检查 FP8 支持
    try:
        # 检查是否有 FP8 数据类型
        _ = torch.float8_e4m3fn
        print(f"FP8 数据类型: 可用")
    except AttributeError:
        print(f"⚠ 警告: PyTorch 可能不支持 FP8 数据类型")
    
    # test data
    dtype = torch.float16  # 输入数据使用 FP16，内部转换为 FP8
    batch_size = 4
    hidden_size = 8192
    seq_length = 8192
    tensor_model_parallel_size = 8

    input, weight, input_grad = initialize_data(hidden_size, tensor_model_parallel_size, batch_size, seq_length)
    
    # 准备反向传播测试数据
    input_data = input.clone()
    output_grad = torch.randn(input.shape[0], weight.shape[0], dtype=torch.float16, device=f"cuda:{torch.cuda.current_device()}")

    # # ========== Forward 测试 ==========
    print("\n" + "="*60)
    print("开始 Forward GEMM 精度对比测试 (FP8 vs FP16)")
    print("="*60)
    test_gemm_fwd_correctness(input, weight, layout="TN", enable_fp8_quantization=True)
    
    # ========== Backward 测试 ==========
    print("\n" + "="*60)
    print("开始 Backward GEMM 精度对比测试 (FP8 vs FP16)")
    print("="*60)
    
    # 测试 dgrad_bwd
    print("\n>>> 测试 dgrad_bwd (FP8 vs FP16)")
    test_dgrad_bwd_correctness(input_grad, weight, layout="NN", enable_fp8_quantization=True)
    
    # # 测试 wgrad_bwd
    print("\n>>> 测试 wgrad_bwd (FP8 vs FP16)")
    test_wgrad_bwd_correctness(input_grad, input_data, layout="NT", grad_accumulate=False, enable_fp8_quantization=True)
    test_wgrad_bwd_correctness(input_grad, input_data, layout="NT", grad_accumulate=True, enable_fp8_quantization=True)
    
    # # 测试 gemm_bwd（同时测试 dgrad 和 wgrad）
    print("\n>>> 测试 gemm_bwd (FP8 vs FP16)")
    test_gemm_bwd_correctness(input_grad, weight, input_data, layout="NNNT", grad_accumulate=False, enable_fp8_quantization=True)
    test_gemm_bwd_correctness(input_grad, weight, input_data, layout="NNNT", grad_accumulate=True, enable_fp8_quantization=True)
    
    # # ========== 性能测试 ==========
    print("\n" + "="*60)
    print("开始性能测试 (FP8 vs FP16)")
    print("="*60)
    test_gemm_performance(input, weight, input_grad, input_data, enable_fp8_quantization=True)

if __name__ == "__main__":
    main()
