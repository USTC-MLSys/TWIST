import torch
from typing import Optional, Tuple, Union
from dhellam._Clib import pygemm as gemm
from dhellam.common.common import get_workspace,print_rank0
from torch import OutOfMemoryError, matmul
import time

try:
    from transformer_engine.pytorch.cpp_extensions import general_gemm
    from transformer_engine.pytorch.module.base import get_workspace as te_get_workspace
    from transformer_engine.pytorch.tensor import quantized_tensor
    USE_TE_GEMM = True
    
    try:
        from transformer_engine.pytorch.tensor.float8_tensor import Float8Quantizer
        import transformer_engine_torch as tex
        USE_FP8_QUANTIZER = True
    except ImportError:
        Float8Quantizer = None
        tex = None
        USE_FP8_QUANTIZER = False
        print_rank0("Warning: FP8 quantizer not available, FP8 quantization will be disabled")
    
    def te_general_gemm_wrapper(
        A: torch.Tensor,
        B: torch.Tensor,
        out_dtype=None,
        layout: str = "TN",
        out=None,
        bias=None,
        grad: bool = False,
        accumulate: bool = False,
        use_fp8: bool = False,
        quantization_params: Optional[quantized_tensor.Quantizer] = None,
    ):
        """
        Wrapper for TE's general_gemm with optional FP8 support.
        
        Args:
            use_fp8: If True, use FP8 GEMM
            quantization_params: Quantizer object for FP8 quantization (None means TE will handle internally)
        """
        # Note: When use_fp8=True and quantization_params=None, TE will handle FP8 internally
        # Quantizer is an abstract class and cannot be instantiated directly
        # If user provides quantization_params, use it; otherwise pass None and let TE handle it
        
        return general_gemm(
            A, B,
            workspace=te_get_workspace(),
            out_dtype=out_dtype,
            quantization_params=quantization_params,  # None is valid - TE will handle FP8 internally
            gelu=None,
            gelu_in=None,
            accumulate=accumulate,
            layout=layout,
            out=out,
            bias=bias,
            use_split_accumulator=use_fp8,  # FP8 benefits from split accumulator
            grad=grad,
            ub=None,
            ub_type=None,
            extra_output=None,
            bulk_overlap=False,
        )
    te_general_gemm = te_general_gemm_wrapper
except ImportError:
    te_general_gemm = None
    USE_TE_GEMM = False
    USE_FP8_QUANTIZER = False
    Float8Quantizer = None
    tex = None
    print_rank0("Warning: Transformer Engine GEMM not available, falling back to pygemm")

# ============================================================================
# FP8 Quantizer Management
# ============================================================================
class FP8QuantizerManager:
    """管理 FP8 quantizer，forward 使用 E4M3，backward 使用 E5M2"""
    
    def __init__(self, device: torch.device):
        self.device = device
        self.fp8_max_e4m3 = 448.0  # E4M3 max value
        self.fp8_max_e5m2 = 57344.0  # E5M2 max value
        
        # Forward quantizers (E4M3)
        self.input_scale_fwd = torch.ones(1, dtype=torch.float32, device=device)
        self.input_amax_fwd = torch.zeros(1, dtype=torch.float32, device=device)
        self.weight_scale_fwd = torch.ones(1, dtype=torch.float32, device=device)
        self.weight_amax_fwd = torch.zeros(1, dtype=torch.float32, device=device)
        self.input_quantizer_fwd = None
        self.weight_quantizer_fwd = None
        
        # Backward quantizers (E5M2)
        self.input_grad_scale_bwd = torch.ones(1, dtype=torch.float32, device=device)
        self.input_grad_amax_bwd = torch.zeros(1, dtype=torch.float32, device=device)
        self.input_grad_quantizer_bwd = None
        
        self.weight_scale_bwd_col = torch.ones(1, dtype=torch.float32, device=device)
        self.weight_amax_bwd_col = torch.zeros(1, dtype=torch.float32, device=device)
        self.weight_quantizer_bwd_col = None
        
        self.input_data_scale_bwd_col = torch.ones(1, dtype=torch.float32, device=device)
        self.input_data_amax_bwd_col = torch.zeros(1, dtype=torch.float32, device=device)
        self.input_data_quantizer_bwd_col = None
        
    def _create_quantizer(self, scale: torch.Tensor, amax: torch.Tensor, fp8_dtype, rowwise: bool = True, columnwise: bool = False):
        """创建 Float8Quantizer"""
        if not USE_FP8_QUANTIZER or Float8Quantizer is None or tex is None:
            return None
        return Float8Quantizer(
            scale=scale,
            amax=amax,
            fp8_dtype=fp8_dtype,
            rowwise=rowwise,
            columnwise=columnwise
        )
    
    def get_forward_quantizers(self):
        """获取 forward 阶段的 quantizers (E4M3)"""
        if not USE_FP8_QUANTIZER or tex is None:
            return None, None
        if self.input_quantizer_fwd is None:
            self.input_quantizer_fwd = self._create_quantizer(
                self.input_scale_fwd, self.input_amax_fwd,
                tex.DType.kFloat8E4M3, rowwise=True, columnwise=False
            )
        if self.weight_quantizer_fwd is None:
            self.weight_quantizer_fwd = self._create_quantizer(
                self.weight_scale_fwd, self.weight_amax_fwd,
                tex.DType.kFloat8E4M3, rowwise=True, columnwise=False
            )
        return self.input_quantizer_fwd, self.weight_quantizer_fwd
    
    def get_backward_quantizers(self):
        """获取 backward 阶段的 quantizers (E5M2)
        
        返回:
            input_grad_quantizer: 用于 input_grad (作为 B，row-wise)
            weight_quantizer_col: 用于 weight (作为 A，column-wise)
            input_data_quantizer_col: 用于 input_data (作为 A，column-wise)
        """
        if not USE_FP8_QUANTIZER or tex is None:
            return None, None, None
        # input_grad 作为 B，在 layout "NT" 中需要同时支持 row-wise 和 column-wise
        # 因为 B 会被转置，需要 column-wise usage
        if self.input_grad_quantizer_bwd is None:
            self.input_grad_quantizer_bwd = self._create_quantizer(
                self.input_grad_scale_bwd, self.input_grad_amax_bwd,
                tex.DType.kFloat8E5M2, rowwise=True, columnwise=True
            )
        # weight 作为 A，需要 column-wise
        # 注意：Transformer Engine 不支持仅 column-wise，需要同时启用 rowwise 和 columnwise
        if self.weight_quantizer_bwd_col is None:
            self.weight_quantizer_bwd_col = self._create_quantizer(
                self.weight_scale_bwd_col, self.weight_amax_bwd_col,
                tex.DType.kFloat8E4M3, rowwise=True, columnwise=True
            )
        # input_data 作为 A，需要 column-wise
        # 注意：Transformer Engine 不支持仅 column-wise，需要同时启用 rowwise 和 columnwise
        if self.input_data_quantizer_bwd_col is None:
            self.input_data_quantizer_bwd_col = self._create_quantizer(
                self.input_data_scale_bwd_col, self.input_data_amax_bwd_col,
                tex.DType.kFloat8E4M3, rowwise=True, columnwise=True
            )
        return self.input_grad_quantizer_bwd, self.weight_quantizer_bwd_col, self.input_data_quantizer_bwd_col
    
    def quantize_tensor_forward(self, tensor: torch.Tensor, quantizer: Float8Quantizer):
        """量化 forward 阶段的张量 (E4M3)"""
        if quantizer is None:
            return tensor
        quantizer.calibrate(tensor)
        # 更新 scale
        amax_val = quantizer.amax.item()
        scale_val = self.fp8_max_e4m3 / max(amax_val, 1e-8)
        quantizer.scale.copy_(torch.tensor(scale_val, device=self.device))
        return quantizer(tensor)
    
    def quantize_tensor_backward(self, tensor: torch.Tensor, quantizer: Float8Quantizer):
        """量化 backward 阶段的张量 (E5M2)"""
        if quantizer is None:
            return tensor
        quantizer.calibrate(tensor)
        # 更新 scale
        amax_val = quantizer.amax.item()
        scale_val = self.fp8_max_e5m2 / max(amax_val, 1e-8)
        quantizer.scale.copy_(torch.tensor(scale_val, device=self.device))
        return quantizer(tensor)

# Global quantizer manager (可以在需要时初始化)
_fp8_quantizer_manager = None

def get_fp8_quantizer_manager(device: torch.device = None) -> FP8QuantizerManager:
    """获取全局 FP8 quantizer manager"""
    global _fp8_quantizer_manager
    if _fp8_quantizer_manager is None:
        if device is None:
            device = torch.device(f"cuda:{torch.cuda.current_device()}")
        _fp8_quantizer_manager = FP8QuantizerManager(device)
    return _fp8_quantizer_manager

def reset_fp8_quantizer_manager():
    """重置全局 quantizer manager（用于测试或重新初始化）"""
    global _fp8_quantizer_manager
    _fp8_quantizer_manager = None

def gemm_fwd(
            args,
            input:torch.Tensor,
            weight:torch.Tensor,
            output: Optional[torch.Tensor] = None,
            layout: str = "TN",
            profiling:bool = False,
            math_sm_count:int = 0,
            is_matmul:bool = False,
            stream:torch.Stream = None,
            enable_fp8_quantization: bool = False,  # 是否启用 FP8 量化
            ):
    transa = layout[0] == "T"
    transb = layout[1] == "T"
    if stream is None:
        stream = torch.cuda.current_stream()
    with torch.cuda.stream(stream):
        if is_matmul:
            if transa:
                weight = torch.transpose(weight, dim0=0, dim1=1)
            if transb:
                input = torch.transpose(input,dim0=0,dim1=1)
            if profiling:
                stream.synchronize()
                start = time.time()
            
            output = matmul(input,weight)
            if profiling:
                stream.synchronize()
                gemm_time = (time.time()-start)*1000
            else:
                gemm_time = 0 
        else:
            if output is None:
                output = torch.empty(
                    input.shape[1] if transb else input.shape[0],
                    weight.shape[0] if transa else weight.shape[1],
                    dtype=torch.float16,
                    device=f"cuda:{torch.cuda.current_device()}",
                )
            
            if USE_TE_GEMM and te_general_gemm is not None:
                quantized_weight = weight
                quantized_input = input
                
                if enable_fp8_quantization and USE_FP8_QUANTIZER:
                    qm = get_fp8_quantizer_manager(input.device)
                    input_quantizer_fwd, weight_quantizer_fwd = qm.get_forward_quantizers()
                    
                    quantized_input = qm.quantize_tensor_forward(input, input_quantizer_fwd)
                    quantized_weight = qm.quantize_tensor_forward(weight, weight_quantizer_fwd)
                    use_fp8 = True
                else:
                    use_fp8 = False
                
                output_quantizer = None
                
                if profiling:
                    stream.synchronize()
                    start_event = torch.cuda.Event(enable_timing=True)
                    end_event = torch.cuda.Event(enable_timing=True)
                    start_event.record(stream)
                
                result = te_general_gemm(
                    A=quantized_weight,
                    B=quantized_input,
                    out_dtype=torch.float16 if not use_fp8 else None,  # FP8 uses its own dtype
                    layout=layout,
                    out=output,
                    bias=None,
                    grad=False,
                    use_fp8=use_fp8,
                    quantization_params=output_quantizer,
                )

                output = result[0] if isinstance(result, (list, tuple)) else result

                if profiling:
                    end_event.record(stream)
                    stream.synchronize()
                    gemm_time = start_event.elapsed_time(end_event)
                else:
                    gemm_time = 0
            else:
                # 回退到原来的 pygemm
                work_tensor = get_workspace()
                #weight first input*weight = [bs,hd]*[qkv,hd]^T
                gemm_args = (
                    weight,
                    input,
                    output,
                    work_tensor,
                    work_tensor[0],
                    transa,
                    transb,
                    False,
                    math_sm_count,
                    profiling
                )
                fn = gemm
                gemm_time = fn(*gemm_args)
    return output,gemm_time

def gemm_fwd_event(
            args,
            input:torch.Tensor,
            weight:torch.Tensor,
            output: Optional[torch.Tensor] = None,
            layout: str = "TN",
            profiling:bool = False,
            math_sm_count:int = 0,
            is_matmul:bool = False,
            enable_fp8_quantization: bool = False,  # 是否启用 FP8 量化
            ):
    transa = layout[0] == "T"
    transb = layout[1] == "T"
    if is_matmul:
        if transa:
            weight = torch.transpose(weight, dim0=0, dim1=1)
        if transb:
            input = torch.transpose(input,dim0=0,dim1=1)
        if profiling:
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            start_event.record()
        
        output = matmul(input,weight)
        if profiling:
            end_event.record()
            end_event.synchronize()
            gemm_time = start_event.elapsed_time(end_event)
        else:
            gemm_time = 0 
    else:
        if output is None:
            output = torch.empty(
                input.shape[1] if transb else input.shape[0],
                weight.shape[0] if transa else weight.shape[1],
                dtype=torch.float16,
                device=f"cuda:{torch.cuda.current_device()}",
            )
        
        if USE_TE_GEMM and te_general_gemm is not None:
            # 使用 Transformer Engine GEMM
            
            # FP8 量化处理
            quantized_weight = weight
            quantized_input = input
            
            if enable_fp8_quantization and USE_FP8_QUANTIZER:
                # 使用 E4M3 进行 forward 量化
                qm = get_fp8_quantizer_manager(input.device)
                input_quantizer_fwd, weight_quantizer_fwd = qm.get_forward_quantizers()
                
                # 量化 input 和 weight
                quantized_input = qm.quantize_tensor_forward(input, input_quantizer_fwd)
                quantized_weight = qm.quantize_tensor_forward(weight, weight_quantizer_fwd)
                use_fp8 = True
            else:
                use_fp8 = False
            
            # 对于 output，使用 None（让 TE 内部处理输出量化）
            output_quantizer = None
            
            if profiling:
                start_event = torch.cuda.Event(enable_timing=True)
                end_event = torch.cuda.Event(enable_timing=True)
                start_event.record()
            
            result = te_general_gemm(
                A=quantized_weight,
                B=quantized_input,
                out_dtype=torch.float16 if not use_fp8 else None,
                layout=layout,
                out=output,
                bias=None,
                grad=False,
                use_fp8=use_fp8,
                quantization_params=output_quantizer,
            )
            
            output = result[0] if isinstance(result, (list, tuple)) else result
            
            if profiling:
                end_event.record()
                end_event.synchronize()
                gemm_time = start_event.elapsed_time(end_event)
            else:
                gemm_time = 0
        else:
            # 回退到原来的 pygemm
            work_tensor = get_workspace()
            #weight first input*weight = [bs,hd]*[qkv,hd]^T
            gemm_args = (
                weight,
                input,
                output,
                work_tensor,
                work_tensor[0],
                transa,
                transb,
                False,
                math_sm_count,
                profiling
            )
            fn = gemm
            gemm_time = fn(*gemm_args)
    return output,gemm_time

def gemm_bwd(
        args,
        input_grad:torch.Tensor,
        weight:torch.Tensor,
        input_data:torch.Tensor,
        dgrad_output:torch.Tensor,
        wgrad_output:torch.Tensor,
        grad_accumulate: bool = False,
        layout: str = "NNNT",
        profiling:bool = False,
        math_sm_count:int = 0,
        is_matmul:bool = False,
        enable_fp8_quantization: bool = False,  # 是否启用 FP8 量化
        ):
    dgrad_transa = layout[0] == "T"
    dgrad_transb = layout[1] == "T"
    wgrad_transa = layout[2] == "T"
    wgrad_transb = layout[3] == "T"
    #input grad [bs,qkv]
    if is_matmul:
        if dgrad_transa:
            weight = torch.transpose(weight, dim0=0, dim1=1)
        if dgrad_transb:
            input_grad = torch.transpose(input_grad,dim0=0,dim1=1)
        current_stream = torch.cuda.current_stream()
        current_stream.synchronize()
        start = time.time()
        dgrad_output = matmul(input_grad,weight)
        current_stream.synchronize()
        dgrad_time = (time.time()-start)*1000

        if wgrad_transa:
            input_data = torch.transpose(input_data, dim0=0, dim1=1)
        if wgrad_transb:
            input_grad = torch.transpose(input_grad,dim0=0,dim1=1)
        current_stream = torch.cuda.current_stream()
        current_stream.synchronize()
        start = time.time()
        wgrad_output = matmul(input_grad,input_data)
        current_stream.synchronize()
        wgrad_time = (time.time()-start)*1000

    else:
        # dgrad: input_grad @ weight
        dgrad_layout = layout[0:2]  
        if dgrad_output is None:
            dgrad_output = torch.empty(
                input_grad.shape[1] if dgrad_transb else input_grad.shape[0],
                weight.shape[0] if dgrad_transa else weight.shape[1],
                dtype=torch.float16,
                device=f"cuda:{torch.cuda.current_device()}",
            )
        
        if USE_TE_GEMM and te_general_gemm is not None:
            quantized_weight = weight
            quantized_input_grad = input_grad
            
            if enable_fp8_quantization and USE_FP8_QUANTIZER:
                # dgrad: input_grad @ weight
                qm = get_fp8_quantizer_manager(input_grad.device)
                input_grad_quantizer_bwd, weight_quantizer_bwd_col, _ = qm.get_backward_quantizers()
                
                quantized_input_grad = qm.quantize_tensor_backward(input_grad, input_grad_quantizer_bwd)
                quantized_weight = qm.quantize_tensor_backward(weight, weight_quantizer_bwd_col)
                use_fp8 = True
            else:
                use_fp8 = False
            
            dgrad_quantizer = None
            
            if profiling:
                start_event = torch.cuda.Event(enable_timing=True)
                end_event = torch.cuda.Event(enable_timing=True)
                start_event.record()
            
            result = te_general_gemm(
                A=quantized_weight,
                B=quantized_input_grad,
                out_dtype=torch.float16 if not use_fp8 else None,
                layout=dgrad_layout,
                out=dgrad_output,
                bias=None,
                grad=True,  # 反向传播
                use_fp8=use_fp8,
                quantization_params=dgrad_quantizer,
            )
            dgrad_output = result[0] if isinstance(result, (list, tuple)) else result
            
            if profiling:
                end_event.record()
                end_event.synchronize()
                dgrad_time = start_event.elapsed_time(end_event)
            else:
                dgrad_time = 0
        else:
            # 回退到原来的 pygemm
            work_tensor = get_workspace()
            #weight first input_grad*weight [bs,qkv]*[qkv,hd] 
            dgrad_args = (
                weight,
                input_grad,
                dgrad_output,
                work_tensor,
                work_tensor[0],
                dgrad_transa,
                dgrad_transb,
                False,
                math_sm_count,
                profiling
            )
            fn = gemm
            dgrad_time = fn(*dgrad_args)

        # wgrad: input_grad^T @ input_data
        wgrad_layout = layout[2:4]  
        if wgrad_output is None:
            if grad_accumulate:
                wgrad_output = torch.zeros(
                    input_grad.shape[1] if wgrad_transb else input_grad.shape[0],
                    input_data.shape[0] if wgrad_transa else input_data.shape[1],
                    dtype=torch.float16,
                    device=f"cuda:{torch.cuda.current_device()}",
                )
            else:
                wgrad_output = torch.empty(
                    input_grad.shape[1] if wgrad_transb else input_grad.shape[0],
                    input_data.shape[0] if wgrad_transa else input_data.shape[1],
                    dtype=torch.float16,
                    device=f"cuda:{torch.cuda.current_device()}",
                )
        
        if USE_TE_GEMM and te_general_gemm is not None:
            # 使用 Transformer Engine GEMM for wgrad
            
            # FP8 量化处理 (E5M2 for backward)
            quantized_input_data = input_data
            quantized_input_grad = input_grad
            
            if enable_fp8_quantization and USE_FP8_QUANTIZER:
                # wgrad: input_grad^T @ input_data
                qm = get_fp8_quantizer_manager(input_grad.device)
                input_grad_quantizer_bwd, _, input_data_quantizer_bwd_col = qm.get_backward_quantizers()
                
                quantized_input_grad = qm.quantize_tensor_backward(input_grad, input_grad_quantizer_bwd)
                quantized_input_data = qm.quantize_tensor_backward(input_data, input_data_quantizer_bwd_col)
                use_fp8 = True
            else:
                use_fp8 = False
            
            wgrad_quantizer = None
            
            if profiling:
                start_event = torch.cuda.Event(enable_timing=True)
                end_event = torch.cuda.Event(enable_timing=True)
                start_event.record()
            
            result = te_general_gemm(
                A=quantized_input_data,
                B=quantized_input_grad,
                out_dtype=torch.float16 if not use_fp8 else None,
                layout=wgrad_layout,
                out=wgrad_output,
                bias=None,
                grad=True,  # 反向传播
                accumulate=grad_accumulate,  # 梯度累积
                use_fp8=use_fp8,
                quantization_params=wgrad_quantizer,
            )
            wgrad_output = result[0] if isinstance(result, (list, tuple)) else result
            
            if profiling:
                end_event.record()
                end_event.synchronize()
                wgrad_time = start_event.elapsed_time(end_event)
            else:
                wgrad_time = 0
        else:
            # 回退到原来的 pygemm
            work_tensor = get_workspace()
            #weight first input_grad^T =input_data[bs,qkv]^T*[bs,hidden] maybe need accumulate
            wgrad_args = (
                input_data,
                input_grad,
                wgrad_output,
                work_tensor,
                work_tensor[0],
                wgrad_transa,
                wgrad_transb,
                grad_accumulate,
                math_sm_count,
                profiling
            )
            fn = gemm
            wgrad_time = fn(*wgrad_args)
    return dgrad_output,wgrad_output,dgrad_time,wgrad_time

def dgrad_bwd(
        args,
        input_grad:torch.Tensor,
        weight:torch.Tensor,
        dgrad_output:torch.Tensor,
        layout: str = "NN",
        profiling:bool = False,
        math_sm_count:int = 0,
        is_matmul:bool = False,
        stream:torch.Stream = None,
        enable_fp8_quantization: bool = False,  # 是否启用 FP8 量化
        ):
    dgrad_transa = layout[0] == "T"
    dgrad_transb = layout[1] == "T"
    if stream is None:
        stream = torch.cuda.current_stream()
    if dgrad_output is None:
        dgrad_output = torch.empty(
            input_grad.shape[1] if dgrad_transb else input_grad.shape[0],
            weight.shape[0] if dgrad_transa else weight.shape[1],
            dtype=torch.float16,
            device=f"cuda:{torch.cuda.current_device()}",
        )
    with torch.cuda.stream(stream):
        if is_matmul:
            if dgrad_transa:
                weight = torch.transpose(weight, dim0=0, dim1=1)
            if dgrad_transb:
                input_grad = torch.transpose(input_grad,dim0=0,dim1=1)
            if profiling:
                stream.synchronize()
                start = time.time()
            matmul(input_grad,weight,out=dgrad_output)
            if profiling:    
                stream.synchronize()
                dgrad_time = (time.time()-start)*1000
            else:
                dgrad_time = 0
        else:
            #dgrad [bs,qkv]
            if USE_TE_GEMM and te_general_gemm is not None:
                quantized_weight = weight
                quantized_input_grad = input_grad
                
                if enable_fp8_quantization and USE_FP8_QUANTIZER:
                    # dgrad: input_grad @ weight
                    
                    input_grad_preprocessed = input_grad.reshape((-1, input_grad.shape[-1]))
                    input_grad_preprocessed = input_grad_preprocessed.contiguous()
                    
                    qm = get_fp8_quantizer_manager(input_grad.device)
                    input_grad_quantizer_bwd, weight_quantizer_bwd_col, _ = qm.get_backward_quantizers()
                    
                    quantized_input_grad = qm.quantize_tensor_backward(input_grad_preprocessed, input_grad_quantizer_bwd)
                    quantized_weight = qm.quantize_tensor_backward(weight, weight_quantizer_bwd_col)
                    use_fp8 = True
                else:
                    use_fp8 = False
                
                dgrad_quantizer = None
                
                if profiling:
                    stream.synchronize()
                    start_event = torch.cuda.Event(enable_timing=True)
                    end_event = torch.cuda.Event(enable_timing=True)
                    start_event.record(stream)
                
                # NN: C = weight @ input_grad
                if use_fp8:
                    if isinstance(quantized_weight, quantized_tensor.QuantizedTensorBase):
                        quantized_weight.update_usage(columnwise_usage=True)                    
                    if isinstance(quantized_input_grad, quantized_tensor.QuantizedTensorBase):
                        quantized_input_grad.update_usage(rowwise_usage=True)
                    
                    result = te_general_gemm(
                        A=quantized_weight,  
                        B=quantized_input_grad,  
                        out_dtype=torch.float16,
                        layout="NN",  
                        out=dgrad_output,
                        bias=None,
                        grad=True,
                        use_fp8=True,
                        quantization_params=None,
                    )
                    dgrad_output = result[0] if isinstance(result, (list, tuple)) else result
                else:
                    # 非 FP8 或已经是 TN layout，直接使用
                    result = te_general_gemm(
                        A=quantized_weight,
                        B=quantized_input_grad,
                        out_dtype=torch.float16 if not use_fp8 else None,
                        layout=layout,
                        out=dgrad_output,
                        bias=None,
                        grad=True,  
                        use_fp8=use_fp8,
                        quantization_params=dgrad_quantizer,
                    )
                    dgrad_output = result[0] if isinstance(result, (list, tuple)) else result
                
                if profiling:
                    end_event.record(stream)
                    stream.synchronize()
                    dgrad_time = start_event.elapsed_time(end_event)
                else:
                    dgrad_time = 0
            else:
                work_tensor = get_workspace()
                dgrad_args = (
                    weight,
                    input_grad,
                    dgrad_output,
                    work_tensor,
                    work_tensor[0],
                    dgrad_transa,
                    dgrad_transb,
                    False,
                    math_sm_count,
                    profiling
                )
                fn = gemm
                dgrad_time = fn(*dgrad_args)
    return dgrad_output,dgrad_time

def wgrad_bwd(
        args,
        input_grad:torch.Tensor,
        input_data:torch.Tensor,
        wgrad_output:torch.Tensor,
        grad_accumulate: bool = False,
        layout: str = "NT",
        profiling:bool = False,
        math_sm_count:int = 0,
        is_matmul:bool = False,
        stream:torch.Stream = None,
        enable_fp8_quantization: bool = False,  # 是否启用 FP8 量化
        ):
    if stream is None:
        stream = torch.cuda.current_stream()
    with torch.cuda.stream(stream):
        wgrad_transa = layout[0] == "T"
        wgrad_transb = layout[1] == "T"
        if is_matmul:
            if wgrad_transa:
                input_data = torch.transpose(input_data, dim0=0, dim1=1)
            if wgrad_transb:
                input_grad = torch.transpose(input_grad,dim0=0,dim1=1)
            if profiling:
                stream.synchronize()
                start = time.time()
            if wgrad_output is None:
                wgrad_output = matmul(input_grad,input_data)
            else:
                wgrad_output = torch.addmm(wgrad_output, input_grad,input_data,out=wgrad_output)
            if profiling:
                stream.synchronize()
                wgrad_time = (time.time()-start)*1000
            else:
                wgrad_time = 0
        else:
            # wgrad_output [qkv,hd] input_grad [bs,qkv]  
            if wgrad_output is None:
                # 如果 accumulate=True，需要初始化为零，否则使用 empty（未初始化）
                # 因为 TE 的 accumulate 会执行 output = output + (A @ B)
                if grad_accumulate:
                    wgrad_output = torch.zeros(
                        input_grad.shape[1] if wgrad_transb else input_grad.shape[0],
                        input_data.shape[0] if wgrad_transa else input_data.shape[1],
                        dtype=torch.float16,
                        device=f"cuda:{torch.cuda.current_device()}",
                    )
                else:
                    wgrad_output = torch.empty(
                        input_grad.shape[1] if wgrad_transb else input_grad.shape[0],
                        input_data.shape[0] if wgrad_transa else input_data.shape[1],
                        dtype=torch.float16,
                        device=f"cuda:{torch.cuda.current_device()}",
                    )
            
            if USE_TE_GEMM and te_general_gemm is not None:
                quantized_input_data = input_data
                quantized_input_grad = input_grad
                
                if enable_fp8_quantization and USE_FP8_QUANTIZER:
                    # wgrad: input_grad^T @ input_data
                    qm = get_fp8_quantizer_manager(input_grad.device)
                    input_grad_quantizer_bwd, _, input_data_quantizer_bwd_col = qm.get_backward_quantizers()
                    
                    quantized_input_grad = qm.quantize_tensor_backward(input_grad, input_grad_quantizer_bwd)
                    quantized_input_data = qm.quantize_tensor_backward(input_data, input_data_quantizer_bwd_col)
                    use_fp8 = True
                else:
                    use_fp8 = False
                
                # 对于 wgrad，使用 None（让 TE 内部处理输出量化）
                wgrad_quantizer = None
                
                if profiling:
                    stream.synchronize()
                    start_event = torch.cuda.Event(enable_timing=True)
                    end_event = torch.cuda.Event(enable_timing=True)
                    start_event.record(stream)
                
                if use_fp8 and layout == "NT":
                    if isinstance(quantized_input_data, quantized_tensor.QuantizedTensorBase):
                        quantized_input_data.update_usage(columnwise_usage=True)
                    if isinstance(quantized_input_grad, quantized_tensor.QuantizedTensorBase):
                        quantized_input_grad.update_usage(columnwise_usage=True)
                    
                    result = te_general_gemm(
                        A=quantized_input_data,  
                        B=quantized_input_grad,  
                        out_dtype=torch.float16,
                        layout="NT",  
                        out=wgrad_output,  
                        bias=None,
                        grad=True,
                        accumulate=grad_accumulate,
                        use_fp8=True,
                        quantization_params=None,
                    )
                    wgrad_output = result[0] if isinstance(result, (list, tuple)) else result
                else:
                    result = te_general_gemm(
                        A=quantized_input_data,
                        B=quantized_input_grad,
                        out_dtype=torch.float16 if not use_fp8 else None,
                        layout=layout,
                        out=wgrad_output,
                        bias=None,
                        grad=True,  # 反向传播
                        accumulate=grad_accumulate,  # 梯度累积
                        use_fp8=use_fp8,
                        quantization_params=wgrad_quantizer,
                    )
                    wgrad_output = result[0] if isinstance(result, (list, tuple)) else result
                
                if profiling:
                    end_event.record(stream)
                    stream.synchronize()
                    wgrad_time = start_event.elapsed_time(end_event)
                else:
                    wgrad_time = 0
            else:
                # 回退到原来的 pygemm
                work_tensor = get_workspace()
                #weight first input_grad^T =input_data[bs,qkv]^T*[bs,hidden] maybe need accumulate
                wgrad_args = (
                    input_data,
                    input_grad,
                    wgrad_output,
                    work_tensor,
                    work_tensor[0],
                    wgrad_transa,
                    wgrad_transb,
                    grad_accumulate,
                    math_sm_count,
                    profiling
                )
                fn = gemm
                wgrad_time = fn(*wgrad_args)
    return wgrad_output,wgrad_time