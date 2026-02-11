import torch
import torch.distributed as dist
import torch.distributed
from torch.nn.parameter import Parameter
from collections import defaultdict
from enum import Enum
import json
import time
import os
from dcllm import gemm_fwd,pylayernorm_fwd,gather_along_first_dim,pymha_varlen_fwd
from megatron.core import parallel_state, tensor_parallel
from megatron.core.transformer.moe.experts import GroupedMLP
from megatron.core.transformer.moe.router import TopKRouter
from megatron.core.transformer.moe.moe_utils import get_default_model_comm_pgs
from dcllm.bda import bda_fwd,bda_bwd
from dcllm.swiglu import swiglu,swiglu_back
from dcllm.common import print_rank0
from dcllm import gemm_bwd,pylayernorm_bwd,gather_along_first_dim,pymha_varlen_bwd,reduce_scatter_along_first_dim,all2all
from dcllm.layernorm_column import dgrad_bwd,wgrad_bwd
from dcllm.template_launch import template_fwd_new, template_bwd_new
# import sys
# sys.path.append('/data/haiqwa/jhe/Megatron-LM-Core-v0.5.0')
from megatron.training import get_args
from cofutils import cofnsys,cofcsv
from typing import List, Type
from dcllm.global_variables import GLOBAL_VARIABLES
from dcllm.moe import preprocess,permute,unpermute
def check_available(tensor):
    if tensor is not None:
        return torch.isfinite(tensor).all()
    else:
        return True

class FuncChoice(Enum):
    ln_attn = 1
    ln_mlp = 2
    gemm_attn_column = 3
    gemm_attn_linear = 4
    gemm_mlp_column =5
    gemm_mlp_linear = 6
    attn = 7
    bda_mlp = 8
    bda_attn = 9
    reduce_scatter = 10
    all_gather = 11
    swiglu = 12
    gemm_dgrad_mlp_c = 13
    gemm_wgrad_mlp_c = 14
    gemm_dgrad_mlp_l = 15
    gemm_wgrad_mlp_l = 16
    gemm_dgrad_attn_c = 17
    gemm_wgrad_attn_c = 18
    gemm_dgrad_attn_l = 19
    gemm_wgrad_attn_l = 20
    swiglu_bwd  = 21
    bda_mlp_bwd = 22
    bda_bwd_attn= 23
    attn_bwd   = 24
    ln_bwd_mlp = 25
    ln_bwd_attn= 26
    allgather_ln_mlp = 27
    allgather_ln_attn = 28
    moe_route_fwd = 60
    moe_route_bwd = 61
    preprocess = 62
    permute_first_fwd = 63
    permute_first_bwd = 64
    permute_second_fwd = 65
    permute_second_bwd = 66
    all2all_permute_fwd = 67
    all2all_permute_bwd = 68
    all2all_unpermute_fwd = 69
    all2all_unpermute_bwd = 70
    gemm_group_fwd = 71
    gemm_group_bwd = 72
    unpermute_first_fwd = 73
    unpermute_first_bwd = 75
    unpermute_second_fwd = 74
    unpermute_second_bwd = 76
    place_holder = 77

def bytes_to_gb(bytes):
    """将字节转换为吉字节（GB）"""
    return bytes / (1024**3)
#TODO 
class DCFunc:
    @staticmethod
    def ln_attn(config, data, stream):
        input, ln_weight, ln_bias = data
        in_features = ln_weight.numel()
        inputmat = input.view((-1, in_features))
        output, attn_mu, attn_rsigma,_ = pylayernorm_fwd(inputmat,ln_weight,ln_bias,1e-05,0,False,stream,profiling=False)
        return output, attn_mu, attn_rsigma, inputmat, input, output
    @staticmethod
    def ln_mlp(config, data, stream):
        input, ln_weight, ln_bias = data
        in_features = ln_weight.numel()
        inputmat = input.view((-1, in_features))
        output, mlp_mu, mlp_rsigma,_ = pylayernorm_fwd(inputmat,ln_weight,ln_bias,1e-05,0,False,stream,profiling=False)
        return output,mlp_mu, mlp_rsigma,inputmat,input,output
    
    @staticmethod
    def gemm_attn_column(config, data, stream):
        input, attn_column_weight = data
        # print(f"[jqruan] rank {torch.distributed.get_rank()} size of input and attn_column_weight: ", input.size(), attn_column_weight.size())
        output,_ = gemm_fwd(config,input,attn_column_weight,None,"TN",False,0,True,stream)
        return output
    @staticmethod
    def gemm_attn_linear(config, data, stream):
        input, attn_linear_weight = data
        input = input.view(-1,input.shape[-1])
        output,_ = gemm_fwd(config,input,attn_linear_weight,None,"TN",False,0,True,stream)
        return output, input
    @staticmethod
    def gemm_mlp_column(config, data, stream):
        input, mlp_column_weight = data
        output,_ = gemm_fwd(config,input,mlp_column_weight,None,"TN",False,0,True,stream)
        return output
    @staticmethod
    def gemm_mlp_linear(config, data, stream):
        input, mlp_linear_weight = data
        input = input.view(config.micro_batch_size*config.seq_length,-1)
        output,_ = gemm_fwd(config,input,mlp_linear_weight,None,"TN",False,0,True,stream)
        return output, input
    @staticmethod
    def attn(config, data, stream): #todo [jqruan] modify attn to support GQA
        qkv, cu_seqlens_q, cu_seqlens_kv = data
        if getattr(config, 'group_query_attention', False):
            # GQA path
            new_tensor_shape = qkv.size()[:-1] + (
                config.num_attention_heads // config.tensor_model_parallel_size + 
                2 * (config.num_query_groups // config.tensor_model_parallel_size),
                config.head_dim
            )
            # [bs, (nh+2*nkv)//tp * head_dim] -> [bs, (nh+2*nkv)//tp, head_dim]
            mixed_qkv = qkv.view(*new_tensor_shape)
            
            num_q_heads = config.num_attention_heads // config.tensor_model_parallel_size
            num_kv_heads = config.num_query_groups // config.tensor_model_parallel_size
            split_arg_list = [num_q_heads, num_kv_heads, num_kv_heads]
            
            # Split along head dimension (dim=-2) assuming packed layout [Q, K, V]
            (query, key, value) = torch.split(mixed_qkv, split_arg_list, dim=-2)
        else:
            # MHA path (Original)
            new_tensor_shape = qkv.size()[:-1] + (
                config.num_attention_heads//config.tensor_model_parallel_size,
                (config.hidden_size//config.num_attention_heads)*3)
            #[bs,3*h//tp]->[bs,nh//tp,3*h//nh]
            mixed_qkv = qkv.view(*new_tensor_shape)
            split_arg_list = [
                config.hidden_size//config.num_attention_heads,
                config.hidden_size//config.num_attention_heads,
                config.hidden_size//config.num_attention_heads
            ]
            # print_rank0(f'dctb attn mixed_qkv:{mixed_qkv.size()}')
            #[bs,nh//tp,3*h//nh]->3*[bs, nh//tp, hn] hn==head hidden
            (query, key, value) = torch.split(mixed_qkv, split_arg_list, dim=2,)
            
        # print_rank0(f'dctb attn query:{query.size()} key:{key.size()}value:{value.size()}')
        with torch.cuda.stream(stream):
            q, k, v = [x.contiguous()
                    for x in (query, key, value)]
            attn_output, q_padded,k_padded,v_padded,out_padded,softmax_lse, p, rng_state = pymha_varlen_fwd(
                        q,
                        k,
                        v,
                        cu_seqlens_q,
                        cu_seqlens_kv,
                        config.seq_length,
                        config.seq_length,
                        0.1,
                        0.125,
                        True,
                        False,
                        0,
                        False
                    )
            output = attn_output.view(config.micro_batch_size,config.seq_length, -1).contiguous()
            
        return output,q_padded,k_padded,v_padded,out_padded,rng_state,softmax_lse
    @staticmethod
    def bda_mlp(config, data, stream):
        input, residual = data
        # print_rank0(f'mlp bda input:{input}')
        input = input.view(config.micro_batch_size,config.seq_length//config.tensor_model_parallel_size,-1)
        output,mlp_mask,_ = bda_fwd(input,residual,stream,False)
        # print_rank0(f'bda output:{output}')
        return output,mlp_mask
    @staticmethod
    def bda_attn(config, data, stream):
        input, residual = data
        input = input.view(config.micro_batch_size,config.seq_length//config.tensor_model_parallel_size,-1)
        output,attn_mask,_ = bda_fwd(input,residual,stream,False)
        return output,attn_mask
    @staticmethod
    def swiglu(config, data, stream):
        input, = data
        input = input.view(config.micro_batch_size,config.seq_length,-1)
        output,_ = swiglu(input,stream,False)
        return output
    @staticmethod
    def bda_attn_bwd(config, data, stream):
        grad_output, mask = data
        grad_output = grad_output.view(config.micro_batch_size,-1,grad_output.shape[-1])
        attn_residual_bwd, output, _ = bda_bwd(grad_output,mask,None,stream,False)
        output = output.view(-1,output.shape[-1]) 
        return output, attn_residual_bwd
    @staticmethod
    def bda_mlp_bwd(config, data, stream):
        grad_output, mask = data
        mlp_residual_bwd, output, _ = bda_bwd(grad_output,mask,None,stream,False)
        output = output.view(-1,output.shape[-1])
        return output, mlp_residual_bwd
    @staticmethod
    def gemm_dgrad_mlp_c(config, data, stream):
        grad_output, mlp_column_weight = data
        output,_ = dgrad_bwd(config,grad_output,mlp_column_weight,None,is_matmul=True,stream=stream)
        return output
    @staticmethod
    def gemm_dgrad_mlp_l(config, data, stream):
        grad_output, mlp_linear_weight = data
        output,_ = dgrad_bwd(config,grad_output,mlp_linear_weight,None,is_matmul=True,stream=stream)
        return output
    @staticmethod
    def gemm_dgrad_attn_c(config, data, stream):
        grad_output,attn_column_weight = data
        output,_ = dgrad_bwd(config,grad_output,attn_column_weight,None,is_matmul=True,stream=stream)
        return output
    @staticmethod
    def gemm_dgrad_attn_l(config,data,stream):
        grad_output,attn_linear_weight = data
        output,_ = dgrad_bwd(config,grad_output,attn_linear_weight,None,is_matmul=True,stream=stream)
        return output
    @staticmethod
    def gemm_wgrad_attn_c(config,data,stream):
        input, grad_output, weight_main_grad = data
        wgrad,_ = wgrad_bwd(config,grad_output,input,weight_main_grad,is_matmul=True,stream=stream)
        # print_rank0(f"weight_main_grad:{weight_main_grad.size()} wgrad:{wgrad.size()}")
        return None
    @staticmethod
    def gemm_wgrad_attn_l(config,data,stream):
        grad_output, input, weight_main_grad = data
        wgrad_bwd(config,grad_output,input,weight_main_grad,is_matmul=True,stream=stream)
        return None
    @staticmethod
    def gemm_wgrad_mlp_c(config,data,stream):
        input, grad_output, weight_main_grad = data
        wgrad_bwd(config,grad_output,input,weight_main_grad,is_matmul=True,stream=stream)
        return None
    @staticmethod
    def gemm_wgrad_mlp_l(config,data,stream):
        grad_output, input, weight_main_grad = data
        wgrad_bwd(config,grad_output,input,weight_main_grad,is_matmul=True,stream=stream)
        return None
    @staticmethod
    def swiglu_bwd(config,data,stream):
        # [bs,*]
        swiglu_input, grad_output = data
        swiglu_input = swiglu_input.view(-1,swiglu_input.shape[-1])
        swiglu_dgrad,_=swiglu_back(grad_output,swiglu_input,None,stream,profiling=False)
        return swiglu_dgrad
    @staticmethod
    def attn_bwd(config,data,stream):
        grad_output,q_padded,k_padded,v_padded,out_padded,softmax_lse,cu_seqlens_q,cu_seqlens_kv,rng_state = data
        if getattr(config, 'group_query_attention', False):
            new_tensor_shape = grad_output.size()[:-1] + (
                config.num_attention_heads//config.tensor_model_parallel_size,config.head_dim)
        else:
            new_tensor_shape = grad_output.size()[:-1] + (
                config.num_attention_heads//config.tensor_model_parallel_size,
                (config.hidden_size//config.num_attention_heads))

        #[bs,h//tp] ->[bs,nh//tp,hn]
        grad_output = grad_output.view(*new_tensor_shape).contiguous()
        dq,dk,dv,*_= pymha_varlen_bwd(grad_output
                                    ,q_padded
                                    ,k_padded
                                    ,v_padded
                                    ,out_padded
                                    ,softmax_lse
                                    ,cu_seqlens_q
                                    ,cu_seqlens_kv
                                    ,config.seq_length
                                    ,config.seq_length
                                    ,0.1
                                    ,0.125
                                    ,True
                                    ,rng_state
                                    ,False
                                    ,0
                                    ,False
                                    ,stream.cuda_stream)
        
        dq = dq[..., : grad_output.shape[-1]]
        dk = dk[..., : grad_output.shape[-1]]
        dv = dv[..., : grad_output.shape[-1]]
        if config.expert_model_parallel_size>1:
            dtype = torch.bfloat16
        else:
            dtype = torch.float16
        
        if getattr(config, 'group_query_attention', False):
            # GQA Path
            with torch.cuda.stream(stream):
                # [..., nq, head_dim] + [..., nk, head_dim] + [..., nv, head_dim]
                # Cat along head dimension (dim=1)
                dgrad_concat = torch.cat((dq, dk, dv), dim=1)
                # Flatten: [tokens, (nq+2nk)*head_dim]
                dgrad_output = dgrad_concat.view(dgrad_concat.shape[0], -1).to(dtype)
        else:
            # MHA Path (Original)
            dgrad_output = torch.empty(dq.size(0),dq.size(1),dq.size(2) + dk.size(2) + dv.size(2), dtype=dtype,device=torch.cuda.current_device())
            with torch.cuda.stream(stream):
                #[bs,hn//tp,3hn]
                torch.cat((dq, dk, dv), dim=2, out=dgrad_output)
            #[bs,3h//tp]
            dgrad_output = dgrad_output.view(dgrad_output.shape[0],-1)
            
        return dgrad_output
    @staticmethod
    def ln_mlp_bwd(config,data,stream):
        output, ln_input, ln_mu, ln_rsigma, ln_weight, ln_bias, residual, ln_weight_main_grad, ln_bias_main_grad = data
        dgrad, mlp_dgamma, mlp_dbeta,_ = pylayernorm_bwd(output,ln_input,ln_mu,ln_rsigma,ln_weight,0,False,stream,False)
        residual = residual.view(-1,residual.shape[-1])
        with torch.cuda.stream(stream):
            dgrad.add_(residual)
            ln_weight_main_grad.add_(mlp_dgamma)
            ln_bias_main_grad.add_(mlp_dbeta)
        return dgrad
    @staticmethod
    def ln_attn_bwd(config,data,stream):
        output, ln_input, ln_mu, ln_rsigma, ln_weight, ln_bias, residual, ln_weight_main_grad, ln_bias_main_grad = data
        dgrad, attn_dgamma, attn_dbeta,_ = pylayernorm_bwd(output,ln_input,ln_mu,ln_rsigma,ln_weight,0,False,stream,False)
        dgrad = dgrad.view(config.micro_batch_size,-1,residual.shape[-1])
        with torch.cuda.stream(stream):
            dgrad.add_(residual)
            ln_weight_main_grad.add_(attn_dgamma)
            ln_bias_main_grad.add_(attn_dbeta)
        return dgrad
    @staticmethod
    def reduce_scatter(config,data,stream):
        input,async_op = data
        out, handle = reduce_scatter_along_first_dim(input,gpus=config.tensor_model_parallel_size,comm_group=config.tp_group,async_op=async_op)
        return out,handle
    @staticmethod
    def allgather(config,data,stream):
        input,async_op = data
        out,handle = gather_along_first_dim(input,gpus=config.tensor_model_parallel_size,comm_group=config.tp_group,async_op=async_op)
        return out,handle
    @staticmethod
    def allgather_ln_mlp(config,data,stream):
        input,async_op = data
        out,handle = gather_along_first_dim(input,gpus=config.tensor_model_parallel_size,comm_group=config.tp_group,async_op=async_op)
        return out,handle
    @staticmethod
    def allgather_ln_attn(config,data,stream):
        input,async_op = data
        out,handle = gather_along_first_dim(input,gpus=config.tensor_model_parallel_size,comm_group=config.tp_group,async_op=async_op)
        return out,handle
    @staticmethod
    def moe_route_fwd(config,data,stream):
        input,moe_route = data
        #route_ctx list list[0] is weights which required grad list[1] is output
        route_ctx,_ = template_fwd_new(moe_route,input,stream=stream)
        return route_ctx
    @staticmethod
    def moe_route_bwd(config,data,stream):
        grad_output,route_ctx,restore = data
        # grad_output is [num_tokens, num_experts]; use its size to restore route_ctx[1]
        expected_size = grad_output.numel()
        restore_sliced = restore.view(-1)[:expected_size]
        route_ctx[1].data=restore_sliced.reshape(grad_output.size())
        dgrad,_ = template_bwd_new(route_ctx,grad_output,stream=stream)
        return dgrad
    @staticmethod
    def preprocess(config,data,stream):
        indices = data
        num_tokens_per_local_expert,global_input_tokens_local_experts_indices,input_splits,output_splits,num_out_tokens = preprocess(indices,stream)
        # preprocess_ctx,_ = template_fwd_new(preprocess,indices,stream)
        # return preprocess_ctx
        return num_tokens_per_local_expert,global_input_tokens_local_experts_indices,input_splits,output_splits,num_out_tokens
    # @staticmethod
    # def preprocess_bwd(config,data,stream):
        
    #     grad_output,preprocess_ctx = data 
    #     dgrad,_ = template_bwd_new(preprocess_ctx,grad_output,stream)
    #     return dgrad
    @staticmethod
    def grouped_gemm_fwd(config,data,stream):
        dispatched_input, tokens_per_expert,experts = data
        # with torch.enable_grad():
            # dispatched_input.requires_grad_(True)
        # permuted_probs is required by GroupedMLP.forward(); use ones to avoid
        # double-applying probs (they are already applied during unpermute_second).
        permuted_probs = torch.ones(
            dispatched_input.size(0), dtype=dispatched_input.dtype,
            device=dispatched_input.device,
        )
        experts_ctx,_ = template_fwd_new(experts,dispatched_input,tokens_per_expert,permuted_probs,stream=stream)
        # GroupedMLP.forward() returns (fc2_output, mlp_bias=None); unwrap to keep
        # ctx[1] as a single tensor so that .detach()/.data and autograd.backward work.
        if isinstance(experts_ctx[1], tuple):
            experts_ctx[1] = experts_ctx[1][0]
        return experts_ctx
    @staticmethod
    def grouped_gemm_bwd(config,data,stream):
        experts_ctx,grad_output,restore = data
        # if torch.distributed.get_rank()==0:
        #         print(f'jhe ->>>>>>> ggm bwd :{experts_ctx} gradoutput:{grad_output}')
        if isinstance(grad_output,list):
            grad_output=grad_output[0]
        # print_rank0(f'grad_output:{grad_output}')
        # print_rank0(f'expert_bwd :{grad_output.size()}')
        expected_size = grad_output.numel()
        restore_sliced = restore.view(-1)[:expected_size]
        experts_ctx[1].data=restore_sliced.reshape(grad_output.size())
        dgrad,_ = template_bwd_new(experts_ctx,grad_output,stream=stream)
        # if torch.distributed.get_rank()==0:
        #     print(f'jhe ggb dgrad:{dgrad}')
        return dgrad
    @staticmethod
    def permute_first_fwd(config,data,stream):
        input,indices,num_out_tokens = data
        # permutated_local_input_tokens, reversed_local_input_permutation_mapping = permute(input,indices,num_out_tokens)
        permute_first_ctx,_ = template_fwd_new(permute,input,indices,num_out_tokens,stream=stream)
        return permute_first_ctx   
    @staticmethod
    def permute_second_fwd(config,data,stream):
        input,indices = data
        permute_second_ctx,_ = template_fwd_new(permute,input,indices,stream=stream)
        # print_rank0(f'permute_second_ctx \:{permute_second_ctx}')
        
        # print_rank0(f'permute_second_ctx .data:{permute_second_ctx}')
        # print_rank0(f'permute_second_ctx:{permute_second_ctx}')
        return permute_second_ctx
        # return permutated_local_input_tokens,reversed_local_input_permutation_mapping
    @staticmethod
    def permute_first_bwd(config,data,stream):
        grad_output,permute_first_ctx,restore = data
        # print_rank0(f'permute_first_bwd :{grad_output.size()}')
        expected_size = grad_output.numel()
        restore_sliced = restore.view(-1)[:expected_size]
        permute_first_ctx[1].data=restore_sliced.reshape(grad_output.size())
        dgrad,_ = template_bwd_new(permute_first_ctx,grad_output,stream=stream)
        # print_rank0(f'permute_first_bwd dgrad:{dgrad[0].size()}')
        return dgrad   
    @staticmethod
    def permute_second_bwd(config,data,stream):
        grad_output,permute_second_ctx,restore = data
        if isinstance(grad_output,list):
            grad_output=grad_output[0]
        # print_rank0(f'permute_second_bwd :{grad_output.size()}')
        expected_size = grad_output.numel()
        restore_sliced = restore.view(-1)[:expected_size]
        tmp = restore_sliced.reshape(grad_output.size())
        permute_second_ctx[0][0].data =tmp
        
        permute_second_ctx[1].data=tmp
        # if torch.distributed.get_rank()==0:
        #     print(f'jhe ---------------> permute_second_ctx:{permute_second_ctx},grad_output:{grad_output}')
        # with torch.
        dgrad,_ = template_bwd_new(permute_second_ctx,grad_output,stream = stream)
        return dgrad   
    @staticmethod
    def unpermute_first_fwd(config,data,stream):
        hidden_states,reversed_global_input_permutation_mapping = data
        # print_rank0(f'jhe dctb hidden_states:{hidden_states}')
        unpermute_first_ctx,_ = template_fwd_new(unpermute,hidden_states,reversed_global_input_permutation_mapping,stream=stream)
        return unpermute_first_ctx
    @staticmethod
    def unpermute_second_fwd(config,data,stream):
        hidden_states,reversed_local_input_permutation_mapping,probs = data
        unpermute_second_ctx,_ = template_fwd_new(unpermute,hidden_states,
                                                  reversed_local_input_permutation_mapping,probs,stream=stream)
        return unpermute_second_ctx
    @staticmethod
    def unpermute_first_bwd(config,data,stream):
        grad_output,unpermute_first_ctx,restore = data
        # print_rank0(f'unpermute_first_bwd :{grad_output.size()}')
        expected_size = grad_output.numel()
        restore_sliced = restore.view(-1)[:expected_size]
        # print_rank0(f'restore_sliced:{restore_sliced.size()}')
        unpermute_first_ctx[1].data=restore_sliced.reshape(grad_output.size())
        dgrad,_ = template_bwd_new(unpermute_first_ctx,grad_output,stream)
        return dgrad   
    @staticmethod
    def unpermute_second_bwd(config,data,stream):
        grad_output,unpermute_second_ctx,restore = data
        # if torch.distributed.get_rank()==0:
            # print(f"jhe ---------output ctx[0]: {unpermute_second_ctx[0]} ctx1 :{unpermute_second_ctx[1]}")
            # print(f"jhe ---------output grad: ",grad_output)
        # print_rank0(f'before unpermute_second_ctx[1]:{unpermute_second_ctx[1]}')
        # print_rank0(f'unpermute_second_bwd :{grad_output.size()}')
        expected_size = grad_output.numel()
        restore_sliced = restore.view(-1)[:expected_size]
        # print_rank0(f'restore_sliced:{restore_sliced.size()}')
        unpermute_second_ctx[1].data=restore_sliced.reshape(grad_output.size())
        # print_rank0(f'unpermute_second_ctx[1]:{unpermute_second_ctx[1]}')
        # print_rank0(f'unpermute_second_ctx[0]:{unpermute_second_ctx[0]}')
        (dgrad,probs_dgrad),_ = template_bwd_new(unpermute_second_ctx,grad_output,stream)
        # print_rank0(f'dgrad:{dgrad}')
        return dgrad,probs_dgrad   
    @staticmethod
    def all2all(config,data,stream): #! [jqruan] all2all is here
        permutated_local_input_tokens,output_splits,input_splits,async_op=data
        output,handle = all2all(permutated_local_input_tokens,parallel_state.get_expert_model_parallel_group(),output_splits,input_splits,async_op)
        return output,handle
class DCoperation:
    @staticmethod
    def perform_operation(dcfunc,operation,config,weight,activation_dict,**kwargs):
        stream = kwargs['stream']
        if operation == 1:
            
            input, ln_weight, ln_bias = kwargs['output'], weight["ln_attn_weight"], weight["ln_attn_bias"]
            # print_rank0(f'dctb ln_attn input:{input.size()}')
            output\
            ,activation_dict["attn_mu"]\
            ,activation_dict["attn_rsigma"]\
            ,activation_dict["ln_attn_input"]\
            ,activation_dict["ln_attn_residual"]\
            ,activation_dict["ln_attn_output"] = dcfunc.ln_attn(config, (input, ln_weight, ln_bias), stream)
            # print_rank0(f'dctb ln_attn output:{output.size()}')
        if operation == 2:
            input, ln_weight, ln_bias = kwargs['output'], weight["ln_mlp_weight"], weight["ln_mlp_bias"]
            output\
            ,activation_dict["mlp_mu"]\
            ,activation_dict["mlp_rsigma"]\
            ,activation_dict["ln_mlp_input"]\
            ,activation_dict["ln_mlp_residual"]\
            ,activation_dict["ln_mlp_output"] = dcfunc.ln_mlp(config, (input, ln_weight, ln_bias), stream)
        if operation == 3:
            input, attn_column_weight = kwargs['output'], weight["column_attn_weight"]
            # print()
            if input.dim()==3:
                input = input.view(input.shape[0]*input.shape[1],input.shape[2])
            # print_rank0(f'dctb qkv input:{input.size()}')
            output = dcfunc.gemm_attn_column(config,(input, attn_column_weight),stream)
        if operation == 4:
            input, attn_linear_weight = kwargs['output'], weight["linear_attn_weight"]
            output, activation_dict["linear_attn_input"] = dcfunc.gemm_attn_linear(config,(input, attn_linear_weight),stream)
        if operation == 5:
            input, mlp_column_weight = kwargs['output'], weight["column_mlp_weight"]
            output = dcfunc.gemm_mlp_column(config,(input, mlp_column_weight),stream)
        if operation == 6:
            input, mlp_linear_weight = kwargs['output'], weight["linear_mlp_weight"]
            output, activation_dict["linear_mlp_input"] = dcfunc.gemm_mlp_linear(config,(input, mlp_linear_weight),stream)
        if operation == 7:
            qkv, cu_seqlens_q, cu_seqlens_kv = kwargs['output'],weight["cu_seqlens_q"],weight["cu_seqlens_kv"]
            output\
            ,activation_dict["q_padded"]\
            ,activation_dict["k_padded"]\
            ,activation_dict["v_padded"]\
            ,activation_dict["out_padded"]\
            ,activation_dict["rng_state"]\
            ,activation_dict["softmax_lse"] = dcfunc.attn(config,(qkv, cu_seqlens_q, cu_seqlens_kv),stream)
        if operation == 8:
            input, residual = kwargs['output'], activation_dict["ln_mlp_residual"]
            output,activation_dict["mlp_mask"] = dcfunc.bda_mlp(config,(input, residual),stream)
            activation_dict.pop('ln_mlp_residual',None)
        if operation == 9:
            input, residual = kwargs['output'], activation_dict["ln_attn_residual"]
            output, activation_dict["attn_mask"] = dcfunc.bda_attn(config,(input, residual),stream)
            activation_dict.pop('ln_attn_residual',None)
        if operation == 10:
            input = kwargs['output']
            output = dcfunc.reduce_scatter(config,(input,True),stream)
        if operation == 11:
            input = kwargs['output']
            output = dcfunc.allgather(config,(input,True),stream)
        if operation == 12:
            input = kwargs['output']
            output = dcfunc.swiglu(config,(input,),stream)
            activation_dict["swiglu_input"] = input
        if operation == 13:
            grad_output, mlp_column_weight = kwargs['output'], weight["column_mlp_weight"]
            #assert check_available(grad_output), "13 error"
            output = dcfunc.gemm_dgrad_mlp_c(config,(grad_output, mlp_column_weight),stream)
        if operation == 17:
            grad_output,attn_column_weight = kwargs['output'],weight["column_attn_weight"]
            #assert check_available(grad_output), "17 error"
            output = dcfunc.gemm_dgrad_attn_c(config,(grad_output,attn_column_weight),stream)
        if operation == 15:
            grad_output, mlp_linear_weight = kwargs['output'], weight["linear_mlp_weight"]
            #assert check_available(grad_output), "15 error"
            output = dcfunc.gemm_dgrad_mlp_l(config,(grad_output, mlp_linear_weight),stream)
        if operation == 19:
            grad_output,attn_linear_weight = kwargs['output'],weight["linear_attn_weight"]
            #assert check_available(grad_output), "19 error"
            # print_rank0(f'gemm jhe grad_output:{grad_output} attn_linear_weight:{attn_linear_weight}')
            output = dcfunc.gemm_dgrad_attn_l(config,(grad_output,attn_linear_weight),stream)
        if operation == 14:
            input, grad_output, weight_ = kwargs['output'], activation_dict["swiglu_dgrad"], weight["column_mlp_weight"]
            #assert check_available(grad_output), "14 error"
            output = dcfunc.gemm_wgrad_mlp_c(config,(input, grad_output, weight_.main_grad ),stream)
            activation_dict.pop("swiglu_dgrad",None)
        if operation == 16:
            grad_output, input, weight_ = kwargs['output'], activation_dict["linear_mlp_input"], weight["linear_mlp_weight"]
            #assert check_available(grad_output), "16 error"
            output = dcfunc.gemm_wgrad_mlp_l(config,(grad_output, input, weight_.main_grad),stream)
            activation_dict.pop("linear_mlp_input",None)
        if operation == 18:
            input, grad_output, weight_ = activation_dict["ln_attn_output"], activation_dict["attn_dgrad"], weight["column_attn_weight"]
            #assert check_available(grad_output), "18 error"
            output = dcfunc.gemm_wgrad_attn_c(config,(input, grad_output, weight_.main_grad),stream)
            activation_dict.pop("attn_dgrad",None)
            activation_dict.pop("ln_attn_output",None)
        if operation == 20:
            grad_output, input, weight_ = kwargs['output'], activation_dict["linear_attn_input"], weight["linear_attn_weight"]
            #assert check_available(grad_output), "20 error"
            # weight_.main_grad = weight_.main_grad.to(torch)
            # print_rank0(f'jhe wgrad grad_output:{grad_output} input:{input} weight_.main_grad:{weight_.main_grad}')
            output = dcfunc.gemm_wgrad_attn_l(config,(grad_output, input, weight_.main_grad),stream)
            activation_dict.pop("linear_attn_input",None)
        if operation == 21:
            swiglu_input, grad_output = activation_dict["swiglu_input"], kwargs['output']
            '''
            assert check_available(grad_output), "21 error"
            if torch.distributed.get_rank() ==0:
                print("[jqruan]:",grad_output)
            '''
            output = dcfunc.swiglu_bwd(config,(swiglu_input, grad_output),stream)
            '''
            if torch.distributed.get_rank() ==0:
                print("[jqruan-output]:",output)
            assert check_available(output), "21 output error"
            '''
            activation_dict["swiglu_dgrad"] = output
            activation_dict.pop("swiglu_input",None)
        if operation == 22:
            grad_output, mask = kwargs['output'], activation_dict["mlp_mask"]
            output, activation_dict["mlp_residual_bwd"] = dcfunc.bda_mlp_bwd(config,(grad_output, mask),stream)
            activation_dict.pop("mlp_mask",None)
        if operation == 23:
            grad_output, mask = kwargs['output'], activation_dict["attn_mask"]
            output, activation_dict["attn_residual_bwd"] = dcfunc.bda_attn_bwd(config,(grad_output, mask),stream)
            activation_dict.pop("attn_mask",None)
        if operation == 24:
            grad_output,q_padded,k_padded,v_padded,out_padded,softmax_lse,cu_seqlens_q,cu_seqlens_kv,rng_state = kwargs['output'], activation_dict["q_padded"], activation_dict["k_padded"], activation_dict["v_padded"], activation_dict["out_padded"], activation_dict["softmax_lse"], weight["cu_seqlens_q"], weight["cu_seqlens_kv"],activation_dict["rng_state"]
            output = dcfunc.attn_bwd(config,(grad_output,q_padded,k_padded,v_padded,out_padded,softmax_lse,cu_seqlens_q,cu_seqlens_kv,rng_state),stream)
            activation_dict.pop("q_padded",None)
            activation_dict.pop("k_padded",None)  
            activation_dict.pop("v_padded",None)  
            activation_dict.pop("out_padded",None)  
            activation_dict.pop("softmax_lse",None)
            activation_dict.pop("rng_state",None)
            activation_dict["attn_dgrad"] = output
        if operation == 25:
            output, ln_input, ln_mu, ln_rsigma, ln_weight, ln_bias, residual = kwargs['output'], activation_dict["ln_mlp_input"], activation_dict["mlp_mu"], activation_dict["mlp_rsigma"], weight["ln_mlp_weight"], weight["ln_mlp_bias"], activation_dict["mlp_residual_bwd"]
            if activation_dict.get('moe_dgrad') !=None:
                with torch.cuda.stream(stream):
                    output.add_(activation_dict['moe_dgrad'])
                    activation_dict.pop('moe_dgrad',None)
            ln_weight_main_grad, ln_bias_main_grad = ln_weight.main_grad, ln_bias.main_grad
            if isinstance(output,list):
                output = output[0]
            output = dcfunc.ln_mlp_bwd(config,(output, ln_input, ln_mu, ln_rsigma, ln_weight, ln_bias, residual, ln_weight_main_grad, ln_bias_main_grad), stream)
            activation_dict.pop("ln_mlp_input",None)
            activation_dict.pop("mlp_mu",None)
            activation_dict.pop("mlp_rsigma",None)
            activation_dict.pop("mlp_residual_bwd",None)

        if operation == 26:
            output, ln_input, ln_mu, ln_rsigma, ln_weight, ln_bias, residual = kwargs['output'], activation_dict["ln_attn_input"], activation_dict["attn_mu"], activation_dict["attn_rsigma"], weight["ln_attn_weight"], weight["ln_attn_bias"], activation_dict["attn_residual_bwd"]
            ln_weight_main_grad = ln_weight.main_grad
            ln_bias_main_grad = ln_bias.main_grad
            output = dcfunc.ln_attn_bwd(config,(output, ln_input, ln_mu, ln_rsigma, ln_weight, ln_bias, residual, ln_weight_main_grad, ln_bias_main_grad),stream)
            activation_dict.pop("ln_attn_input",None)
            activation_dict.pop("attn_mu",None)
            activation_dict.pop("attn_rsigma",None)
            activation_dict.pop("attn_residual_bwd",None)
        if operation ==27:
            input = activation_dict["ln_mlp_output"]
            output = dcfunc.allgather_ln_mlp(config,(input,True),stream)
            activation_dict.pop("ln_mlp_output",None)
        if operation ==28:
            input = activation_dict["ln_attn_output"]
            output = dcfunc.allgather_ln_attn(config,(input,True),stream)
            activation_dict.pop("ln_attn_output",None)
        if operation ==60:
            input= kwargs['output']
            moe_route = weight['moe_route']
            # todo Add the logic of expert capacity
            # Temporarily disable capacity dropping — dcllm has its own token
            # dispatch (permute + AlltoAll + unpermute) and does not rely on the
            # router's capacity constraints.  Without this, capacity dropping may
            # remove some (token, expert) pairs so that routing_map.nonzero()
            # is no longer a multiple of topk, breaking the view(-1, topk) below.
            _saved_cap = moe_route.config.moe_expert_capacity_factor
            moe_route.config.moe_expert_capacity_factor = None
            with torch.enable_grad():
                input.requires_grad_(True)
                route_ctx = dcfunc.moe_route_fwd(config,(input,moe_route),stream)
            moe_route.config.moe_expert_capacity_factor = _saved_cap
            # New TopKRouter returns (routing_probs, routing_map) where
            #   routing_probs: [num_tokens, num_experts] (scattered)
            #   routing_map:   [num_tokens, num_experts] (boolean mask)
            # With capacity dropping disabled, every row has exactly topk
            # non-zero / True entries.
            # Convert to the old format expected by preprocess/permute/unpermute:
            #   probs:   [num_tokens, topk]
            #   indices: [num_tokens, topk]  (integer expert ids)
            routing_probs, routing_map = route_ctx[1]
            topk = config.moe_router_topk if hasattr(config, 'moe_router_topk') else routing_map.sum(dim=-1).max().item()
            indices = routing_map.nonzero(as_tuple=False)[:, 1].view(-1, topk)
            probs = torch.gather(routing_probs, dim=1, index=indices)
            probs_detach = probs.detach()
            # Save the original [num_tokens, num_experts] shape BEFORE .data overwrite
            orig_route_probs_shape = routing_probs.shape
            # Keep routing_probs (which has grad_fn) in route_ctx for backward
            routing_probs.data = weight['tmp']
            route_ctx[1] = routing_probs
            activation_dict['probs'] = probs_detach
            activation_dict['indices'] = indices
            activation_dict['route_ctx'] = route_ctx
            # Save indices and routing_probs shape for backward scattering
            activation_dict['route_indices'] = indices
            activation_dict['route_probs_shape'] = orig_route_probs_shape
            output = None
        if operation == 61:
            probs_dgrad,route_ctx = activation_dict['probs_dgrad'],activation_dict['route_ctx']
            # Scatter probs_dgrad [num_tokens, topk] back to [num_tokens, num_experts]
            # to match routing_probs shape for torch.autograd.backward
            route_indices = activation_dict['route_indices']
            route_probs_shape = activation_dict['route_probs_shape']
            grad_routing_probs = torch.zeros(route_probs_shape, dtype=probs_dgrad.dtype, device=probs_dgrad.device)
            grad_routing_probs.scatter_(1, route_indices, probs_dgrad)
            output = dcfunc.moe_route_bwd(config,(grad_routing_probs,route_ctx,weight['restore']),stream)
            activation_dict['moe_dgrads'] = output
            activation_dict.pop('route_ctx',None)
            activation_dict.pop('probs_dgrad',None)
            activation_dict.pop('route_indices',None)
            activation_dict.pop('route_probs_shape',None)
            output = None
        if operation == 62:
            indices = activation_dict['indices']
            # print_rank0(f'indices:{indices}')
            num_tokens_per_local_expert,global_input_tokens_local_experts_indices,input_splits,output_splits,num_out_tokens = dcfunc.preprocess(config,(indices),stream)
            activation_dict['num_tokens_per_local_expert'] = num_tokens_per_local_expert
            activation_dict['global_input_tokens_local_experts_indices']=global_input_tokens_local_experts_indices
            #保证通信留只从activation_dict中取值
            weight['input_splits'] = activation_dict['input_splits'] = input_splits
            weight['output_splits'] = activation_dict['output_splits'] = output_splits
            # print_rank0(f'fwd product input_splits:{input_splits} output_splits:{output_splits}')
            activation_dict['num_out_tokens'] = num_out_tokens
            output = None
        if operation ==63:
            hidden_states,indices,num_out_tokens = kwargs['output'],activation_dict['indices'],activation_dict['num_out_tokens']
            activation_dict['hidden_shape'] = hidden_states.shape
            hidden_states = hidden_states.view(-1, hidden_states.shape[-1])
            # activation_dict['hiddden_shape_before_permute'] = hidden_states
            permute_first_ctx = dcfunc.permute_first_fwd(config,(hidden_states,indices,num_out_tokens),stream)
            
            permutated_local_input_tokens, activation_dict['reversed_local_input_permutation_mapping'] = permute_first_ctx[1]
            # print_rank0(f'permutated_local_input_tokens:{permutated_local_input_tokens.size()}')
            output = permutated_local_input_tokens.detach()
            permutated_local_input_tokens.data = weight['tmp']
            permute_first_ctx[1] = permutated_local_input_tokens
            activation_dict['permute_first_ctx'] = permute_first_ctx
            
        if operation ==64:
            input,permute_first_ctx = kwargs['output'],activation_dict['permute_first_ctx']
            output = dcfunc.permute_first_bwd(config,(input,permute_first_ctx,weight['restore']),stream)
            # print_rank0(f'dctb permute_bwd size output:{output[0].size()} ctx[0]:{ctx0[0].size()}')
            activation_dict.pop('permute_first_ctx',None)
        if operation == 65:
            if config.num_local_experts>1:
                hidden_states,indices = kwargs['output'],activation_dict['global_input_tokens_local_experts_indices']
                permute_second_ctx = dcfunc.permute_second_fwd(config,(hidden_states,indices),stream)
                permute_second_ctx[0][0].data = weight['tmp']
                global_input_tokens, activation_dict['reversed_global_input_permutation_mapping'] = permute_second_ctx[1]
                output = global_input_tokens.detach()
                global_input_tokens.data = weight['tmp']
                permute_second_ctx[1] = global_input_tokens
                activation_dict['permute_second_ctx'] = permute_second_ctx
                activation_dict.pop('global_input_tokens_local_experts_indices',None)
            else:
                output = kwargs['output']
            
        if operation ==66:
            if config.num_local_experts>1:
                input,permute_second_ctx = kwargs['output'],activation_dict['permute_second_ctx']
            # if torch.distributed.get_rank()==0:
            #     print(f'jhe ----------------->permute_second_ctx')
                output = dcfunc.permute_second_bwd(config,(input,permute_second_ctx,weight['restore']),stream)
                activation_dict.pop('permute_second_ctx',None)
            else:
                output = kwargs['output']
            
        if operation == 67: #* [jqruan] all2all is here
            input,input_splits,output_splits = kwargs['output'],weight['input_splits'],weight['output_splits']
            # print_rank0(f'fwd_permute consume input_splits:{input_splits} output_splits:{output_splits}')
            if isinstance(input,list):
                input = input[0]
            output = dcfunc.all2all(config,(input,output_splits,input_splits,True),stream)
            # print_rank0(f'fwd_permute output:{output[0].size()}')
        if operation == 68:
            input,input_splits,output_splits = kwargs['output'],activation_dict['input_splits'],activation_dict['output_splits']
            # print_rank0(f'bwd_permute consume input_splits:{input_splits} output_splits:{output_splits}')
            if isinstance(input,list):
                input = input[0]
            # print_rank0(f'jhe dctb all2all:{input}')
            output = dcfunc.all2all(config,(input,input_splits,output_splits,True),stream)
            # print_rank0(f'bwd_permute output:{output[0].size()}')
            activation_dict.pop('input_splits',None)
            activation_dict.pop('output_splits',None)
        if operation == 69:
            input,input_splits,output_splits = kwargs['output'],weight['input_splits'],weight['output_splits']
            # print_rank0(f'fwd_unpermute consume input_splits:{input_splits} output_splits:{output_splits}')
            if isinstance(input,list):
                input = input[0]
            output = dcfunc.all2all(config,(input,input_splits,output_splits,True),stream)
            # print_rank0(f'fwd_unpermute output:{output[0].size()}')
            weight.pop('input_splits',None)
            weight.pop('ouput_splits',None)
        if operation == 70:

            input,input_splits,output_splits = kwargs['output'],activation_dict['input_splits'],activation_dict['output_splits']
            # print_rank0(f'bwd_unpermute consume input_splits:{input_splits} output_splits:{output_splits}')
            if isinstance(input,list):
                input = input[0]
            # print_rank0(f'all2all input:{input}')
            output = dcfunc.all2all(config,(input,output_splits,input_splits,True),stream)
            # print_rank0(f'bwd_unpermute output:{output[0].size()}')
        if operation == 71:
            dispatched_input, tokens_per_expert = kwargs['output'],activation_dict['num_tokens_per_local_expert']
            expert = weight['experts']
            
            with torch.enable_grad():
                dispatched_input.requires_grad_(True)
                grouped_gemm_ctx = dcfunc.grouped_gemm_fwd(config,(dispatched_input,tokens_per_expert,expert),stream)
                # if torch.distributed.get_rank()==0:
                    # print(f'grouped_gemm_ctx:{grouped_gemm_ctx}')
                # print_rank0(f'dispatched_input,tokens_per_expert output:{dispatched_input.size(),tokens_per_expert.size(),output.size()}')
                output_deacllocate = grouped_gemm_ctx[1]
                output = output_deacllocate.detach()
                output_deacllocate.data = weight['tmp']
                grouped_gemm_ctx[1] = output_deacllocate
                activation_dict['grouped_gemm_ctx'] = grouped_gemm_ctx
                activation_dict.pop('num_tokens_per_local_expert',None)
            # print_rank0(f'------------------expert gemm done---------------------')
        if operation == 72:
            grad_input,grouped_gemm_ctx = kwargs['output'],activation_dict['grouped_gemm_ctx'] 
            output = dcfunc.grouped_gemm_bwd(config,(grouped_gemm_ctx,grad_input,weight['restore']),stream)
            activation_dict.pop('grouped_gemm_ctx',None)
        if operation == 73:
            if config.num_local_experts>1:
                input,reversed_global_input_permutation_mapping = kwargs['output'],activation_dict['reversed_global_input_permutation_mapping']
                unpermute_first_ctx = dcfunc.unpermute_first_fwd(config,(input,reversed_global_input_permutation_mapping),stream)
                output_deacllocate= unpermute_first_ctx[1]
                output = output_deacllocate.detach()
                output_deacllocate.data = weight['tmp']
                unpermute_first_ctx[1] = output_deacllocate
                activation_dict.pop('reversed_global_input_permutation_mapping',None)
                activation_dict['unpermute_first_ctx'] = unpermute_first_ctx
            else:
                output = kwargs["output"]
        if operation == 74:
            input,reversed_local_input_permutation_mapping,probs = kwargs['output'],activation_dict['reversed_local_input_permutation_mapping'],activation_dict['probs']
            unpermute_second_ctx = dcfunc.unpermute_second_fwd(config,(input,reversed_local_input_permutation_mapping,probs),stream)
            output_deacllocate = unpermute_second_ctx[1]
            output = output_deacllocate.detach()
            output_deacllocate.data = weight['tmp']
            unpermute_second_ctx[1] = output_deacllocate
            # print_rank0(f'output:{output.size()}')
            # output = output.view(activation_dict['hidden_shape'])
            # print_rank0(f'output hidden:{output.size()}')
            # activation_dict.pop('hidden_shape',None)
            activation_dict['unpermute_second_ctx'] = unpermute_second_ctx
        if operation == 75:
            if config.num_local_experts>1:
                input,unpermute_first_ctx = kwargs["output"],activation_dict['unpermute_first_ctx']
                output = dcfunc.unpermute_first_bwd(config,(input,unpermute_first_ctx,weight['restore']),stream)
                activation_dict.pop('unpermute_first_ctx',None)
            else:
                output = kwargs["output"]
        if operation == 76:
            input,unpermute_second_ctx = kwargs["output"],activation_dict['unpermute_second_ctx']
            output,probs_dgrad = dcfunc.unpermute_second_bwd(config,(input,unpermute_second_ctx,weight['restore']),stream)
            activation_dict['probs_dgrad']=probs_dgrad 
            activation_dict.pop('unpermute_second_ctx',None)
        if operation == 77:
            input = kwargs["output"]
            # print_rank0(f"input:{input}")
            output = input
            # print_rank0(f'output:{output}')
        return output
class DCOP:
    def __init__(self,pre_op,stream,num,is_first_mb,is_comm=False):
        self.pre = pre_op
        self.stream = stream
        self.op_num = num
        self.is_first_mb = is_first_mb
        self.is_comm = is_comm
        self.next_op = []
        self.handle = None
        self.output = None
    def set_next_op(self,next_op):
        self.next_op.append(next_op)
    def set_handle(self,handle):
        self.handle = handle
    def get_handle(self):
        return self.handle
    def set_output(self,output):
        self.output = output
    def get_op_num(self):
        return self.op_num
    def get_output(self):
        return self.output
    def get_next_op(self):
        return self.next_op

class DCBlock:
    def __init__(self,stream1_op:List[DCOP],stream2_op:List[DCOP],stream3_op:DCOP):
        self.stream1_op = stream1_op
        self.stream2_op = stream2_op
        self.stream3_op = stream3_op

#TODO isfirstmb
def init_DCBlocks(config = None,stream1=None,stream2=None):
    #fwd
    # print_rank0(f'stream1:{stream1} stream2:{stream2}')
    ln_attn = DCOP(None,stream1,1,True)
    #ln_attn -> allgather_attn
    # allgather_attn = DCOP(ln_attn,None,11,False,True)
    # ln_attn.set_next_op(gemm_attn_c)
    #allgather_attn ->gemm_attn_c
    gemm_attn_c = DCOP(ln_attn,stream1,3,False)
    ln_attn.set_next_op(gemm_attn_c)
    #gemm_attn_c ->fl_attn
    fl_attn = DCOP(gemm_attn_c,stream1,7,False)
    gemm_attn_c.set_next_op(fl_attn)
    #fl_attn->gemm_attn_l
    gemm_attn_l = DCOP(fl_attn,stream1,4,False)
    fl_attn.set_next_op(gemm_attn_l)
    #fl_attn->reduce_scatter_attn
    # reduce_scatter_attn = DCOP(gemm_attn_l,None,10,False,True)
    # gemm_attn_l.set_next_op(reduce_scatter_attn)
    #reduce_scatter_attn ->bda_attn
    bda_attn = DCOP(gemm_attn_l,stream1,9,False)
    gemm_attn_l.set_next_op(bda_attn)
    #bda_attn ->ln_mlp
    ln_mlp = DCOP(bda_attn,stream1,2,False)
    bda_attn.set_next_op(ln_mlp)
    moe_route_fwd = DCOP(ln_mlp,stream1,60,False)
    ln_mlp.set_next_op(moe_route_fwd)
    # route_place_holder = DCOP(moe_route_fwd,stream1,77,False)
    # moe_route_fwd.set_next_op(route_place_holder)
    preprocess = DCOP(moe_route_fwd,stream1,62,False)
    moe_route_fwd.set_next_op(preprocess)


    #* [jqruan] Construction of the forward computation graph of MoE
    permute_first_fwd = DCOP(preprocess,stream1,63,False)
    preprocess.set_next_op(permute_first_fwd)
    all2all_permute_fwd = DCOP(permute_first_fwd,stream1,67,False)
    permute_first_fwd.set_next_op(all2all_permute_fwd)
    permute_second_fwd = DCOP(all2all_permute_fwd,stream1,65,False)
    all2all_permute_fwd.set_next_op(permute_second_fwd)
    # permute_second_place_holder = DCOP(permute_second_fwd,stream1,77,False)
    # permute_second_fwd.set_next_op(permute_second_place_holder)
    gemm_group_fwd = DCOP(permute_second_fwd,stream1,71,False)
    permute_second_fwd.set_next_op(gemm_group_fwd)
    # gemm_group_place_holder = DCOP(gemm_group_fwd,stream1,77,False)
    # gemm_group_fwd.set_next_op(gemm_group_place_holder)
    unpermute_first_fwd = DCOP(gemm_group_fwd,stream1,73,False)
    gemm_group_fwd.set_next_op(unpermute_first_fwd)
    all2all_unpermute_fwd = DCOP(unpermute_first_fwd,stream1,69,False)
    unpermute_first_fwd.set_next_op(all2all_unpermute_fwd)
    unpermute_second_fwd = DCOP(all2all_unpermute_fwd,stream1,74,False)
    all2all_unpermute_fwd.set_next_op(unpermute_second_fwd)
    bda_mlp = DCOP(unpermute_second_fwd,stream1,8,False)
    unpermute_second_fwd.set_next_op(bda_mlp)
    # #ln_mlp -> allgather_mlp
    # allgather_mlp = DCOP(ln_mlp,None,11,False,True)
    # ln_mlp.set_next_op(allgather_mlp)
    # #allgather_mlp ->gemm_mlp_c
    # gemm_mlp_c = DCOP(allgather_mlp,stream1,5,False)
    # allgather_mlp.set_next_op(gemm_mlp_c)
    # #gemm_mlp_c ->swiglu_mlp
    # swiglu_mlp = DCOP(gemm_mlp_c,stream1,12,False)
    # gemm_mlp_c.set_next_op(swiglu_mlp)
    # #swiglu_mlp->gemm_mlp_l
    # gemm_mlp_l = DCOP(swiglu_mlp,stream1,6,False)
    # swiglu_mlp.set_next_op(gemm_mlp_l)
    # #fl_mlp->reduce_scatter_mlp
    # reduce_scatter_mlp = DCOP(gemm_mlp_l,None,10,False,True)
    # gemm_mlp_l.set_next_op(reduce_scatter_mlp)
    # #reduce_scatter_mlp ->bda_mlp
    
    # reduce_scatter_mlp.set_next_op(bda_mlp)
    
    ##bwd
    bda_mlp_bwd = DCOP(None,stream2,22,False)
    unpermute_second_bwd = DCOP(bda_mlp_bwd,stream2,76,False)
    bda_mlp_bwd.set_next_op(unpermute_second_bwd)
    all2all_unpermute_bwd = DCOP(unpermute_second_bwd,stream2,70,False)
    unpermute_second_bwd.set_next_op(all2all_unpermute_bwd)
    unpermute_first_bwd = DCOP(all2all_unpermute_bwd,stream2,75,False)
    all2all_unpermute_bwd.set_next_op(unpermute_first_bwd)
    gemm_group_bwd = DCOP(unpermute_first_bwd,stream2,72,False)
    unpermute_first_bwd.set_next_op(gemm_group_bwd)
    permute_second_bwd = DCOP(gemm_group_bwd,stream2,66,False)
    gemm_group_bwd.set_next_op(permute_second_bwd)
    all2all_permute_bwd = DCOP(permute_second_bwd,stream2,68,False)
    permute_second_bwd.set_next_op(all2all_permute_bwd)
    permute_first_bwd = DCOP(all2all_permute_bwd,stream2,64,False)
    all2all_permute_bwd.set_next_op(permute_first_bwd)
    moe_route_bwd = DCOP(unpermute_second_bwd,stream2,61,False)
    unpermute_second_bwd.set_next_op(moe_route_bwd)
    # permute_first_bwd.set_next_op(moe_route_bwd)
    # allgather_mlp_bwd = DCOP(bda_mlp_bwd,None,11,False,True)
    # # bda_mlp_bwd ->allgather_mlp_bwd
    # bda_mlp_bwd.set_next_op(allgather_mlp_bwd)
    # # allgather_mlp_bwd -> gemm_dgrad_mlp_linear
    # gemm_dgrad_mlp_l = DCOP(allgather_mlp_bwd,stream2,15,False)
    # allgather_mlp_bwd.set_next_op(gemm_dgrad_mlp_l)
    # # gemm_dgrad_mlp_linear ->gemm_wgrad_mlp_l
    # gemm_wgrad_mlp_l = DCOP(allgather_mlp_bwd,stream2,16,False)
    # allgather_mlp_bwd.set_next_op(gemm_wgrad_mlp_l)
    # #gemm_wgrad_mlp_l -> swiglu_bwd
    # swiglu_bwd = DCOP(gemm_dgrad_mlp_l,stream2,21,False)
    # gemm_dgrad_mlp_l.set_next_op(swiglu_bwd)
    # # swiglu_bwd -> allgather_mlp_c_bwd
    # allgather_mlp_c_bwd = DCOP(swiglu_bwd,None,27,False,True)
    # swiglu_bwd.set_next_op(allgather_mlp_c_bwd)
    # # swiglu_bwd -> gemm_dgrad_mlp_c
    # gemm_dgrad_mlp_c = DCOP(swiglu_bwd,stream2,13,False)
    # swiglu_bwd.set_next_op(gemm_dgrad_mlp_c)
    # # allgather_mlp_c_bwd -> gemm_wgrad_mlp_c
    # gemm_wgrad_mlp_c = DCOP(allgather_mlp_c_bwd,stream2,14,False,True)
    # allgather_mlp_c_bwd.set_next_op(gemm_wgrad_mlp_c)
    # # gemm_dgrad_mlp_c ->reduce_scatter_mlp_c_bwd
    # reduce_scatter_mlp_c_bwd = DCOP(gemm_dgrad_mlp_c,None,10,False,True)
    # gemm_dgrad_mlp_c.set_next_op(reduce_scatter_mlp_c_bwd)
    ## reduce_scatter_mlp_c_bwd -> ln_mlp_bwd
    ln_mlp_bwd = DCOP(permute_first_bwd,stream2,25,False)
    permute_first_bwd.set_next_op(ln_mlp_bwd)
    ## ln_mlp_bwd->bda_attn_bwd
    bda_attn_bwd = DCOP(ln_mlp_bwd,stream2,23,False)
    ln_mlp_bwd.set_next_op(bda_attn_bwd)
    # bda_attn_bwd-> allgather_attn_bwd
    # allgather_attn_bwd = DCOP(bda_attn_bwd,None,11,False,True)
    # bda_attn_bwd.set_next_op(allgather_attn_bwd)
    # allgather_attn_bwd -> gemm_dgrad_attn_l
    gemm_dgrad_attn_l = DCOP(bda_attn_bwd,stream2,19,False)
    bda_attn_bwd.set_next_op(gemm_dgrad_attn_l)
    # gemm_dgrad_attn_l -> gemm_wgrad_attn_l
    gemm_wgrad_attn_l = DCOP(bda_attn_bwd,stream2,20,False)
    bda_attn_bwd.set_next_op(gemm_wgrad_attn_l)
    # gemm_wgrad_attn_l -> attn_bwd
    attn_bwd = DCOP(gemm_dgrad_attn_l,stream2,24,False)
    gemm_dgrad_attn_l.set_next_op(attn_bwd)
    # attn_bwd ->allgather_attn_c_bwd
    # allgather_attn_c_bwd = DCOP(attn_bwd,None,28,False,True)
    # attn_bwd.set_next_op(allgather_attn_c_bwd)
    # attn_bwd -> gemm_dgrad_attn_c
    gemm_dgrad_attn_c = DCOP(attn_bwd,stream2,17,False)
    attn_bwd.set_next_op(gemm_dgrad_attn_c)
    # allgather_attn_c_bwd -> gemm_wgrad_attn_c
    gemm_wgrad_attn_c = DCOP(attn_bwd,stream2,18,False,True)
    attn_bwd.set_next_op(gemm_wgrad_attn_c)
    # gemm_dgrad_attn_c -> reduce_scatter_attn_c_bwd
    # reduce_scatter_attn_c_bwd = DCOP(gemm_dgrad_attn_c,None,10,False,True)
    # gemm_dgrad_attn_c.set_next_op(reduce_scatter_attn_c_bwd)
    # reduce_scatter_attn_c_bwd -> ln_attn_bwd
    ln_attn_bwd = DCOP(gemm_dgrad_attn_c,stream2,26,False)
    gemm_dgrad_attn_c.set_next_op(ln_attn_bwd)
    
    string_to_OP ={
        "ln_attn":ln_attn,
        "bda_mlp_bwd":bda_mlp_bwd,
        # "allgather_attn":allgather_attn,
        "gemm_attn_c":gemm_attn_c,
        "fl_attn":fl_attn,
        # "allgather_mlp_bwd":allgather_mlp_bwd,
        "gemm_attn_l":gemm_attn_l,
        # "gemm_dgrad_mlp_l":gemm_dgrad_mlp_l,
        # "gemm_wgrad_mlp_l":gemm_wgrad_mlp_l,
        # "reduce_scatter_attn":reduce_scatter_attn,
        # "swiglu_bwd":swiglu_bwd,
        # "gemm_dgrad_mlp_c":gemm_dgrad_mlp_c,
        # "allgather_mlp_c_bwd":allgather_mlp_c_bwd,
        # "gemm_wgrad_mlp_c":gemm_wgrad_mlp_c,
        # "reduce_scatter_mlp_c_bwd":reduce_scatter_mlp_c_bwd,
        "bda_attn":bda_attn,
        "ln_mlp":ln_mlp,
        "ln_mlp_bwd":ln_mlp_bwd,
        "bda_attn_bwd":bda_attn_bwd,
        # "allgather_mlp":allgather_mlp,
        # "gemm_mlp_c":gemm_mlp_c,
        # "allgather_attn_bwd":allgather_attn_bwd,
        # "swiglu_mlp":swiglu_mlp,
        # "gemm_mlp_l":gemm_mlp_l,
        "gemm_dgrad_attn_l":gemm_dgrad_attn_l,
        "gemm_wgrad_attn_l":gemm_wgrad_attn_l,
        "attn_bwd":attn_bwd,
        # "reduce_scatter_mlp":reduce_scatter_mlp,
        "bda_mlp":bda_mlp,
        "gemm_dgrad_attn_c":gemm_dgrad_attn_c,
        # "allgather_attn_c_bwd":allgather_attn_c_bwd,
        "gemm_wgrad_attn_c":gemm_wgrad_attn_c,
        # "reduce_scatter_attn_c_bwd":reduce_scatter_attn_c_bwd,
        "ln_attn_bwd":ln_attn_bwd,
        "moe_route_fwd":moe_route_fwd,
        "preprocess":preprocess,
        "permute_first_fwd":permute_first_fwd,
        "permute_second_fwd":permute_second_fwd,
        "gemm_group_fwd":gemm_group_fwd,
        "all2all_permute_fwd":all2all_permute_fwd,
        "unpermute_first_fwd":unpermute_first_fwd,
        "all2all_unpermute_fwd":all2all_unpermute_fwd,
        "unpermute_second_fwd":unpermute_second_fwd,
        "moe_route_bwd":moe_route_bwd,
        "permute_first_bwd":permute_first_bwd,
        "permute_second_bwd":permute_second_bwd,
        "all2all_permute_bwd":all2all_permute_bwd,
        "all2all_unpermute_bwd":all2all_unpermute_bwd,
        "gemm_group_bwd":gemm_group_bwd,
        "unpermute_first_bwd":unpermute_first_bwd,
        "unpermute_second_bwd":unpermute_second_bwd,
        # "gemm_group_place_holder":gemm_group_place_holder,
        # "permute_second_place_holder":permute_second_place_holder,
        # "route_place_holder":route_place_holder,
        "None":None
    }
    dcblocks = None
    fwd_only = None
    bwd_only = None
    # print_rank0(f"config read {config}")
    if config is not None:
        dcblocks = []
        fwd_only = []
        bwd_only = []
        fwd_only_json = None
        bwd_only_json = None
        with open(config, 'r') as file:
            data = json.load(file)
        dc_blocks_json = data['DCBlocks']
        if 'fwd_only' in data:
            fwd_only_json = data['fwd_only']
        if 'bwd_only' in data:
            bwd_only_json = data['bwd_only']
        if dc_blocks_json is not None:
            # print_rank0(f"config read")
            for i,dc_blocks_array in enumerate(dc_blocks_json):
                stream1_ops_array = dc_blocks_array[0]
                stream2_ops_array = dc_blocks_array[1]
                stream3_op = string_to_OP[dc_blocks_array[2]]
                stream1_ops = []
                stream2_ops = []
                # print_rank0(stream2_ops_array)
                if isinstance(stream1_ops_array,list):
                    for stream1_op in stream1_ops_array:
                        stream1_ops.append(string_to_OP[stream1_op])
                elif isinstance(stream1_ops_array,str):
                    if stream1_ops_array =="None":
                        stream1_ops = None
                    else:
                        stream1_ops.append(string_to_OP[stream1_ops_array])
                else:
                    stream1_ops = None
                if isinstance(stream2_ops_array,list):
                    for stream2_op in stream2_ops_array:
                        # print_rank0(stream2_op)
                        stream2_ops.append(string_to_OP[stream2_op])
                elif isinstance(stream2_ops_array,str):
                    if stream2_ops_array =="None":
                        stream2_ops = None
                    else:
                        stream2_ops.append(string_to_OP[stream2_ops_array])
                else:
                    stream2_ops = None
                dcblock = DCBlock(stream1_ops,stream2_ops,stream3_op)
                dcblocks.append(dcblock)
        if fwd_only_json is not None:
            for i,fwd_only_array in enumerate(fwd_only_json):
                stream1_ops_array = fwd_only_array[0]
                stream2_ops_array = fwd_only_array[1]
                stream3_op = string_to_OP[fwd_only_array[2]]
                stream1_ops = []
                stream2_ops = []
                if isinstance(stream1_ops_array,list):
                    for stream1_op in stream1_ops_array:
                        stream1_ops.append(string_to_OP[stream1_op])
                elif isinstance(stream1_ops_array,str):
                    if stream1_ops_array =="None":
                        stream1_ops = None
                    else:
                        stream1_ops.append(string_to_OP[stream1_ops_array])
                else:
                    stream1_ops = None
                if isinstance(stream2_ops_array,list):
                    for stream2_op in stream2_ops_array:
                        # print_rank0(stream2_op)
                        stream2_ops.append(string_to_OP[stream2_op])
                elif isinstance(stream2_ops_array,str):
                    if stream2_ops_array =="None":
                        stream2_ops = None
                    else:
                        stream2_ops.append(string_to_OP[stream2_ops_array])
                else:
                    stream2_ops = None
                dcblock = DCBlock(stream1_ops,stream2_ops,stream3_op)
                fwd_only.append(dcblock)
        if bwd_only_json is not None:
            for i,bwd_only_array in enumerate(bwd_only_json):
                stream1_ops_array = bwd_only_array[0]
                stream2_ops_array = bwd_only_array[1]
                stream3_op = string_to_OP[bwd_only_array[2]]
                stream1_ops = []
                stream2_ops = []
                if isinstance(stream1_ops_array,list):
                    for stream1_op in stream1_ops_array:
                        stream1_ops.append(string_to_OP[stream1_op])
                elif isinstance(stream1_ops_array,str):
                    if stream1_ops_array =="None":
                        stream1_ops = None
                    else:
                        stream1_ops.append(string_to_OP[stream1_ops_array])
                else:
                    stream1_ops = None
                if isinstance(stream2_ops_array,list):
                    for stream2_op in stream2_ops_array:
                        # print_rank0(stream2_op)
                        stream2_ops.append(string_to_OP[stream2_op])
                elif isinstance(stream2_ops_array,str):
                    if stream2_ops_array =="None":
                        stream2_ops = None
                    else:
                        stream2_ops.append(string_to_OP[stream2_ops_array])
                else:
                    stream2_ops = None
                dcblock = DCBlock(stream1_ops,stream2_ops,stream3_op)
                bwd_only.append(dcblock)
    if len(dcblocks) ==0:
        dcblocks = [DCBlock([ln_attn],None,None),
                    DCBlock(None,[bda_mlp_bwd],allgather_attn),
                    DCBlock([gemm_attn_c,fl_attn],None,allgather_mlp_bwd),
                    DCBlock([gemm_attn_l],None,None),
                    DCBlock(None,[gemm_dgrad_mlp_l,gemm_wgrad_mlp_l],reduce_scatter_attn),
                    DCBlock(None,[swiglu_bwd],None),
                    DCBlock(None,[gemm_dgrad_mlp_c],allgather_mlp_c_bwd),
                    DCBlock(None,[gemm_wgrad_mlp_c],reduce_scatter_mlp_c_bwd),
                    DCBlock([bda_attn,ln_mlp],None,None),
                    # DCBlock(None,[ln_mlp_bwd,bda_attn_bwd],allgather_mlp),
                    # DCBlock([gemm_mlp_c],None,allgather_attn_bwd),
                    # DCBlock([swiglu_mlp,gemm_mlp_l],None,None),
                    # DCBlock(None,[gemm_dgrad_attn_l,gemm_wgrad_attn_l,attn_bwd],reduce_scatter_mlp),
                    DCBlock([bda_mlp],None,None),
                    DCBlock(None,[gemm_dgrad_attn_c],allgather_attn_c_bwd),
                    DCBlock(None,[gemm_wgrad_attn_c],reduce_scatter_attn_c_bwd),
                    DCBlock(None,[ln_attn_bwd],None)
                    ]
    if len(fwd_only) == 0 :
        fwd_only = [
            #fwd
            DCBlock([ln_attn],None,None),
            # DCBlock(None,None,allgather_attn),
            DCBlock([gemm_attn_c,fl_attn],None,None),
            DCBlock([gemm_attn_l],None,None),
            # DCBlock(None,None,reduce_scatter_attn),
            DCBlock([bda_attn,ln_mlp],None,None),
            DCBlock([moe_route_fwd],None,None),
            DCBlock([preprocess],None,None),
            DCBlock([permute_first_fwd],None,None),
            DCBlock(None,None,all2all_permute_fwd),
            DCBlock([permute_second_fwd],None,None),
            DCBlock([gemm_group_fwd],None,None),
            # DCBlock(None,[gemm_group_bwd],None),
            DCBlock([unpermute_first_fwd],None,None),
            DCBlock(None,None,all2all_unpermute_fwd),
            DCBlock([unpermute_second_fwd],None,None),
            DCBlock([bda_mlp],None,None),
        ]
    if len(bwd_only) ==0 :
        bwd_only=[
            #bwd
            DCBlock(None,[bda_mlp_bwd],None),
            DCBlock(None,[unpermute_second_bwd],None),
            DCBlock(None,None,all2all_unpermute_bwd),
            DCBlock(None,[unpermute_first_bwd],None),
            DCBlock(None,[gemm_group_bwd],None),
            DCBlock(None,[permute_second_bwd],None),
            DCBlock(None,None,all2all_permute_bwd),
            DCBlock(None,[permute_first_bwd],None),
            DCBlock(None,[moe_route_bwd],None),
            DCBlock(None,[ln_mlp_bwd,bda_attn_bwd],None),
            # DCBlock(None,None,allgather_attn_bwd),
            DCBlock(None,[gemm_dgrad_attn_l,gemm_wgrad_attn_l,attn_bwd],None),
            DCBlock(None,[gemm_dgrad_attn_c],None),
            DCBlock(None,[gemm_wgrad_attn_c],None),
            DCBlock(None,[ln_attn_bwd],None)
            ]
    return dcblocks,fwd_only,bwd_only

def exec(config,dcoperation,fwd_weight,bwd_weight,input,grad_output,dcblocks:List[DCBlock],stream1,stream2,activation_dict,new_activation_dict):
    fwd_result = None
    bwd_result = None
    for i,now_block in enumerate(dcblocks):
        handle_status = False
        # stream3
        if now_block.stream3_op!=None:
            now_op = now_block.stream3_op
            # if config.tensor_model_parallel_size == 1:
            #     handle_status = False
            #     output = now_op.get_output()
            # else:
            output,handle = dcoperation.perform_operation(DCFunc,now_op.get_op_num(),config,fwd_weight,activation_dict,output=now_op.get_output(),stream=None)
            now_op.set_output(None)
            if config.tensor_model_parallel_size >1:
                handle_status = True
            # if handle is not None:
            #     handle.wait()
            next_op = now_op.get_next_op()
            for nop in next_op:
                nop.set_output(output)
                nop.set_handle(handle)       
        #stream1 fwd
        
        if now_block.stream1_op!=None:
            now_ops = now_block.stream1_op
            for _,now_op in enumerate(now_ops):
                if now_op.get_handle()!=None:
                    now_op.get_handle().wait()
                    now_op.set_handle(None)
                out = input if now_op.get_output() is None else now_op.get_output()
                # print(f'jhe rank:{torch.distributed.get_rank()} fwd_weight:{fwd_weight}')
                output = dcoperation.perform_operation(DCFunc,now_op.get_op_num(),config,fwd_weight,new_activation_dict,output=out,stream=now_op.stream)
                now_op.set_output(None)
                next_op = now_op.get_next_op()
                if output is not None and len(next_op)==0:
                    fwd_result = output
                for nop in next_op:
                    nop.set_output(output)
        
        #stream2 bwd
        if now_block.stream2_op!=None:
            now_ops = now_block.stream2_op
            for _,now_op in enumerate(now_ops):
                if now_op.get_handle()!=None:
                    now_op.get_handle().wait()
                    now_op.set_handle(None)
                out = grad_output if now_op.get_output() is None else now_op.get_output()
                output = dcoperation.perform_operation(DCFunc,now_op.get_op_num(),config,bwd_weight,activation_dict,output=out,stream=now_op.stream)
                now_op.set_output(None)
                next_op = now_op.get_next_op()
                if output is not None and len(next_op)==0:
                    bwd_result = output
                for nop in next_op:
                    nop.set_output(output)
        if handle_status:
            torch.cuda.synchronize()
    return fwd_result,bwd_result

class DCTB_(torch.autograd.Function):
    @staticmethod
    def forward(ctx, placeholder,config, bwd_weight, fwd_weight,schedule,stream1,stream2):
        bwd_input, fwd_input = GLOBAL_VARIABLES['inputs']
        ctx.fwd_weight = fwd_weight
        ctx.bwd_weight = bwd_weight
        ctx.schedule = schedule
        ctx.stream1 = stream1
        ctx.stream2 = stream2
        ctx.config = config
        activation_dict_new = {}
        activation_dict = {}
        if bwd_input is None:
            # 
                # only fwd this mb

                # print(f'jhe >>>>{fwd_weight}')
            # print_rank0(f'DCTB fwd:only fwd ')
            fwd_result, _ = exec(config,DCoperation,fwd_weight,None,fwd_input,None,schedule,stream1,stream2,{},activation_dict_new)
            GLOBAL_VARIABLES['fwd_activations'][-1].push(activation_dict_new)
            GLOBAL_VARIABLES['inputs']=[None,fwd_result]
            return placeholder
        # get activations of the last micro-batch firstly
        activation_dict = GLOBAL_VARIABLES['bwd_activations'][0].pop()
        if GLOBAL_VARIABLES['bwd_activations'][0].is_empty():
            GLOBAL_VARIABLES['bwd_activations'].pop(0)
        if fwd_input is None:
            # with torch.no_grad():
                # only bwd last mb
            # print_rank0(f'DCTB fwd:only bwd ')
            _ , bwd_result = exec(config,DCoperation,None,bwd_weight,None,bwd_input,schedule,stream1,stream2,activation_dict,{})
            GLOBAL_VARIABLES['inputs']=[bwd_result,None]
            return placeholder
        # with torch.no_grad():
            # foward and backward pass here!
        # print_rank0(f'DCTB fwd: fwd&bwd ')
        fwd_result , bwd_result = exec(config,DCoperation,fwd_weight,bwd_weight,fwd_input,bwd_input,schedule,stream1,stream2,activation_dict,activation_dict_new)
        GLOBAL_VARIABLES['fwd_activations'][-1].push(activation_dict_new)
        GLOBAL_VARIABLES['inputs']=[bwd_result,fwd_result]
        return placeholder
    
    @staticmethod
    def backward(ctx,*args):
        bwd_input, fwd_input = GLOBAL_VARIABLES['inputs']
        # need to exchange the positions
        bwd_weight = ctx.fwd_weight
        fwd_weight = ctx.bwd_weight
        schedule = ctx.schedule
        stream1 = ctx.stream1
        stream2 = ctx.stream2
        config = ctx.config
        activation_dict_new = {}
        activation_dict = {}
        if bwd_input is None:
            # with torch.no_grad():
                # only fwd this mb
            # print_rank0(f'DCTB bwd:only fwd ')
            fwd_result, _ = exec(config,DCoperation,fwd_weight,None,fwd_input,None,schedule,stream1,stream2,{},activation_dict_new)
            GLOBAL_VARIABLES['bwd_activations'][-1].push(activation_dict_new)
            GLOBAL_VARIABLES['inputs']=[None,fwd_result]
            return None,None,None,None,None,None,None

        activation_dict = GLOBAL_VARIABLES['fwd_activations'][0].pop()
        if GLOBAL_VARIABLES['fwd_activations'][0].is_empty():
            GLOBAL_VARIABLES['fwd_activations'].pop(0)
        if fwd_input is None:
            # with torch.no_grad():
                # only bwd
            # print_rank0(f'DCTB bwd:only bwd ')
            _ , bwd_result = exec(config,DCoperation,None,bwd_weight,None,bwd_input,schedule,stream1,stream2,activation_dict,{})
            GLOBAL_VARIABLES['inputs']=[bwd_result,None]
            return None,None,None,None,None,None,None
        # with torch.no_grad():
            # foward and backward pass here!
        # print_rank0(f'DCTB bwd: fwd&bwd ')
        fwd_result , bwd_result = exec(config,DCoperation,fwd_weight,bwd_weight,fwd_input,bwd_input,schedule,stream1,stream2,activation_dict,activation_dict_new)
        GLOBAL_VARIABLES['bwd_activations'][-1].push(activation_dict_new)
        GLOBAL_VARIABLES['inputs']=[bwd_result,fwd_result]
        return None,None,None,None,None,None,None
#TODO bwd weight need to be related to fwd weight
class DCTB(torch.nn.Module):
    def __init__(self, config,stream1,stream2,tmp,restore) -> None:
        args = get_args()
        super(DCTB, self).__init__()
        #first layer means fwd weight
        self.num_local_experts = args.num_experts // args.expert_model_parallel_size
        # print_rank0(f'dctb jhe self.num_local_experts:{self.num_local_experts}')
        self.stream1 = stream1
        self.stream2 = stream2
        model_comm_pgs = get_default_model_comm_pgs()
        self.experts_first = GroupedMLP(self.num_local_experts, config, model_comm_pgs=model_comm_pgs)
        self.experts_first.train()
        self.route_first = TopKRouter(config, model_comm_pgs=model_comm_pgs)
        self.route_first.train()
        self.experts_second = GroupedMLP(self.num_local_experts, config, model_comm_pgs=model_comm_pgs)
        self.experts_second.train()
        self.route_second = TopKRouter(config, model_comm_pgs=model_comm_pgs)
        self.route_second.train()
        self.tmp = tmp
        self.restore = restore
        if args.expert_model_parallel_size >1:
            dtype = torch.bfloat16
        else:
            dtype = torch.float16
        # print_rank0(f'dctb dtype:{dtype}')
        self.ln_attn_weight_first = Parameter(torch.empty(config.hidden_size,dtype=dtype,device=f"cuda:{torch.cuda.current_device()}"))
        if not config.group_query_attention:
            self.column_attn_weight_first = Parameter(torch.empty(int((config.hidden_size*3)/config.tensor_model_parallel_size),config.hidden_size,dtype=dtype,device=f"cuda:{torch.cuda.current_device()}"))
        else:
            total_head_num = config.num_attention_heads + 2 * config.num_query_groups
            combined_iter_size = total_head_num * config.head_dim
            self.column_attn_weight_first = Parameter(torch.empty(int(combined_iter_size/config.tensor_model_parallel_size),config.hidden_size,dtype=dtype,device=f"cuda:{torch.cuda.current_device()}"))
        if not config.group_query_attention:
            self.linear_attn_weight_first = Parameter(torch.empty(config.hidden_size,int(config.hidden_size/config.tensor_model_parallel_size),dtype=dtype,device=f"cuda:{torch.cuda.current_device()}"))
        else:
            query_iter_size = config.num_attention_heads * config.head_dim
            self.linear_attn_weight_first = Parameter(torch.empty(config.hidden_size,int(query_iter_size/config.tensor_model_parallel_size),dtype=dtype,device=f"cuda:{torch.cuda.current_device()}"))
        self.ln_attn_bias_first = Parameter(torch.empty(config.hidden_size,dtype=dtype,device=f"cuda:{torch.cuda.current_device()}"))
        self.ln_mlp_weight_first = Parameter(torch.empty(config.hidden_size,dtype=dtype,device=f"cuda:{torch.cuda.current_device()}"))
        # self.column_mlp_weight_first = Parameter(torch.empty(int((2*config.ffn_hidden_size)/config.tensor_model_parallel_size),config.hidden_size,dtype=dtype,device=f"cuda:{torch.cuda.current_device()}"))
        # self.linear_mlp_weight_first = Parameter(torch.empty(config.hidden_size,int(config.ffn_hidden_size/config.tensor_model_parallel_size),dtype=dtype,device=f"cuda:{torch.cuda.current_device()}"))
        self.ln_mlp_bias_first = Parameter(torch.empty(config.hidden_size,dtype=dtype,device=f"cuda:{torch.cuda.current_device()}"))
        #second layer means last mb fwd weight which uses for bwd
        self.ln_attn_weight_second = Parameter(torch.empty(config.hidden_size,dtype=dtype,device=f"cuda:{torch.cuda.current_device()}"))
        if not config.group_query_attention:
            self.column_attn_weight_second = Parameter(torch.empty(int((config.hidden_size*3)/config.tensor_model_parallel_size),config.hidden_size,dtype=dtype,device=f"cuda:{torch.cuda.current_device()}"))
        else:
            total_head_num = config.num_attention_heads + 2 * config.num_query_groups
            combined_iter_size = total_head_num * config.head_dim
            self.column_attn_weight_second = Parameter(torch.empty(int(combined_iter_size/config.tensor_model_parallel_size),config.hidden_size,dtype=dtype,device=f"cuda:{torch.cuda.current_device()}"))
        if not config.group_query_attention:
            self.linear_attn_weight_second = Parameter(torch.empty(config.hidden_size,int(config.hidden_size/config.tensor_model_parallel_size),dtype=dtype,device=f"cuda:{torch.cuda.current_device()}"))
        else:
            query_iter_size = config.num_attention_heads * config.head_dim
            self.linear_attn_weight_second = Parameter(torch.empty(config.hidden_size,int(query_iter_size/config.tensor_model_parallel_size),dtype=dtype,device=f"cuda:{torch.cuda.current_device()}"))
        #self.column_attn_weight_second = Parameter(torch.empty(int((config.hidden_size*3)/config.tensor_model_parallel_size),config.hidden_size,dtype=dtype,device=f"cuda:{torch.cuda.current_device()}"))
        #self.linear_attn_weight_second = Parameter(torch.empty(config.hidden_size,int(config.hidden_size/config.tensor_model_parallel_size),dtype=dtype,device=f"cuda:{torch.cuda.current_device()}"))
        self.ln_attn_bias_second = Parameter(torch.empty(config.hidden_size,dtype=dtype,device=f"cuda:{torch.cuda.current_device()}"))
        self.ln_mlp_weight_second = Parameter(torch.empty(config.hidden_size,dtype=dtype,device=f"cuda:{torch.cuda.current_device()}"))
        # self.column_mlp_weight_second = Parameter(torch.empty(int((2*config.ffn_hidden_size)/config.tensor_model_parallel_size),config.hidden_size,dtype=dtype,device=f"cuda:{torch.cuda.current_device()}"))
        # self.linear_mlp_weight_second = Parameter(torch.empty(config.hidden_size,int(config.ffn_hidden_size/config.tensor_model_parallel_size),dtype=dtype,device=f"cuda:{torch.cuda.current_device()}"))
        self.ln_mlp_bias_second = Parameter(torch.empty(config.hidden_size,dtype=dtype,device=f"cuda:{torch.cuda.current_device()}"))
        
        # self.experts_second = GroupedMLP(self.num_local_experts, self.config)
        # print_rank0(config)
        # init parameters
        # config.init_method(self.ln_attn_weight_first)
        with torch.no_grad():
            self.ln_attn_weight_first.fill_(float(True))
            self.ln_mlp_weight_first.fill_(float(True))
            self.ln_attn_bias_first.zero_()
            self.ln_mlp_bias_first.zero_()

        config.init_method(self.column_attn_weight_first)
        config.init_method(self.linear_attn_weight_first)
        #config.init_method(self.ln_attn_bias_first)

        #config.init_method(self.ln_mlp_weight_first)
        # config.init_method(self.column_mlp_weight_first)
        # config.init_method(self.linear_mlp_weight_first)
        #config.init_method(self.ln_mlp_bias_first)

        with torch.no_grad():
            self.ln_attn_weight_second.fill_(float(True))
            self.ln_mlp_weight_second.fill_(float(True))
            self.ln_attn_bias_second.zero_()
            self.ln_mlp_bias_second.zero_()
        
        # config.init_method(self.ln_attn_weight_second)
        config.init_method(self.column_attn_weight_second)
        config.init_method(self.linear_attn_weight_second)
        # config.init_method(self.ln_attn_bias_second)
        # config.init_method(self.ln_mlp_weight_second)
        # config.init_method(self.column_mlp_weight_second)
        # config.init_method(self.linear_mlp_weight_second)
        # config.init_method(self.ln_mlp_bias_second)
        # set seq parallel flag, only layernorm layer should set this flag
        setattr(self.ln_attn_weight_first, 'sequence_parallel', config.sequence_parallel)
        setattr(self.ln_mlp_weight_first, 'sequence_parallel', config.sequence_parallel)
        setattr(self.ln_attn_weight_second, 'sequence_parallel', config.sequence_parallel)
        setattr(self.ln_mlp_weight_second, 'sequence_parallel', config.sequence_parallel)
        setattr(self.ln_attn_bias_first, 'sequence_parallel', config.sequence_parallel)
        setattr(self.ln_mlp_bias_first, 'sequence_parallel', config.sequence_parallel)
        setattr(self.ln_attn_bias_second, 'sequence_parallel', config.sequence_parallel)
        setattr(self.ln_mlp_bias_second, 'sequence_parallel', config.sequence_parallel)
        #TODO config
        self.weight_first={}
        self.weight_first["ln_attn_weight"] = self.ln_attn_weight_first
        self.weight_first["column_attn_weight"] = self.column_attn_weight_first
        self.weight_first["linear_attn_weight"] = self.linear_attn_weight_first
        self.weight_first["ln_attn_bias"] = self.ln_attn_bias_first
        self.weight_first["ln_mlp_weight"] = self.ln_mlp_weight_first
        # self.weight_first["column_mlp_weight"] = self.column_mlp_weight_first
        # self.weight_first["linear_mlp_weight"] = self.linear_mlp_weight_first
        self.weight_first["ln_mlp_bias"] = self.ln_mlp_bias_first
        self.weight_first['experts'] = self.experts_first
        self.weight_first['moe_route'] = self.route_first
        self.weight_first['tmp']  = self.tmp
        self.weight_first['restore'] = self.restore
        self.weight_first["cu_seqlens_q"] = torch.arange(0,int((args.micro_batch_size+1)*args.seq_length),step=args.seq_length, device=f"cuda:{torch.cuda.current_device()}", dtype=torch.int32)
        self.weight_first["cu_seqlens_kv"] = torch.arange(0,int((args.micro_batch_size+1)*args.seq_length),step=args.seq_length, device=f"cuda:{torch.cuda.current_device()}", dtype=torch.int32)
        self.weight_second={}
        self.weight_second["ln_attn_weight"] = self.ln_attn_weight_second
        self.weight_second["column_attn_weight"] = self.column_attn_weight_second
        self.weight_second["linear_attn_weight"] = self.linear_attn_weight_second
        self.weight_second["ln_attn_bias"] = self.ln_attn_bias_second
        self.weight_second["ln_mlp_weight"] = self.ln_mlp_weight_second
        self.weight_second['tmp'] = self.tmp
        self.weight_second['restore'] = self.restore
        # self.weight_second["column_mlp_weight"] = self.column_mlp_weight_second
        # self.weight_second["linear_mlp_weight"] = self.linear_mlp_weight_second
        self.weight_second["ln_mlp_bias"] = self.ln_mlp_bias_second
        self.weight_second['moe_route'] = self.route_second
        self.weight_second['experts'] = self.experts_second
        # self.weight_second['experts_second'] = self.experts_second
        self.weight_second["cu_seqlens_q"] = torch.arange(0,int((args.micro_batch_size+1)*args.seq_length),step=args.seq_length, device=f"cuda:{torch.cuda.current_device()}", dtype=torch.int32)
        self.weight_second["cu_seqlens_kv"] = torch.arange(0,int((args.micro_batch_size+1)*args.seq_length),step=args.seq_length, device=f"cuda:{torch.cuda.current_device()}", dtype=torch.int32)
        config.micro_batch_size = args.micro_batch_size
        config.seq_length = args.seq_length
        self.dcblocks,self.fwd_only_dcblocks,self.bwd_only_dcblocks = init_DCBlocks(args.schedule_config,stream1,stream2)
        self.config = config
        self.config.expert_model_parallel_size = args.expert_model_parallel_size
        self.config.num_local_experts = self.num_local_experts
    def forward(self, inputs):
        placeholder = inputs
        # x2 means fwd_input x1 means bwd_input
        # print_rank0(f"x2 :{x2.size()}")
        x1, x2 = GLOBAL_VARIABLES['inputs']
        if x2 is None:
            schedule = self.bwd_only_dcblocks
        elif x1 is None:
            schedule = self.fwd_only_dcblocks
        else:
            schedule = self.dcblocks
        placeholder = DCTB_.apply(placeholder,
                                  self.config, 
                                  self.weight_second, 
                                  self.weight_first,
                                  schedule,
                                  self.stream1,
                                  self.stream2)
        
        return placeholder
