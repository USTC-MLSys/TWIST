import torch
import torch.distributed
from megatron.training import get_args
from dcllm import _gather_along_first_dim_expert_parallel
from megatron.core.parallel_state import (
    get_expert_model_parallel_group,
    get_expert_model_parallel_rank,
)

def preprocess(indices: torch.Tensor,stream) -> torch.Tensor:
    """
    Preprocess token indices for AlltoAll communication and token permutation. This method computes the number of tokens assigned to each expert based on the input indices.
    It also initializes the necessary data structures for AlltoAll communication, such as input
    and output splits, and the mapping between global tokens and local experts.

    Args:
        indices (torch.Tensor): Tensor of indices mapping tokens to experts.

    Returns:
        torch.Tensor: Tensor containing the number of tokens assigned to local expert.
    """
    with torch.cuda.stream(stream):
        config = get_args()
        num_experts = config.num_experts
        num_local_tokens_per_expert = torch.histc(
            indices.to(torch.int64), bins=num_experts, min=0, max=num_experts
        )
        ep_size = config.expert_model_parallel_size
        
        assert num_experts % ep_size == 0
        num_local_experts = num_experts // ep_size
        local_expert_indices_offset = (
            get_expert_model_parallel_rank() * num_local_experts
        )
        local_expert_indices = [
            local_expert_indices_offset + i for i in range(num_local_experts)
        ]
        # print(f'rank:{torch.distributed.get_rank()} num_local_tokens_per_expert:{num_local_tokens_per_expert} self.num_local_experts:{self.num_local_experts} num_local_tokens_per_expert.reshape(ep_size, self.num_local_experts):{num_local_tokens_per_expert.reshape(ep_size, self.num_local_experts)}')
        # num_local_tokens_per_expert: [num_experts]
        
        num_out_tokens = None
        if config.moe_expert_capacity_factor is not None:
            num_out_tokens = num_local_tokens_per_expert.sum().cpu()

        if ep_size > 1:
            # ===================================================
            # Calculate input_splits, output_splits for alltoall-v.
            # ===================================================
            input_splits = (
                num_local_tokens_per_expert.reshape(ep_size, num_local_experts)
                .sum(axis=1)
                .to(torch.device("cpu"))
                .numpy()
            )
            #expert groups token
            ep_group = get_expert_model_parallel_group()
            num_global_tokens_per_expert = _gather_along_first_dim_expert_parallel(
                num_local_tokens_per_expert,ep_group
            ).reshape(ep_size, num_experts)
            num_global_tokens_per_local_expert = num_global_tokens_per_expert[
                :, local_expert_indices
            ]
            # print(f'jhe||||||||| rank:{torch.distributed.get_rank()} self.num_global_tokens_per_local_expert:{self.num_global_tokens_per_local_expert}  self.local_expert_indices:{self.local_expert_indices} num_global_tokens_per_expert:{num_global_tokens_per_expert}')
            output_splits = (
                num_global_tokens_per_local_expert.sum(axis=-1).to(torch.device("cpu")).numpy()
            )
            num_tokens_per_local_expert = num_global_tokens_per_local_expert.sum(axis=0).to(
                torch.device("cpu"), non_blocking=True
            )
            # ===================================================
            # num_global_tokens_per_expert: [ep_size, num_experts]
            # num_global_tokens_per_local_expert: [ep_size, num_local_experts]
            # num_tokens_per_local_expert: [num_local_experts]
            # ===================================================
        else:
            num_global_tokens_per_local_expert = num_local_tokens_per_expert.reshape(
                -1, num_experts
            )
            num_tokens_per_local_expert = num_local_tokens_per_expert.to(
                torch.device("cpu"), non_blocking=True
            )
        global_input_tokens_local_experts_indices = None
        if num_local_experts > 1:
            expert_ids_per_ep_rank = torch.tensor(
                [i % num_local_experts for i in range(num_experts )],
                dtype=torch.int32,
                device=torch.cuda.current_device(),
            )
            global_input_tokens_local_experts_indices = torch.repeat_interleave(
                expert_ids_per_ep_rank, num_global_tokens_per_local_expert.ravel()
            )
    # print(f'rank:{torch.distributed.get_rank()} jhe-------> input_splits:{input_splits} output_splits:{output_splits}')
    return num_tokens_per_local_expert,global_input_tokens_local_experts_indices,input_splits,output_splits,num_out_tokens

def permute(tokens, indices, num_out_tokens: int = None):
    with torch.enable_grad():
        tokens.requires_grad_(True)
        if indices.dim() == 1:
            topk = 1
        else:
            topk = indices.size(1)
        flatten_indices = indices.view(-1)
        sorted_indices = torch.argsort(flatten_indices, stable=True)
        if num_out_tokens is not None:
            sorted_indices = sorted_indices[:num_out_tokens]
        permuted_tokens = tokens.index_select(0, sorted_indices // topk)
        return permuted_tokens, sorted_indices

def unpermute(
    permuted_tokens: torch.Tensor,
    sorted_indices: torch.Tensor,
    probs: torch.Tensor = None,
):
    with torch.enable_grad():
        permuted_tokens.requires_grad_(True)
        
        assert sorted_indices.numel() == permuted_tokens.size(0),f'sorted_indices.numel:{sorted_indices.numel()} permuted_tokens:{permuted_tokens.size(0)}'
        if probs is not None:
            probs.requires_grad_(True)
            # Unpermute and merge the tokens with their probabilities
            num_unpermuted_tokens = probs.numel()
            topk = probs.size(1)
        else:
            # Unpermute the tokens without merge
            num_unpermuted_tokens = permuted_tokens.size(0)
            topk = 1
        
        unpermuted_tokens = torch.zeros(
            [num_unpermuted_tokens, permuted_tokens.shape[-1]],
            dtype=permuted_tokens.dtype,
            device=permuted_tokens.device,
        )
        unpermuted_tokens.index_copy_(0, sorted_indices, permuted_tokens)
        unpermuted_tokens = unpermuted_tokens.reshape(-1, topk, permuted_tokens.size(-1))
        if probs is not None:
            unpermuted_tokens = unpermuted_tokens * probs.unsqueeze(-1)
        unpermuted_tokens = unpermuted_tokens.sum(dim=1)

        return unpermuted_tokens
