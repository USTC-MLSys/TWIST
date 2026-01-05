import torch
import os
from dcllm.megatron import initialize_dcllm_megatron
args = initialize_dcllm_megatron("/data/haiqwa/gpt/gpt/code/Megatron-LM-Core-v0.5.0")
from megatron.arguments import core_transformer_config_from_args
from megatron.training import get_args
from megatron.core.models.common.embeddings.language_model_embedding import LanguageModelEmbedding
from dcllm.common import print_rank0
from dcllm.template_launch import template_fwd_new, template_bwd_new
from megatron.core import tensor_parallel
from cofutils import cofnsys
from megatron.utils import average_losses_across_data_parallel_group
from megatron.core import mpu
config = core_transformer_config_from_args(get_args())

def loss_func(loss_mask: torch.Tensor, output_tensor: torch.Tensor):
    """Loss function.

    Args:
        loss_mask (torch.Tensor): Used to mask out some portions of the loss
        output_tensor (torch.Tensor): The tensor with the losses
    """    
    args = get_args()

    losses = output_tensor.float()
    loss_mask = loss_mask.view(-1).float()
    if args.context_parallel_size > 1:
        loss = torch.cat([torch.sum(losses.view(-1) * loss_mask).view(1), loss_mask.sum().view(1)])
        torch.distributed.all_reduce(loss, group=mpu.get_context_parallel_group())
        loss = loss[0] / loss[1]
    else:
        loss = torch.sum(losses.view(-1) * loss_mask) / loss_mask.sum()

    # Check individual rank losses are not NaN prior to DP all-reduce.
    if args.check_for_nan_in_loss_and_grad:
        global_rank = torch.distributed.get_rank()
        assert not loss.isnan(), (
            f'Rank {global_rank}: found NaN in local forward loss calculation. '
            f'Device: {torch.cuda.current_device()}, node: {os.uname()[1]}'
        )

    # Reduce loss for logging.
    averaged_loss = average_losses_across_data_parallel_group([loss])

    return loss * args.context_parallel_size, {'lm loss': averaged_loss[0]}

def initialize_pre_process_data(args):
    mbs = args.micro_batch_size
    seq_len =args.seq_length
    hidden_size = args.hidden_size

    vocab_size = args.padded_vocab_size
    tp_size = args.tensor_model_parallel_size
    sp_size = args.tensor_model_parallel_size
    tp_vocab_size = vocab_size//tp_size
    sp_seq_len = seq_len//sp_size
    
    token_ids = torch.randint(0,vocab_size,(mbs,seq_len),device=torch.cuda.current_device(),dtype=torch.int64)
    pos_ids = torch.randint(0,seq_len,(mbs,seq_len),device=torch.cuda.current_device(),dtype=torch.int64)
    hidden_states = torch.randn(sp_seq_len,mbs,hidden_size,device=torch.cuda.current_device(),dtype=torch.float16)
    hidden_states = hidden_states/hidden_states.max()
    hidden_states.requires_grad_()
    labels = torch.randint(0,vocab_size,(mbs,seq_len),device=torch.cuda.current_device(),dtype=torch.int64)
    loss_mask = torch.randint(0,vocab_size,(mbs,seq_len),device=torch.cuda.current_device(),dtype=torch.int64)>vocab_size//2
    loss_mask=loss_mask.to(torch.int64)

    return token_ids,pos_ids,hidden_states,labels,loss_mask

embedding = LanguageModelEmbedding(
                                    config=config,
                                    vocab_size=args.padded_vocab_size,
                                    max_sequence_length=args.max_position_embeddings,
                                    position_embedding_type='learned_absolute',
                                ).cuda(torch.cuda.current_device()).half()
output_layer = tensor_parallel.ColumnParallelLinear(
                config.hidden_size,
                args.padded_vocab_size,
                config=config,
                init_method=config.init_method,
                bias=False,
                skip_bias_add=False,
                gather_output=not True,
                skip_weight_param_allocation=True,
            ).cuda(torch.cuda.current_device()).half()

def post_process(output_layer, hidden_states, labels, loss_mask, word_embedding_weight):
    # input: [s//tp,b,h]; output: [s,b,h]
    logits, _ = output_layer(hidden_states, word_embedding_weight)
    # input: label([b,s]); output: loss([b,s])
    loss = tensor_parallel.vocab_parallel_cross_entropy(logits.float(), labels.transpose(0, 1).contiguous()).transpose(0, 1).contiguous()
    loss,_ = loss_func(loss_mask=loss_mask, output_tensor=loss)
    # TODO: div micro_batch num?
    return loss

for module in [embedding, output_layer]:
    for p in module.parameters():
        config.init_method(p)
        p.main_grad = torch.zeros(
                    p.data.shape,
                    dtype=torch.float32,
                    device=torch.cuda.current_device(),
                    requires_grad=False,
                )

cofnsys.start()
for _ in range(10):
    word_embedding_weight = embedding.word_embeddings.weight
    token_ids,pos_ids,hidden_states,labels,loss_mask = initialize_pre_process_data(args)
    # with cofnsys('fwd-emb') as nsys:
        # input: [b,s], [b,s]; output: [s//tp, b, h]
    torch.cuda.nvtx.range_push("fwd-emb")
    ctx, fwd_elapsed_time = template_fwd_new(embedding, token_ids, pos_ids, stream=None, profiling=False)
    torch.cuda.synchronize()
    torch.cuda.nvtx.range_pop()
    torch.cuda.nvtx.range_push("bwd-emb")
    _, bwd_elapsed_time = template_bwd_new(ctx, torch.randn_like(ctx[1]), stream=None, profiling=False)
    torch.cuda.synchronize()
    torch.cuda.nvtx.range_pop()
    torch.cuda.nvtx.range_push("fwd-loss")
    ctx, fwd_elapsed_time = template_fwd_new(post_process, output_layer, hidden_states, labels, loss_mask, word_embedding_weight, stream=None, profiling=False)
    torch.cuda.synchronize()
    torch.cuda.nvtx.range_pop()
    torch.cuda.nvtx.range_push("bwd-loss")
    _, bwd_elapsed_time = template_bwd_new(ctx, torch.randn_like(ctx[1]), stream=None, profiling=False)
    torch.cuda.synchronize()
    torch.cuda.nvtx.range_pop()
cofnsys.stop()