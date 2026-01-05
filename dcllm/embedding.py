import torch
from torch.nn.parameter import Parameter
from .template_launch import *
from dcllm.parallel_state import *
from typing import List, Sequence


def vocab_range_from_per_partition_vocab_size(
    per_partition_vocab_size: int, rank, world_size: int
) -> Sequence[int]:
    index_f = rank * per_partition_vocab_size
    index_l = index_f + per_partition_vocab_size
    return index_f, index_l


def word_embedding_fwd(inputs):
    vocab=inputs["vocab"]
    token_ids=inputs["token_ids"]

    tp_vocab_size = vocab.shape[0]
    (vocab_start_index,
     vocab_end_index) = vocab_range_from_per_partition_vocab_size(tp_vocab_size,get_tensor_model_parallel_rank(),get_tensor_model_parallel_world_size())
    if get_tensor_model_parallel_world_size() > 1:
        # Build the mask.
        input_mask = (token_ids < vocab_start_index) | (token_ids >= vocab_end_index)
        # Mask the input.
        masked_input = token_ids.clone() - vocab_start_index
        masked_input[input_mask] = 0
    else:
        masked_input = token_ids
    # Get the embeddings.
    output_parallel = vocab[masked_input]
    # Mask the output embedding.
    if get_tensor_model_parallel_world_size() > 1:
        output_parallel[input_mask, :] = 0.0

    output_dict={}
    output_dict["word_embeddings"]=output_parallel
    return output_dict


def word_embedding_bwd(context,dout):
    input_dict = context[0]
    output_dict = context[1]
    out=output_dict["word_embeddings"]
    vocab=input_dict["vocab"]
    token_ids=input_dict["token_ids"]
    torch.autograd.backward(out,grad_tensors=dout,inputs=[vocab],retain_graph=True)
    return None

def pos_embedding():
    pass



if __name__ == "__main__":
    vocab_param = Parameter(torch.randn(50432,2048,device=torch.cuda.current_device(),dtype=torch.float16))
    token_ids_tensor = torch.randint(0,50432,(5,2048),device=torch.cuda.current_device(),dtype=torch.int64)
    input_dict={}
    input_dict["vocab"]= vocab_param; input_dict["token_ids"] = token_ids_tensor
    warmup_times = 4
    test_times = 10
    fwd_acc=0
    bwd_acc=0
    for i in range(warmup_times):
        context_bundle,_= template_fwd(word_embedding_fwd,input_dict,None,True)
    for i in range(test_times):
        context_bundle,elapsed_time= template_fwd(word_embedding_fwd,input_dict,None,True)
        fwd_acc+=elapsed_time

    print("fwd time: ",fwd_acc/test_times)
    grad_out = torch.randn_like(context_bundle[1]["word_embeddings"])

    for i in range(warmup_times):
        grads,_=template_bwd(word_embedding_bwd,context_bundle,grad_out,None,True)
    for i in range(test_times):
        grads,bwd_elapsed_time=template_bwd(word_embedding_bwd,context_bundle,grad_out,None,True)
        bwd_acc+=bwd_elapsed_time
    
    print("bwd time: ",bwd_acc/test_times)



'''

fwd(torch_fn, inputs, profiling,stream):
    # requires grad?
    outputs = torch_fn(inputs)
    return [[inputs],[outputs]], time

bwd(list, grad_inputs, profiling, stream):
    # inputs has grad_fn?
    torch.autograd.backward(...)


'''