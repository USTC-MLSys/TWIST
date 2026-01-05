import torch
import torch.distributed as dist
import torch.distributed
from dcllm.embedding import *
from dcllm.template_launch import *
from dcllm.parallel_state import *
from dcllm.bda import bda_fwd,bda_bwd,dropout_fwd,dropout_bwd
from dcllm import gemm_fwd,pylayernorm_fwd,gather_along_first_dim,pymha_varlen_fwd,_get_qkv_layout,reduce_scatter_along_first_dim
from dcllm import gemm_bwd,pylayernorm_bwd,gather_along_first_dim,pymha_varlen_bwd,_get_qkv_layout
from dcllm.comm import split_along_first_dim
from dcllm.layernorm_column import dgrad_bwd,wgrad_bwd
from dcllm.common import print_rank0
from torch.nn.parameter import Parameter
import argparse
import time


def parse():
    parser = argparse.ArgumentParser(description='Arguments',
                                     allow_abbrev=False)

    parser.add_argument('--local-rank', type=int, default=None,
                        help='local rank passed from distributed launcher.')
    parser.add_argument('--stage',type=str,default="llama1.1_2gpus",
                            help='suit for different mb llama')
    parser.add_argument('--iteration',type=int, default=None,
                            help='iteration')
    args = parser.parse_args()

    # config: (vocab_size, num_layers, seq_len, hidden_size, ffn_hidden_size, num_attention_heads,micro_batch,gpus)
    configs = {
        "llama1.1_2gpus": (32000,22, 2048, 2048, 5632, 32, 11, 2),
        "llama1.1_4gpus": (32000,22, 2048, 2048, 5632, 32, 19, 4),
        "llama1.1_8gpus": (32000,22, 2048, 2048, 5632, 32, 50, 8),
    }
    args.vocab_size,args.num_layers, args.seq_len, args.hidden_size, args.ffn_hidden_size, args.num_attention_heads,args.mb,args.gpus = configs[args.stage]
    
    return args


def initialize_pre_process_data(args):
    mbs = args.mb
    seq_len =args.seq_len
    hidden_size = args.hidden_size

    vocab_size = args.vocab_size
    tp_size = args.tp_size 
    sp_size = args.sp_size
    tp_vocab_size = vocab_size//tp_size
    sp_seq_len = seq_len//sp_size
    
    grad_dropout_output = torch.randn(sp_seq_len,mbs,hidden_size,device=torch.cuda.current_device(),dtype=torch.float16)
    tp_vocab_weight = Parameter(torch.randn(tp_vocab_size,hidden_size,device=torch.cuda.current_device(),dtype=torch.float16))

    token_ids = torch.randint(0,vocab_size,(mbs,seq_len),device=torch.cuda.current_device(),dtype=torch.int64)
    pos_id_row = torch.arange(0,vocab_size,device=torch.cuda.current_device(),dtype=torch.int64)
    pos_ids = pos_id_row.repeat(mbs,1)

    return token_ids,pos_ids,tp_vocab_weight,grad_dropout_output

def pre_process(
        args,
        tp_embed_weights:torch.Tensor,
        token_ids:torch.Tensor,
        pos_ids:torch.Tensor

        ):
    #* input size should be [b,s,h]
    #TODO Lack Pos Embedding
    word_embed_dict={}
    word_embed_dict["token_ids"]= token_ids
    word_embed_dict["vocab"] = tp_embed_weights
    word_embed_ctx,word_embed_time=template_fwd(word_embedding_fwd,word_embed_dict,None,True)
    word_embeddings = word_embed_ctx[1]["word_embeddings"]
    all_reduce_time=0
    if get_tensor_model_parallel_world_size()>1:
        #torch.cuda.synchronize()
        #start = time.time()
        torch.distributed.all_reduce(word_embeddings,group=get_tensor_model_parallel_group())
        #torch.cuda.synchronize()
        #end = time.time()
        #all_reduce_time=(end-start)*1000
    '''
    if args.add_position_embedding:
        pass
    '''
    word_embeddings = word_embeddings.transpose(0, 1).contiguous()
    if args.sequence_parallel:
        word_embeddings=split_along_first_dim(word_embeddings,get_tensor_model_parallel_world_size(),get_tensor_model_parallel_rank())
    '''
    with tensor_parallel.get_cuda_rng_tracker().fork():
        embeddings = self.embedding_dropout(embeddings)
    '''
    embeddings,mask,dropout_time = dropout_fwd(word_embeddings,None,True)

    #* transpose form [s//sp, b,h] to [b, s//sp,h]
    embeddings = embeddings.transpose(0,1).contiguous()
    print("The shape of embedding layer output is ",embeddings.shape)
    return embeddings,mask,word_embed_ctx


#* The size of grad_output should be [s,b,h]
def pre_process_bwd(args,
                    word_embedding_ctx,
                    grad_output: torch.Tensor,
                    mask:torch.Tensor,
                    ):
    dgrad_embeddings, bda_bwd_time = dropout_bwd(grad_output,mask,None,True)
    if args.sequence_parallel:
        dgrad_embeddings,handle= gather_along_first_dim(dgrad_embeddings,get_tensor_model_parallel_world_size(),get_tensor_model_parallel_group(),False,True)
    dgrad_embeddings = dgrad_embeddings.transpose(0,1).contiguous()
    grad_input,word_embed_bwd_time=template_bwd(word_embedding_bwd,word_embedding_ctx,dgrad_embeddings,None,True)
    
    return grad_input


def main():
    args = parse()
    if not dist.is_initialized():
        dist.init_process_group(backend='nccl')
    world_size = dist.get_world_size()
    rank_range= range(0,world_size)
    group = dist.new_group(ranks=rank_range)
    set_tensor_model_parallel_group(group)
    tp_rank= get_tensor_model_parallel_rank()
    args.tp_rank = tp_rank
    args.tp_size = get_tensor_model_parallel_world_size()
    args.sp_size = args.tp_size
    args.sequence_parallel =True  #* Open SP by default
    torch.cuda.set_device(tp_rank)

    token_ids,pos_ids,tp_vocab_weight,grad_dropout_output = initialize_pre_process_data(args)
    embedding_output,dropout_mask,word_embedding_ctx = pre_process(args,tp_vocab_weight,token_ids,pos_ids)
    grad_embedding = pre_process_bwd(args,word_embedding_ctx,grad_dropout_output,dropout_mask)

    assert grad_embedding is None,"The data gradient of embedding layer should be None!"


if __name__ == "__main__":
    main()

