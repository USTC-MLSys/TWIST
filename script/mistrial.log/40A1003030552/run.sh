#!/bin/bash

%GPUS_PER_NODE
%MASTER_ADDR
%MASTER_PORT
%NNODES
%NCCL_SOCKET_IFNAME
%TENSOR_MODEL_PARALLEL_SIZE
%PIPELINE_MODEL_PARALLEL_SIZE
%EXPERT_MODEL_PARALLEL_SIZE
%CODE
%DATA_PATH
%CONFIG
%SCHEDULE_CONFIG
%TOP_K
%CAPACITY
%MTYPE
%NUM_LAYERS
%HIDDEN_SIZE
%FFN_HIDDEN_SIZE
%NUM_ATTENTION_HEADS
%SEQ_LENGTH
%USE_FLASH_ATTENTION
%TRANSFORMER_IMPL
%NUM_EXPERTS
%AUX_LOSS
%GLOBAL_BATCH_SIZE
%MICRO_BATCH_SIZE
%TRAIN_ITERS
%FP16
%DCLLM
%USE_DISTRIBUTED_OPTIMIZER
%VOCAB_SIZE
&NODE_RANK
# export CUDA_VISIBLE_DEVICES=1
export NCCL_SOCKET_IFNAME=${_NCCL_SOCKET_IFNAME}
export CUDA_DEVICE_MAX_CONNECTIONS=1
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export NVTE_FUSED_ATTN=0
export TORCH_NCCL_AVOID_RECORD_STREAMS=1
export GLOO_SOCKET_IFNAME=${_NCCL_SOCKET_IFNAME}
export NCCL_NTHREADS=128
export NCCL_MAX_NCHANNELS=2
/sbin/ldconfig
GPUS_PER_NODE=$_GPUS_PER_NODE
MASTER_ADDR=$_MASTER_ADDR
MASTER_PORT=$_MASTER_PORT
NUM_NODES=$_NNODES
NODE_RANK=$_NODE_RANK
WORLD_SIZE=$(($GPUS_PER_NODE*$NUM_NODES))
DATASET_PATH=$_DATA_PATH


if [ "$_MTYPE" = "gpt" ]; then
    # GPT-datasets
    VOCAB_FILE=$DATASET_PATH/gpt2-vocab.json #<Specify path to file>/gpt2-vocab.json
    MERGE_FILE=$DATASET_PATH/gpt2-merges.txt #<Specify path to file>/gpt2-merges.txt
    DATA_PATH=$DATASET_PATH/my-gpt2_text_document #<Specify path and file prefix>_text_document
    DATA_ARGS=(
        --data-path $DATA_PATH 
        --vocab-file $VOCAB_FILE 
        --merge-file $MERGE_FILE 
        --split 949,50,1
    )
    GPT_MODEL_ARGS=(
    --num-layers $_NUM_LAYERS
    --hidden-size $_HIDDEN_SIZE
    --num-attention-heads $_NUM_ATTENTION_HEADS
    --seq-length $_SEQ_LENGTH
    --max-position-embeddings $_SEQ_LENGTH
    --vocab-size $_VOCAB_SIZE
    --transformer-impl $_TRANSFORMER_IMPL
    )
elif [ "$_MTYPE" = "llama" ]; then
    # Llama-datasets
    DATA_PATH=$DATASET_PATH/oscar-en-10k-meg-llama_text_document #<Specify path and file prefix>_text_document
    TOKENIZER_PATH=${DATASET_PATH}/tokenizer.model
    DATA_CACHE_PATH=${DATASET_PATH}/cache
    DATA_ARGS=(
    --data-cache-path ${DATA_CACHE_PATH}
    --tokenizer-type Llama2Tokenizer
    --tokenizer-model ${TOKENIZER_PATH}
    --data-path $DATA_PATH 
    --split 949,50,1
    )
    GPT_MODEL_ARGS=(
    --num-layers $_NUM_LAYERS
    --hidden-size $_HIDDEN_SIZE
    --num-attention-heads $_NUM_ATTENTION_HEADS
    --seq-length $_SEQ_LENGTH
    --max-position-embeddings $_SEQ_LENGTH
    --transformer-impl $_TRANSFORMER_IMPL
    --ffn-hidden-size $_FFN_HIDDEN_SIZE
    --vocab-size $_VOCAB_SIZE
    --swiglu
    )
else
    echo "unsupported model type: $_MTYPE"
    exit 1
fi


DISTRIBUTED_ARGS=(
    --nproc_per_node $GPUS_PER_NODE 
    --nnodes $NUM_NODES 
    --master_addr $MASTER_ADDR 
    --master_port $MASTER_PORT
    --node_rank $NODE_RANK
)



TRAINING_ARGS=(
    --global-batch-size $_GLOBAL_BATCH_SIZE
    --micro-batch-size $_MICRO_BATCH_SIZE
    --train-iters $_TRAIN_ITERS
    --weight-decay 0.1 
    --adam-beta1 0.9 
    --adam-beta2 0.95 
    --init-method-std 0.006 
    --clip-grad 1.0 
    --lr 6.0e-5 
    --lr-decay-style cosine 
    --min-lr 6.0e-6
    --lr-warmup-fraction .001 
    --lr-decay-iters 430000 
    --use-mcore-models
    --distributed-backend nccl
    --initial-loss-scale 65536
    --disable-bias-linear
)

if [ "$_EXPERT_MODEL_PARALLEL_SIZE" -gt 1 ]; then
    TRAINING_ARGS+=(--moe-grouped-gemm
                    --expert-model-parallel-size $_EXPERT_MODEL_PARALLEL_SIZE
                    --num-experts $_NUM_EXPERTS
                    --moe-aux-loss-coeff $_AUX_LOSS
                    --bf16
                    # --moe-expert-capacity-factor $_CAPACITY
                    --moe-router-topk $_TOP_K
    )
else
    TRAINING_ARGS+=("--fp16") 
fi

MODEL_PARALLEL_ARGS=(
	--tensor-model-parallel-size $_TENSOR_MODEL_PARALLEL_SIZE
	--pipeline-model-parallel-size $_PIPELINE_MODEL_PARALLEL_SIZE 
    --distributed-timeout-minutes 2
    --sequence-parallel
    # --attention-mask-cuda-init
)


EVAL_AND_LOGGING_ARGS=(
    --log-throughput
    --timing-log-level 2
    --log-interval 1
    --save-interval 10000
    --eval-interval 10000
    --eval-iters 0
)
# if [ "$_FP16" = "true" ]; then
#     TRAINING_ARGS+=("--fp16")  # add fp16
# fi
if [ "$_DCLLM" = "true" ]; then
    TRAINING_ARGS+=(
        --dcllm
        --schedule-config $_SCHEDULE_CONFIG
        )  # add dcllm
fi
if [ "$_USE_FLASH_ATTENTION" = "true" ]; then
    GPT_MODEL_ARGS+=("--use-flash-attn")  # add flash attention
fi
if [ "$_USE_DISTRIBUTED_OPTIMIZER" = "true" ]; then
    TRAINING_ARGS+=("--use-distributed-optimizer")  # use zero-1
fi


torchrun ${DISTRIBUTED_ARGS[@]} $_CODE \
    ${GPT_MODEL_ARGS[@]} \
    ${TRAINING_ARGS[@]} \
    ${MODEL_PARALLEL_ARGS[@]} \
    ${DATA_ARGS[@]} \
    ${EVAL_AND_LOGGING_ARGS[@]}
