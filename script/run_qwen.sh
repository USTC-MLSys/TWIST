#!/bin/bash
#export CUDA_VISIBLE_DEVICES=4,5,6,7
_GPUS_PER_NODE=8
_MASTER_ADDR=localhost
_MASTER_PORT=12254
_NNODES=1
_NCCL_SOCKET_IFNAME=bond0
_TENSOR_MODEL_PARALLEL_SIZE=1
_PIPELINE_MODEL_PARALLEL_SIZE=2
_EXPERT_MODEL_PARALLEL_SIZE=4
_CODE=../3rdparty/Megatron-LM/pretrain_gpt.py
_DATA_PATH=../data/llama-data
_CONFIG=
_SCHEDULE_CONFIG=../search/config/best_overlap.json
_TOP_K=8
_CAPACITY=1
_MTYPE=qwen
_NUM_LAYERS=48
_HIDDEN_SIZE=2048
_FFN_HIDDEN_SIZE=768
_GROUP_QUERY_ATTENTION=true
_NUM_ATTENTION_HEADS=32
_NUM_QUERY_GROUPS=4
_HEAD_DIM=128
_SEQ_LENGTH=4096
_USE_FLASH_ATTENTION=true
_TRANSFORMER_IMPL=transformer_engine
_NUM_EXPERTS=128
_AUX_LOSS=0.001
_GLOBAL_BATCH_SIZE=40
_MICRO_BATCH_SIZE=1
_TRAIN_ITERS=5
_FP16=true
_DCLLM=true
_USE_DISTRIBUTED_OPTIMIZER=true
_VOCAB_SIZE=32000
_NODE_RANK=0
# export CUDA_VISIBLE_DEVICES=1
export NCCL_SOCKET_IFNAME=${_NCCL_SOCKET_IFNAME}
export CUDA_DEVICE_MAX_CONNECTIONS=1
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export NVTE_FUSED_ATTN=0
export TORCH_NCCL_AVOID_RECORD_STREAMS=1
export GLOO_SOCKET_IFNAME=${_NCCL_SOCKET_IFNAME}
# export NCCL_NTHREADS=128
# export NCCL_MAX_NCHANNELS=2
# Force NCCL to use TCP only to avoid IB issues in Docker
#export NCCL_IB_DISABLE=1
# Increase timeout to avoid premature failures
#export NCCL_COMM_ID_TIMEOUT=3600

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
elif [ "$_MTYPE" = "qwen" ]; then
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
    if [ "$_GROUP_QUERY_ATTENTION" = "true" ]; then
        GPT_MODEL_ARGS+=(
        --group-query-attention
        --num-query-groups $_NUM_QUERY_GROUPS
        --head-dim $_HEAD_DIM
        )
    fi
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
    --lr 0
    --lr-decay-style cosine 
    --min-lr 0
    --lr-warmup-fraction .001 
    --lr-decay-iters 430000 
    --use-mcore-models
    --distributed-backend nccl
    --initial-loss-scale 65536
    --disable-bias-linear
    --attention-backend flash
)

if [ "$_EXPERT_MODEL_PARALLEL_SIZE" -gt 1 ]; then
    TRAINING_ARGS+=(--moe-grouped-gemm
                    --expert-model-parallel-size $_EXPERT_MODEL_PARALLEL_SIZE
                    --num-experts $_NUM_EXPERTS
                    --moe-aux-loss-coeff $_AUX_LOSS
                    --bf16
                    --moe-expert-capacity-factor $_CAPACITY
                    --moe-router-topk $_TOP_K
                    --moe-token-dispatcher-type alltoall
                    --moe-use-legacy-grouped-gemm
    )
else
    TRAINING_ARGS+=("--fp16") 
fi

MODEL_PARALLEL_ARGS=(
	--tensor-model-parallel-size $_TENSOR_MODEL_PARALLEL_SIZE
	--pipeline-model-parallel-size $_PIPELINE_MODEL_PARALLEL_SIZE 
    --distributed-timeout-minutes 60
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
