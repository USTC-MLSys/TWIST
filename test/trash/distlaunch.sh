#!/bin/bash
export OMP_NUM_THREADS=3
rm /data/haiqwa/jhe/DCLLM/result.txt
GPUS_PER_NODE=2
MASTER_ADDR=localhost
NNODES=1
NODE_RANK=0
MASTER_PORT=12345
CONFIG_PATH="/data/haiqwa/gpt/gpt/code/DCLLM/config/wavelet"
while getopts "g:n:i:a:p:c:" opt
do
    case ${opt} in
        g )
            GPUS_PER_NODE=$OPTARG
        ;;

        n )
            NNODES=$OPTARG
        ;;
        
        i )
            NODE_RANK=$OPTARG
        ;;

        a )
            MASTER_ADDR=$OPTARG
        ;;

        p )
            MASTER_PORT=$OPTARG
        ;;

        c )
            _NCCL_SOCKET_IFNAME=$OPTARG
        ;;
        
        \? )
            echo "Invalid option: -$OPTARG" >&2
            echo "Usage: \
bash batch_launch.sh [-g][-n][-i][-a][-p] test.py" 
        ;;
    esac
done
PY_SCRIPT="${@:$OPTIND}"
shift $((OPTIND-1))
export NCCL_SOCKET_IFNAME=$_NCCL_SOCKET_IFNAME
export CUDA_DEVICE_MAX_CONNECTIONS=1


echo "GPUS_PER_NODE: $GPUS_PER_NODE"
echo "NNODES: $NNODES"
echo "NODE_RANK: $NODE_RANK"
echo "MASTER_ADDR: $MASTER_ADDR"
echo "MASTER_PORT: $MASTER_PORT"
echo "NCCL_SOCKET_IFNAME: $_NCCL_SOCKET_IFNAME"
echo "PY_SCRIPT: $PY_SCRIPT"
WORLD_SIZE=$(($GPUS_PER_NODE*$NNODES))
# 这个stage对应模型 一一映射
STAGE="llama1.1_${GPUS_PER_NODE}gpus"
DISTRIBUTED_ARGS="--nproc_per_node $GPUS_PER_NODE --nnodes $NNODES --node_rank $NODE_RANK --master_addr $MASTER_ADDR --master_port $MASTER_PORT"
SCRIPT_ARGS="--stage ${STAGE}"
# comm
# /usr/bin/python -m torch.distributed.launch $DISTRIBUTED_ARGS $PY_SCRIPT $SCRIPT_ARGS
nsys start --stop-on-exit=false --stats=true -c cudaProfilerApi -f true -o /tmp/target ;nsys launch --wait=primary --trace=cuda,nvtx  /usr/bin/python -m torch.distributed.launch $DISTRIBUTED_ARGS $PY_SCRIPT $SCRIPT_ARGS