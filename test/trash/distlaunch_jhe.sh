#!/bin/bash
export OMP_NUM_THREADS=3
GPUS_PER_NODE=4
MASTER_ADDR=localhost
NNODES=1
NODE_RANK=0
MASTER_PORT=12345
STAGE=""
ITERATION=10
while getopts "g:n:i:a:p:c:s:i:" opt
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

        s )
            STAGE=$OPTARG
	    
        ;;
	    i )
		    ITERATION=$OPTARG
	    ;;
        \? )
            echo "Invalid option: -$OPTARG" >&2
            echo "Usage: \
bash batch_launch.sh [-g][-n][-i][-a][-p][-s] test.py" 
        ;;
    esac
done
PY_SCRIPT="${@:$OPTIND}"
shift $((OPTIND-1))
export NCCL_SOCKET_IFNAME=$_NCCL_SOCKET_IFNAME
export CUDA_DEVICE_MAX_CONNECTIONS=1
STAGE="llama1.1_${GPUS_PER_NODE}gpus"

echo "GPUS_PER_NODE: $GPUS_PER_NODE"
echo "NNODES: $NNODES"
echo "NODE_RANK: $NODE_RANK"
echo "MASTER_ADDR: $MASTER_ADDR"
echo "MASTER_PORT: $MASTER_PORT"
echo "NCCL_SOCKET_IFNAME: $_NCCL_SOCKET_IFNAME"
echo "PY_SCRIPT: $PY_SCRIPT"
WORLD_SIZE=$(($GPUS_PER_NODE*$NNODES))

DISTRIBUTED_ARGS="--nproc_per_node $GPUS_PER_NODE --nnodes $NNODES --node_rank $NODE_RANK --master_addr $MASTER_ADDR --master_port $MASTER_PORT"
SCRIPT_ARGS="--stage ${STAGE} "
#--iteration ${ITERATION}
# comm
nsys start --stop-on-exit=false --stats=true -c cudaProfilerApi -f true -o /tmp/target ;nsys launch --wait=primary --trace=cuda,nvtx  /usr/bin/python -m torch.distributed.launch $DISTRIBUTED_ARGS $PY_SCRIPT $SCRIPT_ARGS
