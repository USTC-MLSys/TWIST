import torch
import time

import torch.distributed
from dcllm.common import print_rank0
def benchmark(repeat, fn, *args, **kwargs):
    time_list = list()
    for _ in range(repeat):
        torch.cuda.synchronize()
        start = time.time()
        fn(*args, **kwargs)
        torch.cuda.synchronize()
        end = time.time()
        elapsed_time = (end-start)*1000
        time_list.append(elapsed_time)
    return sum(time_list)/repeat


def benchmark_ms(repeat, s1, s2, fn1, fn2, *args):
    fn1_args, kfn1 = fn1(*args)
    fn2_args, kfn2 = fn2(*args)
    torch.cuda.synchronize()
    start1 = time.time()
    for _ in range(repeat):
        with torch.cuda.stream(s1):
            kfn1(*fn1_args)
        with torch.cuda.stream(s2):
            kfn2(*fn2_args)
    torch.cuda.synchronize()
    end1 = time.time()
    torch.distributed.barrier()
    torch.cuda.synchronize()
    start2 = time.time()
    for _ in range(repeat):
        with torch.cuda.stream(s2):
            kfn2(*fn2_args)
        with torch.cuda.stream(s1):
            kfn1(*fn1_args)
    torch.cuda.synchronize()
    end2 = time.time()
    elapsed_time = min((end1-start1),(end2-start2))
    return elapsed_time/repeat*1000

def benchmark_ms_ops(repeat, s1, s2, fn1, fn2, fn3, *args):

    stream1_list = []
    stream2_list = []
    for op in fn1:
        fn1_args, kfn1 = op(*args,s1)
        tmp = [fn1_args, kfn1]
        stream1_list.append(tmp)
    for op in fn2:
        fn2_args, kfn2 = op(*args,s2)
        tmp = [fn2_args, kfn2]
        stream2_list.append(tmp)
    if fn3 is not None:
        fn3_args,kfn3 = fn3(*args,s1)
        # print_rank0(f"{fn3.__name__}")
    all_time =0
    time_list = []
    for _ in range(repeat):
        torch.cuda.synchronize()
        torch.distributed.barrier()
        start = time.time()
        if fn3 is not None:
            if s1 == s2:
                input,async_op = fn3_args[1]
                _ , handle = kfn3(fn3_args[0],(input,False),fn3_args[2])
                if fn1 is not None or fn2 is not None:
                    torch.cuda.synchronize()
            else:
                _ , handle = kfn3(*fn3_args)
        for item in stream1_list:
            item[1](*item[0])
        torch.distributed.barrier()
        for item in stream2_list:
                # print(item[0])
            item[1](*item[0])
        torch.distributed.barrier()
        torch.cuda.synchronize()
        tmp =  time.time()-start
        if torch.distributed.get_rank()==0:
            time_list.append(tmp)
    if torch.distributed.get_rank()==0:
        time_list.sort()
        print(time_list)
    total_items = len(time_list)
    percentage_to_remove = 0.2  # 20%
    items_to_remove = int(total_items * percentage_to_remove)
    if round(items_to_remove,0) > 0 and total_items>10:
            time_list = time_list[items_to_remove:-items_to_remove]
    print_rank0(f"time_list delete :{len(time_list)}")
    if len(time_list)>0:
        origin = sum(value for  value in time_list) / len(time_list)
    else:
        origin = 0
    print_rank0(f"average:{origin*1000}")
    return origin*1000
    
def benchmark_dcllm(repeat, s1, s2, fn1, fn2, fn3, *args):
    stream1_list = []
    stream2_list = []
    for op in fn1:
        fn1_args, kfn1 = op(*args)
        tmp = [fn1_args, kfn1]
        stream1_list.append(tmp)
    for op in fn2:
        fn2_args, kfn2 = op(*args)
        tmp = [fn2_args, kfn2]
        stream2_list.append(tmp)
    if fn3 is not None:
        fn3_args,kfn3 = fn3(*args)
    all_time =0
    time_list = []
    for _ in range(repeat):
        torch.cuda.synchronize()
        start = time.time()
        if fn3 is not None:
            if s1 == s2:
                # print_rank0("sync comm")
                _ , handle = kfn3(fn3_args[0],fn3_args[1],None,False,fn3_args[4])
                torch.cuda.synchronize()
            else:
                # print_rank0("async comm")
                _ , handle = kfn3(*fn3_args)
        with torch.cuda.stream(s1):
            for item in stream1_list:
                # print_rank0(f"item:{item}")
                item[1](*item[0])
        with torch.cuda.stream(s2):
            for item in stream2_list:
                item[1](*item[0])
        torch.cuda.synchronize()
        tmp =  time.time()-start
        # print_rank0(tmp)
        if torch.distributed.get_rank()==0:
            time_list.append(tmp)
    # print_rank0(len(time_list))
    if torch.distributed.get_rank()==0:
        time_list.sort()
        # print(time_list)
    total_items = len(time_list)
    percentage_to_remove = 0.2  # 20%
    items_to_remove = int(total_items * percentage_to_remove)
    if round(items_to_remove,0) > 0 and total_items>10:
            time_list = time_list[items_to_remove:-items_to_remove]
    if len(time_list)>0:
        origin = sum(value for  value in time_list) / len(time_list)
    else:
        origin = 0
    # print_rank0(f"average:{origin*1000}")
    return origin*1000