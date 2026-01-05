import re
from functools import lru_cache
import multiprocessing
import sys,os
op_names_table = {
    'allgather_attn': 0,
    'allgather_attn_bwd': 1,
    'allgather_mlp': 2,
    'allgather_mlp_bwd': 3,
    'reduce_scatter_attn': 4,
    'reduce_scatter_mlp': 5,
    'gemm_dgrad_attn_c': 6,
    'gemm_dgrad_mlp_c': 7,
    'gemm_wgrad_attn_c_reduce_scatter_attn_c_bwd': 8,
    'gemm_wgrad_mlp_c_reduce_scatter_mlp_c_bwd': 9,
    'attn_bwd': 10,
    'fl_attn': 11,
    'bda_attn': 12,
    'bda_mlp': 13,
    'bda_attn_bwd': 14,
    'bda_mlp_bwd': 15,
    'gemm_attn_c': 16,
    'gemm_attn_l': 17,
    'gemm_dgrad_attn_l': 18,
    'gemm_dgrad_mlp_l': 19,
    'gemm_mlp_c': 20,
    'gemm_mlp_l': 21,
    'gemm_wgrad_attn_l': 22,
    'gemm_wgrad_mlp_l': 23,
    'ln_attn': 24,
    'ln_mlp': 25,
    'ln_attn_bwd': 26,
    'ln_mlp_bwd': 27,
    'swiglu_bwd': 28,
    'swiglu': 29
}

fwd_operators = [
    [24],  # ln_attn
    [0],   # allgather_attn
    [16, 11, 17],  # gemm_attn_c, fl_attn, gemm_attn_l
    [4],   # reduce_scatter_attn
    [12, 25],  # bda_attn, ln_mlp
    [2],   # allgather_mlp
    [20, 29, 21],  # gemm_mlp_c, swiglu_mlp, gemm_mlp_l
    [5],   # reduce_scatter_mlp
    [13]   # bda_mlp
]

bwd_operators = [
    [15],  # bda_mlp_bwd
    [3],   # allgather_mlp_bwd
    [19, 23, 28, 7],  # gemm_dgrad_mlp_l, gemm_wgrad_mlp_l, swiglu_bwd, gemm_dgrad_mlp_c
    [9],   # gemm_wgrad_mlp_c_reduce_scatter_mlp_c_bwd
    [27, 14],  # ln_mlp_bwd, bda_attn_bwd
    [1],   # allgather_attn_bwd
    [18, 22, 10, 6],  # gemm_dgrad_attn_l, gemm_wgrad_attn_l, attn_bwd, gemm_dgrad_attn_c
    [8],   # gemm_wgrad_attn_c_reduce_scatter_attn_c_bwd
    [26]   # ln_attn_bwd
]
result_dict = {}
fwd_order_map = {key: i for i, key in enumerate([item for sublist in fwd_operators for item in sublist])}
bwd_order_map = {key: i for i, key in enumerate([item for sublist in bwd_operators for item in sublist])}
op_names_table_reversed = {value: key for key, value in op_names_table.items()}
def sort_sublist_and_inner_elements(unsorted_list, order_map):
    # 先根据子列表中包含的第一个在顺序列表中找到的元素进行排序
    sorted_list = sorted(unsorted_list, key=lambda x: min(order_map[item] for item in x if item in order_map))
    # 再对每个子列表内部的元素进行排序
    sorted_list = [sorted(sublist, key=lambda x: order_map[x] if x in order_map else float('inf')) for sublist in sorted_list]
    return sorted_list

def generate_sub_groups(ops_list, n):
    @lru_cache(maxsize=None)  # 使用无限大小的缓存
    def split_list(input_list):
        # 将输入列表转换为元组，因为lru_cache需要不可变类型作为参数
        input_list = tuple(input_list)
        result = []
        length = len(input_list)
        for i in range(1, length):
            part1 = input_list[:i]
            part2 = input_list[i:]
            result.append((part1, part2))
        return result

    def generate_splits(lists, n):
        if len(lists) == n:
            return {frozenset(tuple(frozenset(lst) for lst in lists))}
        
        all_splits = set()
        for index, lst in enumerate(lists):
            if len(lists) + 1 <= n:
                possible_splits = split_list(tuple(lst))  # 确保传入元组
                for split in possible_splits:
                    new_lists = lists[:index] + [list(split[0]), list(split[1])] + lists[index+1:]
                    further_splits = generate_splits(new_lists, n)
                    all_splits.update(further_splits)
        
        return all_splits

    ops_groups = generate_splits(ops_list,n)
    # print(ops_groups)
    result = []
    for way in ops_groups:
        result.append([list(sublist) for sublist in way])
    return result

def parse_op_file(file_path):
    pattern = r'\[\s*\[\s*((?:\d+(?:,\s*\d+)*)?)\s*\],\s*\[\s*((?:\d+(?:,\s*\d+)*)?)\s*\]\]\s*speedup:\s*([0-9.]+)\s*seq_time:\s*([0-9.]+)\s*para_time:\s*([0-9.]+)'
    data_dict = {}
    with open(file_path, 'r') as file:
        for line in file:
            match = re.match(pattern, line)
            if match:
                first_list = match.group(1)
                second_list = [int(num) for num in match.group(2).split(',') if num.strip()]
                para_time = float(match.group(5))
                key = f"[[{first_list}], {second_list}]"
                data_dict[key] = para_time
            else:
                print(f"line:{line} is not match")
    return data_dict

def dp(m, n, result_dict, fwd_operators, bwd_operators, fwd_order_map, bwd_order_map, op_names_table):
    # print(m,n)
    fwd_result = generate_sub_groups(fwd_operators, m)
    for index, item in enumerate(fwd_result):
        fwd_result[index] = sort_sublist_and_inner_elements(item, fwd_order_map)
    bwd_result = generate_sub_groups(bwd_operators, n)
    for index, item in enumerate(bwd_result):
        bwd_result[index] = sort_sublist_and_inner_elements(item, bwd_order_map)

    tmp = sys.maxsize
    best_answer = None
    for fwd_item in fwd_result:
        for bwd_item in bwd_result:
            fwd_length = len(fwd_item)
            bwd_length = len(bwd_item)
            dcllm = [[0.0 for _ in range(bwd_length + 1)] for _ in range(fwd_length + 1)]
            dcllm_tmp = [[[] for _ in range(bwd_length + 1)] for _ in range(fwd_length + 1)]
            for i in range(fwd_length + 1):
                if i == 0:
                    dcllm[i][0] = 0.0
                else:
                    dcllm[i][0] = dcllm[i - 1][0] + result_dict[f"[{fwd_item[i - 1]}, []]"]
                    dcllm_tmp[i][0] = dcllm_tmp[i - 1][0].copy()
                    dcllm_tmp[i][0].append(f"[{fwd_item[i - 1]}, []]")
            for i in range(bwd_length + 1):
                if i == 0:
                    dcllm[0][i] = 0.0
                else:
                    dcllm[0][i] = dcllm[0][i - 1] + result_dict[f"[[], {bwd_item[i - 1]}]"]
                    dcllm_tmp[0][i] = dcllm_tmp[0][i - 1].copy()
                    dcllm_tmp[0][i].append(f"[[], {bwd_item[i - 1]}]")
            id_to_op_name = {value: key for key, value in op_names_table.items()}
            for i in range(1, fwd_length + 1):
                for j in range(1, bwd_length + 1):
                    fwd_list = eval(f"{fwd_item[i - 1]}")
                    bwd_list = eval(f"{bwd_item[j - 1]}")
                    fwd_list_str = [id_to_op_name[num] for num in fwd_list]
                    bwd_list_str = [id_to_op_name[num] for num in bwd_list]
                    if (any('allgather' in name for name in fwd_list_str) or any('reduce' in name for name in fwd_list_str)) and (any('allgather' in name for name in bwd_list_str) or any('reduce' in name for name in bwd_list_str)):
                        result = min(dcllm[i - 1][j] + result_dict[f"[{fwd_item[i - 1]}, []]"],
                                     dcllm[i][j - 1] + result_dict[f"[[], {bwd_item[j - 1]}]"])
                        dcllm[i][j] = result
                        if result == dcllm[i - 1][j] + result_dict[f"[{fwd_item[i - 1]}, []]"]:
                            dcllm_tmp[i][j] = dcllm_tmp[i - 1][j].copy()
                            dcllm_tmp[i][j].append(f"[{fwd_item[i - 1]},[]]")
                        elif result == dcllm[i][j - 1] + result_dict[f"[[], {bwd_item[j - 1]}]"]:
                            dcllm_tmp[i][j] = dcllm_tmp[i][j - 1].copy()
                            dcllm_tmp[i][j].append(f"[[], {bwd_item[j - 1]}]")
                    else:
                        result = min(dcllm[i - 1][j] + result_dict[f"[{fwd_item[i - 1]}, []]"],
                                     dcllm[i][j - 1] + result_dict[f"[[], {bwd_item[j - 1]}]"],
                                     dcllm[i - 1][j - 1] + result_dict[f"[{fwd_item[i - 1]}, {bwd_item[j - 1]}]"])
                        dcllm[i][j] = result
                        if result == dcllm[i - 1][j] + result_dict[f"[{fwd_item[i - 1]}, []]"]:
                            dcllm_tmp[i][j] = dcllm_tmp[i - 1][j].copy()
                            dcllm_tmp[i][j].append(f"[{fwd_item[i - 1]},[]]")
                        elif result == dcllm[i][j - 1] + result_dict[f"[[], {bwd_item[j - 1]}]"]:
                            dcllm_tmp[i][j] = dcllm_tmp[i][j - 1].copy()
                            dcllm_tmp[i][j].append(f"[[], {bwd_item[j - 1]}]")
                        else:
                            dcllm_tmp[i][j] = dcllm_tmp[i - 1][j - 1].copy()
                            dcllm_tmp[i][j].append(f"[{fwd_item[i - 1]}, {bwd_item[j - 1]}]")
            if dcllm[i][j] < tmp:
                tmp = dcllm[i][j]
                best_answer = dcllm_tmp[i][j].copy()
    return tmp, best_answer

def worker_task(i, j, result_dict, fwd_operators, bwd_operators, fwd_order_map, bwd_order_map, op_names_table, output):
    result, answer = dp(i, j, result_dict, fwd_operators, bwd_operators, fwd_order_map, bwd_order_map, op_names_table)
    output.put((i, j, result, answer))

if __name__ == "__main__":
    print(f">>>> execute dp algo to find profiler best config ...")
    file_path = 'op_profile_num.txt'
    result_dict = parse_op_file(file_path)

    best_result = sys.maxsize
    best_answer = None
    manager = multiprocessing.Manager()
    output = manager.Queue()

    processes = []

    for i in range(9, 15):
        for j in range(11, 17):
            p = multiprocessing.Process(target=worker_task, args=(i, j, result_dict, fwd_operators, bwd_operators, fwd_order_map, bwd_order_map, op_names_table, output))
            processes.append(p)
            p.start()

    for p in processes:
        p.join()

    while not output.empty():
        i, j, result, answer = output.get()
        if result < best_result:
            print(f"result:{result} best_result:{best_result}")
            best_result = result
            best_answer = answer.copy()

    best_answer = str(best_answer).replace("'", "")
    with open('dp_best.txt', 'a') as fp:
        fp.write(f"{best_answer}")
    print(f"best result:{round(best_result, 5)} best_answer:{best_answer}")
    os.system(f'python dump.py dp_best.txt config/dcllm/dp_best.json')
    print(f"dump dp_best.txt to config/dcllm/dp_best.json")