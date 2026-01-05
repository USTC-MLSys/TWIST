import os
import re
import ast
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import Manager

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

import os
import ast
import heapq
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import Manager

def process_file(file_path, result_dict):
    local_heap = []
    try:
        with open(file_path, 'r') as file:
            for line in file:
                print(f"file:{file}")
                try:
                    line_data = ast.literal_eval(line.strip())
                    for op_group in line_data:
                        print(f"{str(op_group)}:{result_dict.get(str(op_group), 0)}")
                    total_sum = sum(result_dict.get(str(op_group), 0) for op_group in line_data)
                    # 保持堆的大小为100
                    print(total_sum)
                    if len(local_heap) < 100:
                        heapq.heappush(local_heap, (-total_sum, line_data))
                    else:
                        heapq.heappushpop(local_heap, (-total_sum, line_data))
                except ValueError as e:
                    print(f"Error parsing line: {line}. Error: {e}")
    except Exception as e:
        print(f"Error processing file {file_path}: {e}")
    # 请注意，我们存储的是总和的负值，因为 heapq 默认是最小堆
    return local_heap

def main(directory, result_dict):
    final_heap = []
    with ProcessPoolExecutor(max_workers=os.cpu_count()) as executor:
        futures = [executor.submit(process_file, os.path.join(root, file), result_dict)
                   for root, _, files in os.walk(directory) for file in files if file.endswith(".txt")]
        
        # 收集所有进程的结果并维护一个全局堆
        for future in as_completed(futures):
            local_heap = future.result()
            for item in local_heap:
                if len(final_heap) < 100:
                    heapq.heappush(final_heap, item)
                else:
                    heapq.heappushpop(final_heap, item)

    # 将结果输出，这里转换回正值
    final_results = sorted([(-score, data) for score, data in final_heap], reverse=True)
    for score, data in final_results:
        with open('/data/haiqwa/jhe/DCLLM/predict.txt', 'a') as fp:
            fp.write(f"data:{data} score:{score}")
        
if __name__ == "__main__":
    file_path = '/data/haiqwa/jhe/DCLLM/search/op_profile_num.txt'  
    result_dict = parse_op_file(file_path)
    print(result_dict)
    directory = '/data/haiqwa/jhe/DCLLM/search/test/'
    main(directory, result_dict)