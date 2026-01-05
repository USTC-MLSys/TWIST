import ast
import json
import os
import sys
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
    'swiglu_mlp': 29
}
op_names_table_inverse = {value: key for key, value in op_names_table.items()}
def convert_numbers_to_names(data_list, op_names_table_inverse):
    """将数字列表转换为名称列表"""
    return [[op_names_table_inverse.get(num, "Unknown") for num in sublist] for sublist in data_list]

def parse_data_from_file(file_path, op_names_table_inverse):
    # 存储所有解析后的数据
    all_data = []
    
    # 打开文件并逐行读取
    with open(file_path, 'r') as file:
        for line in file:
            # 使用 ast.literal_eval 安全地解析字符串为 Python 对象
            try:
                data = ast.literal_eval(line.strip())
                # 将数字转换为对应的操作名称
                converted_data = [convert_numbers_to_names(sublist, op_names_table_inverse) for sublist in data]
                all_data.append(converted_data)
            except Exception as e:
                print(f"Error parsing line: {line}. Error: {e}")

    return all_data
# 文件路径

file_path = '/data/haiqwa/jhe/DCLLM/search/test/test2.txt'
file_path = sys.argv[1]
json_path = sys.argv[2]
# 解析文件数据
parsed_data = parse_data_from_file(file_path,op_names_table_inverse)
def check_comm(str,key1,key2):
    return key1 in str or key2 in str
if not os.path.exists('.dcllm_config_tmp'):
    os.makedirs('.dcllm_config_tmp')
# 处理解析后的数据
for i,data_group in enumerate(parsed_data):
    json_structure = {"DCBlocks": []}

    for block in data_group:
        # 每个 block 包含两个列表，需要转换为 JSON 需求的三元组形式
        # 检查列表是否为空，如果为空替换为 "None"
        third="None"
        first="None"
        second="None"
        if block[0] == []:  # 检查第一个列表
            first = "None"
        elif check_comm(block[0][0],"reduce_scatter","allgather"):
            if block[0][0].count('_')==7:
                underscore_positions = [i for i, char in enumerate(block[0][0]) if char == '_']
                fourth_underscore_index = underscore_positions[3]
                first = [block[0][0][:fourth_underscore_index]]
                third = block[0][0][fourth_underscore_index + 1:]
            else:
                third = block[0][0]
        else:
            first = block[0]
        if block[1] == []:  # 检查第二个列表
            second = "None"
        elif check_comm(block[1][0],"reduce_scatter","allgather"):
            if block[1][0].count('_')>=7:
                underscore_positions = [i for i, char in enumerate(block[1][0]) if char == '_']
                fourth_underscore_index = underscore_positions[3]
                second = [block[1][0][:fourth_underscore_index]]
                third = block[1][0][fourth_underscore_index + 1:]
            else:
                third = block[1][0]
        else:
            second = block[1]
        # 由于需要三个元素，最后一个总是 "None"，这里可能需要根据实际需要调整
        json_structure['DCBlocks'].append([first, second, third])
    with open(f'{json_path}', 'w') as json_file:
        json.dump(json_structure, json_file, indent=4)

