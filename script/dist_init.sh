#!/bin/bash

# 定义存放服务器IP的列表
# server_list=("172.20.15.2")
server_list=("172.20.2.2" "172.20.1.2" "172.20.3.2" "172.20.6.2" "172.20.9.2" "172.20.10.2" "172.20.11.2" "172.20.13.2" "172.20.15.2")
# 远程服务器上要执行的脚本路径
remote_script_path="/data/haiqwa/jhe/DCLLM/script/dcllm_init.sh"

# SSH 用户名
user="root"

for server_ip in "${server_list[@]}"
do
  echo "Connecting to $server_ip ..."
  
  # 使用 SSH 连接到服务器并执行脚本
  ssh "$user@$server_ip" "bash $remote_script_path" &
  
  if [ $? -eq 0 ]; then
    echo "Script executed successfully on $server_ip"
  else
    echo "Failed to execute script on $server_ip"
  fi
done