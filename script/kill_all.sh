#!/bin/bash

# 定义IP地址列表
# ips=("172.20.15.2" "172.20.1.2" "172.20.2.2" "172.20.6.2" "172.20.9.2" "172.20.10.2" "172.20.11.2" "172.20.13.2")
ips=("172.20.1.2" "172.20.9.2")
# 定义需要终止的进程
processes=("cofrun" "mpirun" "python")

# 遍历IP地址和进程列表
for ip in "${ips[@]}"; do
  for process in "${processes[@]}"; do
    ssh root@"$ip" "pkill $process"
  done
done