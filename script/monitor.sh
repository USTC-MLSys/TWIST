#!/bin/bash
AVAILABLE_HOST_FILE=/data/haiqwa/gpt/gpt/code/scripts/available_host
FILE=/tmp/`date +%s`.log;

# hosts=("172.20.2.2" "172.20.9.2" "172.20.20.2")
hosts=("172.20.1.2" "172.20.2.2" "172.20.3.2" "172.20.4.2" "172.20.5.2" "172.20.6.2" "172.20.7.2" "172.20.8.2" "172.20.9.2" "172.20.10.2" "172.20.11.2" "172.20.12.2" "172.20.13.2" "172.20.14.2" "172.20.15.2" "172.20.16.2" "172.20.17.2" "172.20.18.2" "172.20.19.2" "172.20.20.2")

# Array to store hosts with passwordless access
passwordless_hosts=()

# Iterate over each host and check for passwordless SSH
for host in "${hosts[@]}"; do
    # Check if the host allows passwordless SSH
    ssh_output=$(ssh -o StrictHostKeyChecking=no -o BatchMode=yes -o ConnectTimeout=5 $host true 2>&1)
    if echo "$ssh_output" | grep -q "No route to host"; then
        :
    elif echo "$ssh_output" | grep -q "Permission denied"; then
        :
    elif echo "$ssh_output" | grep -q "Connection refused"; then
        :
    else
        # Add the host to the array of passwordless hosts
        passwordless_hosts+=("$host")
        # ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null $host "pip show dcllm transformer_engine cofutils sentencepiece | grep Location"
    fi
done
echo "Hosts that allow passwordless SSH: ${passwordless_hosts[@]}"
# Process each host
for i in "${passwordless_hosts[@]}" ; do
    # Print the hostname to the file
    echo "$i" >> $FILE;
    # Get GPU usage, sort, and pick the highest memory used GPU
    ssh $i "nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader" |
    sort -t, -k2 -nr | head -n1 >> $FILE;
    # ssh $i "pip install cofutils sentencepiece;cd /data/haiqwa/gpt/gpt/code/DCLLM;pip install -e .;cd /data/haiqwa/gpt/gpt/code/TransformerEngine-v1.1.4;pip install -e ."&
done;
# Display the results from the file
cat $FILE;