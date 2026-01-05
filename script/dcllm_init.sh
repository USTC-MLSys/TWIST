# pip install protobuf==3.20.0 -i https://pypi.tuna.tsinghua.edu.cn/simple
# pip install sentencepiece==0.2.0 -i https://pypi.tuna.tsinghua.edu.cn/simple
# pip install cofutils -i https://pypi.tuna.tsinghua.edu.cn/simple 
rm /usr/local/lib/python3.10/dist-packages/dcllm.egg-link
pip uninstall -y dcllm
pip install --upgrade opencv-python
cd /data/haiqwa/jhe/DCLLM
MAX_JOBS=52 pip install -e .
# cd /data/haiqwa/jhe/grouped_gemm
# pip install -e .
# cd /data/haiqwa/gpt/gpt/code/TransformerEngine-v1.1.4
# pip install -e .