export CUDA_VISIBLE_DEVICES=6,7

# python -m vllm.entrypoints.openai.api_server \
#   --model Qwen/Qwen3-4B \
#   --host 0.0.0.0 \
#   --port 30000 \
#   --dtype bfloat16 \
#   --max-model-len 8192 \
#   --gpu-memory-utilization 0.85

model=Qwen/Qwen2.5-32B-Instruct
# model=Qwen/Qwen3-30B-A3B-Instruct-2507

vllm serve $model --port 30000 --gpu-memory-utilization 0.8 --tensor-parallel-size 2 --dtype bfloat16 