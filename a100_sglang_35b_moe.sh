#!/bin/bash
# Qwen3.5-35B-A3B MoE on A100 40GB — BEST RESULTS
# TPS 40-47, TTFT avg 267-324ms, max 434-606ms (PASSES ALL TARGETS)
# 240-290 messages in 60s with RAG 200 words, 5 users

docker stop sglang-qwen 2>/dev/null; docker rm sglang-qwen 2>/dev/null

docker run -d --name sglang-qwen --gpus all \
    -p 8000:30000 --ipc=host \
    -v /home/a100/vllm_3090/Qwen3.5-35B-A3B-GPTQ-Int4:/model \
    lmsysorg/sglang:latest \
    python -m sglang.launch_server \
        --model-path /model \
        --context-length 12000 \
        --max-running-requests 10 \
        --reasoning-parser qwen3 \
        --tool-call-parser qwen3_coder \
        --mem-fraction-static 0.85 \
        --quantization moe_wna16 \
        --mamba-ssm-dtype float16 \
        --mamba-scheduler-strategy extra_buffer \
        --page-size 128 \
        --host 0.0.0.0 \
        --port 30000

echo "Waiting for server..."
for i in $(seq 1 120); do
    curl -sf http://localhost:8000/health > /dev/null 2>&1 && echo "READY" && break
    sleep 5
done
