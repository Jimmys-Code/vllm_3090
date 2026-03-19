#!/bin/bash
# Best SGLang config for RAG workloads — 2026-03-20
# 5 concurrent users + 200-word RAG context
# TTFT avg ~440ms, P95 ~750ms (consistent), TPS avg ~27-29
# Key: extra_buffer, page-size 128, track-interval 512, moe_wna16, torch-compile

docker stop sglang-qwen 2>/dev/null; docker rm sglang-qwen 2>/dev/null

docker run -d --name sglang-qwen --gpus all \
    -p 8000:30000 --ipc=host \
    -v /home/a100/vllm_3090/Qwen3.5-27B-GPTQ-Int4:/model \
    lmsysorg/sglang:latest \
    python -m sglang.launch_server \
        --model-path /model \
        --context-length 12000 \
        --max-running-requests 10 \
        --reasoning-parser qwen3 \
        --tool-call-parser qwen3_coder \
        --mem-fraction-static 0.91 \
        --mamba-ssm-dtype float16 \
        --mamba-scheduler-strategy extra_buffer \
        --page-size 128 \
        --mamba-track-interval 512 \
        --quantization moe_wna16 \
        --enable-torch-compile \
        --enable-piecewise-cuda-graph \
        --host 0.0.0.0 \
        --port 30000

echo "Waiting for server..."
for i in $(seq 1 180); do
    curl -sf http://localhost:8000/health > /dev/null 2>&1 && echo "READY" && break
    sleep 5
done
