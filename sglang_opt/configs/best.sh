#!/bin/bash
# Best SGLang config — Attempt 7
# TTFT avg 238ms, P95 400ms, max 806ms
# TPS avg 30.3 (PASSES), VRAM 37.26 GB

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
        --mem-fraction-static 0.90 \
        --mamba-ssm-dtype float16 \
        --mamba-scheduler-strategy extra_buffer \
        --page-size 64 \
        --host 0.0.0.0 \
        --port 30000
