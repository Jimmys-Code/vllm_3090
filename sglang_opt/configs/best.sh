#!/bin/bash
# Best SGLang config — Attempt 11
# TTFT avg 169-188ms, P95 276-320ms, TPS avg 30.8-30.9
# All 5 bots above 30 TPS. Only issue: rare max TTFT spike 676-941ms.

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
        --page-size 64 \
        --host 0.0.0.0 \
        --port 30000
