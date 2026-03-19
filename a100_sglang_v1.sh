#!/bin/bash
# Qwen3.5-27B-GPTQ-Int4 on SGLang latest — A100 40GB, 12k context, 5-10 concurrent users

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
        --mem-fraction-static 0.85 \
        --disable-radix-cache \
        --host 0.0.0.0 \
        --port 30000

docker logs -f sglang-qwen
