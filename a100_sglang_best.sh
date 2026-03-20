#!/bin/bash
# Best SGLang config — AWQ-BF16-INT4 with PR #20370 fix
# 5 concurrent users + 200-word RAG: TPS 28-32, TTFT avg 430-560ms
# Requires: PR fix mounted for Marlin alignment bug

MODEL_DIR=/home/a100/vllm_3090/Qwen3.5-27B-AWQ-BF16-INT4
PR_FIX=/tmp/sglang-pr20370/python/sglang/srt/models/qwen3_5.py

# Clone fix if not present
if [ ! -f "$PR_FIX" ]; then
    echo "Cloning PR #20370 fix..."
    git clone --depth 1 --branch bug/qwen3-5-marlin-repack \
        https://github.com/blazingbhavneek/sglang.git /tmp/sglang-pr20370
fi

docker stop sglang-qwen 2>/dev/null; docker rm sglang-qwen 2>/dev/null

docker run -d --name sglang-qwen --gpus all \
    -p 8000:30000 --ipc=host \
    -v ${MODEL_DIR}:/model \
    -v ${PR_FIX}:/sgl-workspace/sglang/python/sglang/srt/models/qwen3_5.py:ro \
    lmsysorg/sglang:latest \
    python -m sglang.launch_server \
        --model-path /model \
        --context-length 12000 \
        --max-running-requests 6 \
        --reasoning-parser qwen3 \
        --tool-call-parser qwen3_coder \
        --mem-fraction-static 0.91 \
        --mamba-ssm-dtype float16 \
        --mamba-scheduler-strategy extra_buffer \
        --page-size 128 \
        --mamba-track-interval 384 \
        --enable-torch-compile \
        --enable-piecewise-cuda-graph \
        --host 0.0.0.0 \
        --port 30000

echo "Waiting for server..."
for i in $(seq 1 180); do
    curl -sf http://localhost:8000/health > /dev/null 2>&1 && echo "READY" && break
    sleep 5
done
