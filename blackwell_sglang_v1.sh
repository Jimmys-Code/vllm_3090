#!/bin/bash
# Blackwell RTX PRO 6000 (96 GB) — Qwen3.5-27B-AWQ-4bit (fully INT4, ~14 GB weights)
# Target: 10-20 concurrent users, TPS >30, TTFT <600ms
# Based on A100 best config, scaled up for 96 GB VRAM + Blackwell arch

# Mount the entire HF cache model dir (snapshot uses symlinks to ../blobs)
MODEL_CACHE=/home/s6000/.cache/huggingface/hub/models--cyankiwi--Qwen3.5-27B-AWQ-4bit
MODEL_SNAPSHOT=snapshots/6e1e121f40def5d8c9940bdd0b47684db115fe0b
PATCH_SCRIPT=/home/s6000/jimmys_projects/vllm_3090/patch_config.py
PR_FIX=/tmp/sglang-pr20370/python/sglang/srt/models/qwen3_5.py

# Clone fix if not present (needed for weight name mapping)
if [ ! -f "$PR_FIX" ]; then
    echo "Cloning PR #20370 fix..."
    git clone --depth 1 --branch bug/qwen3-5-marlin-repack \
        https://github.com/blazingbhavneek/sglang.git /tmp/sglang-pr20370
fi

docker stop sglang-qwen 2>/dev/null; docker rm sglang-qwen 2>/dev/null

docker run -d --name sglang-qwen --gpus all \
    -p 8000:30000 --ipc=host \
    -v ${MODEL_CACHE}:/model_cache \
    -v ${PATCH_SCRIPT}:/patch_config.py:ro \
    -v ${PR_FIX}:/sgl-workspace/sglang/python/sglang/srt/models/qwen3_5.py:ro \
    lmsysorg/sglang:latest \
    python /patch_config.py \
        --model-path /model_cache/${MODEL_SNAPSHOT} \
        --context-length 12000 \
        --max-running-requests 22 \
        --chunked-prefill-size 512 \
        --reasoning-parser qwen3 \
        --tool-call-parser qwen3_coder \
        --mem-fraction-static 0.92 \
        --mamba-ssm-dtype float16 \
        --mamba-scheduler-strategy extra_buffer \
        --page-size 128 \
        --mamba-track-interval 384 \
        --enable-torch-compile \
        --attention-backend triton \
        --enable-piecewise-cuda-graph \
        --host 0.0.0.0 \
        --port 30000

# Fast-fail: check if container died immediately
sleep 3
if ! docker ps --filter name=sglang-qwen --filter status=running -q | grep -q .; then
    echo "CONTAINER DIED — logs:"
    docker logs sglang-qwen 2>&1 | tail -30
    exit 1
fi

echo "Container running. Waiting for server health..."
START=$(date +%s)
for i in $(seq 1 120); do
    curl -sf http://localhost:8000/health > /dev/null 2>&1 && break
    sleep 5
done
END=$(date +%s)
WAIT=$((END-START))
if curl -sf http://localhost:8000/health > /dev/null 2>&1; then
    echo "SERVER READY in ${WAIT}s"
else
    echo "TIMEOUT after ${WAIT}s — check: docker logs sglang-qwen"
fi
