#!/usr/bin/env bash
# Launch Qwen3.5-4B-AWQ alongside the 27B on vLLM nightly.
# Role: lightweight summarizer for web-search results (~10 pages in, short summary out).
# Sized to coexist with hermes_blackwell.sh which holds ~86 GB; this one fits in the
# remaining ~10 GB of the 97 GB GPU.
set -euo pipefail

NAME=vllm-qwen-4b
PORT=8001

# Stop + remove any previous instance so the name is free.
if docker ps -a --format '{{.Names}}' | grep -qx "$NAME"; then
  echo "Stopping existing $NAME container..."
  docker stop "$NAME" >/dev/null 2>&1 || true
  docker rm   "$NAME" >/dev/null 2>&1 || true
fi

docker run -d \
  --name "$NAME" \
  --restart unless-stopped \
  --gpus all \
  --ipc=host \
  --shm-size=4g \
  -p "${PORT}:8000" \
  -v /home/s6000/.cache/huggingface:/root/.cache/huggingface \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -e VLLM_ENABLE_CUDA_COMPATIBILITY=0 \
  -e TORCH_CUDA_ARCH_LIST="7.0 7.5 8.0 8.9 9.0 10.0 12.0" \
  vllm/vllm-openai:nightly \
    SubSir/Qwen3.5-4B-AWQ \
    --max-model-len 24000 \
    --reasoning-parser qwen3 \
    --enable-auto-tool-choice \
    --tool-call-parser qwen3_coder \
    --gpu-memory-utilization 0.09 \
    --kv-cache-dtype auto \
    --max-num-seqs 2 \
    --enable-prefix-caching \
    --max-num-batched-tokens 2048 \
    --mamba-ssm-cache-dtype float16 \
    --mamba-cache-mode align \
    -cc '{"inductor_compile_config": {"benchmark_combo_kernel": false, "combo_kernels": false}}'

echo
echo "Started $NAME on http://localhost:${PORT}/v1"
echo "Follow boot:   docker logs -f $NAME"
echo "Probe models:  curl -s http://localhost:${PORT}/v1/models | jq ."
