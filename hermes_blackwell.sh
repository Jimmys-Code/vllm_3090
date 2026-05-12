#!/usr/bin/env bash
# Relaunch vllm-bench with vision enabled for Hermes.
#
# Difference vs the previous launch:
#   - Dropped:  --language-model-only      (this was killing the vision tower)
#   - Added:    --limit-mm-per-prompt '{"image":16}'
#               -> allows up to 16 images per prompt so multi-GIF chats
#                  (4 frames each) don't hit "At most N images" errors.
#
# Everything else matches the running container so behaviour stays
# identical for text-only traffic.
set -euo pipefail

NAME=vllm-bench
PORT=8000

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
    cyankiwi/Qwen3.5-27B-AWQ-4bit \
    --max-model-len 120000 \
    --reasoning-parser qwen3 \
    --enable-auto-tool-choice \
    --tool-call-parser qwen3_coder \
    --gpu-memory-utilization 0.70 \
    --kv-cache-dtype auto \
    --max-num-seqs 6 \
    --limit-mm-per-prompt '{"image":16}' \
    --enable-prefix-caching \
    --max-num-batched-tokens 2048 \
    --mamba-ssm-cache-dtype float16 \
    --mamba-cache-mode align \
    -cc '{"inductor_compile_config": {"benchmark_combo_kernel": false, "combo_kernels": false}}'

echo
echo "Started $NAME on http://localhost:${PORT}/v1"
echo "Follow boot:   docker logs -f $NAME"
echo "Probe models:  curl -s http://localhost:${PORT}/v1/models | jq ."
