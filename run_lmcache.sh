#!/bin/bash
# Attempt 38 + LMCache disk-backed KV cache persistence
# Based on attempt38_best.sh with LMCache KV connector added
#
# What this adds:
#   - LMCache saves KV cache blocks to ~/kv_cache_store/
#   - After restart, prefix cache hits come from disk (no recompute)
#   - Supports multiple different system prompts cached simultaneously
#
# Usage:
#   ./run_lmcache.sh          # start the server
#   ./test_lmcache.sh         # test that caching works

set -e

# Clean up any existing container
echo "Stopping existing containers..."
docker stop vllm-bench 2>/dev/null || true
docker rm vllm-bench 2>/dev/null || true
podman stop vllm-bench 2>/dev/null || true
podman rm vllm-bench 2>/dev/null || true

# Create host directories
mkdir -p ~/kv_cache_store

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

echo "Starting vLLM with LMCache disk persistence..."
docker run -d --name vllm-bench --gpus all \
    -p 8000:8000 --ipc=host \
    -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    -e LMCACHE_CONFIG_FILE=/root/lmcache_config.yaml \
    -v ~/.cache/huggingface:/root/.cache/huggingface \
    -v "$SCRIPT_DIR/lmcache_config.yaml":/root/lmcache_config.yaml:ro \
    -v ~/kv_cache_store:/kv_cache \
    vllm/vllm-openai:nightly \
    cyankiwi/Qwen3.5-27B-AWQ-4bit \
    --max-model-len 13000 --reasoning-parser qwen3 \
    --enable-auto-tool-choice --tool-call-parser qwen3_coder \
    --gpu-memory-utilization 0.89 --kv-cache-dtype auto \
    --max-num-seqs 2 --language-model-only \
    --enable-prefix-caching --max-num-batched-tokens 800 \
    --kv-transfer-config '{"kv_connector":"LMCacheConnectorV1","kv_role":"kv_both"}' \
    --disable-hybrid-kv-cache-manager \
    -cc '{"cudagraph_mode": "FULL_AND_PIECEWISE", "inductor_compile_config": {"benchmark_combo_kernel": false, "combo_kernels": false}}'

echo "Waiting for health endpoint..."
for i in $(seq 1 60); do
    if curl -s -o /dev/null -w "%{http_code}" http://localhost:8000/health | grep -q 200; then
        echo "Server is up! (took ~$((i*5))s)"
        exit 0
    fi
    sleep 5
done

echo "ERROR: Server did not start within 5 minutes"
docker logs --tail 30 vllm-bench
exit 1
