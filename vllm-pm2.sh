#!/bin/bash
# PM2-managed vLLM Docker service
# - Starts the container
# - Follows logs (keeps PM2 process alive)
# - Stops/removes container on SIGINT/SIGTERM (pm2 stop)

CONTAINER_NAME="vllm-bench"

cleanup() {
    echo "Stopping container ${CONTAINER_NAME}..."
    docker stop "$CONTAINER_NAME" 2>/dev/null
    docker rm "$CONTAINER_NAME" 2>/dev/null
    exit 0
}

trap cleanup SIGINT SIGTERM EXIT

# Stop any existing instance
docker stop "$CONTAINER_NAME" 2>/dev/null
docker rm "$CONTAINER_NAME" 2>/dev/null

# Start the container
docker run -d --name "$CONTAINER_NAME" --gpus all \
    -p 8000:8000 --ipc=host \
    -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    -v ~/.cache/huggingface:/root/.cache/huggingface \
    vllm/vllm-openai:nightly \
    cyankiwi/Qwen3.5-27B-AWQ-4bit \
    --max-model-len 13000 --reasoning-parser qwen3 \
    --enable-auto-tool-choice --tool-call-parser qwen3_coder \
    --gpu-memory-utilization 0.89 --kv-cache-dtype auto \
    --max-num-seqs 2 --language-model-only \
    --enable-prefix-caching --max-num-batched-tokens 400 \
    --mamba-ssm-cache-dtype float16 --mamba-cache-mode align \
    -cc '{"cudagraph_mode": "FULL_AND_PIECEWISE", "inductor_compile_config": {"benchmark_combo_kernel": false, "combo_kernels": false}}'

if [ $? -ne 0 ]; then
    echo "Failed to start container"
    exit 1
fi

echo "Container started, following logs..."

# Follow logs to keep the process alive — when PM2 sends SIGTERM, trap fires cleanup
docker logs -f "$CONTAINER_NAME"
