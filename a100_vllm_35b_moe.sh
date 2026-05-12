#!/bin/bash
# Qwen3.5-35B-A3B MoE on vLLM — A100 40GB
# Based on best 27B vLLM config, adapted for MoE model

docker stop vllm-bench 2>/dev/null; docker rm vllm-bench 2>/dev/null

docker run -d --name vllm-bench --gpus all \
    -p 8001:8000 \
    --ipc=host \
    -v /home/s6000/jimmys_projects/vllm_3090/Qwen3.5-35B-A3B-GPTQ-Int4:/model \
    vllm/vllm-openai:nightly \
    /model \
    --max-model-len 20000 \
    --reasoning-parser qwen3 \
    --enable-auto-tool-choice \
    --tool-call-parser qwen3_coder \
    --gpu-memory-utilization 0.75 \
    --enable-prefix-caching \
    --max-num-batched-tokens 2048 \
    --mamba-ssm-cache-dtype float16 \
    --mamba-cache-mode align \
    -cc '{"cudagraph_mode": "FULL_AND_PIECEWISE", "inductor_compile_config": {"benchmark_combo_kernel": false, "combo_kernels": false}}'

echo "Waiting for vLLM server on port 8001..."
echo "Streaming docker logs (Ctrl+C to stop logs, container keeps running)..."
echo "---"

# Stream logs in background
docker logs -f vllm-bench &
LOGS_PID=$!

START=$(date +%s)
for i in $(seq 1 180); do
    curl -sf http://localhost:8001/health > /dev/null 2>&1 && break
    sleep 5
done
WAIT=$(($(date +%s)-START))

# Stop log streaming
kill $LOGS_PID 2>/dev/null
wait $LOGS_PID 2>/dev/null

echo ""
echo "---"
if curl -sf http://localhost:8001/health > /dev/null 2>&1; then
    echo "SERVER READY in ${WAIT}s"
else
    echo "NOT READY after ${WAIT}s — check: docker logs vllm-bench"
fi
