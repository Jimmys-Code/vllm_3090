#!/bin/bash
# Attempt 18 — CLOSE — vLLM nightly
# VRAM 20.46 ✅ | Single TTFT 190ms ✅ | TPS 40+ ✅ | Conc TPS 32.8+ ✅
# ONLY MISS: concurrent first-message TTFT 306-391ms (target <300ms)
docker run -d --name vllm-bench --gpus all \
    -p 8000:8000 --ipc=host \
    -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    -v ~/.cache/huggingface:/root/.cache/huggingface \
    vllm/vllm-openai:nightly \
    cyankiwi/Qwen3.5-27B-AWQ-4bit \
    --max-model-len 120000 --reasoning-parser qwen3 \
    --enable-auto-tool-choice --tool-call-parser qwen3_coder \
    --gpu-memory-utilization 0.85 --kv-cache-dtype auto \
    --max-num-seqs 5 --language-model-only \
    --enable-prefix-caching --max-num-batched-tokens 400 \
    --mamba-ssm-cache-dtype float16 --mamba-cache-mode align \
    -cc '{"inductor_compile_config": {"benchmark_combo_kernel": false, "combo_kernels": false}}'
