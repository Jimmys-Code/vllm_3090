#!/bin/bash
# BEST CONFIG — Attempt 38 (2026-03-04)
# nightly 2026-03-03 + FULL_AND_PIECEWISE cudagraph
#
# Results:
#   VRAM (vLLM): 19.62 GB  ✅ (<20.5, under 20.0 stretch!)
#   Single TTFT: 188ms     ✅
#   Conc TTFT:   297-375ms (UserB 297ms PASS, UserA 375ms ~80ms over)
#   Single TPS:  40.8      ✅
#   Conc TPS:    32.9-40.9 ✅
#
# Note: --disable-log-requests removed in new nightly (no longer valid arg)

podman run -d --name vllm-bench --device nvidia.com/gpu=all \
    -p 8000:8000 --ipc=host \
    -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    -v ~/.cache/huggingface:/root/.cache/huggingface \
    vllm/vllm-openai:nightly \
    cyankiwi/Qwen3.5-27B-AWQ-4bit \
    --max-model-len 12000 --reasoning-parser qwen3 \
    --enable-auto-tool-choice --tool-call-parser qwen3_coder \
    --gpu-memory-utilization 0.90 --kv-cache-dtype auto \
    --max-num-seqs 2 --language-model-only \
    --enable-prefix-caching --max-num-batched-tokens 400 \
    --mamba-ssm-cache-dtype float16 --mamba-cache-mode align \
    -cc '{"cudagraph_mode": "FULL_AND_PIECEWISE", "inductor_compile_config": {"benchmark_combo_kernel": false, "combo_kernels": false}}'
