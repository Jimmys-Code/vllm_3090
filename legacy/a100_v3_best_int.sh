docker run --gpus all \
    -p 8000:8000 \
    --ipc=host \
    -v ~/.cache/huggingface:/root/.cache/huggingface \
    -v /home/a100/vllm_3090/Qwen3.5-27B-AWQ-BF16-INT4:/models/Qwen3.5-27B-AWQ-BF16-INT4 \
    vllm/vllm-openai:nightly \
    /models/Qwen3.5-27B-AWQ-BF16-INT4 \
    --max-model-len 12000 \
    --reasoning-parser qwen3 \
    --enable-auto-tool-choice \
    --tool-call-parser qwen3_coder \
    --gpu-memory-utilization 0.95 \
    --enable-prefix-caching \
    --max-num-seqs 5 \
    --max-num-batched-tokens 2048 \
    --mamba-ssm-cache-dtype float16 \
    --mamba-cache-mode align \
    --mamba-block-size 64 \
    -cc '{"cudagraph_mode": "FULL_AND_PIECEWISE", "inductor_compile_config": {"benchmark_combo_kernel": false, "combo_kernels": false}}'
