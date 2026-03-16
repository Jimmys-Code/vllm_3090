docker run -d --name sglang-bench --gpus all \
    -p 8000:8000 \
    --shm-size 32g \
    --ipc=host \
    -v ~/.cache/huggingface:/root/.cache/huggingface \
    lmsysorg/sglang:dev \
    python3 -m sglang.launch_server \
    --model-path cyankiwi/Qwen3.5-27B-AWQ-4bit \
    --host 0.0.0.0 \
    --port 8000 \
    --context-length 12000 \
    --mem-fraction-static 0.88 \
    --mamba-ssm-dtype bfloat16 \
    --kv-cache-dtype bf16 \
    --reasoning-parser qwen3 \
    --enable-auto-tool-choice \
    --tool-call-parser qwen3_coder \
    --quantization awq