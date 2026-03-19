#!/bin/bash
docker run -d --name sglang-bench --gpus all \
  -p 8000:8000 --ipc=host \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  -v /home/a100/vllm_3090/Qwen3.5-27B-GPTQ-Int4:/models/Qwen3.5-27B-GPTQ-Int4 \
  lmsysorg/sglang:latest \
  python -m sglang.launch_server \
  --model-path /models/Qwen3.5-27B-GPTQ-Int4 \
  --port 8000 \
  --host 0.0.0.0 \
  --tp-size 1 \
  --mem-fraction-static 0.8 \
  --context-length 16384 \
  --reasoning-parser qwen3 \
  --quantization moe_wna16
