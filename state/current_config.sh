docker run -d --name sglang-bench --gpus all \
    -p 8000:8000 --shm-size 32g --ipc=host \
    -e SGLANG_MAMBA_CONV_DTYPE=float16 \
    -v ~/.cache/huggingface:/root/.cache/huggingface \
    -v /mnt/bigdrive/jimmys_projects/vllm/sglang_patches/compressed_tensors_wNa16.py:/sgl-workspace/sglang/python/sglang/srt/layers/quantization/compressed_tensors/schemes/compressed_tensors_wNa16.py \
    lmsysorg/sglang:dev \
    python3 -m sglang.launch_server \
    --model-path cyankiwi/Qwen3.5-27B-AWQ-4bit \
    --host 0.0.0.0 --port 8000 \
    --context-length 12000 --mem-fraction-static 0.85 \
    --dtype float16 --mamba-ssm-dtype float16 --kv-cache-dtype bf16 \
    --reasoning-parser qwen3 --tool-call-parser qwen3_coder \
    --quantization compressed-tensors
