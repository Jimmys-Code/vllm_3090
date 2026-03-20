# SGLang + Qwen3.5-27B Setup Guide

How to set up the optimized SGLang server for Qwen3.5-27B on any machine with an NVIDIA GPU (40GB+ VRAM).

---

## Prerequisites

- NVIDIA GPU with 40GB+ VRAM (A100, H100, etc.)
- Docker with NVIDIA Container Toolkit (`nvidia-docker`)
- ~30 GB free disk space for the model

---

## Step 1: Download the Model

```bash
# Install huggingface_hub if needed
pip3 install huggingface_hub

# Download Qwen3.5-27B-AWQ-BF16-INT4 (26 GB, best for SGLang on A100)
HF_HUB_DISABLE_XET=1 python3 -c "
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id='cyankiwi/Qwen3.5-27B-AWQ-BF16-INT4',
    local_dir='./Qwen3.5-27B-AWQ-BF16-INT4',
    revision='main',
)
"
```

If the above fails with xet errors, try:
```bash
GIT_LFS_SKIP_SMUDGE=1 git clone https://huggingface.co/cyankiwi/Qwen3.5-27B-AWQ-BF16-INT4
cd Qwen3.5-27B-AWQ-BF16-INT4 && git lfs pull
```

---

## Step 2: Apply the Marlin Alignment Fix (PR #20370)

**This is required.** The AWQ model crashes on stock SGLang due to a weight name mapping bug (Marlin kernel gets layers it can't handle). PR #20370 fixes this by correcting the name mapping so those layers stay in bf16.

```bash
# Clone the fix branch (only need 1 file from it)
git clone --depth 1 --branch bug/qwen3-5-marlin-repack \
    https://github.com/blazingbhavneek/sglang.git /tmp/sglang-pr20370
```

This gives you the patched `qwen3_5.py` at:
```
/tmp/sglang-pr20370/python/sglang/srt/models/qwen3_5.py
```

**What the fix does:** Adds a `hf_to_sglang_mapper` to `Qwen3_5ForConditionalGeneration` that keeps weight names aligned with the quantization ignore rules. Without it, `in_proj_a` and `in_proj_b` layers (output dim 48, not divisible by Marlin's tile size of 64) get accidentally quantized and crash.

**When this becomes unnecessary:** Once PR #20370 is merged into SGLang and a new Docker image is released, you can skip this step entirely and just use `lmsysorg/sglang:latest`.

---

## Step 3: Pull the SGLang Docker Image

```bash
docker pull lmsysorg/sglang:latest
```

As of March 2026, `latest` points to v0.5.9 (Feb 24, 2026).

---

## Step 4: Start the Server

```bash
# Set paths (adjust to your setup)
MODEL_DIR=/path/to/Qwen3.5-27B-AWQ-BF16-INT4
PR_FIX=/tmp/sglang-pr20370/python/sglang/srt/models/qwen3_5.py

docker stop sglang-qwen 2>/dev/null; docker rm sglang-qwen 2>/dev/null

docker run -d --name sglang-qwen --gpus all \
    -p 8000:30000 --ipc=host \
    -v ${MODEL_DIR}:/model \
    -v ${PR_FIX}:/sgl-workspace/sglang/python/sglang/srt/models/qwen3_5.py:ro \
    lmsysorg/sglang:latest \
    python -m sglang.launch_server \
        --model-path /model \
        --context-length 12000 \
        --max-running-requests 6 \
        --reasoning-parser qwen3 \
        --tool-call-parser qwen3_coder \
        --mem-fraction-static 0.91 \
        --mamba-ssm-dtype float16 \
        --mamba-scheduler-strategy extra_buffer \
        --page-size 128 \
        --mamba-track-interval 384 \
        --enable-torch-compile \
        --enable-piecewise-cuda-graph \
        --host 0.0.0.0 \
        --port 30000
```

**The key `-v` mount** is what applies the PR fix:
```
-v ${PR_FIX}:/sgl-workspace/sglang/python/sglang/srt/models/qwen3_5.py:ro
```
This replaces the container's `qwen3_5.py` with the fixed version at runtime. The `:ro` means read-only.

---

## Step 5: Wait for Server Ready

The server takes ~5 minutes to start (model loading + JIT compilation + CUDA graph capture).

```bash
echo "Waiting for server..."
for i in $(seq 1 120); do
    curl -sf http://localhost:8000/health > /dev/null 2>&1 && echo "READY!" && break
    sleep 5
done
```

---

## Step 6: Test It

```bash
curl http://localhost:8000/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{
        "messages": [{"role": "user", "content": "Hello!"}],
        "max_tokens": 100,
        "temperature": 0.7,
        "stream": true,
        "chat_template_kwargs": {"enable_thinking": false}
    }'
```

**Important:** Always include `"chat_template_kwargs": {"enable_thinking": false}` to disable thinking mode.

---

## What Each Flag Does

| Flag | Purpose |
|------|---------|
| `--context-length 12000` | Max context window (tokens) |
| `--max-running-requests 6` | Limits concurrent requests (5 decode + 1 prefill) to prevent TTFT spikes |
| `--mem-fraction-static 0.91` | Sweet spot for A100 40GB — enough cache without OOM |
| `--mamba-ssm-dtype float16` | Halves GDN state memory — doubles cache slots |
| `--mamba-scheduler-strategy extra_buffer` | Enables overlap scheduling for GDN layers (**critical for TPS**) |
| `--page-size 128` | Larger KV cache pages — better memory access patterns |
| `--mamba-track-interval 384` | GDN state checkpoint frequency — balances TTFT spikes vs overhead |
| `--enable-torch-compile` | JIT optimizes GDN kernels (+2-3 TPS) |
| `--enable-piecewise-cuda-graph` | Better CUDA graph coverage for variable batch sizes |

---

## Expected Performance (A100-SXM4-40GB, 5 concurrent users, 200-word RAG)

| Metric | Typical Range |
|--------|---------------|
| TTFT avg | 430-560ms |
| TTFT P95 | 720-790ms |
| TTFT max | 760-1340ms |
| TPS avg | 28-32 |
| TPS min | 16-20 |
| VRAM | ~37 GB / 40 GB |

---

## Troubleshooting

**Server won't start / OOM:**
- Lower `--mem-fraction-static` to 0.88 or 0.85
- Remove `--enable-torch-compile` (saves ~1 GB during compilation)

**Marlin crash (size_n not divisible by 64):**
- You forgot to mount the PR fix. Check the `-v` mount for `qwen3_5.py`.

**Low TPS:**
- Make sure `--mamba-scheduler-strategy extra_buffer` is set (default `no_buffer` is much slower)
- Make sure `--page-size` is set (required for `extra_buffer`)

**High TTFT spikes:**
- `--max-running-requests 6` limits concurrent prefills
- Lower `--mamba-track-interval` for more frequent GDN checkpoints (trades TPS for stability)
