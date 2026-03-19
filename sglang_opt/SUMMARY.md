# SGLang Optimization Summary — 2026-03-20

## Model: Qwen3.5-27B-GPTQ-Int4
## Hardware: NVIDIA A100-SXM4-40GB (single GPU)
## Engine: SGLang v0.5.9 (lmsysorg/sglang:latest)

---

## Best Configuration (with RAG, 200 words)

```bash
docker run -d --name sglang-qwen --gpus all \
    -p 8000:30000 --ipc=host \
    -v /path/to/Qwen3.5-27B-GPTQ-Int4:/model \
    lmsysorg/sglang:latest \
    python -m sglang.launch_server \
        --model-path /model \
        --context-length 12000 \
        --max-running-requests 10 \
        --reasoning-parser qwen3 \
        --tool-call-parser qwen3_coder \
        --mem-fraction-static 0.91 \
        --mamba-ssm-dtype float16 \
        --mamba-scheduler-strategy extra_buffer \
        --page-size 128 \
        --mamba-track-interval 384 \
        --quantization moe_wna16 \
        --enable-torch-compile \
        --enable-piecewise-cuda-graph \
        --host 0.0.0.0 \
        --port 30000
```

## Results (5 concurrent users, RAG 200 words)

### 60s benchmark (typical):
| Metric | Avg | P50 | P95 | Max |
|--------|-----|-----|-----|-----|
| TTFT | ~400-500ms | ~350-500ms | ~616-850ms | ~777-1558ms |
| TPS | ~26-28 | ~25-27 | ~35-41 | ~43 |

### Best single runs:
- Best TTFT P95: **616ms** (interval=384, page=128)
- Best TPS: **30.2** (interval=256, page=128)
- Best max spike: **697ms** (interval=512, page=64)

---

## What Each Optimization Does

| Flag | Impact | Notes |
|------|--------|-------|
| `--mamba-scheduler-strategy extra_buffer` | **+48% TPS, -48% TTFT** | THE breakthrough. Enables overlap scheduling for GDN layers |
| `--page-size 128` | +2-3 TPS, better spike stability | Larger pages = better memory access patterns |
| `--mamba-track-interval 384` | Better P95 spikes | Controls GDN state checkpoint frequency |
| `--mamba-ssm-dtype float16` | Doubles mamba cache slots | No quality loss observed |
| `--quantization moe_wna16` | +1-2 TPS | Official Qwen recommendation for mixed quant |
| `--enable-torch-compile` | +2-3 TPS | JIT optimizes GDN kernels |
| `--enable-piecewise-cuda-graph` | +1-2 TPS | Better CUDA graph coverage for variable batch sizes |
| `--mem-fraction-static 0.91` | Sweet spot | 0.90 = less TPS, 0.92 = worse TTFT |

## What Didn't Work

| Approach | Result | Why |
|----------|--------|-----|
| NEXTN speculative | TPS 34.4 but TTFT 1365ms | MTP head adds inherent prefill overhead |
| FP8 model on A100 | Worse than GPTQ | A100 lacks FP8 tensor cores, uses Marlin fallback |
| AWQ model | Crash | Marlin alignment bug (size_n=48 not div by 64) |
| NGRAM speculative | Crash | NgramVerifyInput.topk bug |
| fp8 KV cache | Negligible | KV bandwidth is only 1-2% of weight reads |
| Nightly dev image | Similar perf | No significant improvement for our model |
| Dynamic chunking | Worse | Added overhead without benefit |
| CUDA IPC transport | Worse | Single GPU, doesn't help |
| Prefill delayer | Crash | Requires DP attention (multi-GPU only) |

## Fundamental Bottleneck

The GPTQ-Int4 quantization only quantizes MLP layers. The 48 GDN layers and 16 attention layers remain in bf16:
- **Effective weight reads: ~28 GB per decode step**
- A100 bandwidth: 2039 GB/s → theoretical max ~69 TPS/user at batch=5
- Observed: ~26-28 TPS/user = **~40% efficiency**
- At ~82% of realistic ceiling (~38 TPS/user accounting for overhead)

The path to 30+ TPS requires either:
1. A model where ALL layers are INT4 (cuts weights to ~14 GB)
2. An H100/H200 with FP8 tensor cores
3. Multiple GPUs (tensor parallelism)

## Total Attempts: ~45+
