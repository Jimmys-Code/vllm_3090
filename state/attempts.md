# SGLang Attempt Log

## Attempt 0 — FAIL — 2026-03-02

**Config changes:** Baseline SGLang config

**Docker command:**
```bash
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
    --tool-call-parser qwen3_coder
```

**Results:**
| Metric | Conc=1 | Conc=2 | Target | Status |
|--------|--------|--------|--------|--------|
| VRAM | N/A | N/A | <20.5 | FAIL |
| TTFT | N/A | N/A | <300ms | FAIL |
| TPS | N/A | N/A | >30 | FAIL |

**Notes:** Server crashed during weight loading. Marlin kernel repack fails with `size_n = 48 is not divisible by tile_n_size = 64`. The compressed-tensors AWQ quantization has linear layers with output dimensions not aligned to 64. Need to find a workaround or different kernel backend.

## Attempt 1 — FAIL — 2026-03-02

**Config changes:** Added `--disable-cuda-graph`

**Notes:** Same Marlin repack crash. The error is in weight loading (post-processing), not CUDA graph capture. `--disable-cuda-graph` doesn't help.

## Attempt 2 — FAIL — 2026-03-02

**Config changes:** Added `--model-impl transformers`

**Notes:** Fails with `ValueError: Cannot find model module. 'Qwen3_5ForConditionalGeneration' is not a registered model in the Transformers library`. Qwen3.5 isn't in HF transformers yet.

## Attempt 3 — FAIL — 2026-03-02

**Config changes:** Added `--quantization compressed-tensors` explicitly

**Notes:** Same Marlin repack crash. The compressed-tensors quantization always uses Marlin kernel for wNa16 scheme, no way around it with this model.

## Research Finding — 2026-03-02

The `cyankiwi/Qwen3.5-27B-AWQ-4bit` model is incompatible with SGLang's Marlin kernel due to layer dimensions. Alternative models to try:
1. `Qwen/Qwen3.5-27B-FP8` — Official FP8, ~14GB, avoids Marlin
2. `QuantTrio/Qwen3.5-27B-AWQ` — Different AWQ quant, may have compatible sizes
3. GGUF variants (unsloth, bartowski)

## Attempt 4 — WORKING (FAIL on targets) — 2026-03-03

**Config changes:**
- Patched `compressed_tensors_wNa16.py` with Marlin fallback (dequantize to fp16 for layers with size_n % 64 != 0)
- Set `SGLANG_MAMBA_CONV_DTYPE=float16` env var to fix conv_states dtype mismatch
- Modified model config.json: text_config.dtype=float16, mamba_ssm_dtype=float16
- mem-fraction-static=0.92, --dtype float16

**Docker command:**
```bash
docker run -d --name sglang-bench --gpus all \
    -p 8000:8000 --shm-size 32g --ipc=host \
    -e SGLANG_MAMBA_CONV_DTYPE=float16 \
    -v ~/.cache/huggingface:/root/.cache/huggingface \
    -v /path/to/sglang_patches/compressed_tensors_wNa16.py:/sgl-workspace/sglang/python/sglang/srt/layers/quantization/compressed_tensors/schemes/compressed_tensors_wNa16.py \
    lmsysorg/sglang:dev \
    python3 -m sglang.launch_server \
    --model-path cyankiwi/Qwen3.5-27B-AWQ-4bit \
    --host 0.0.0.0 --port 8000 \
    --context-length 12000 --mem-fraction-static 0.92 \
    --dtype float16 --mamba-ssm-dtype float16 --kv-cache-dtype bf16 \
    --reasoning-parser qwen3 --tool-call-parser qwen3_coder \
    --quantization compressed-tensors
```

**Results:**
| Metric | Single | Conc=2 | Target | Status |
|--------|--------|--------|--------|--------|
| VRAM | 23.20 GB | 23.20 GB | <20.5 GB | FAIL |
| TTFT | 1537-1543ms | 1481-3171ms | <300ms | FAIL |
| TPS | 40.1 | 27.7-36.1 | >30 | MIXED |

KV: 14,662 max tokens. 3 max running requests.

**CRITICAL ACHIEVEMENT:** Both SGLang bugs are now FIXED:
1. Marlin repack crash → patched with dequantized matmul fallback (17 layers affected, 6MB extra)
2. conv_states dtype mismatch → SGLANG_MAMBA_CONV_DTYPE=float16 env var
3. Model generates coherent output at 40+ TPS

**Remaining issues:**
- No prefix caching for Mamba state → TTFT 1.5s per request
- VRAM too high (23.2 GB) — need to reduce mem-fraction
- Concurrent TPS drops to 27.7

## Attempt 5 — FAIL — 2026-03-03

**Config changes:** mem-fraction-static=0.85

**Notes:** CUDA graph capture failed: `capture_bs=[0]`. Not enough memory for any batch size after KV allocation.

---

## Attempt 6 — FAIL — 2026-03-03

**Config changes:** mem-fraction-static=0.88, --disable-cuda-graph

**Results:**
| Metric | Single | Conc=2 | Target | Status |
|--------|--------|--------|--------|--------|
| VRAM | 21.83 GB | 21.83 GB | <20.5 GB | FAIL |
| TTFT | 97-99ms | 98-172ms | <300ms | PASS |
| TPS | N/A (1 tok) | N/A (1 tok) | >30 | FAIL |

max_total_num_tokens=7176, max_running_requests=1. System prompt (~7k tokens) consumes nearly all KV cache, leaving ~176 tokens for generation → only 1 token output. USELESS config.

**Notes:** disable-cuda-graph didn't save meaningful VRAM (21.83 vs ~22.7 at 0.92). Model only generates 1 token per response due to KV exhaustion.

---

## Attempt 7 — FAIL — 2026-03-03

**Config changes:** kv-cache-dtype fp8_e5m2 (instead of bf16), mem-fraction-static=0.90

**Results:**
| Metric | Single | Conc=2 | Target | Status |
|--------|--------|--------|--------|--------|
| VRAM | 22.72 GB | 22.72 GB | <20.5 GB | FAIL |
| TTFT | 1559-1564ms | 1493-2966ms | <300ms | FAIL |
| TPS | 40.1-40.3 | 5.1-36.0 | >30 | FAIL conc |

max_total_num_tokens=21843, max_running_requests=2. fp8 KV gives plenty of tokens but doesn't help TTFT (still 1.5s Mamba recomputation). Concurrent TPS drops to 5.1 — terrible.

**CONCLUSION: SGLang fundamentally unsuitable for this model.**
- No prefix caching for Mamba states → TTFT stuck at 1.5s
- Concurrent performance terrible (5.1 TPS)
- Higher VRAM than vLLM (22.72 vs 20.5-21)
- vLLM is clearly the better engine for Qwen3.5 hybrid Mamba/Transformer

---

## Attempt 8 — FAIL — 2026-03-03

**Config changes:** Fresh SGLang dev image (pulled 2026-03-03), mem-fraction-static=0.90, with Marlin patch + SGLANG_MAMBA_CONV_DTYPE=float16

**Docker command:**
```bash
docker run -d --name vllm-bench --gpus all \
    -p 8000:8000 --shm-size 32g --ipc=host \
    -e SGLANG_MAMBA_CONV_DTYPE=float16 \
    -v ~/.cache/huggingface:/root/.cache/huggingface \
    -v sglang_patches/compressed_tensors_wNa16.py:/sgl-workspace/sglang/python/sglang/srt/layers/quantization/compressed_tensors/schemes/compressed_tensors_wNa16.py \
    lmsysorg/sglang:dev \
    python3 -m sglang.launch_server \
    --model-path cyankiwi/Qwen3.5-27B-AWQ-4bit \
    --host 0.0.0.0 --port 8000 \
    --context-length 12000 --mem-fraction-static 0.90 \
    --dtype float16 --mamba-ssm-dtype float16 --kv-cache-dtype bf16 \
    --reasoning-parser qwen3 --tool-call-parser qwen3_coder \
    --quantization compressed-tensors
```

**Results:**
| Metric | Single | 2-Phone | Mixed-Phone | Mixed-Helper | Target |
|--------|--------|---------|-------------|-------------|--------|
| VRAM | 22.75 GB | 22.75 GB | 22.75 GB | — | <20.5 |
| TTFT | 1489ms | 4260ms | 13960ms | 13398ms | <300/<400 |
| TPS | 40.7 | 40.6 | 40.6 | 41.1 | >30/>20 |

**Notes:**
- NEW: SGLang now has GDN kernel support (linear_attn_backend=triton) and hybrid linear attention
- NEW: CUDA graph capture works (bs=[1])
- max_running_requests=1, KV cache 7824 tokens, max_mamba_cache_size=4
- TTFT still 1.5s single (no Mamba prefix caching)
- Concurrent: requests serialize, TTFT explodes to 4s+ (2-phone) and 13-14s (mixed 2+2)
- TPS is EXCELLENT (40.7 consistently) — better than vLLM concurrent
- Output quality questionable: repetitive loops in creative writing prompt
- STILL fundamentally blocked by no Mamba prefix caching → 1.5s minimum TTFT per request

---
