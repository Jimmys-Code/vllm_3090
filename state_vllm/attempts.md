# ATTEMPT LOG

All configurations tested, with full results. Never repeat a config listed here.

---

## Attempt 0 — FAIL — 2026-03-02 ~21:00

**Config:** Baseline with max-model-len=12000 (server already running)

**Docker command:**
```bash
docker run --gpus all \
    -p 8000:8000 \
    --ipc=host \
    -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    -v ~/.cache/huggingface:/root/.cache/huggingface \
    vllm/vllm-openai:working \
    cyankiwi/Qwen3.5-27B-AWQ-4bit \
    --max-model-len 12000 \
    --reasoning-parser qwen3 \
    --enable-auto-tool-choice \
    --tool-call-parser qwen3_coder \
    --gpu-memory-utilization 0.91 \
    --kv-cache-dtype fp8 \
    --max-num-seqs 2 \
    --language-model-only \
    --enable-prefix-caching \
    --max-num-batched-tokens 1568 \
    -cc '{"inductor_compile_config": {"benchmark_combo_kernel": false, "combo_kernels": false}}'
```

**Results:**
| Metric | Single | Conc=2 | Target | Status |
|--------|--------|--------|--------|--------|
| VRAM | 21.34 GB | 21.34 GB | <20.5 GB | FAIL |
| TTFT | 1306-1318ms | 1319-2588ms | <300ms | FAIL |
| TPS | 40.4-40.7 | 20.5-40.4 | >30 | MIXED |

**Notes:**
- TPS is excellent at 40 tok/s single user
- TTFT is catastrophically bad at 1300ms — likely because max-num-batched-tokens=1568 chunks the ~7k system prompt into ~4.5 prefill passes
- VRAM 0.84 GB over target
- Concurrency hiccup: UserB_msg1 got 20.5 TPS while UserA was streaming
- Prefix caching may not be eliminating prefill cost on Mamba layers

---

## Attempt 1 — FAIL (unusable) — 2026-03-02 ~22:37

**Config changes:** gpu-memory-utilization 0.91→0.87, max-num-batched-tokens 1568→8192

**Results:** VRAM 20.09 GB (PASS) but KV cache only 1,568 tokens (0.25 GiB). Can't fit one 7k system prompt. Max concurrency 0.36x. Dead end — gpu-mem below ~0.90 starves KV cache.

---

## Attempt 2 — FAIL (crash) — 2026-03-02 ~23:29

**Config changes:** cpu-offload-gb=4, gpu-mem=0.91, max-num-batched-tokens 1568→8192

**Results:** CRASH — "Cannot re-initialize input batch when CPU weight offloading is enabled." cpu-offload-gb incompatible with this vLLM version for Qwen3.5. OFF THE TABLE.

---

## Attempt 3 — FAIL — 2026-03-02 ~23:38

**Config changes from baseline:** max-num-batched-tokens 1568→8192 (only change)

**Results:**
| Metric | Single | Conc=2 | Target | Status |
|--------|--------|--------|--------|--------|
| VRAM | 22.16 GB | 22.16 GB | <20.5 GB | FAIL |
| TTFT | 1320-1338ms | 1370-2656ms | <300ms | FAIL |
| TPS | 40.2-40.5 | 9.3-36.3 | >30 | FAIL |

KV cache: 9,408 tokens / 1.2 GiB. Max concurrency 1.71x. Prefix cache hit rate: 0%.

**Critical finding:** batched=8192 DID NOT improve TTFT vs 1568. TTFT still ~1300ms. Bottleneck is Mamba state recomputation, not chunked prefill. Concurrency TPS catastrophic at 9.3 — KV cache too small for 2 users.

---

## Attempt 4 — FAIL — 2026-03-02 ~23:42

**Config changes from baseline:** enforce-eager=True, max-num-batched-tokens=1568

**Results:**
| Metric | Single | Conc=2 | Target | Status |
|--------|--------|--------|--------|--------|
| VRAM | 23.42 GB | 23.42 GB | <20.5 GB | FAIL |
| TTFT | 1334-1340ms | 1344-2728ms | <300ms | FAIL |
| TPS | 16.8-16.9 | 10.5-16.9 | >30 | FAIL |

KV cache: 28,224 tokens / 3.47 GiB. Max concurrency 5.14x.

**Critical finding:** enforce-eager HALVED the TPS (40→16.8). CUDA graphs essential for speed. enforce-eager OFF THE TABLE.

---

## Attempt 5 — FAIL — 2026-03-02 ~23:48

**Config changes from baseline:** prefix caching DISABLED (--no-enable-prefix-caching)

**Results:**
| Metric | Single | Conc=2 | Target | Status |
|--------|--------|--------|--------|--------|
| VRAM | 21.34 GB | 21.34 GB | <20.5 GB | FAIL |
| TTFT | 6598-6637ms | 6672-13291ms | <300ms | FAIL |
| TPS | 40.1 | 4.1-40.2 | >30 | FAIL |

**MAJOR FINDING:** Without prefix caching, TTFT jumped from 1300ms to 6600ms! This proves prefix caching IS helping — it caches the attention KV for the system prompt, reducing TTFT by ~5300ms. The remaining 1300ms is the Mamba state recomputation which prefix caching cannot help with. Prefix caching MUST stay enabled.

---

## Attempt 6 — FAIL (unusable) — 2026-03-03 ~00:05

**Config changes from baseline:** gpu-memory-utilization 0.91→0.89

**Results:** KV cache only 0.85 GiB / 6,272 tokens (4 blocks). System prompt needs 5 blocks (~7k tokens). Max concurrency 1.21x. Can't fit one full request. Dead end — confirms gpu-mem < 0.90 is unusable.

---

## Attempt 7 — FAIL (PROGRESS!) — 2026-03-03 ~00:15

**Config changes from baseline:** added --mamba-ssm-cache-dtype float16

**Docker command:**
```bash
docker run -d --name vllm-bench --gpus all \
    -p 8000:8000 --ipc=host \
    -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    -v ~/.cache/huggingface:/root/.cache/huggingface \
    vllm/vllm-openai:working \
    cyankiwi/Qwen3.5-27B-AWQ-4bit \
    --max-model-len 12000 --reasoning-parser qwen3 \
    --enable-auto-tool-choice --tool-call-parser qwen3_coder \
    --gpu-memory-utilization 0.91 --kv-cache-dtype fp8 \
    --max-num-seqs 2 --language-model-only \
    --enable-prefix-caching --max-num-batched-tokens 1568 \
    --mamba-ssm-cache-dtype float16 \
    -cc '{"inductor_compile_config": {"benchmark_combo_kernel": false, "combo_kernels": false}}'
```

**Results:**
| Metric | Single | Conc=2 | Target | Status |
|--------|--------|--------|--------|--------|
| VRAM | 21.39 GB | 21.39 GB | <20.5 GB | FAIL |
| TTFT | 561-568ms | 601-1119ms | <300ms | FAIL |
| TPS | 39.3-39.8 | 16.6-35.5 | >30 | MIXED |

KV cache: 12,000 tokens / 1.47 GiB. Block size: 800 (down from 1568!). Max concurrency 2.86x.

**MAJOR PROGRESS:**
- Block size HALVED: 1568→800 thanks to float16 Mamba state
- KV blocks increased from 6 to 15 (12,000 tokens)
- TTFT improved from 1300ms→561ms (57% reduction!)
- Single user TPS unchanged at 39+ (quality appears ok with float16)
- Concurrent TPS still drops to 16.6 (needs investigation)
- VRAM unchanged at 21.39 GB (float16 state doesn't help VRAM)

**Next step:** Try --mamba-cache-mode align to actually cache Mamba states for prefix reuse, which could eliminate the remaining 561ms Mamba recomputation on cache-warm requests.

---

## Attempt 8 — FAIL — 2026-03-03 ~00:30

**Config changes from baseline:** --mamba-ssm-cache-dtype float16 + --mamba-cache-mode align

**Results:**
| Metric | Single | Conc=2 | Target | Status |
|--------|--------|--------|--------|--------|
| VRAM | 21.26 GB | 21.26 GB | <20.5 GB | FAIL |
| TTFT | 541-549ms | 578-1083ms | <300ms | FAIL |
| TPS | 41.0-41.4 | 17.0-37.3 | >30 | MIXED |

KV cache: 10,400 tokens / 1.32 GiB. Block size: 800. Max concurrency 2.57x.

**Notes:**
- mamba-cache-mode align uses slightly more memory (1.32 vs 1.47 GiB KV), reducing blocks from 15 to 13
- TTFT similar to Attempt 7 (~549 vs ~561ms) — align mode doesn't significantly help
- TPS slightly improved (41.0 vs 39.3) — maybe align mode reduces recomputation slightly
- VRAM slightly lower (21.26 vs 21.39)
- Concurrent TPS still drops heavily (17.0 worst)
- Prefix cache likely still not retaining blocks between requests

---

## Attempt 9 — SKIPPED (duplicate) — 2026-03-03 ~00:50

**Config changes from baseline:** --mamba-ssm-cache-dtype float16 + --mamba-cache-mode all

**Results:** Server started but logged: "Hybrid or mamba-based model detected without support for prefix caching with Mamba cache 'all' mode: falling back to 'align' mode." Config identical to Attempt 8. Skipped benchmark.

**Finding:** mamba-cache-mode "all" is NOT supported with prefix caching for hybrid models. Falls back to "align" automatically.

---

## Side Mission — try_these.txt — 2026-03-03 ~00:40

**Config 1:** gpu-mem=0.95, max-model-len=16096, max-num-seqs=1
**Result:** CRASHED — needs 22.35 GiB free, only 22.32 GiB available.

**Config 2 (modified to 0.91):** gpu-mem=0.91, max-model-len=14000, max-num-seqs=1, no prefix caching

| Metric | Single | Conc=2 | Target | Status |
|--------|--------|--------|--------|--------|
| VRAM | 21.45 GB | 21.45 GB | <20.5 GB | FAIL |
| TTFT | 6844-6913ms | 6914-16606ms | <300ms | FAIL |
| TPS | 39.4 | 39.0 | >30 | PASS |

KV cache: 10,976 tokens / 1.37 GiB. Max concurrency 2.33x.

**Notes:**
- No prefix caching = 6.9s TTFT (full recomputation every request)
- max-num-seqs=1 serializes requests, so concurrent TPS is fine (39.0) but TTFT stacks to 16.6s
- Saved to benchmark_results/try_these_results.md

---

## Attempt 10 — SKIPPED — 2026-03-03 ~01:00

**Config changes from Attempt 8:** Added max_cudagraph_capture_size=2 via -cc flag (reduce CUDA graph VRAM)
**Notes:** Context reset before benchmark could run. Superseded by nightly image testing.

---

## Attempt 11 — FAIL (CLOSE!) — 2026-03-03

**Config changes:** Switched to `vllm/vllm-openai:nightly` (v0.16.1rc1.dev48). Kept all Attempt 8 optimizations (mamba-ssm-cache-dtype float16, mamba-cache-mode align, fp8 KV, prefix caching). gpu-mem=0.90.

**Docker command:**
```bash
docker run -d --name vllm-bench --gpus all \
    -p 8000:8000 --ipc=host \
    -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    -v ~/.cache/huggingface:/root/.cache/huggingface \
    vllm/vllm-openai:nightly \
    cyankiwi/Qwen3.5-27B-AWQ-4bit \
    --max-model-len 12000 --reasoning-parser qwen3 \
    --enable-auto-tool-choice --tool-call-parser qwen3_coder \
    --gpu-memory-utilization 0.90 --kv-cache-dtype fp8 \
    --max-num-seqs 2 --language-model-only \
    --enable-prefix-caching --max-num-batched-tokens 1568 \
    --mamba-ssm-cache-dtype float16 --mamba-cache-mode align \
    -cc '{"inductor_compile_config": {"benchmark_combo_kernel": false, "combo_kernels": false}}'
```

**Results:**
| Metric | Single | Conc=2 | Target | Status |
|--------|--------|--------|--------|--------|
| VRAM | 20.95 GB | 20.95 GB | <20.5 GB | FAIL (+0.45) |
| TTFT | 582ms | 2057ms | <300ms | FAIL |
| TPS | 37.3-37.5 | 37.2-37.5 | >30 | PASS |

KV cache: 8,800 tokens / 1.09 GiB. Block size: 800. Max concurrency: 2.10x.

**KEY FINDINGS:**
- Nightly has MUCH better concurrent TPS: 37.2 vs 16.6 on working image!
- VRAM dropped from 21.3 to 20.95 (nightly is more efficient)
- TTFT 582ms single — Mamba recomputation bottleneck unchanged
- Concurrent TTFT up to 2057ms — prefill blocking under concurrency
- Warmup TTFT 47s (JIT compilation), then consistent 582ms

---


## Attempt 12 — CLOSE — 2026-03-03

**Config changes:** kv-cache-dtype auto (instead of fp8)

**Docker command:**
```bash
docker run -d --name vllm-bench --gpus all \
    -p 8000:8000 --ipc=host \
    -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    -v ~/.cache/huggingface:/root/.cache/huggingface \
    vllm/vllm-openai:nightly \
    cyankiwi/Qwen3.5-27B-AWQ-4bit \
    --max-model-len 12000 --reasoning-parser qwen3 \
    --enable-auto-tool-choice --tool-call-parser qwen3_coder \
    --gpu-memory-utilization 0.90 --kv-cache-dtype auto \
    --max-num-seqs 2 --language-model-only \
    --enable-prefix-caching --max-num-batched-tokens 1568 \
    --mamba-ssm-cache-dtype float16 --mamba-cache-mode align \
    -cc '{"inductor_compile_config": {"benchmark_combo_kernel": false, "combo_kernels": false}}'
```

**Results:**
| Metric | Single | Conc=2 | Target | Status |
|--------|--------|--------|--------|--------|
| VRAM | 20.62 GB | 20.62 GB | <20.5 GB | CLOSE (+0.12) |
| TTFT | 195-204ms | 240-400ms | <300ms | PASS single / FAIL conc |
| TPS | 40.4-40.8 | 24.8-39.2 | >30 | PASS single / FAIL conc |

KV cache: 4,400 tokens / 1.09 GiB. Max concurrency: 1.22x.

**KEY FINDINGS:**
- kv-cache-dtype auto uses bf16 for KV, not fp8 → fewer tokens per GB
- VRAM dropped from 20.95 to 20.62 GB (0.33 less!) — very close to 20.5 target
- Single user TTFT 195ms — PASSES 300ms target! (vs 582ms with fp8)
- Single user TPS 40.4 — PASSES
- Concurrent performance degrades badly: only 4,400 KV tokens, max concurrency 1.22x
- The KV cache is too tight for 2 users with 7k+ system prompts
- Prefix caching seems more effective with bf16 KV (195ms vs 582ms TTFT!)

---

## Attempt 13 — FAIL — 2026-03-03

**Config changes:** gpu-memory-utilization 0.92 + kv-cache-dtype auto

**Results:**
| Metric | Single | Conc=2 | Target | Status |
|--------|--------|--------|--------|--------|
| VRAM | 21.07 GB | 21.07 GB | <20.5 GB | FAIL (+0.57) |
| TTFT | 195-203ms | 317-399ms | <300ms | PASS single / FAIL conc |
| TPS | 40.4-40.6 | 24.5-36.8 | >30 | PASS single / FAIL conc |

KV cache: 6,000 tokens / 1.56 GiB. Max concurrency: 1.75x.

**Notes:** Higher gpu-mem gives more KV tokens (6000 vs 4400) but VRAM increases. Concurrent still struggles — 1.75x concurrency not enough for 2 full users with 7k system prompts. auto/bf16 KV gives great single-user TTFT but fundamentally can't support 2 concurrent users on a 24GB card.

---

## Attempt 14 — CLOSE — 2026-03-03

**Config changes:** fp8 KV + gpu-memory-utilization 0.88

**Results:**
| Metric | Single | Conc=2 | Target | Status |
|--------|--------|--------|--------|--------|
| VRAM | 20.46 GB | 20.46 GB | <20.5 GB | PASS! |
| TTFT | 545-554ms | 583-1091ms | <300ms | FAIL |
| TPS | 41.2-41.5 | 28.1-41.3 | >30 | PASS single / FAIL conc worst |

KV cache: 4,800 tokens / 0.62 GiB. Max concurrency: 1.19x.

**KEY FINDINGS:**
- VRAM PASSES at 20.46 GB! First VRAM pass with fp8 KV.
- But fp8 KV adds ~350ms TTFT overhead vs bf16 (545ms vs 195ms)
- Single TPS excellent (41.2+)
- Concurrent TPS drops to 28.1 worst case (KV too tight, 1.19x concurrency)
- Fundamental tension: bf16 KV = good TTFT / bad concurrency; fp8 KV = bad TTFT / good concurrency

---
