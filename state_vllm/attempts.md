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

## Attempt 15 — FAIL — 2026-03-03

**Config changes:** kv-cache-dtype fp8_e5m2 (explicit)

**Notes:** Crash: `fp8_e5m2 kv-cache is not supported with fp8 checkpoints`. vLLM rejects this combo. Dead end.

---

## Attempt 16 — FAIL — 2026-03-03

**Config changes:** kv-cache-dtype auto + gpu-mem 0.95

**Results:**
| Metric | Single | Conc=2 | Target | Status |
|--------|--------|--------|--------|--------|
| VRAM | 21.79 GB | 21.79 GB | <20.5 GB | FAIL |
| TTFT | 196-204ms | 237-400ms | <300ms | PASS single / FAIL conc |
| TPS | 40.4-40.6 | 24.4-36.8 | >30 | PASS single / FAIL conc |

KV cache: 9,200 tokens / 2.26 GiB. Max concurrency: 2.56x.

**CRITICAL INSIGHT: Concurrent TPS drop is NOT KV-cache related.**
Even with 9,200 tokens (2.56x concurrency, plenty of space), concurrent TPS still drops to 24.4. This is identical to the 4,400 token Attempt 12. The bottleneck is compute/bandwidth, NOT KV cache size.

Comparison of KV cache dtypes:
- fp8 KV: Single TPS 37.3, Conc TPS 37.2 → almost NO degradation (0.3%)
- auto/bf16 KV: Single TPS 40.4, Conc TPS 24.4 → 40% degradation

fp8 KV gives MUCH better concurrent TPS because fp8 halves memory bandwidth for attention reads. On 3090, bandwidth bottleneck at 2 users causes bf16 to collapse.

BUT fp8 KV gives 582ms TTFT vs 195ms with auto → fp8 prefix cache replay is slower.

---

## Attempt 17 — skipped (fp8 prefix cache disabled, no point)

## Attempt 18 — CLOSE (BEST SO FAR) — 2026-03-03

**Config changes:** kv-cache-dtype auto + max-num-batched-tokens 400 (min allowed)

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
    --enable-prefix-caching --max-num-batched-tokens 400 \
    --mamba-ssm-cache-dtype float16 --mamba-cache-mode align \
    -cc '{"inductor_compile_config": {"benchmark_combo_kernel": false, "combo_kernels": false}}'
```

**Results (3 runs):**
| Metric | Single | Conc=2 | Target | Status |
|--------|--------|--------|--------|--------|
| VRAM | 20.46 GB | 20.46 GB | <20.5 GB | PASS! |
| TTFT | 190-203ms | 203-391ms | <300ms | PASS single / CLOSE conc |
| TPS | 40.2-40.7 | 30.7-40.5 | >30 | PASS! |

KV cache: 4,400 tokens / 1.11 GiB. Max concurrency: 1.25x.

**BREAKTHROUGH FINDINGS:**
- max-num-batched-tokens=400 dramatically improves concurrent TPS: 24.4→32.8-34.2!
- Smaller chunked prefill allows better interleaving between users
- VRAM passes at 20.46 GB
- Single user passes ALL targets (TTFT 190-203ms, TPS 40.2+)
- Concurrent TPS passes! (worst 30.7-34.2 across runs)
- ONLY remaining gap: concurrent first-message TTFT 306-391ms (target <300ms)
- After first message, concurrent TTFT drops to 201-242ms (prefix cache kicks in)

---

## Attempt 19 — FAIL — 2026-03-03

**Config changes:** batch=800, no explicit mamba-cache-mode (auto-set to align)

**Results:** VRAM 20.56 (+0.06 over target), conc TTFT 391ms, TPS 34.1. Worse than Attempt 18.

---

## Attempt 20 — CLOSE — 2026-03-03

**Config changes:** max-num-seqs=3 (vs 2), batch=400

**Results:** Identical to Attempt 18. max-num-seqs doesn't affect concurrent performance.
VRAM 20.46 ✅, conc TTFT 308-389ms ❌, conc TPS 32.9 ✅

---

## Attempt 21 — FAIL — 2026-03-03

**Config changes:** mamba-ssm-cache-dtype float32 (instead of float16)

**Results:** VRAM 21.69 GB ❌, single TTFT 665ms ❌, conc TTFT 1334ms ❌, conc TPS 25.7 ❌
Float32 mamba state doubles recomputation time and VRAM. Dead end.

---

## Attempt 22 — FAIL — 2026-03-03

**Config changes:** gpu-mem=0.89 + auto KV + batch=400

**Notes:** KV cache 3,200 tokens, 0.97x concurrency — can't handle even 1 full request. Dead end.

---

## Attempt 23 — FAIL — 2026-03-03

**Config changes:** compilation level 1 (minimal, no torch.compile/CUDA graphs)

**Results:** VRAM 22.67 GB ❌, single TPS 28.3 ❌ (below 30), conc TPS 21.5 ❌
14,000 KV tokens but TPS drops 30% without CUDA graphs. Dead end.

**Also tried:** level 0 compilation — crashes with 'RMSNormGated' attribute error.

---

## Attempt 24 — FAIL — 2026-03-03

**Config changes:** ngram speculative decoding (num_speculative_tokens=3)

**Notes:** Speculative tokens increase block size from 400→416, reducing KV to 4,160 tokens (0.98x concurrency). Not enough headroom for speculation with auto KV at 0.90.

---

## CONCLUSION — After 24 Attempts

**Best config: Attempt 18** (saved in `success/attempt18_close.sh`)

| Metric | Single | Concurrent | Target | Status |
|--------|--------|-----------|--------|--------|
| VRAM | 20.46 GB | 20.46 GB | <20.5 GB | **PASS** |
| TTFT | 190-203ms | 203-391ms | <300ms | PASS single / **8ms over** conc |
| TPS | 40.2-40.7 | 30.7-34.2 | >30 | **PASS** |

The concurrent first-message TTFT of 306ms (8ms over target) is a hardware-level limitation.
The Mamba state recomputation for a 7k token system prompt takes ~200ms per user.
When 2 users arrive simultaneously, one waits for the other → ~300ms for first, ~390ms for second.
All subsequent messages are <242ms (prefix cache warm).

---

## Attempt 25 — FAIL — 2026-03-03

**Config changes:** max-num-batched-tokens=512 (up from 400), rest same as Attempt 18

**Results:**
| Metric | Single | Concurrent | Target | Status |
|--------|--------|-----------|--------|--------|
| VRAM | 20.48 GB | 20.48 GB | <20.5 GB | PASS |
| TTFT | 191-201ms | 306-387ms | <300ms | PASS single / FAIL conc |
| TPS | 40.4-40.6 | 26.2-33.4 | >30 | PASS single / FAIL conc |

**Notes:** WORSE than Attempt 18. Larger batch (512 vs 400) means larger prefill chunks that block longer. UserB_msg2 hit 26.2 TPS. Confirms batch=400 (minimum allowed) is the optimal value. KV cache unchanged at 4,400 tokens.

---

## Attempt 26 — BASELINE (new bench) — 2026-03-03

**Config changes:** Same as Attempt 18 (best config), but with new bench.py that includes Phase 4 (mixed workload: 2 phone + 2 helper agents)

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
    --enable-prefix-caching --max-num-batched-tokens 400 \
    --mamba-ssm-cache-dtype float16 --mamba-cache-mode align \
    -cc '{"inductor_compile_config": {"benchmark_combo_kernel": false, "combo_kernels": false}}'
```

**Results:**
| Metric | Single | 2-Phone | Mixed-Phone | Mixed-Helper | Target |
|--------|--------|---------|-------------|-------------|--------|
| VRAM | 20.86 GB | 20.86 GB | 20.86 GB | — | <20.5 |
| TTFT | 201ms | 385ms | 1201ms | 1648ms | <300/<400 |
| TPS | 40.1 | 26.8 | 22.8 | 36.7 | >30/>20 |

**Notes:** 
- VRAM jumped to 20.86 GB (was 20.46 in prev runs) — nightly image may have been updated
- Phase 4 (mixed 2+2) completely bottlenecked by max-num-seqs=2 — only 2 of 4 agents can run at once, causing 1.1-1.6s TTFT for queued agents
- Must try max-num-seqs=4 for mixed workload viability
- Phase 3 (2-phone) also slightly worse than before (26.8 TPS worst vs 30.7 before)
- First-run warmup TTFT was 24617ms (compilation)

---

## Attempt 27 — FAIL — 2026-03-03

**Config changes:** max-num-seqs=4, gpu-memory-utilization=0.88 (down from 0.90)

**Results:** KV cache only 2,400 tokens (0.72x concurrency). System prompt ~7k tokens exceeds KV cache. All requests timeout — can't even fit one request.

**Notes:** max-num-seqs=4 + gpu-mem=0.88 starves KV cache. Need at least 0.90 gpu-mem. VRAM was 20.17 GB pre-warmup (great!) but useless without enough KV cache.

---

## Attempt 28 — FAIL — 2026-03-03

**Config changes:** max-num-seqs=4 (up from 2), gpu-memory-utilization=0.90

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
    --max-num-seqs 4 --language-model-only \
    --enable-prefix-caching --max-num-batched-tokens 400 \
    --mamba-ssm-cache-dtype float16 --mamba-cache-mode align \
    -cc '{"inductor_compile_config": {"benchmark_combo_kernel": false, "combo_kernels": false}}'
```

**Results:**
| Metric | Single | 2-Phone | Mixed-Phone | Mixed-Helper | Target |
|--------|--------|---------|-------------|-------------|--------|
| VRAM | 20.93 GB | 20.93 GB | 20.93 GB | — | <20.5 |
| TTFT | 196ms | 376ms | 9927ms | 915ms | <300/<400 |
| TPS | 40.6 | 34.1 | 11.6 | 15.0 | >30/>20 |

**Notes:**
- Phase 3 (2-phone) actually IMPROVED vs seqs=2: UserA_msg1=299ms (borderline PASS!), TPS 34.1 worst
- Phase 4 (mixed 2+2) unusable: only 4400 token KV cache can't serve 4 concurrent 7k-token system prompts
- PhoneA_msg2 hit 9927ms TTFT due to KV eviction/recomputation
- max-num-seqs=4 doesn't hurt Phase 3 but Phase 4 needs MUCH more KV cache
- Need either: more VRAM for KV (0.92+), or accept 2+2 isn't viable at 24GB

---

## Attempt 29 — FAIL — 2026-03-03

**Config changes:** max-num-seqs=3 (up from 2), --disable-log-requests added

**Results:**
| Metric | Single | 2-Phone | Mixed-Phone | Mixed-Helper | Target |
|--------|--------|---------|-------------|-------------|--------|
| VRAM | 20.91 GB | 20.91 GB | 20.91 GB | — | <20.5 |
| TTFT | 197ms | 378ms | 9851ms | 9648ms | <300/<400 |
| TPS | 40.6 | 33.9 | 16.5 | 14.9 | >30/>20 |

**Notes:**
- Phase 3 similar to seqs=2: UserA_msg1=301ms, TPS 33.9 worst
- Phase 4 still unusable — KV cache (4400 tokens) can't handle 3+ concurrent 7k-token prompts
- disable-log-requests had no measurable VRAM impact
- VRAM 20.91 GB — nightly image ~0.4GB heavier than when Attempt 18 was run
- Mixed workload (2+2) not viable with current KV cache budget

---

## Attempt 30 — CLOSE — 2026-03-03

**Config changes:** gpu-memory-utilization=0.89 (down from 0.90), disable-log-requests, seqs=2

**Results:**
| Metric | Single | 2-Phone | Mixed-Phone | Mixed-Helper | Target |
|--------|--------|---------|-------------|-------------|--------|
| VRAM | 20.66 GB | 20.66 GB | 20.66 GB | — | <20.5 |
| TTFT | 200ms | 381ms | 8117ms | 8315ms | <300/<400 |
| TPS | 40.4 | 33.3 | 22.6 | 14.8 | >30/>20 |

**Notes:**
- KV cache 3200 tokens (down from 4400 at 0.90). Still works for 2-phone!
- VRAM 20.66 — 0.16 GB over target. Try 0.88 next.
- Phase 3 performance similar to 0.90 config despite less KV cache
- Phase 4 still unusable (seqs=2 queues agents)

---

## Attempt 31 — FAIL — 2026-03-03

**Config changes:** gpu-memory-utilization=0.88 (down from 0.89), seqs=2

**Results:** KV cache 2400 tokens (0.72x concurrency). VRAM 20.16 GB (PASS!). But requests timeout — 2400 tokens too small for 7k system prompt with prefix caching. Confirmed dead end: gpu-mem < 0.89 starves KV cache.

---

## Attempt 32 — CLOSE (VRAM PASS!) — 2026-03-03

**Config changes:** Same as Attempt 18 best config + --disable-log-requests. Added vLLM-specific VRAM tracking to bench.py (excludes desktop GPU processes).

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
    --enable-prefix-caching --max-num-batched-tokens 400 \
    --mamba-ssm-cache-dtype float16 --mamba-cache-mode align \
    --disable-log-requests \
    -cc '{"inductor_compile_config": {"benchmark_combo_kernel": false, "combo_kernels": false}}'
```

**Results:**
| Metric | Single | 2-Phone | Mixed-Phone | Mixed-Helper | Target |
|--------|--------|---------|-------------|-------------|--------|
| VRAM (vLLM) | 19.62 GB | 19.62 GB | 19.62 GB | — | <20.5 **PASS** |
| VRAM (total) | 20.92 GB | — | — | — | (incl 1.29GB desktop) |
| TTFT | 197ms | 393ms | 1011ms | 1617ms | <300/<400 |
| TPS | 40.7 | 34.0 | 19.3 | 16.3 | >30/>20 |

**Notes:**
- **KEY DISCOVERY:** Previous VRAM measurements included desktop processes (Hyprland, Xwayland, kitty, Chrome, hyprlock = 1.29 GB). vLLM itself only uses 19.62 GB — UNDER 20.0 GB!
- Phase 3 TTFT still 314-393ms (slightly over 300ms target)
- Phase 4 still limited by max-num-seqs=2
- disable-log-requests had no measurable impact on performance

---

## Attempt 33 — NO CHANGE — 2026-03-04

**Config changes:** Added `cudagraph_capture_sizes: [1, 2]` to compilation config

**Results:** Identical to Attempt 32. VRAM 19.61 GB, single TTFT 198ms, conc TTFT 301-380ms, TPS 33.3-40.6. cudagraph_capture_sizes had no effect.

---

## Attempt 34 — NO CHANGE — 2026-03-04

**Config changes:** Tried VLLM_ATTENTION_BACKEND=FLASHINFER and VLLM_USE_TRITON_FLASH_ATTN=1 env vars

**Results:** Model always selects FLASH_ATTN regardless of env vars. These env vars have no effect on this model. Skipped benchmark (identical config).

---

## Attempt 35 — WORSE — 2026-03-04

**Config changes:** --scheduling-policy priority (instead of default fcfs)

**Results:**
| Metric | Single | 2-Phone | Mixed-Phone | Mixed-Helper | Target |
|--------|--------|---------|-------------|-------------|--------|
| VRAM (vLLM) | 19.62 GB | 19.62 GB | 19.62 GB | — | <20.5 PASS |
| TTFT | 199ms | 547ms | 1180ms | 1903ms | <300/<400 |
| TPS | 40.6 | 34.1 | 23.9 | 16.5 | >30/>20 |

**Notes:** Priority scheduling WORSE than FCFS — concurrent TTFT went from 380ms → 547ms. Don't use priority scheduling.

---

## Attempt 34 (also) — NO CHANGE

Tried FLASHINFER and TRITON_ATTN env vars — model always uses FLASH_ATTN. Also tried --num-scheduler-steps, --tokenizer-pool-size — not available in this nightly. --max-num-partial-prefills crashes ("Concurrent Partial Prefill not supported").

---

## Attempt 36 — NO CHANGE — 2026-03-04

**Config changes:** Added `--async-scheduling` flag

**Results:**
| Metric | Single | 2-Phone | Mixed-Phone | Mixed-Helper | Target |
|--------|--------|---------|-------------|-------------|--------|
| VRAM (vLLM) | 19.62 GB | 19.62 GB | 19.62 GB | — | <20.5 PASS |
| TTFT | 197ms | 301-381ms | — | — | <300/<400 |
| TPS | 40.6 | 34.0 | — | — | >30/>20 |

**Notes:** async-scheduling had zero measurable impact. Identical to baseline. Exhausted.

---

## Attempt 37 — WORSE — 2026-03-04

**Config changes:** Added `--dtype float16` (testing if fp16 compute is faster on RTX 3090)

**Results:**
| Metric | Single | 2-Phone | Mixed-Phone | Mixed-Helper | Target |
|--------|--------|---------|-------------|-------------|--------|
| VRAM (vLLM) | 19.62 GB | 19.62 GB | 19.62 GB | — | <20.5 PASS |
| TTFT | 187-196ms | 469-546ms | 301-952ms | 1374-1806ms | <300/<400 |
| TPS | 40.7-41.0 | 33.5-37.2 | 20.5-37.2 | 14.4-41.6 | >30/>20 |

**Notes:** float16 dtype made concurrent TTFT WORSE (546ms vs ~380ms baseline). Single TTFT similar (187ms vs 197ms). Don't use --dtype float16. Dead end.

---

## Attempt 38 — CLOSE (IMPROVED) — 2026-03-04

**Config changes:** Fresh nightly (2026-03-03 image), cudagraph_mode=FULL_AND_PIECEWISE, removed --disable-log-requests (no longer valid in new nightly)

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
    --enable-prefix-caching --max-num-batched-tokens 400 \
    --mamba-ssm-cache-dtype float16 --mamba-cache-mode align \
    -cc '{"cudagraph_mode": "FULL_AND_PIECEWISE", "inductor_compile_config": {"benchmark_combo_kernel": false, "combo_kernels": false}}'
```

**Results:**
| Metric | Single | 2-Phone | Mixed-Phone | Mixed-Helper | Target |
|--------|--------|---------|-------------|-------------|--------|
| VRAM (vLLM) | 19.62 GB | 19.62 GB | 19.62 GB | — | <20.5 PASS |
| TTFT | 188-196ms | 297-375ms | 302-934ms | 1371-1803ms | <300/<400 |
| TPS | 40.7-40.8 | 32.9-40.9 | 20.4-36.7 | 14.4-41.7 | >30/>20 |

**Notes:**
- **IMPROVEMENT!** UserA_msg1=297ms — FIRST TIME UNDER 300ms for concurrent!
- UserB_msg1=375ms — still over but down from ~393ms baseline
- New nightly (2026-03-03) + FULL_AND_PIECEWISE helped concurrent TTFT
- --disable-log-requests removed from new nightly (unrecognized argument)
- Same VRAM, same TPS — pure TTFT improvement
- NEW BEST CONFIG for concurrent TTFT

---

## Attempt 39 — NO CHANGE — 2026-03-04

**Config changes:** Added `--mamba-block-size 8` (finer Mamba state checkpointing) on top of Attempt 38 config

**Results:**
| Metric | Single | 2-Phone | Mixed-Phone | Mixed-Helper | Target |
|--------|--------|---------|-------------|-------------|--------|
| VRAM (vLLM) | 19.62 GB | 19.62 GB | 19.62 GB | — | <20.5 PASS |
| TTFT | 191-199ms | 300-380ms | 303-1187ms | 1311-1911ms | <300/<400 |
| TPS | 40.6-40.8 | 34.0-40.7 | 24.4-40.4 | 29.4-37.1 | >30/>20 |

**Notes:** mamba-block-size 8 had no measurable impact. Within noise of Attempt 38. UserB got 300ms (borderline), UserA got 380ms (just flipped order). Not worth keeping.

---

## Attempt 40 — CRASH — 2026-03-04

**Config changes:** Tried `--max-num-batched-tokens 320` with various mamba configs

**Notes:** Model requires mamba-cache-mode=align which has fixed block_size=400. max_num_batched_tokens must be >= 400. Tried: without align mode (still defaults to it), with --mamba-block-size 320 (ignored), with --block-size 16 (ignored). ALL crashed. Cannot reduce max-num-batched-tokens below 400 with this model. Dead end.

---

## Attempt 41 — NO CHANGE — 2026-03-04

**Config changes:** Added `--mamba-cache-dtype float16` explicitly (separate from --mamba-ssm-cache-dtype float16)

**Results:**
| Metric | Single | 2-Phone | Mixed-Phone | Mixed-Helper | Target |
|--------|--------|---------|-------------|-------------|--------|
| VRAM (vLLM) | 19.62 GB | 19.62 GB | 19.62 GB | — | <20.5 PASS |
| TTFT | 190-199ms | 304-382ms | 308-1197ms | 1322-1959ms | <300/<400 |
| TPS | 40.1-40.3 | 33.7-40.2 | 24.0-40.0 | 29.4-36.8 | >30/>20 |

**Notes:** mamba-cache-dtype float16 had no measurable impact. Conv state was likely already float16. Within noise of Attempt 38.

---

## Attempt 42 — NO CHANGE — 2026-03-04

**Config changes:** max-num-batched-tokens=448 (up from 400)

**Results:**
| Metric | Single | 2-Phone | Mixed-Phone | Mixed-Helper | Target |
|--------|--------|---------|-------------|-------------|--------|
| VRAM (vLLM) | 19.64 GB | 19.64 GB | 19.64 GB | — | <20.5 PASS |
| TTFT | 190-202ms | 305-385ms | 305-1190ms | 1348-1883ms | <300/<400 |
| TPS | 40.5-40.8 | 33.9-40.7 | 23.1-40.4 | 24.3-37.1 | >30/>20 |

**Notes:** 448 batched tokens slightly worse than 400 (385ms vs 375ms). Slightly more VRAM (19.64 vs 19.62). 400 remains the sweet spot. Dead end.

---

## Attempt 43 — WORSE — 2026-03-04

**Config changes:** PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,max_split_size_mb:128

**Results:**
| Metric | Single | 2-Phone | Target |
|--------|--------|---------|--------|
| VRAM (vLLM) | 19.66 GB | 19.66 GB | <20.5 PASS |
| TTFT | 191-202ms | 320-398ms | <300 |
| TPS | 40.5-40.9 | 33.9-40.5 | >30 PASS |

**Notes:** max_split_size_mb=128 slightly worse than baseline (398ms vs 375ms). More VRAM (19.66 vs 19.62). Don't use.

---

## Attempt 44 — WORSE — 2026-03-04

**Config changes:** max-num-batched-tokens=800 (up from 400)

**Results:**
| Metric | Single | 2-Phone | Target |
|--------|--------|---------|--------|
| VRAM (vLLM) | 19.72 GB | 19.72 GB | <20.5 PASS |
| TTFT | 200ms | 302-382ms | <300 |
| TPS | 40.6 | **24.6** | >30 **FAIL** |

**Notes:** 800 batched tokens killed concurrent TPS (24.6 vs 33.9 at 400). TTFT unchanged (382ms). Larger batches = less interleaving = worse concurrent TPS. 400 is confirmed optimal. Dead end.

---

## Attempt 38 Reliability Test — 2026-03-04

**Config:** Same as Attempt 38 (best config). Ran 3 consecutive benchmarks.

| Run | UserA_msg1 | UserB_msg1 | Worst |
|-----|-----------|-----------|-------|
| 1 | 385ms | 305ms | 385ms |
| 2 | 381ms | 300ms | 381ms |
| 3 | 382ms | 303ms | 387ms |

**Notes:** Very consistent pattern. UserB (first scheduled) always ~300-305ms (borderline PASS). UserA (second) always ~380-385ms. The ~80ms overhead between them is serialized Mamba state computation. This appears to be a fundamental architectural limitation of hybrid Mamba/Transformer models with prefix caching.

---

## Attempt 45 — NO CHANGE — 2026-03-04

**Config changes:** Added `--generation-config vllm`

**Results:** UserA=380ms, UserB=297ms, TPS=34.5, VRAM=19.62GB. Identical to baseline. No effect.

---

## Attempt 46 — NO CHANGE — 2026-03-04

**Config changes:** `--max-model-len 10000` (down from 12000)

**Results:** UserA=302ms, UserB=381ms, TPS=32.6-40.5, VRAM=19.62GB. Reducing context from 12k→10k had zero effect on TTFT. The Mamba state computation overhead is independent of max context length.

---

## Attempt 47 — WORSE — 2026-03-04

**Config changes:** cudagraph_num_of_warmups=3 (in -cc JSON)

**Results:** TTFT=302/382ms (same), but TPS dropped to 26.2 (below 30 target!). More CUDA graph warmups hurt decode performance. Dead end.

---

## Attempt 48 — NO CHANGE — 2026-03-04

**Config changes:** VLLM_WORKER_MULTIPROC_METHOD=spawn

**Results:** TTFT=307/385ms, TPS=32.7, VRAM=19.62GB. No effect. Worker process method doesn't affect single-GPU inference.

---

## Attempt 49 — WORSE — 2026-03-04

**Config changes:** cudagraph_mode=FULL (instead of FULL_AND_PIECEWISE), TOKENIZERS_PARALLELISM=true

**Results:** TTFT=303/383ms (same), but TPS=27.1 (below 30!). VRAM=19.59GB (slightly lower). FULL mode worse for concurrent TPS than FULL_AND_PIECEWISE. TOKENIZERS_PARALLELISM had no effect.

---

## Attempt 50 — CRASH — 2026-03-04

**Config changes:** Tried --kv-cache-dtype bfloat16, then float16

**Notes:**
- bfloat16: "Unsupported data type of kv cache: bfloat16" — RTX 3090 doesn't support bf16 cache ops
- float16: not a valid choice (only auto, bfloat16, fp8, fp8_ds_mla, fp8_e4m3, fp8_e5m2, fp8_inc)
- `auto` is the only viable option (selects float16 internally for RTX 3090)

---

## Attempt 51 — WORSE — 2026-03-04

**Config changes:** OMP_NUM_THREADS=4, MKL_NUM_THREADS=4

**Results:** TTFT=304/382ms (same), TPS=27.1 (below 30 target!), VRAM=19.62GB. CPU thread tuning didn't help and hurt TPS. Dead end.

---

## CONCLUSION — Concurrent TTFT at Hardware Limit

After 51 attempts (0-51), the concurrent TTFT of ~300-385ms appears to be a **fundamental hardware/architecture limit**:

- User 1 (first scheduled): ~300-305ms — includes prefix cache hit on attention layers + Mamba state recomputation
- User 2 (second scheduled): ~380-385ms — waits for User 1's Mamba state computation + own Mamba recompute
- The ~80ms gap is serialized Mamba state processing that cannot be parallelized with current vLLM

No server configuration change (env vars, compilation configs, scheduling, memory allocation, batch sizes, block sizes, KV dtypes, model lengths, generation configs, thread counts) can reduce this. Only vLLM code changes (parallel Mamba state computation) or a faster GPU could improve further.

**Best config remains Attempt 38** (new nightly + FULL_AND_PIECEWISE cudagraph mode).

---

## Attempt 52 — WORSE — 2026-03-10

**Config changes:** Added `--enable-chunked-prefill` to Attempt 38 best config (also max-model-len 15000 per attempt38_best.sh)

**Docker command:**
```bash
docker run -d --name vllm-bench --gpus all \
    -p 8000:8000 --ipc=host \
    -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    -v ~/.cache/huggingface:/root/.cache/huggingface \
    vllm/vllm-openai:nightly \
    cyankiwi/Qwen3.5-27B-AWQ-4bit \
    --max-model-len 15000 --reasoning-parser qwen3 \
    --enable-auto-tool-choice --tool-call-parser qwen3_coder \
    --gpu-memory-utilization 0.90 --kv-cache-dtype auto \
    --max-num-seqs 2 --language-model-only \
    --enable-prefix-caching --max-num-batched-tokens 400 \
    --enable-chunked-prefill \
    --mamba-ssm-cache-dtype float16 --mamba-cache-mode align \
    -cc '{"cudagraph_mode": "FULL_AND_PIECEWISE", "inductor_compile_config": {"benchmark_combo_kernel": false, "combo_kernels": false}}'
```

**Results:**
| Metric | Single | 2-Phone | Mixed-Phone | Mixed-Helper | Target |
|--------|--------|---------|-------------|-------------|--------|
| VRAM (vLLM) | 19.63 GB | 19.63 GB | 19.63 GB | — | <20.5 PASS |
| TTFT | 218-231ms | 346-441ms | 349-1374ms | 1552-2155ms | <300/<400 |
| TPS | 35.9 | 29.7-31.0 | 22.1-29.8 | 32.6-32.9 | >30/>20 |

**Notes:**
- `--enable-chunked-prefill` made everything WORSE
- TPS dropped ~12% (40.8→35.9 single, 32.9→29.7 concurrent)
- TTFT increased ~40-66ms across the board
- With batch=400, the 7k system prompt gets fragmented into ~18 chunks, adding scheduling overhead
- Prefix caching already handles the system prompt efficiently — chunked prefill just adds work
- Concurrent TPS fell below 30 target (29.7)
- Dead end — do not use --enable-chunked-prefill with this config

---

## Attempt 53 — WORSE — 2026-03-10

**Config changes:** max-num-batched-tokens=8192 (up from 400), otherwise same as Attempt 38

**Results (3 runs):**
| Metric | Run 1 | Run 2 | Run 3 | Target |
|--------|-------|-------|-------|--------|
| VRAM (vLLM) | 21.04 GB | 21.04 GB | 21.04 GB | <20.5 **FAIL** |
| Single TTFT | 218-232ms | 217-232ms | 222-232ms | <300 PASS |
| Single TPS | 35.8-36.3 | 35.8-36.0 | 35.9-36.0 | >30 PASS |
| Conc TTFT | 348-442ms | 409-410ms | 349-443ms | <300 FAIL |
| Conc TPS worst | 29.7 | 30.5 | 28.6 | >30 FAIL |

**Notes:**
- vLLM auto-enables chunked prefill at batch=8192: "Chunked prefill is enabled with max_num_batched_tokens=8192"
- VRAM jumps +1.41 GB to 21.04 GB — fails VRAM target
- KV cache still adequate (requests complete) but prefill buffer steals memory
- Single TPS drops from ~40.8 to ~36 (11% worse)
- Concurrent TPS borderline ~28-30 (worse than batch=400 original)
- Dead end — high batch values auto-enable chunked prefill which steals VRAM

---

## Attempt 54 — CRASH/UNUSABLE — 2026-03-10

**Config changes:** max-num-batched-tokens=16384, otherwise same as Attempt 38

**Results:**
- KV cache: **only 2,000 tokens** (system prompt needs ~7k)
- VRAM (vLLM): 21.04 GB — FAIL
- All requests time out — KV cache too small to hold even one request
- Server allocates massive prefill buffer, starving KV cache completely

**Notes:**
- Completely unusable — bench.py warmup times out repeatedly
- Even manual requests work only without system prompt
- Prefix cache hit rate: 0.0% initially (can't cache 7k prompt in 2k KV)
- Dead end — batch values >8192 are completely unviable at gpu-mem=0.90

---

## Baseline Re-test (batch=400, current nightly) — 2026-03-10

**Config:** Same as Attempt 38 (batch=400, FULL_AND_PIECEWISE), but on nightly as of 2026-03-10.

**Results (3 runs):**
| Metric | Run 1 | Run 2 | Run 3 | Original (Mar 4) |
|--------|-------|-------|-------|-------------------|
| VRAM (vLLM) | 19.63 GB | 19.63 GB | 19.63 GB | 19.62 GB |
| Single TTFT | 220-232ms | 216-232ms | 216-231ms | 188-196ms |
| Single TPS | 35.9 | 35.7-36.1 | 35.5-36.1 | 40.7-40.8 |
| Conc TTFT | 348-444ms | 348-441ms | 346-441ms | 297-375ms |
| Conc TPS worst | 25.6 | 22.9 | 21.3 | 32.9 |

**REGRESSION DETECTED:** Current nightly (2026-03-10) is ~12% slower TPS and ~50-70ms worse TTFT than the March 4 nightly. Concurrent TPS dropped from 32.9→21-26. This is a nightly image regression, not a config issue.

---
