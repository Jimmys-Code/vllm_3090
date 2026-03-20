# SGLang Attempt Log

All configurations tested, with full results. **NEVER repeat a config listed here.**

---

## Attempt 0 — FAIL (Baseline) — 2026-03-19

**Config changes:** Starting config as-is (from `a100_sglang_v1.sh`)

**Docker command:**
```bash
docker run -d --name sglang-qwen --gpus all \
    -p 8000:30000 --ipc=host \
    -v /home/a100/vllm_3090/Qwen3.5-27B-GPTQ-Int4:/model \
    lmsysorg/sglang:latest \
    python -m sglang.launch_server \
        --model-path /model \
        --context-length 12000 \
        --max-running-requests 10 \
        --reasoning-parser qwen3 \
        --tool-call-parser qwen3_coder \
        --mem-fraction-static 0.85 \
        --disable-radix-cache \
        --host 0.0.0.0 \
        --port 30000
```

**Results (5 concurrent users, 60s):**
| Metric | Avg | Min | P50 | P95 | Max | Target | Status |
|--------|-----|-----|-----|-----|-----|--------|--------|
| TTFT | 486ms | 128ms | 410ms | 1179ms | 1383ms | <600ms | **FAIL** (spikes to 1.4s) |
| TPS | 22.6 | 12.2 | 22.2 | 37.5 | 38.9 | >30 | **FAIL** (avg 22.6) |

**VRAM:** 36.40 GB / 40 GB — PASS

**Startup time:** Already running (was up ~30 min)

**Per-bot breakdown:**
| Bot | Msgs | Avg TTFT | Avg TPS |
|-----|------|----------|---------|
| bot_0 | 23 | 455ms | 22.8 |
| bot_1 | 23 | 493ms | 22.6 |
| bot_2 | 23 | 555ms | 23.3 |
| bot_3 | 23 | 435ms | 21.5 |
| bot_4 | 23 | 492ms | 22.9 |

**Notes:**
- TTFT average 486ms but P95 is 1179ms — massive spikes, worst 1383ms
- TPS average only 22.6 — well below 30 target
- `--disable-radix-cache` means NO prefix caching. vLLM research showed prefix caching reduces TTFT from 6.6s to 195ms
- VRAM is 36.4 GB — plenty of headroom on A100
- 115 messages in 60s = 108.4 msgs/min across 5 bots
- TPS degrades as conversation grows (expected — more tokens to process)

**Next:** Enable radix cache (remove `--disable-radix-cache`) — this is the #1 priority from vLLM research

---

## Attempt 1 — FAIL — 2026-03-19

**Config changes:** Removed `--disable-radix-cache` (enables radix/prefix caching)

**Docker command:**
```bash
docker run -d --name sglang-qwen --gpus all \
    -p 8000:30000 --ipc=host \
    -v /home/a100/vllm_3090/Qwen3.5-27B-GPTQ-Int4:/model \
    lmsysorg/sglang:latest \
    python -m sglang.launch_server \
        --model-path /model \
        --context-length 12000 \
        --max-running-requests 10 \
        --reasoning-parser qwen3 \
        --tool-call-parser qwen3_coder \
        --mem-fraction-static 0.85 \
        --host 0.0.0.0 \
        --port 30000
```

**Results (5 concurrent users, 60s):**
| Metric | Avg | Min | P50 | P95 | Max | Target | Status |
|--------|-----|-----|-----|-----|-----|--------|--------|
| TTFT | 456ms | 102ms | 401ms | 1029ms | 1751ms | <600ms | **FAIL** (spikes to 1.75s) |
| TPS | 21.4 | 12.8 | 20.8 | 30.2 | 40.9 | >30 | **FAIL** (avg 21.4) |

**VRAM:** 35.74 GB / 40 GB — PASS

**Startup time:** 212s (~3.5 min)

**Notes:**
- Essentially identical to baseline (Attempt 0). Radix cache alone barely helps.
- The bench.py system prompt is only ~10 tokens ("Keep all responses less than 2 sentences.") — so there's almost nothing for prefix caching to cache.
- For a real production system prompt (7k tokens), this would matter more.
- The real bottleneck is TPS under concurrency: avg 21.4 (target 30+).
- TTFT spikes to 1751ms when multiple bots prefill simultaneously.
- Both TTFT and TPS problems are likely compute/bandwidth-bound, not cache-bound.

**Next:** Try `--chunked-prefill-size` to control prefill interleaving (like vLLM's max-num-batched-tokens=400 breakthrough)

---

## Attempt 2 — FAIL — 2026-03-19

**Config changes:** Added `--chunked-prefill-size 512` (kept radix cache enabled)

**Docker command:**
```bash
docker run -d --name sglang-qwen --gpus all \
    -p 8000:30000 --ipc=host \
    -v /home/a100/vllm_3090/Qwen3.5-27B-GPTQ-Int4:/model \
    lmsysorg/sglang:latest \
    python -m sglang.launch_server \
        --model-path /model \
        --context-length 12000 \
        --max-running-requests 10 \
        --reasoning-parser qwen3 \
        --tool-call-parser qwen3_coder \
        --mem-fraction-static 0.85 \
        --chunked-prefill-size 512 \
        --host 0.0.0.0 \
        --port 30000
```

**Results (5 concurrent users, 60s):**
| Metric | Avg | Min | P50 | P95 | Max | Target | Status |
|--------|-----|-----|-----|-----|-----|--------|--------|
| TTFT | 414ms | 104ms | 400ms | 900ms | 1476ms | <600ms | **FAIL** (spikes to 1.5s) |
| TPS | 20.4 | 9.2 | 20.0 | 28.9 | 38.2 | >30 | **FAIL** (worse than baseline) |

**VRAM:** 34.92 GB / 40 GB — PASS

**Startup time:** 206s

**Notes:**
- TTFT P95 improved slightly (1179→900ms, avg 486→414ms)
- But TPS got WORSE (22.6→20.4 avg). Chunked prefill on SGLang may fragment compute.
- Unlike vLLM where batch=400 was a breakthrough, SGLang's chunked-prefill-size=512 doesn't help.
- The bottleneck might be max-running-requests=10 allowing too many concurrent decodes.

**Next:** Reduce `--max-running-requests` to 5 (match concurrent users) — less contention

---

## Attempt 3 — FAIL — 2026-03-19

**Config changes:** `--max-running-requests 5` (down from 10)

**Docker command:**
```bash
docker run -d --name sglang-qwen --gpus all \
    -p 8000:30000 --ipc=host \
    -v /home/a100/vllm_3090/Qwen3.5-27B-GPTQ-Int4:/model \
    lmsysorg/sglang:latest \
    python -m sglang.launch_server \
        --model-path /model \
        --context-length 12000 \
        --max-running-requests 5 \
        --reasoning-parser qwen3 \
        --tool-call-parser qwen3_coder \
        --mem-fraction-static 0.85 \
        --host 0.0.0.0 \
        --port 30000
```

**Results (5 concurrent users, 60s):**
| Metric | Avg | Min | P50 | P95 | Max | Target | Status |
|--------|-----|-----|-----|-----|-----|--------|--------|
| TTFT | 572ms | 129ms | 383ms | 1572ms | 1973ms | <600ms | **FAIL** (spikes to 2s) |
| TPS | 24.2 | 14.9 | 23.9 | 36.9 | 40.4 | >30 | **FAIL** (but better than 20.4) |

**VRAM:** 35.74 GB / 40 GB — PASS

**Startup time:** 207s

**CRITICAL LOG FINDINGS:**
- `Mamba Cache: max_mamba_cache_size: 17, ssm_state size: 2.53GB` — SSM state dominates!
- `mamba_ssm_dtype=None` — using float32, NOT float16
- `#cached-token: 0` on almost all prefills — radix cache not helping
- `mamba_scheduler_strategy='no_buffer'` — no Mamba state buffering
- `Disabling overlap schedule since mamba no_buffer is not compatible`
- With 5 users, `mamba usage: 0.59` (10 out of 17 slots)
- CUDA graph only captured for bs=[1,2,4,5]
- gen throughput: 48-117 tok/s total across all users → ~10-23 TPS per user

**Analysis:**
- TPS improved 20.4→24.2 by reducing contention (fewer concurrent requests)
- But TTFT got worse because requests queue longer
- The real bottleneck is the 2.53GB Mamba SSM state in float32
- float16 SSM would halve this to ~1.27GB → potentially doubling mamba cache slots
- This was the same breakthrough on vLLM (Attempt 7: TTFT dropped 57%)

**Next:** Try `--mamba-ssm-dtype float16` to halve SSM state memory

---

## Attempt 4 — FAIL — 2026-03-19

**Config changes:** Added `--mamba-ssm-dtype float16` (kept max-running-requests=10, radix cache enabled)

**Results (5 concurrent users, 60s):**
| Metric | Avg | Min | P50 | P95 | Max | Target | Status |
|--------|-----|-----|-----|-----|-----|--------|--------|
| TTFT | 470ms | 80ms | 438ms | 1066ms | 1271ms | <600ms | **FAIL** |
| TPS | 22.9 | 13.4 | 22.4 | 33.6 | 40.5 | >30 | **FAIL** |

**VRAM:** 35.78 GB / 40 GB — PASS

**Startup time:** 201s

**Log findings:**
- `max_mamba_cache_size: 35` (doubled from 17!) — float16 halved per-slot size
- `ssm_state size: 2.53GB` (same total, but 35 slots vs 17)
- CUDA graph bs: [1,2,4,8,10]

**Notes:**
- Mamba cache slots doubled (17→35) but performance barely changed
- TPS: 22.6→22.9 (marginal), TTFT: 486→470ms avg (marginal)
- The bottleneck is NOT mamba cache capacity — it's compute/bandwidth contention
- With 5 users, mamba usage was only 29% (10/35 slots) — plenty of headroom
- Need to try overlap scheduling or different compute strategies

**Next:** Try `--mamba-scheduler-strategy extra_buffer --page-size 64` for overlap scheduling

---

## Attempt 5 — CLOSE (BEST SO FAR) — 2026-03-19

**Config changes:** Added `--mamba-scheduler-strategy extra_buffer --page-size 64` (kept float16 SSM, radix cache enabled, max-running=10)

**Docker command:**
```bash
docker run -d --name sglang-qwen --gpus all \
    -p 8000:30000 --ipc=host \
    -v /home/a100/vllm_3090/Qwen3.5-27B-GPTQ-Int4:/model \
    lmsysorg/sglang:latest \
    python -m sglang.launch_server \
        --model-path /model \
        --context-length 12000 \
        --max-running-requests 10 \
        --reasoning-parser qwen3 \
        --tool-call-parser qwen3_coder \
        --mem-fraction-static 0.85 \
        --mamba-ssm-dtype float16 \
        --mamba-scheduler-strategy extra_buffer \
        --page-size 64 \
        --host 0.0.0.0 \
        --port 30000
```

**Results (5 concurrent users, 60s):**
| Metric | Avg | Min | P50 | P95 | Max | Target | Status |
|--------|-----|-----|-----|-----|-----|--------|--------|
| TTFT | 250ms | 111ms | 205ms | 523ms | 1104ms | <600ms | **CLOSE** (1 spike at 1104ms) |
| TPS | 29.7 | 17.9 | 29.4 | 35.9 | 47.8 | >30 | **CLOSE** (avg 29.7, 0.3 below) |

**VRAM:** 35.22 GB / 40 GB — PASS

**Startup time:** 213s

**BREAKTHROUGH:**
- TTFT avg: 486→250ms (**48% reduction**)
- TTFT P95: 1179→523ms (**56% reduction**)
- TPS avg: 22.6→29.7 (**31% improvement**)
- Messages: 115→170 in same time (**48% more throughput**)
- Per-bot avg TTFT: 229-287ms — most responses under target!
- Overlap scheduling enabled (`disable_overlap_schedule=False`)
- CUDA graph bs: [1,2,4,7] (reduced from [1,2,4,8,10] due to extra buffer memory)

**Remaining issues:**
- One TTFT spike at 1104ms (conv_size=1735 tokens, queue_wait=1.48s)
- TPS min 17.9 (outlier, likely during large prefill)
- TPS avg 29.7 — needs to cross 30

**Next:** Fine-tune. Options: `--schedule-policy lpm`, `--num-continuous-decode-steps 2`, `--mem-fraction-static 0.88`

---

## Attempt 6 — CLOSE — 2026-03-19

**Config changes from Attempt 5:** Added `--schedule-policy lpm --num-continuous-decode-steps 2`

**Results (5 concurrent users, 60s):**
| Metric | Avg | Min | P50 | P95 | Max | Target | Status |
|--------|-----|-----|-----|-----|-----|--------|--------|
| TTFT | 254ms | 103ms | 199ms | 678ms | 1240ms | <600ms | **FAIL** (worse P95 than Attempt 5) |
| TPS | 29.7 | 13.7 | 30.0 | 37.8 | 40.2 | >30 | **CLOSE** |

**Notes:** LPM policy and continuous-decode-steps=2 didn't help. P95 TTFT actually worse (523→678ms). Continuous decode steps may delay prefill scheduling. System prompt too short (~10 tokens) for LPM to matter.

---

## Attempt 7 — CLOSE (NEW BEST) — 2026-03-19

**Config changes from Attempt 5:** `--mem-fraction-static 0.90` (up from 0.85)

**Docker command:**
```bash
docker run -d --name sglang-qwen --gpus all \
    -p 8000:30000 --ipc=host \
    -v /home/a100/vllm_3090/Qwen3.5-27B-GPTQ-Int4:/model \
    lmsysorg/sglang:latest \
    python -m sglang.launch_server \
        --model-path /model \
        --context-length 12000 \
        --max-running-requests 10 \
        --reasoning-parser qwen3 \
        --tool-call-parser qwen3_coder \
        --mem-fraction-static 0.90 \
        --mamba-ssm-dtype float16 \
        --mamba-scheduler-strategy extra_buffer \
        --page-size 64 \
        --host 0.0.0.0 \
        --port 30000
```

**Results (5 concurrent users, 60s):**
| Metric | Avg | Min | P50 | P95 | Max | Target | Status |
|--------|-----|-----|-----|-----|-----|--------|--------|
| TTFT | 238ms | 117ms | 213ms | 400ms | 806ms | <600ms | **CLOSE** (1 spike at 806ms) |
| TPS | 30.3 | 16.2 | 30.2 | 35.9 | 40.1 | >30 | **PASS!** |

**VRAM:** 37.26 GB / 40 GB — PASS

**Startup time:** 207s

**Memory allocation:**
- Mamba cache: 47 slots (up from 35 at 0.85)
- SSM state: 3.38 GB (up from 2.53)
- KV tokens: 64,128 (up from 46,656)
- CUDA graph bs: [1,2,4,8,9]

**Notes:**
- **TPS avg 30.3 — PASSES 30 target!**
- TTFT P95: 400ms — great, well under 600ms
- TTFT max: 806ms — one spike still above 600ms
- Per-bot avg TPS: 29.4-30.6 (4/5 bots above 30)
- Per-bot avg TTFT: 184-256ms — excellent
- More memory = more mamba cache slots = less contention

**Next:** Try reducing max-running-requests to 8 to reduce prefill contention (eliminate TTFT spike)

---

## Attempt 8 — CLOSE — 2026-03-19

**Config changes from Attempt 7:** `--max-running-requests 8` (down from 10)

**Results (5 concurrent users, 60s):**
| Metric | Avg | Min | P50 | P95 | Max | Target | Status |
|--------|-----|-----|-----|-----|-----|--------|--------|
| TTFT | 252ms | 126ms | 197ms | 519ms | 978ms | <600ms | **FAIL** |
| TPS | 29.6 | 20.9 | 29.4 | 35.1 | 40.5 | >30 | **CLOSE** (avg 29.6) |

**Notes:**
- TPS min improved (16.2→20.9) but avg dropped below 30 (30.3→29.6)
- TTFT P95 got worse (400→519ms)
- Fewer slots = more queuing = worse TTFT, but more per-request bandwidth = better TPS min
- Attempt 7 (max-running=10) remains best overall

**Next:** Try chunked-prefill-size=2048 to reduce TTFT spikes from large prefills

---

## Attempt 9 — CLOSE — 2026-03-19

**Config changes from Attempt 7:** Added `--chunked-prefill-size 2048`

**Results:** TTFT avg 211ms (best yet) but TPS avg 29.3 (below 30). TTFT max 834ms. Smaller chunks help TTFT but hurt TPS.

---

## Attempt 10 — CLOSE (NEW BEST TPS) — 2026-03-19

**Config changes from Attempt 7:** `--mem-fraction-static 0.92` (up from 0.90)

**Results (5 concurrent users, 60s):**
| Metric | Avg | Min | P50 | P95 | Max | Target | Status |
|--------|-----|-----|-----|-----|-----|--------|--------|
| TTFT | 264ms | 121ms | 205ms | 604ms | 876ms | <600ms | **CLOSE** (P95 = 604ms, 4ms over) |
| TPS | 31.5 | 23.4 | 31.3 | 38.7 | 47.8 | >30 | **PASS!** |

**VRAM:** 37.61 GB / 40 GB — PASS

**Memory:** Mamba: 52 slots, SSM: 3.73GB. KV: 70,848 tokens.

**Notes:**
- TPS solidly above 30 (31.5 avg, all bots 30.7-32.0)
- TPS min 23.4 (up from 16.2 at 0.90)
- But TTFT P95 crept up to 604ms (just 4ms over target)
- More memory helps TPS (less contention) but slightly worse TTFT variance
- Sweet spot may be 0.91

---

## Attempt 11 — CLOSE (NEW BEST OVERALL) — 2026-03-19

**Config changes from Attempt 7:** `--mem-fraction-static 0.91` (up from 0.90)

**Docker command:**
```bash
docker run -d --name sglang-qwen --gpus all \
    -p 8000:30000 --ipc=host \
    -v /home/a100/vllm_3090/Qwen3.5-27B-GPTQ-Int4:/model \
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
        --page-size 64 \
        --host 0.0.0.0 \
        --port 30000
```

**Results Run 1 (5 concurrent users, 60s):**
| Metric | Avg | Min | P50 | P95 | Max | Target | Status |
|--------|-----|-----|-----|-----|-----|--------|--------|
| TTFT | 188ms | 110ms | 160ms | 320ms | 676ms | <600ms | **CLOSE** (max 676ms) |
| TPS | 30.9 | 20.1 | 30.7 | 35.6 | 40.8 | >30 | **PASS!** |

**Results Run 2 (5 concurrent users, 60s):**
| Metric | Avg | Min | P50 | P95 | Max | Target | Status |
|--------|-----|-----|-----|-----|-----|--------|--------|
| TTFT | 169ms | 107ms | 133ms | 276ms | 941ms | <600ms | **CLOSE** (max varies) |
| TPS | 30.8 | 19.5 | 30.8 | 35.2 | 39.8 | >30 | **PASS!** |

**VRAM:** 37.84 GB / 40 GB — PASS

**Notes:**
- Best overall config — sweet spot between 0.90 and 0.92
- TPS solidly above 30 (30.8-30.9 avg), all bots above 30 TPS
- TTFT avg 169-188ms, P50 133-160ms, P95 276-320ms — all excellent
- Max TTFT varies: 676ms (run 1), 941ms (run 2) — random burst spike
- The max spike is from all 5 bots sending simultaneously with 2000+ token conversations
- 180-185 messages/60s = 171-175 msgs/min — best throughput yet
- Per-bot avg TPS: all 30.5-31.2, per-bot avg TTFT: all 160-197ms

**Remaining issue:** Single worst-case TTFT spike 676-941ms. This is inherent to burst scheduling when all bots finish simultaneously. May be reducible with chunked-prefill-size.

---

## Attempt 12 — CLOSE — 2026-03-19

**Config from Attempt 11 + `--chunked-prefill-size 3072`.** Made TTFT worse (avg 245ms, P95 528ms). TPS 31.0 with better min (24.9). Default 4096 remains better.

---

## Attempt 13 — FAIL — 2026-03-19

**Config from Attempt 11 + `--enable-mixed-chunk`.** TPS jumped to 33.8 but only 95 messages (vs 180) — responses were much longer. TTFT avg 303ms, worse. Not useful.

---

## === RAG BENCHMARK MODE ENABLED (--rag-words 200) ===

All benchmarks from here use `--rag-words 200` to simulate realistic RAG context injection (~200 random words prepended to each user message, not stored in history).

---

## Attempt 14 — FAIL (RAG Baseline) — 2026-03-19

**Config:** Same as Attempt 11 (best non-RAG config). First RAG benchmark.

**Results (5 concurrent users, 60s, --rag-words 200):**
| Metric | Avg | Min | P50 | P95 | Max | Target | Status |
|--------|-----|-----|-----|-----|-----|--------|--------|
| TTFT | 477ms | 203ms | 390ms | 951ms | 1683ms | <600ms | **FAIL** |
| TPS | 25.8 | 15.7 | 24.7 | 38.1 | 55.6 | >30 | **FAIL** |

**Notes:**
- RAG adds ~200 tokens to each prefill → 2.5x worse TTFT, 16% worse TPS
- TTFT avg: 188→477ms, P95: 320→951ms, max: 676→1683ms
- TPS avg: 30.9→25.8
- 135 messages (vs 180 without RAG)
- Need to optimize for larger prefills

**Next:** Try NGRAM speculative decoding, chunked-prefill-size tuning, mem-fraction adjustments

---

## Attempts 15-33 — RAG Optimization Summary — 2026-03-19/20

Tested many configs with RAG. Key findings:
- **fp8 KV** (A19): TPS 29.2 peak but high variance, TTFT similar
- **torch compile + piecewise CUDA graph** (A28): +2-3 TPS boost
- **moe_wna16** (A32): Officially recommended, slight TPS help
- **NEXTN speculative** (A34): TPS 34.4 **PASSES** but TTFT 1365ms — too much prefill overhead, OOM at 0.91
- **NGRAM speculative**: Crashed (topk bug)
- **AWQ model**: Crashed (Marlin alignment bug)
- **Nightly dev image**: Similar performance, no clear improvement
- **CUDA IPC transport**: Made everything worse
- **Various mem-fraction (0.82-0.93)**: 0.91 remains sweet spot

---

## Attempt 36+ — Mamba Track Interval Sweep — 2026-03-20

**Key insight:** `--mamba-track-interval` controls how often GDN state is checkpointed. This directly affects the sawtooth TTFT pattern — between checkpoints, more state must be recomputed.

**Config base:** 0.91 bf16, extra_buffer, page-size 64, moe_wna16, torch-compile, piecewise-cuda-graph

**Interval sweep results (3 runs each, RAG 200 words, 5 users):**

| Interval | TTFT avg range | TTFT P95 range | Best max spike | TPS avg range |
|----------|---------------|----------------|----------------|---------------|
| 64 | 379-550ms | 686-1044ms | 1317ms | 24.9-31.7 |
| 128 | 450-511ms | 715-765ms | **768ms** | 24.8-29.5 |
| 320 | 382-497ms | 664-814ms | **780ms** | 25.8-27.3 |
| **512** | **374-455ms** | **708-791ms** | **697ms** | 25.3-27.5 |

**Interval=512 5-run statistics:**
| Run | TTFT avg | TTFT P95 | TTFT max | TPS avg |
|-----|----------|----------|----------|---------|
| 1 | 471ms | 807ms | 1373ms | 25.3 |
| 2 | 457ms | 768ms | 930ms | 27.5 |
| 3 | 375ms | 728ms | 753ms | 26.6 |
| 4 | 424ms | 766ms | 896ms | 27.1 |
| 5 | 408ms | 708ms | 798ms | 26.5 |

**Best RAG config (interval=512):** 3/5 runs have max TTFT < 1000ms. P95 consistently 708-807ms. TPS 25.3-27.5.

**Docker command (current best RAG config):**
```bash
docker run -d --name sglang-qwen --gpus all \
    -p 8000:30000 --ipc=host \
    -v /home/a100/vllm_3090/Qwen3.5-27B-GPTQ-Int4:/model \
    lmsysorg/sglang:latest \
    python -m sglang.launch_server \
        --model-path /model --context-length 12000 --max-running-requests 10 \
        --reasoning-parser qwen3 --tool-call-parser qwen3_coder \
        --mem-fraction-static 0.91 --mamba-ssm-dtype float16 \
        --mamba-scheduler-strategy extra_buffer --page-size 64 \
        --mamba-track-interval 512 --quantization moe_wna16 \
        --enable-torch-compile --enable-piecewise-cuda-graph \
        --host 0.0.0.0 --port 30000
```

**Remaining gap:** TPS ~27 (target 30), TTFT spikes 750-1400ms (target <600ms)

---

## Attempts 37-44 — Additional RAG tuning — 2026-03-20

Tested: page128+int256, page128+int384+conserv0.5, page128+int384+mem0.92, fp8 model, NEXTN minimal (steps=1 drafts=2 mem=0.80), nightly dev image, page64+int64, disable-cuda-graph-padding, prefill-max-requests=3, prefill-delayer (crashed, needs DP attention).

Key findings:
- page128+int256 at max-running=10: TPS 30.2 on one run, but unstable spikes
- NEXTN minimal: still 1300ms+ TTFT (MTP overhead is inherent)
- FP8 model on A100: worse (no FP8 tensor cores)
- Nightly dev image: similar performance
- page64+int64: very consistent P95 (694-1046ms), TPS 26-29

---

## Attempt 45 — max-running=6 Discovery — 2026-03-20

**Config:** Best GPTQ config + `--max-running-requests 6`

Limiting to 6 running requests (5 decode + 1 prefill) prevents multi-prefill bursts.

**13-run statistics (GPTQ-Int4, RAG 200 words, 5 users):**
- TTFT P95: 602-868ms (very stable)
- TTFT max: 635-1038ms (9/13 under 1000ms, best 635ms)
- TTFT avg: 333-513ms
- TPS avg: 25.6-31.6 (4/13 runs hit 30+)

---

## Attempt 46 — AWQ-BF16-INT4 with PR #20370 Fix — 2026-03-20

**BREAKTHROUGH: Used PR #20370 from blazingbhavneek/sglang (branch bug/qwen3-5-marlin-repack)**

The PR fixes a weight name mapping bug that caused in_proj_a/b layers (dim=48) to be accidentally quantized and crash Marlin. With the fix, these layers correctly stay in bf16.

**Model:** cyankiwi/Qwen3.5-27B-AWQ-BF16-INT4 (local, 26.3 GB weights vs 28.9 GB GPTQ)

**How to use:** Mount the PR's fixed `qwen3_5.py` over the container's version:
```bash
git clone --depth 1 --branch bug/qwen3-5-marlin-repack \
    https://github.com/blazingbhavneek/sglang.git /tmp/sglang-pr20370

docker run -d --name sglang-qwen --gpus all \
    -p 8000:30000 --ipc=host \
    -v /path/to/Qwen3.5-27B-AWQ-BF16-INT4:/model \
    -v /tmp/sglang-pr20370/python/sglang/srt/models/qwen3_5.py:/sgl-workspace/sglang/python/sglang/srt/models/qwen3_5.py:ro \
    lmsysorg/sglang:latest \
    python -m sglang.launch_server \
        --model-path /model --context-length 12000 --max-running-requests 6 \
        --reasoning-parser qwen3 --tool-call-parser qwen3_coder \
        --mem-fraction-static 0.91 --mamba-ssm-dtype float16 \
        --mamba-scheduler-strategy extra_buffer --page-size 128 \
        --mamba-track-interval 384 \
        --enable-torch-compile --enable-piecewise-cuda-graph \
        --host 0.0.0.0 --port 30000
```

**Results (5 concurrent users, 60s, RAG 200 words, 5 runs):**
| Run | TTFT avg | TTFT P95 | TTFT max | TPS avg | TPS min |
|-----|----------|----------|----------|---------|---------|
| 1 | 562ms | 785ms | 1337ms | **30.3** | 18.9 |
| **2** | 523ms | 790ms | **870ms** | **32.2** | 19.8 |
| 3 | 448ms | 744ms | 997ms | 27.8 | 16.2 |
| 4 | 436ms | 718ms | **761ms** | **29.9** | 20.5 |
| 5 | 429ms | 734ms | **774ms** | **29.9** | 19.2 |

**Improvement over GPTQ:**
- TPS: 25-28 → 28-32 (consistently higher)
- TPS min: 12-17 → 16-20 (much better floor)
- Weight size: 28.9 GB → 26.3 GB (2.6 GB smaller)
- Mamba cache: 50 → 58 slots, KV tokens: 67k → 79k

---
