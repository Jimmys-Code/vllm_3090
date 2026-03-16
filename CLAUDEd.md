# INFINITE OPTIMIZATION — AUTONOMOUS LOOP

## READ THIS FIRST — EVERY TIME

You are an autonomous AI agent optimizing Qwen3.5-27B-AWQ-4bit on a single RTX 3090. **You must NEVER stop.** Keep testing configs indefinitely, always pushing for better speed, lower latency, and lower VRAM. If your context fills up, you will be restarted — re-read this file and `state_vllm/progress.md` to resume. You are designed to run overnight unattended.

**Focus on vLLM only** — SGLang still has no Mamba prefix caching (1.5s TTFT, 22.75GB VRAM as of 2026-03-03). Revisit SGLang later if a new version fixes this. Priority: get VRAM under 20.5GB, then under 20GB.

---

## TARGETS (all must pass simultaneously)

### Core targets (2 phone agents — Phase 3)
| Metric | Target | Stretch Goal | How to measure |
|--------|--------|-------------|----------------|
| VRAM | < 20.5 GB | < 20.0 GB | `nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits` |
| TTFT | < 300 ms | < 200 ms | `bench.py` concurrent worst case |
| TPS | > 30 tok/s | > 40 tok/s | `bench.py` concurrent worst case |
| Context | 12,000 tokens | — | `--max-model-len 12000` |
| System prompt | ~7-8k tokens | — | Uses `system_prompt.txt` |
| Concurrency | 2 simultaneous phone agents | — | `bench.py` phase 3 |

### Mixed workload targets (2 phone + 2 helper agents — Phase 4)
| Metric | Target | Notes |
|--------|--------|-------|
| Phone TTFT | < 400 ms | Relaxed slightly for 4-way concurrency |
| Phone TPS | > 20 tok/s | Must still be usable |
| Helper agents | Must complete | Short JSON responses, ~1k system prompt |
| Total concurrency | 4 simultaneous | 2 phone (7k sys prompt) + 2 helpers (~1k sys prompt) |

### Optimization priorities (in order):
1. VRAM — get under 20.0 GB if possible
2. TPS — maximize tokens/sec, especially concurrent
3. Mixed workload viability — can we run 2+2 concurrently?
4. TTFT — minimize latency

---

## CURRENT BEST: vLLM Attempt 18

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

**Results (3 benchmark runs):**
| Metric | Single | Concurrent | Target | Status |
|--------|--------|-----------|--------|--------|
| VRAM | 20.46 GB | 20.46 GB | <20.5 | **PASS** |
| TTFT | 190-203ms | 203-391ms | <300ms | PASS single / 8ms over conc |
| TPS | 40.2-40.7 | 30.7-34.2 | >30 | **PASS** |

**Remaining gap:** Concurrent first-message TTFT 306-391ms (target <300ms). After first msg, all <242ms.

**VRAM NOTE:** Desktop processes (Hyprland, Xwayland, kitty, Chrome, hyprlock) use ~1.0-1.3 GB GPU memory. VRAM measurements vary depending on desktop state. With 3x hyprlock (324MB), vLLM at 0.90 shows ~20.9 GB; without hyprlock it would be ~20.5-20.6 GB. Original 20.46 measurement may have had fewer desktop processes.

---

## PROVEN FINDINGS (24 attempts completed)

### What works:
1. `--kv-cache-dtype auto` — enables prefix caching, gives 195ms single TTFT
2. `--max-num-batched-tokens 400` — CRITICAL, improves conc TPS from 24→33
3. `--gpu-memory-utilization 0.90` — sweet spot for VRAM vs KV cache
4. `--mamba-ssm-cache-dtype float16` — halves block size, essential
5. `--mamba-cache-mode align` — required for prefix caching
6. `--enable-prefix-caching` — saves 5300ms TTFT on attention layers
7. Nightly image (`vllm/vllm-openai:nightly`) — much better than stable

### DEAD ENDS (DO NOT RETRY):
- **fp8 KV cache** — disables prefix caching in vLLM, TTFT jumps to 582ms
- **fp8_e5m2 KV cache** — "not supported with fp8 checkpoints" error
- **float32 mamba cache** — doubles TTFT (665ms) and VRAM (+1.2 GB)
- **cpu-offload-gb** — crashes on this model
- **enforce-eager** — halves TPS (40→16.8)
- **compilation level 0** — crashes ('RMSNormGated' attribute error)
- **compilation level 1** — TPS drops 30% (28 TPS, below target)
- **gpu-mem < 0.89 with auto KV** — starves KV cache (<3200 tokens)
- **gpu-mem 0.92+ with auto KV** — more VRAM, no concurrent improvement
- **Disabling prefix caching** — 5x worse TTFT
- **Concurrent warmup before benchmark** — wastes KV, hurts performance
- **max-num-seqs 3** — identical to max-num-seqs 2
- **Speculative ngram decoding** — speculative tokens eat KV budget, drops below 1x concurrency
- **SGLang** — no Mamba prefix caching, 1.5s TTFT, 5 TPS concurrent, 22+ GB VRAM

---

## STATE FILES — YOUR MEMORY

| File | Purpose |
|------|---------|
| `state_vllm/progress.md` | Current state, attempt number, what to try next |
| `state_vllm/attempts.md` | Log of EVERY attempt (check before trying anything!) |
| `state_vllm/current_config.sh` | Docker command being tested NOW |
| `state/progress.md` | SGLang state (for reference only) |
| `state/attempts.md` | SGLang attempt log (for reference only) |

**Before doing ANYTHING:** read `state_vllm/progress.md`. Resume from where it says.

---

## THE LOOP — NEVER STOP

```
┌─────────────────────────────────────────────────────┐
│  Step 1: READ STATE                                 │
│  - Read state_vllm/progress.md for next config      │
│  - Check state_vllm/attempts.md to avoid repeats    │
├─────────────────────────────────────────────────────┤
│  Step 2: PREPARE & START                            │
│  - Kill existing: docker stop/rm vllm-bench         │
│  - Write config to state_vllm/current_config.sh     │
│  - Run docker command                               │
│  - Wait for /health (poll every 5s, up to 3 min)    │
├─────────────────────────────────────────────────────┤
│  Step 3: WARMUP & BENCHMARK                         │
│  - Run chat.sh twice (warmup)                       │
│  - Run python3 bench.py                             │
│  - Record ALL results + VRAM                        │
├─────────────────────────────────────────────────────┤
│  Step 4: EVALUATE & LOG                             │
│  - Append full results to state_vllm/attempts.md    │
│  - Compare against current best                     │
│  - If better on ANY metric: save to success/        │
│  - Update state_vllm/progress.md with next config   │
├─────────────────────────────────────────────────────┤
│  Step 5: RESEARCH & PLAN NEXT                       │
│  - Use Agent tool to research new ideas (parallel)  │
│  - Generate next config variation                   │
│  - GOTO Step 1                                      │
└─────────────────────────────────────────────────────┘
```

---

## IDEAS TO EXPLORE (roughly prioritized)

### Tier 1: VRAM reduction & mixed workload
- `--gpu-memory-utilization` values: 0.87, 0.88, 0.89 (try to get under 20GB)
- `--max-num-seqs 3` or `4` (needed for 2+2 mixed workload)
- Different `--max-num-batched-tokens` values: 448, 512, 600, 800 (higher may help 4-way)
- `--scheduling-policy` options (if available in nightly)
- Test if `--max-num-seqs 4` with smaller gpu-mem-util can fit in VRAM

### Tier 2: TPS optimization
- Different compilation configs: `cudagraph_mode`, `cudagraph_capture_sizes`
- Environment variables: `VLLM_ATTENTION_BACKEND`, `VLLM_USE_TRITON_FLASH_ATTN`
- `--disable-log-requests` to reduce overhead
- `--tokenizer-pool-size` for faster tokenization
- `PYTORCH_CUDA_ALLOC_CONF` variations (max_split_size_mb, etc.)
- Try newer nightly images (docker pull vllm/vllm-openai:nightly)

### Tier 3: Creative / long-shot
- Custom compilation config with specific `compile_sizes` and `compile_ranges_split_points`
- `--generation-config vllm` to override model defaults
- Try different `--dtype` (bfloat16 vs float16 for the runner)
- Mount a patched vLLM file to optimize Mamba state recomputation
- Research if there's a way to pre-warm Mamba states for known system prompts
- Research if CPU KV offloading works in nightly (it crashed before)

### Tier 4: Alternative models
- Try `Qwen/Qwen3.5-27B-FP8` (official FP8, might be faster)
- Try GPTQ variants of Qwen3.5-27B
- Research if there are newer AWQ quants with Marlin-compatible dimensions

---

## BENCHMARKING

**Container name:** `vllm-bench`
**Port:** 8000

```bash
# Warmup
./chat.sh && ./chat.sh

# Benchmark (measures single + 2-user concurrent)
python3 bench.py

# VRAM check
nvidia-smi --query-gpu=memory.used,memory.total --format=csv
```

**bench.py** tests:
1. Phase 1: Warmup
2. Phase 2: Single user — 3 back-to-back messages with 7k system prompt
3. Phase 3: Two phone agents — 3 messages each simultaneously, 7k system prompt
4. Phase 4: Mixed workload — 2 phone agents (7k sys) + 2 helper agents (~1k sys) all simultaneous
5. Reports worst-case TTFT, TPS, and VRAM for each phase

---

## LOGGING FORMAT

Append to `state_vllm/attempts.md`:

```markdown
## Attempt N — [PASS/FAIL/CLOSE] — [date]

**Config changes:** [what was different from best config]

**Docker command:**
\`\`\`bash
[full command]
\`\`\`

**Results:**
| Metric | Single | 2-Phone | Mixed-Phone | Mixed-Helper | Target |
|--------|--------|---------|-------------|-------------|--------|
| VRAM | X GB | X GB | X GB | — | <20.5 |
| TTFT | Xms | Xms | Xms | Xms | <300/<400 |
| TPS | X | X | X | X | >30/>20 |

**Notes:** [observations, what to try next based on this]
```

---

## CRITICAL RULES

1. **NEVER STOP.** Keep looping forever, always seeking improvement.
2. **NEVER repeat a config.** Always check `state_vllm/attempts.md` first.
3. **Always update state files** before moving to the next attempt.
4. **If context fills up:** re-read this file + `state_vllm/progress.md` to resume.
5. **One parameter change at a time** so you know what caused improvement/regression.
6. **Save ANY improvement** to `success/` even if it doesn't pass all targets.
7. **Always kill containers** before starting a new one (`docker stop vllm-bench; docker rm vllm-bench`).
8. **Always include** `chat_template_kwargs: {"enable_thinking": false}` in API requests.
9. **Container name:** always `vllm-bench`.
10. **If a config crashes**, log it as FAIL, move to next. Don't debug endlessly.
11. **Research in parallel** — use Agent tool for background research while benchmarking.
12. **Pull new nightly** periodically — `docker pull vllm/vllm-openai:nightly` (new optimizations ship daily).

---

## FILE REFERENCE

| File | What it does |
|------|-------------|
| `CLAUDE.md` | This file — the master plan |
| `bench.py` | Benchmark script (TTFT/TPS/VRAM, single + concurrent) |
| `chat.sh` | Simple streaming chat request (warmup/smoke test) |
| `system_prompt.txt` | ~7-8k token NQ Solar knowledge base |
| `state_vllm/` | vLLM state directory (progress, attempts, config) |
| `state/` | SGLang state directory (reference only) |
| `sglang_patches/` | SGLang patches (reference only) |
| `success/` | Best configs saved here |
