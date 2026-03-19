# SGLang Optimization — Autonomous Research Loop

## READ THIS FIRST — EVERY TIME

You are optimizing **Qwen3.5-27B-GPTQ-Int4** on SGLang on a single **NVIDIA A100-SXM4-40GB**.
Your job is to find the best SGLang configuration through systematic testing.
Focus **exclusively on SGLang** — do NOT use or test vLLM.

**Before doing ANYTHING:** Read the state files:
1. `sglang_opt/attempts/log.md` — every config tested so far (NEVER repeat one)
2. `sglang_opt/research/notes.md` — accumulated research findings
3. This file — targets, rules, and the loop

---

## TARGETS (all must pass simultaneously)

| Metric | Target | Stretch Goal | How to measure |
|--------|--------|-------------|----------------|
| TTFT | < 600 ms (no spikes) | < 300 ms | `bench.py --rag-words 200` worst case across all users |
| TPS | > 30 tok/s | > 40 tok/s | `bench.py --rag-words 200` worst case concurrent |
| Concurrency | 5 simultaneous users | 10 users | `bench.py -n 5 --rag-words 200` / `-n 10 --rag-words 200` |
| Max Context | 12,000 tokens minimum | — | `--context-length 12000` (this is the max context window, not a per-request limit) |
| VRAM | fits in 40 GB | — | `nvidia-smi` |

**TTFT priority:** No single response should spike above 600ms. Ideally all < 500ms, stretch < 300ms.

**RAG simulation:** All benchmarks MUST use `--rag-words 200` to simulate realistic RAG context injection. This prepends ~200 random words to each user message (not stored in conversation history), simulating retrieval-augmented generation workloads. Without this, benchmarks are unrealistically easy because the system prompt is tiny.

---

## HARDWARE & MODEL

- **GPU:** NVIDIA A100-SXM4-40GB (40,960 MiB)
- **Model:** Qwen3.5-27B-GPTQ-Int4 (local at `/home/a100/vllm_3090/Qwen3.5-27B-GPTQ-Int4`)
- **Architecture:** Hybrid Mamba + Attention (NOT a pure transformer)
- **Container:** `sglang-qwen` on port 8000 (mapped from internal 30000)
- **Image:** `lmsysorg/sglang:latest`

---

## STARTING CONFIG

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

---

## MODEL-SPECIFIC KNOWLEDGE (from vLLM research — 24 attempts)

These findings are about the Qwen3.5-27B model architecture and apply regardless of serving engine:

1. **Hybrid Mamba+Attention architecture** — prefix caching only helps the attention layers. Mamba layers must recompute state for every request unless the engine explicitly caches Mamba states.
2. **Mamba state is LARGE** — each layer's temporal_state is (48, 128, 128) in float32 = 3 MB. This dominates KV cache memory.
3. **float16 Mamba SSM cache** halves the Mamba state size with no observed quality loss (vLLM Attempt 7 confirmed).
4. **Prefix caching is critical** — without it, TTFT on a 7k system prompt was 6.6s vs 195ms with it (on vLLM). The starting SGLang config has `--disable-radix-cache` which disables prefix caching — this is likely very bad for TTFT.
5. **max-num-batched-tokens matters hugely** — smaller chunked prefill (e.g., 400 tokens) allows better interleaving between concurrent users. On vLLM, going from default to 400 improved concurrent TPS from 24→33.
6. **`chat_template_kwargs: {"enable_thinking": false}`** must be included in API requests to disable thinking mode.
7. **Concurrent TPS drops under memory bandwidth pressure** — fp8 KV gave better concurrent TPS than bf16 on the 3090 because it halves bandwidth. A100 has much higher bandwidth (2 TB/s vs 936 GB/s) so this may be less of an issue.
8. **A100 has ~2x the VRAM of the 3090** — memory should NOT be the bottleneck here. We can be more aggressive with KV cache allocation, larger batch sizes, and more concurrent sequences.
9. **SGLang was previously tested on the 3090 and deemed "fundamentally unsuitable"** due to no Mamba prefix caching (1.5s TTFT, 5 TPS concurrent). But that was an older version and a much weaker GPU. SGLang may have improved Mamba support since then.

---

## DIRECTORY STRUCTURE

```
sglang_opt/
├── attempts/
│   └── log.md          # Every attempt logged here (NEVER repeat a config)
├── research/
│   └── notes.md        # Research findings, SGLang docs, GitHub issues, etc.
└── configs/
    └── best.sh         # Current best config (updated when a new best is found)
```

---

## WAITING STRATEGY — HOW TO STAY PRODUCTIVE DURING LONG WAITS

SGLang takes **5-10 minutes to start** (model loading + JIT compilation) and benchmarks take **2-3 minutes**. You MUST handle these waits efficiently or you'll waste context and lose your place.

### Strategy 1: Single blocking poll (SERVER STARTUP)

Start the container, then block in ONE Bash call that polls `/health` every 5s with a max timeout. You "wake up" the instant the server is ready — no wasted context.

```bash
# ONE Bash call — blocks until ready or 10 min timeout
docker stop sglang-qwen 2>/dev/null; docker rm sglang-qwen 2>/dev/null
docker run -d --name sglang-qwen --gpus all [... config ...]
echo "Waiting for server..."
START=$(date +%s)
for i in $(seq 1 120); do
    curl -sf http://localhost:8000/health > /dev/null 2>&1 && break
    sleep 5
done
END=$(date +%s)
WAIT=$((END-START))
if curl -sf http://localhost:8000/health > /dev/null 2>&1; then
    echo "SERVER READY in ${WAIT}s"
else
    echo "TIMEOUT after ${WAIT}s — check docker logs sglang-qwen"
fi
```

This is one tool call. You sleep the entire startup. When it returns, you're ready to benchmark immediately.

### Strategy 2: Sleep-then-poll (WHEN YOU KNOW THE TIMING)

If previous attempts show startup takes ~7 minutes, sleep for 5 minutes first, THEN poll. Saves even the polling overhead:

```bash
echo "Sleeping 300s (server usually takes ~7min)..."
sleep 300
echo "Now polling..."
for i in $(seq 1 60); do
    curl -sf http://localhost:8000/health > /dev/null 2>&1 && echo "READY" && break
    sleep 5
done
```

Track startup times in `sglang_opt/attempts/log.md` so you can tune the initial sleep.

### Strategy 3: Background start + parallel research (BEST USE OF TIME)

Use `run_in_background: true` on the Bash tool to start the server, then launch research Agent(s) in parallel. When notified the server is up, switch to benchmarking.

```
1. Bash(run_in_background=true): docker run + poll loop (Strategy 1)
2. WHILE WAITING: Launch Agent tools to research next parameters
3. When background Bash completes → server is ready → run benchmark
```

This is the most efficient pattern: you get research done during the 5-10 min startup wait.

### Strategy 4: Benchmark as background (FOR LONG BENCHMARKS)

Run the benchmark itself in background if you have logging/analysis to do:

```bash
# run_in_background=true
python3 bench.py -n 5 -d 120 2>&1 | tee /tmp/bench_result.txt
```

Then do analysis or write up the previous attempt's notes while waiting.

### Key timing expectations (UPDATE THESE AS YOU LEARN):
- **Server startup (cold):** ~5-10 min (model load + JIT compile)
- **Server startup (image cached):** ~3-7 min
- **Benchmark (60s duration):** ~2-3 min total (with warmup/cooldown)
- **Benchmark (120s duration):** ~3-5 min total
- **Docker pull:** ~2-5 min (if needed)

### CRITICAL: Always use timeouts

Never wait forever. Every poll loop must have a max iteration count. If the server doesn't come up in 10 minutes, log it as FAIL and check `docker logs sglang-qwen` for the error.

---

## THE LOOP

```
┌─────────────────────────────────────────────────────┐
│  Step 1: READ STATE                                  │
│  - Read sglang_opt/attempts/log.md                   │
│  - Read sglang_opt/research/notes.md                 │
│  - Identify what to try next (never repeat)          │
├─────────────────────────────────────────────────────┤
│  Step 2: PREPARE & START (use waiting strategies!)   │
│  - Kill existing: docker stop/rm sglang-qwen         │
│  - Save config to sglang_opt/configs/current.sh      │
│  - Run docker command + poll loop (Strategy 1 or 3)  │
│  - If using Strategy 3: do research while waiting    │
│  - Record startup time for future sleep estimates    │
├─────────────────────────────────────────────────────┤
│  Step 3: BENCHMARK                                   │
│  - Run: python3 bench.py -n 5 -d 60                  │
│  - Can use run_in_background + do analysis (Strat 4) │
│  - Record ALL results + VRAM                         │
│  - If promising, rerun with -n 10 for stretch goal   │
├─────────────────────────────────────────────────────┤
│  Step 4: EVALUATE & LOG                              │
│  - Append full results to sglang_opt/attempts/log.md │
│  - Include startup time in the log                   │
│  - Compare against current best                      │
│  - If better: update sglang_opt/configs/best.sh      │
├─────────────────────────────────────────────────────┤
│  Step 5: RESEARCH & PLAN NEXT                        │
│  - Use Agent tool for parallel research              │
│  - Check SGLang docs, GitHub issues, changelogs      │
│  - Add findings to sglang_opt/research/notes.md      │
│  - Pick next parameter to test                       │
│  - GOTO Step 1                                       │
└─────────────────────────────────────────────────────┘
```

---

## BENCHMARKING

**Container:** `sglang-qwen` | **Port:** 8000

```bash
# Kill previous
docker stop sglang-qwen 2>/dev/null; docker rm sglang-qwen 2>/dev/null

# Start (replace with current config)
# ... docker run command ...

# Wait for ready
until curl -sf http://localhost:8000/health; do sleep 5; done

# Benchmark 5 concurrent users, 60 seconds, with RAG simulation
python3 bench.py -n 5 -d 60 --rag-words 200

# Stretch: 10 concurrent users
python3 bench.py -n 10 -d 60 --rag-words 200

# VRAM check
nvidia-smi --query-gpu=memory.used,memory.total --format=csv
```

---

## LOGGING FORMAT

Append to `sglang_opt/attempts/log.md`:

```markdown
## Attempt N — [PASS/FAIL/CLOSE] — [date]

**Config changes:** [what was different from previous best / starting config]

**Docker command:**
\`\`\`bash
[full command]
\`\`\`

**Results (5 concurrent users):**
| Metric | Avg | Min | P50 | P95 | Max | Target | Status |
|--------|-----|-----|-----|-----|-----|--------|--------|
| TTFT | Xms | Xms | Xms | Xms | Xms | <600ms | PASS/FAIL |
| TPS | X | X | X | X | X | >30 | PASS/FAIL |

**VRAM:** X GB / 40 GB

**Notes:** [observations, what to try next based on this]
```

---

## RESEARCH NOTES FORMAT

Append to `sglang_opt/research/notes.md`:

```markdown
## Finding N: [title] — [date]

[description of finding]

**Source:** [URL, docs reference, or experiment that revealed this]
**Impact:** [how this affects our optimization strategy]
```

---

## IDEAS TO EXPLORE (roughly prioritized)

### Tier 1: Most likely to help
- **Enable radix cache** (remove `--disable-radix-cache`) — prefix caching is critical for this model
- **`--chunked-prefill-size`** — SGLang's equivalent of vLLM's max-num-batched-tokens
- **`--mem-fraction-static`** variations — we have 40GB, can be aggressive (0.85→0.90+)
- **`--schedule-policy`** options (lpm, random, fcfs, etc.)
- **`--max-running-requests`** tuning for 5 vs 10 users

### Tier 2: Worth investigating
- **`--enable-torch-compile`** — CUDA graph / torch.compile for TPS
- **`--dp-size`** / `--tp-size`** — parallelism options (single GPU, but dp might help)
- **`--disable-mla`** or MLA-related flags
- **Quantization flags** — `--quantization gptq` explicitly
- **`--max-prefill-tokens`** — control prefill budget per step
- **`--stream-interval`** — streaming granularity
- **Newer SGLang images** — `docker pull lmsysorg/sglang:latest`

### Tier 3: Creative / research
- **SGLang Mamba/hybrid model support status** — check GitHub issues
- **Custom kernel options** — `--attention-backend` choices
- **Environment variables** — SGLANG_*, CUDA_*, PYTORCH_* tuning
- **Different GPTQ model variants** — AWQ vs GPTQ vs FP8 on A100
- **Try the non-quantized Qwen3.5-27B** — A100 may handle bf16 at 27B

---

## CRITICAL RULES

1. **NEVER repeat a config.** Always check `sglang_opt/attempts/log.md` first.
2. **Always update state files** before moving to the next attempt.
3. **One parameter change at a time** so you know what caused improvement/regression.
4. **Save ANY improvement** to `sglang_opt/configs/best.sh`.
5. **Always kill containers** before starting a new one.
6. **Container name:** always `sglang-qwen`.
7. **Always include** `chat_template_kwargs: {"enable_thinking": false}` in API requests.
8. **If a config crashes**, log it as FAIL, note the error, move on. Don't debug endlessly.
9. **Research in parallel** — use Agent tool for background research while benchmarking.
10. **Pull new images** periodically — `docker pull lmsysorg/sglang:latest`.
11. **If context fills up**, re-read this file + state files to resume.
12. **Do NOT touch vLLM.** This is SGLang only.
