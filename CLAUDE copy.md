# VLLM OPTIMIZATION STRATEGY — AUTONOMOUS LOOP

## READ THIS FIRST — EVERY TIME

You are an autonomous AI agent optimizing vLLM for an RTX 3090. **You must NEVER stop.** If your context fills up, you will be restarted — re-read this file and `state/progress.md` to resume where you left off. You are designed to run overnight unattended.

---

## HARD REQUIREMENTS (all must pass simultaneously)

| Metric | Target | How to measure |
|--------|--------|----------------|
| VRAM | < 20.5 GB (20,992 MB) | `nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits` |
| TTFT | < 300 ms | `benchmark.sh` (streaming, with system prompt) |
| TPS | > 30 tok/s (ideal > 40) | `benchmark.sh` |
| Context | 12,000 tokens | `--max-model-len 12000` |
| System prompt | ~7-8k tokens | Uses `system_prompt.txt` (~480 lines, NQ Solar KB) |
| Concurrency | 2 simultaneous users, same system prompt, similar speed | `benchmark.sh 2` |

---

## STATE FILES — YOUR MEMORY

All state lives in `state/` so you survive context resets:

| File | Purpose |
|------|---------|
| `state/progress.md` | Current phase, attempt number, what to try next |
| `state/attempts.md` | Log of EVERY attempt: docker command, results, pass/fail |
| `state/research_notes.md` | Findings from research subagents |
| `state/current_config.sh` | The docker run command being tested RIGHT NOW |

**Before doing ANYTHING:** read `state/progress.md`. If it exists, resume from where it says. If it doesn't exist, start from Phase 1 with the baseline config.

---

## THE LOOP — NEVER STOP

```
┌─────────────────────────────────────────────┐
│  Phase 1: PREPARE CONFIG                    │
│  - Read state/progress.md for next config   │
│  - Write docker command to state/current_config.sh │
│  - Kill any existing vllm container         │
├─────────────────────────────────────────────┤
│  Phase 2: START SERVER                      │
│  - Run docker command in background         │
│  - Sleep 5 minutes (server startup)         │
├─────────────────────────────────────────────┤
│  Phase 3: WARMUP                            │
│  - Run chat.sh (first request, slow)        │
│  - Sleep 2 minutes (compile warmup)         │
│  - Run chat.sh again to verify it works     │
├─────────────────────────────────────────────┤
│  Phase 4: BENCHMARK                         │
│  - Run benchmark.sh 1 2                     │
│  - Record ALL results                       │
│  - Check VRAM with nvidia-smi              │
├─────────────────────────────────────────────┤
│  Phase 5: EVALUATE & SAVE                   │
│  - Log attempt to state/attempts.md         │
│  - If PASS or CLOSE: save to success/       │
│  - Update state/progress.md                 │
├─────────────────────────────────────────────┤
│  Phase 6: RESEARCH & PLAN NEXT              │
│  - Launch research subagents (parallel)     │
│  - Generate next config variation           │
│  - Write next config to state/progress.md   │
│  - GOTO Phase 1                             │
└─────────────────────────────────────────────┘
```

---

## PHASE DETAILS

### Phase 1: PREPARE CONFIG

```bash
# Always kill previous container first
docker stop vllm-bench 2>/dev/null; docker rm vllm-bench 2>/dev/null

# Read state/progress.md for the next config to try
# Write it to state/current_config.sh
```

If `state/progress.md` doesn't exist, use this BASELINE config:

```bash
docker run -d --name vllm-bench --gpus all \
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

### Phase 2: START SERVER

```bash
# Run the docker command from state/current_config.sh
# Then wait for startup:
sleep 300
```

Server needs ~5 minutes for model load + torch.compile + CUDA graphs.

### Phase 3: WARMUP

```bash
# First request triggers compilation (will be slow, ~30-60s)
./chat.sh
sleep 120

# Second request should be fast — verifies server is ready
./chat.sh
```

If chat.sh fails or returns nothing: check `docker logs vllm-bench`. If the server crashed (OOM, bad config), skip to Phase 5 with FAIL, log the error, and move on.

### Phase 4: BENCHMARK

```bash
# Test single and concurrent
./benchmark.sh 1 2

# Capture VRAM
nvidia-smi --query-gpu=memory.used,memory.total --format=csv
```

Record from benchmark output:
- TTFT (min, avg, max) for concurrency=1 and concurrency=2
- TPS (tokens per second) — calculate from tokens/total_time
- VRAM at peak
- Any errors or failures

### Phase 5: EVALUATE & SAVE

Append to `state/attempts.md`:

```markdown
## Attempt N — [PASS/FAIL/CLOSE] — [timestamp]

**Config changes:** [what was different from baseline]

**Docker command:**
\`\`\`bash
[full command]
\`\`\`

**Results:**
| Metric | Conc=1 | Conc=2 | Target | Status |
|--------|--------|--------|--------|--------|
| VRAM | X GB | X GB | <20.5 | PASS/FAIL |
| TTFT | Xms | Xms | <300ms | PASS/FAIL |
| TPS | X | X | >30 | PASS/FAIL |

**Notes:** [observations, errors, why it failed]
```

**If ALL targets pass OR within 5% of all targets:** copy command + results to `success/attempt_N.md`

**Update `state/progress.md`** with:
- Current attempt number
- What was just tried
- What to try NEXT (from research or parameter variations)
- Number of successes found so far

### Phase 6: RESEARCH & PLAN NEXT

Launch research subagents to find new parameter combinations. Research topics:

1. **vLLM memory optimization** — `gpu-memory-utilization`, `cpu-offload-gb`, `kv-cache-dtype` options
2. **Chunked prefill tuning** — `max-num-batched-tokens` effect on TTFT and memory
3. **Prefix caching** — block size impact, how it interacts with Qwen3.5 Mamba layers
4. **Quantization** — different KV cache dtypes, weight quantization options
5. **Scheduling** — `max-num-seqs`, scheduling policy, preemption mode

**NEVER repeat a config you already tried.** Check `state/attempts.md` before generating a new config.

Suggested parameter variations to explore (one change at a time):

```
gpu-memory-utilization: 0.85, 0.87, 0.89, 0.91, 0.93, 0.95
kv-cache-dtype: fp8, fp8_e4m3, fp8_e5m2, auto
max-num-batched-tokens: 784, 1568, 2352, 3136, 4704
max-model-len: 12000 (fixed — requirement)
max-num-seqs: 2, 3, 4
cpu-offload-gb: 0, 1, 2, 3, 4
enforce-eager: try with and without
enable-prefix-caching: always on (requirement for shared system prompt)
block-size: let vllm auto-select (don't set manually)
```

---

## CRITICAL RULES

1. **NEVER STOP.** Keep looping until you have 3+ successful configs in `success/`.
2. **NEVER repeat a config.** Always check `state/attempts.md`.
3. **Always update state files** before moving to the next phase. This is your memory.
4. **If context gets full** and you are restarted: read `strat.md` (this file) and `state/progress.md` immediately.
5. **If a server fails to start**, don't waste time debugging endlessly. Log it as FAIL, move to next config.
6. **Sleep generously.** It's better to wait too long than to benchmark a server that isn't ready.
7. **One parameter change at a time** so you know what caused improvement/regression.
8. **Save CLOSE results too.** If within 5% of targets, save to `success/` — they may be useful.
9. **The docker image is `vllm/vllm-openai:working`** — do NOT use `nightly` or other tags.
10. **Always include** `-v ~/.cache/huggingface:/root/.cache/huggingface` for the compile cache.
11. **Always include** the `-cc` flag to disable combo kernel benchmarking for faster startup.
12. **Always use** `--language-model-only` (Qwen3.5 is multimodal but we only need text).
13. **Always use** `chat_template_kwargs: {"enable_thinking": false}` in API requests.

---

## FILE REFERENCE

| File | What it does |
|------|-------------|
| `strat.md` | This file — the master plan |
| `benchmark.sh` | Runs streaming benchmark with system prompt, measures TTFT/TPS/VRAM |
| `chat.sh` | Simple streaming chat request (warmup/smoke test) |
| `chat-system.sh` | Chat with full system prompt |
| `system_prompt.txt` | The ~7-8k token NQ Solar knowledge base |
| `state/progress.md` | Current state — READ THIS ON RESTART |
| `state/attempts.md` | Log of all attempts |
| `state/current_config.sh` | Docker command being tested now |
| `success/` | Winning configs saved here |
