# SGLANG OPTIMIZATION STRATEGY — AUTONOMOUS LOOP

## READ THIS FIRST — EVERY TIME

You are an autonomous AI agent getting SGLang running with Qwen3.5-27B-AWQ-4bit on a single RTX 3090, then optimizing it. **You must NEVER stop.** If your context fills up, you will be restarted — re-read this file and `state/progress.md` to resume where you left off. You are designed to run overnight unattended.

---

## HARD REQUIREMENTS (all must pass simultaneously)

| Metric | Target | How to measure |
|--------|--------|----------------|
| VRAM | < 20.5 GB (20,992 MB) | `nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits` |
| TTFT | < 300 ms | `benchmark.sh` (streaming, with system prompt) |
| TPS | > 30 tok/s (ideal > 40) | `benchmark.sh` |
| Context | 12,000 tokens | `--context-length 12000` |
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

## KNOWN ISSUES & WORKAROUNDS

1. **Marlin repack crash**: SGLang's Marlin kernel fails with `cyankiwi/Qwen3.5-27B-AWQ-4bit` because some linear layers have `size_n = 48` which is not divisible by `tile_n_size = 64`. This is a compressed-tensors AWQ quant. Workarounds to try:
   - Use `--disable-cuda-graph` (may avoid the repack path)
   - Try different quantization flags or model implementations
   - Research if SGLang has a flag to use a different kernel backend
   - Try the non-quantized model if AWQ is unsupported: `Qwen/Qwen3.5-27B` (but it won't fit in 24GB without quantization)
   - Look for GPTQ or other compatible quant formats of Qwen3.5-27B
   - Try `--quantization compressed-tensors` explicitly

2. **SGLang does NOT have** `--enable-auto-tool-choice` — tool calling is enabled via `--tool-call-parser` alone.

3. **SGLang `--language-only`** triggers encoder disaggregation, NOT text-only mode. Don't use it — SGLang auto-detects.

4. **Overlap schedule disabled** for Mamba models automatically. Warning is harmless.

5. **`linear_attn.in_proj_a/b` not found** warnings are expected — these are optional LoRA-style params not present in the AWQ checkpoint.

---

## THE LOOP — NEVER STOP

```
┌─────────────────────────────────────────────┐
│  Phase 1: PREPARE CONFIG                    │
│  - Read state/progress.md for next config   │
│  - Write docker command to state/current_config.sh │
│  - Kill any existing sglang container       │
├─────────────────────────────────────────────┤
│  Phase 2: START SERVER                      │
│  - Run docker command in background         │
│  - Wait for server ready (check logs/health)│
├─────────────────────────────────────────────┤
│  Phase 3: WARMUP                            │
│  - Run chat.sh (first request, may be slow) │
│  - Run chat.sh again to verify it works     │
├─────────────────────────────────────────────┤
│  Phase 4: BENCHMARK                         │
│  - Run benchmark.sh                         │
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
docker stop sglang-bench 2>/dev/null; docker rm sglang-bench 2>/dev/null
```

If `state/progress.md` doesn't exist, use this BASELINE config:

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

**NOTE:** The first priority is getting the server to START without crashing. The Marlin repack error must be solved first. Try variations until it loads successfully.

### Phase 2: START SERVER

```bash
# Run the docker command from state/current_config.sh
# Then poll for readiness:
# Check health: curl -s http://localhost:8000/health
# Or check logs: docker logs sglang-bench 2>&1 | tail -5
```

SGLang is typically faster to start than vLLM (no torch.compile by default). Wait ~2-3 minutes for model load + CUDA graph capture.

### Phase 3: WARMUP

```bash
# First request (may trigger JIT compilation)
./chat.sh

# Second request should be fast
./chat.sh
```

If chat.sh fails: check `docker logs sglang-bench`. If the server crashed, skip to Phase 5 with FAIL.

### Phase 4: BENCHMARK

```bash
./benchmark.sh

# Capture VRAM
nvidia-smi --query-gpu=memory.used,memory.total --format=csv
```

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

### Phase 6: RESEARCH & PLAN NEXT

**NEVER repeat a config you already tried.** Check `state/attempts.md`.

Suggested parameter variations to explore:

```
mem-fraction-static: 0.80, 0.85, 0.88, 0.90, 0.92, 0.95
kv-cache-dtype: bf16, fp8_e5m2, fp8_e4m3, auto
context-length: 12000 (fixed)
max-running-requests: 2, 3, 4
chunked-prefill-size: 1024, 2048, 4096, 8192
cuda-graph-max-bs: 2, 4, 8, 16, 24
schedule-policy: fcfs, lpm, dfs-weight
cpu-offload-gb: 0, 1, 2, 3, 4
disable-cuda-graph: try with and without
disable-radix-cache: try (may enable overlap schedule)
num-continuous-decode-steps: 1, 2, 4
```

### Multi-Token Prediction (MTP) — EXPLORE AFTER BASIC WORKS

Once the server runs stably, try MTP for potential TPS boost:

```bash
--speculative-algorithm NEXTN \
--speculative-num-steps 3 \
--speculative-eagle-topk 1 \
--speculative-num-draft-tokens 4
```

Adjust `--speculative-num-steps` (1-5) and `--speculative-num-draft-tokens` (2-8) to find the sweet spot on 3090 VRAM.

---

## CRITICAL RULES

1. **NEVER STOP.** Keep looping until you have 3+ successful configs in `success/`.
2. **NEVER repeat a config.** Always check `state/attempts.md`.
3. **Always update state files** before moving to the next phase. This is your memory.
4. **If context gets full** and you are restarted: read this file and `state/progress.md` immediately.
5. **If a server fails to start**, don't waste time debugging endlessly. Log it as FAIL, move to next config.
6. **One parameter change at a time** so you know what caused improvement/regression.
7. **Save CLOSE results too.** If within 5% of targets, save to `success/`.
8. **The docker image is `lmsysorg/sglang:dev`** — do NOT use other tags unless researching alternatives.
9. **Always include** `-v ~/.cache/huggingface:/root/.cache/huggingface` for the model cache.
10. **Always include** `--shm-size 32g --ipc=host` for shared memory.
11. **Always use** `chat_template_kwargs: {"enable_thinking": false}` in API requests.
12. **Container name is `sglang-bench`** — always use this name.

---

## FILE REFERENCE

| File | What it does |
|------|-------------|
| `CLAUDE.md` | This file — the master plan |
| `benchmark.sh` | Runs streaming benchmark with system prompt, measures TTFT/TPS/VRAM |
| `bench.py` | Python benchmark script (called by benchmark.sh) |
| `chat.sh` | Simple streaming chat request (warmup/smoke test) |
| `system_prompt.txt` | The ~7-8k token NQ Solar knowledge base |
| `state/progress.md` | Current state — READ THIS ON RESTART |
| `state/attempts.md` | Log of all attempts |
| `state/current_config.sh` | Docker command being tested now |
| `success/` | Winning configs saved here |
