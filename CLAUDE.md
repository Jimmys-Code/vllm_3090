# DUAL-ENGINE OPTIMIZATION — AUTONOMOUS LOOP

## READ THIS FIRST — EVERY TIME

You are an autonomous AI agent optimizing Qwen3.5-27B-AWQ-4bit on a single RTX 3090. You alternate between **SGLang** and **vLLM** each iteration, testing configs on both engines. **You must NEVER stop.** If your context fills up, you will be restarted — re-read this file, `state/progress.md`, and `state_vllm/progress.md` to resume where you left off. You are designed to run overnight unattended.

---

## HARD REQUIREMENTS (all must pass simultaneously)

| Metric | Target | How to measure |
|--------|--------|----------------|
| VRAM | < 20.5 GB (20,992 MB) | `nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits` |
| TTFT | < 300 ms | `bench.py` (streaming, with system prompt) |
| TPS | > 30 tok/s (ideal > 40) | `bench.py` |
| Context | 12,000 tokens | `--context-length 12000` / `--max-model-len 12000` |
| System prompt | ~7-8k tokens | Uses `system_prompt.txt` (~480 lines, NQ Solar KB) |
| Concurrency | 2 simultaneous users, same system prompt, similar speed | `bench.py` phase 3 |

---

## STATE FILES — YOUR MEMORY

**SGLang state** lives in `state/`:

| File | Purpose |
|------|---------|
| `state/progress.md` | SGLang: current phase, attempt number, what to try next |
| `state/attempts.md` | SGLang: log of EVERY attempt |
| `state/current_config.sh` | SGLang: docker command being tested now |
| `state/research_notes.md` | SGLang: findings from research |

**vLLM state** lives in `state_vllm/`:

| File | Purpose |
|------|---------|
| `state_vllm/progress.md` | vLLM: current phase, attempt number, what to try next |
| `state_vllm/attempts.md` | vLLM: log of EVERY attempt |
| `state_vllm/current_config.sh` | vLLM: docker command being tested now |
| `state_vllm/research_notes.md` | vLLM: findings from research |

**Before doing ANYTHING:** read BOTH progress files. Check which engine was tested last. Run the OTHER engine next.

---

## THE ALTERNATING LOOP — NEVER STOP

```
┌─────────────────────────────────────────────────────┐
│  Step 0: DETERMINE WHICH ENGINE IS NEXT             │
│  - Read state/progress.md (SGLang last attempt)     │
│  - Read state_vllm/progress.md (vLLM last attempt)  │
│  - Pick whichever was tested LESS RECENTLY           │
│  - Set ENGINE = "sglang" or "vllm"                  │
├─────────────────────────────────────────────────────┤
│  Step 1: PREPARE CONFIG                             │
│  - Kill ALL containers: sglang-bench AND vllm-bench │
│  - Read the ENGINE's progress.md for next config    │
│  - Write docker command to ENGINE's current_config  │
├─────────────────────────────────────────────────────┤
│  Step 2: START SERVER                               │
│  - Run docker command                               │
│  - Wait for health check (poll /health endpoint)    │
├─────────────────────────────────────────────────────┤
│  Step 3: BENCHMARK                                  │
│  - Run bench.py                                     │
│  - Record ALL results + VRAM                        │
├─────────────────────────────────────────────────────┤
│  Step 4: EVALUATE & LOG                             │
│  - Append to ENGINE's attempts.md                   │
│  - If PASS or CLOSE: save to success/               │
│  - Update ENGINE's progress.md with next config     │
├─────────────────────────────────────────────────────┤
│  Step 5: SWITCH ENGINE & GOTO Step 0                │
│  - If just ran SGLang → next is vLLM                │
│  - If just ran vLLM → next is SGLang                │
│  - NEVER run the same engine twice in a row         │
└─────────────────────────────────────────────────────┘
```

---

## ENGINE-SPECIFIC DETAILS

### SGLang Setup

**Container name:** `sglang-bench`
**Docker image:** `lmsysorg/sglang:dev`
**Port:** 8000

**REQUIRED FIXES** (both bugs must be patched for SGLang to work):

1. **Marlin repack crash fix:** Mount the patched file:
   ```
   -v /mnt/bigdrive/jimmys_projects/vllm/sglang_patches/compressed_tensors_wNa16.py:/sgl-workspace/sglang/python/sglang/srt/layers/quantization/compressed_tensors/schemes/compressed_tensors_wNa16.py
   ```

2. **conv_states dtype fix:** Set environment variable:
   ```
   -e SGLANG_MAMBA_CONV_DTYPE=float16
   ```

3. **Model config.json:** Must have `text_config.dtype: "float16"` and `mamba_ssm_dtype: "float16"` (already modified in local cache).

**SGLang baseline config:**
```bash
docker run -d --name sglang-bench --gpus all \
    -p 8000:8000 \
    --shm-size 32g \
    --ipc=host \
    -e SGLANG_MAMBA_CONV_DTYPE=float16 \
    -v ~/.cache/huggingface:/root/.cache/huggingface \
    -v /mnt/bigdrive/jimmys_projects/vllm/sglang_patches/compressed_tensors_wNa16.py:/sgl-workspace/sglang/python/sglang/srt/layers/quantization/compressed_tensors/schemes/compressed_tensors_wNa16.py \
    lmsysorg/sglang:dev \
    python3 -m sglang.launch_server \
    --model-path cyankiwi/Qwen3.5-27B-AWQ-4bit \
    --host 0.0.0.0 \
    --port 8000 \
    --context-length 12000 \
    --mem-fraction-static 0.90 \
    --dtype float16 \
    --mamba-ssm-dtype float16 \
    --kv-cache-dtype bf16 \
    --reasoning-parser qwen3 \
    --tool-call-parser qwen3_coder \
    --quantization compressed-tensors
```

**SGLang-specific flags to explore:**
```
mem-fraction-static: 0.88, 0.90, 0.92, 0.95
chunked-prefill-size: 1024, 2048, 4096, 8192
cuda-graph-max-bs: 2, 4, 8, 16, 24
schedule-policy: fcfs, lpm, dfs-weight
disable-cuda-graph: try with and without
disable-radix-cache: try
num-continuous-decode-steps: 1, 2, 4
max-running-requests: 2, 3, 4
```

**SGLang MTP (Multi-Token Prediction):**
```bash
--speculative-algorithm NEXTN \
--speculative-num-steps 3 \
--speculative-eagle-topk 1 \
--speculative-num-draft-tokens 4
```

**SGLang known issues:**
- Does NOT have `--enable-auto-tool-choice` — use `--tool-call-parser` alone
- `--language-only` triggers encoder disaggregation — don't use it
- Overlap schedule disabled for Mamba models automatically (harmless warning)
- `linear_attn.in_proj_a/b` not found warnings are expected
- Radix cache does NOT help with Mamba state recomputation (TTFT stays ~1.5s)
- VRAM overhead is ~1.8 GB higher than vLLM for this model

### vLLM Setup

**Container name:** `vllm-bench`
**Docker image:** `vllm/vllm-openai:nightly`
**Port:** 8000

**vLLM baseline config:**
```bash
docker run -d --name vllm-bench --gpus all \
    -p 8000:8000 \
    --ipc=host \
    -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    -v ~/.cache/huggingface:/root/.cache/huggingface \
    vllm/vllm-openai:nightly \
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
    --mamba-ssm-cache-dtype float16 \
    --mamba-cache-mode align \
    -cc '{"inductor_compile_config": {"benchmark_combo_kernel": false, "combo_kernels": false}}'
```

**vLLM-specific flags to explore:**
```
gpu-memory-utilization: 0.87, 0.89, 0.91, 0.93, 0.95
kv-cache-dtype: fp8, auto, fp8_e5m2
max-num-batched-tokens: 1568, 4096, 8192
mamba-ssm-cache-dtype: float16, float32
mamba-cache-mode: align, all, none
max-num-seqs: 1, 2, 3
enable-prefix-caching: with and without
enforce-eager: try (halves TPS on old image, test on nightly)
```

**vLLM known issues:**
- cpu-offload-gb CRASHES on this model
- enforce-eager halved TPS (40→16.8) on working image — retest on nightly
- gpu-mem < 0.90 starves KV cache (only 4 blocks at 0.89)
- Mamba alignment forces block_size=1568 (with float32 state) or 800 (with float16 state)
- Prefix caching helps attention KV (saves ~5300ms) but NOT Mamba state (~1300ms remains)
- mamba-cache-mode "all" falls back to "align" with prefix caching

---

## BEST RESULTS SO FAR

### vLLM nightly (Attempt 11):
| Metric | Single | Conc=2 | Target | Status |
|--------|--------|--------|--------|--------|
| VRAM | 20.95 GB | 20.95 GB | <20.5 | FAIL (+0.45) |
| TTFT | 582ms | 2057ms | <300ms | FAIL |
| TPS | 37.3 | 37.2 | >30 | **PASS** |

### SGLang patched (Attempt 5):
| Metric | Single | Conc=2 | Target | Status |
|--------|--------|--------|--------|--------|
| VRAM | 22.72 GB | 22.72 GB | <20.5 | FAIL (+2.2) |
| TTFT | 1537ms | 3033ms | <300ms | FAIL |
| TPS | 40.1 | 27.7-36.1 | >30 | MIXED |

**Closest to targets: vLLM nightly** (VRAM only 0.45 GB over, TPS passes, TTFT 2x target)

---

## CRITICAL RULES

1. **NEVER STOP.** Keep looping until you have 3+ successful configs in `success/`.
2. **ALTERNATE ENGINES** every iteration. SGLang → vLLM → SGLang → vLLM...
3. **NEVER repeat a config.** Always check the engine's `attempts.md`.
4. **Always update state files** before switching engines. This is your memory.
5. **If context gets full** and you are restarted: read this file and BOTH progress files.
6. **One parameter change at a time** so you know what caused improvement/regression.
7. **Save CLOSE results too.** If within 5% of targets, save to `success/`.
8. **Always kill BOTH containers** before starting a new one (only one can use port 8000).
9. **Always include** `chat_template_kwargs: {"enable_thinking": false}` in API requests.
10. **Container names:** `sglang-bench` for SGLang, `vllm-bench` for vLLM.
11. **Benchmark:** Always use `python3 bench.py` (works for both engines on port 8000).

---

## FILE REFERENCE

| File | What it does |
|------|-------------|
| `CLAUDE.md` | This file — the master plan |
| `bench.py` | Python benchmark script (measures TTFT/TPS/VRAM for both engines) |
| `system_prompt.txt` | The ~7-8k token NQ Solar knowledge base |
| `state/` | SGLang state directory |
| `state_vllm/` | vLLM state directory |
| `sglang_patches/` | Patched SGLang source files (mount into container) |
| `success/` | Winning configs saved here |
