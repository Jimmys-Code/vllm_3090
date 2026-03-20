# Knowledge Dump: Serving Qwen3.5-27B on SGLang

Everything learned from ~50+ optimization attempts over one overnight session. This is raw, practical knowledge for anyone trying to serve this model (or similar hybrid GDN+Attention models) on SGLang.

---

## The Model: Qwen3.5-27B

### It's NOT a Transformer

Qwen3.5-27B is a **hybrid Gated Delta Network (GDN) + Attention** model. This is critical — most LLM serving optimizations assume pure transformers and don't apply here.

- **64 total layers:** 48 GDN layers + 16 full attention layers
- **Grouped as:** 16 groups of (3 GDN + 1 Attention)
- **GDN layers** are recurrent (like Mamba/SSM) — they maintain state that must be updated sequentially
- **Attention layers** are standard GQA (24 Q heads, 4 KV heads, dim 256)
- SGLang treats GDN layers using its "Mamba" infrastructure, but the kernels are different (Triton FLA, not Mamba2)

### The Quantization Trap

The official `Qwen/Qwen3.5-27B-GPTQ-Int4` is **misleadingly named**. It's NOT fully INT4:

```json
"dynamic": {
    "*:.*attn.*": {"bits": "bf16"},
    "*:.*shared_expert.*": {},
    "*:.*mtp.*": {},
    "*:.*visual.*": {}
}
```

**Only MLP layers are INT4. All 48 GDN layers and 16 attention layers stay in bf16.**

- Effective weight reads per decode step: **~28 GB** (not 14 GB!)
- On-disk size: ~30 GB
- This is the #1 performance bottleneck — you're reading 28 GB through 2 TB/s bandwidth every decode step

### The Better Model: cyankiwi/Qwen3.5-27B-AWQ-BF16-INT4

This model uses `compressed-tensors` format and quantizes more layers than the official GPTQ:
- Weight size: **26.3 GB** (vs 28.9 GB)
- More KV cache headroom: 79k tokens vs 67k
- More Mamba cache slots: 58 vs 50
- **TPS improvement: ~3-4 tok/s higher** across the board

**BUT** it requires a bug fix (PR #20370) to load on SGLang. See SETUP_GUIDE.md.

### Why the AWQ Model Crashes Without the Fix

Three tiny GDN projection matrices (`in_proj_a`, `in_proj_b`, `in_proj_ba`) have output dimension 48 (or 32 on some variants). Marlin's GEMM kernel requires output dimensions divisible by 64.

The bug: SGLang's weight name mapping causes the quantization "ignore" rules to miss these layers, so they get quantized and hit the Marlin alignment check. The fix (PR #20370) corrects the name mapping so these layers stay in bf16.

---

## SGLang Flags That Matter (Ranked by Impact)

### Tier 1: Massive Impact

**`--mamba-scheduler-strategy extra_buffer`** (+ `--page-size 64` or `128`)
- **THE single biggest optimization.** Enables overlap scheduling for GDN layers.
- Without it: TTFT ~486ms, TPS ~22.6
- With it: TTFT ~250ms, TPS ~29.7
- That's a **48% TTFT reduction and 31% TPS improvement** in one flag.
- The `extra_buffer` strategy allocates 2x Mamba state memory per running request (ping-pong buffers) to allow prefill and decode to overlap.
- `--page-size` must be set with `extra_buffer`. Valid values: 64, 128, 256. We found **128 is the sweet spot** (best TPS/stability balance).
- Default (`no_buffer`) disables overlap scheduling entirely — never use it for production.

**`--mamba-ssm-dtype float16`**
- Halves the GDN state memory per cache slot (from ~152 MB to ~76 MB per request across 48 layers)
- Doubles the number of Mamba cache slots (17→35 at 0.85 mem)
- No observed quality loss (confirmed across hundreds of requests)
- Always use this.

**`--max-running-requests 6`** (for 5 concurrent users)
- Limits concurrent requests to 5 decode + 1 prefill slot
- **Prevents multi-prefill bursts** that cause TTFT spikes
- Without it (default 10): TTFT spikes to 1400-1700ms when all 5 users submit simultaneously
- With it: TTFT spikes typically 750-1000ms, occasionally sub-700ms
- Rule of thumb: set to `num_users + 1`

### Tier 2: Moderate Impact

**`--mamba-track-interval N`** (default 256)
- Controls how often GDN state is checkpointed during decode
- Directly affects the **sawtooth TTFT pattern**: between checkpoints, TTFT grows linearly as more state needs recomputation; at the checkpoint boundary, it drops
- Lower interval = less TTFT variance but more checkpoint overhead
- Higher interval = more TTFT variance but less overhead (higher TPS)
- **384** was our sweet spot for RAG workloads (250 extra tokens per request)
- Must be divisible by `page-size`
- The FLA kernel internally uses 64-token chunks, so intervals that are multiples of 64 are most efficient

**`--enable-torch-compile --enable-piecewise-cuda-graph`**
- Together they give **+2-3 TPS** by JIT-optimizing GDN kernels and improving CUDA graph coverage
- `torch-compile` alone adds ~90 seconds to startup (JIT compilation)
- `piecewise-cuda-graph` captures graphs for variable token counts, not just fixed batch sizes
- Known to use more memory during compilation — may need to lower `mem-fraction-static` by 0.01-0.02

**`--quantization moe_wna16`**
- Officially recommended by Qwen team for this model's mixed-quantization architecture
- Tells SGLang to handle INT4 and bf16 layers correctly
- +1-2 TPS improvement
- Only tested with GPTQ model; may or may not help with AWQ

**`--mem-fraction-static 0.91`**
- Sweet spot for A100 40GB
- **0.90:** Less TPS (less cache), better TTFT variance
- **0.91:** Best balance
- **0.92:** Higher TPS peak but worse TTFT spikes
- **0.93+:** Worse — too little headroom for CUDA operations
- **0.85 and below:** Too little cache, performance drops significantly

### Tier 3: Small or No Impact

**`--kv-cache-dtype fp8_e5m2`**
- Doubles KV cache token capacity (67k→134k)
- **Negligible TPS impact** — KV cache bandwidth is only 1-2% of total weight reads
- The bottleneck is the 28 GB weight reads, not the ~330 MB KV reads
- Don't bother unless you need very long conversations (10k+ tokens)

**`--schedule-policy lpm`**
- Longest Prefix Match scheduling — prioritizes requests sharing cached prefixes
- Only helps when requests share a substantial common prefix
- With random RAG context, there's nothing to share — no benefit
- `fcfs` (default) is fine for most workloads

**`--chunked-prefill-size N`**
- Controls prefill chunk granularity
- Smaller chunks (1024-2048) slightly reduce TTFT spikes but hurt TPS
- Larger chunks (4096, default) slightly help TPS but bigger spikes
- **Dynamic chunking** (`--enable-dynamic-chunking`) didn't help
- Not worth tuning — the impact is marginal compared to the Tier 1 flags

**`--stream-interval 2`**
- Buffers 2 tokens before streaming to client
- Inconsistent results — sometimes helps TPS, sometimes hurts
- Can cause TPS measurement anomalies in benchmarks

**`--num-continuous-decode-steps N`**
- Batches N decode steps before re-checking scheduler
- Values >1 consistently hurt TTFT without meaningfully helping TPS
- Leave at default (1)

---

## Things That Don't Work

### NEXTN Speculative Decoding
- **TPS: 34.4 (passes!)** but **TTFT: 1365ms (catastrophic)**
- The MTP head adds inherent prefill overhead to EVERY request
- Even with minimal settings (steps=1, drafts=2), TTFT is still 1300ms+
- The overhead is in loading/initializing the MTP head, not proportional to speculation depth
- OOMs at mem-fraction > 0.82 (MTP head needs ~2-3 GB extra)
- **Verdict:** Incompatible with low-TTFT requirements

### NGRAM Speculative Decoding
- Crashes: `NgramVerifyInput has no attribute 'topk'`
- Bug tracked in SGLang #20721 (still open as of March 2026)
- Dead end until fixed

### AWQ Model (without PR fix)
- Crashes: `size_n = 48 is not divisible by tile_n_size = 64`
- Marlin kernel alignment issue for GDN projection layers
- **Fixed by PR #20370** (mount the patched `qwen3_5.py`)

### FP8 Model on A100
- `Qwen/Qwen3.5-27B-FP8` loads but performs WORSE than GPTQ
- A100 has no FP8 tensor cores (that's H100/Hopper)
- Falls back to Marlin weight-only decompression with bf16 compute
- Effective weight size similar (~27 GB) with more overhead
- **Only useful on H100/H200 with native FP8 support**

### Nightly Dev Image (`lmsysorg/sglang:dev`)
- 25 days newer than `latest` (v0.5.9)
- Contains Mamba/GDN fixes but **no significant performance improvement** for our workload
- Some runs had TPS measurement bugs (6000+ TPS readings)
- Not worth the instability risk

### `--enable-mixed-chunk`
- Allows mixing prefill and decode in same batch
- TPS jumped to 33.8 but **responses were much longer** (only 95 messages vs 180)
- Something about the scheduling changes how the model generates
- Not useful — the throughput "improvement" is an artifact

### `--enable-prefill-delayer`
- Crashes: "requires enable_dp_attention" (multi-GPU only)
- Dead end for single GPU

### `SGLANG_USE_CUDA_IPC_TRANSPORT=1`
- Environment variable for inter-process communication
- Made everything worse on single GPU (designed for multi-GPU)

### `--schedule-conservativeness 0.5`
- More aggressive request admission
- Worse spikes, no TPS improvement
- Default (1.0) is fine

### `--mamba-full-memory-ratio 0.5`
- Reduced Mamba pool to give more KV cache
- **Reduced CUDA graph batch sizes** (fewer captured graphs)
- Net negative — the CUDA graph coverage loss hurts more than the extra KV helps

### `--disable-cuda-graph-padding`
- Slightly more consistent TPS but worse spikes
- Not worth it

---

## The Sawtooth Pattern

The user noticed a sawtooth TTFT pattern. Here's what causes it:

1. GDN layers maintain recurrent state that gets **checkpointed** at intervals controlled by `--mamba-track-interval`
2. Between checkpoints, any new prefill must **recompute** GDN state from the last checkpoint
3. Right after a checkpoint boundary: minimal recomputation → low TTFT
4. Approaching the next checkpoint: up to `interval - 1` tokens of recomputation → high TTFT
5. At the checkpoint: state saved → TTFT drops back down
6. **This creates a sawtooth wave** with period = track_interval tokens

With RAG adding ~250 tokens per request, a track_interval of 256 means you're almost always at the worst-case recomputation (255 tokens). Setting interval to 384 or 512 changes the phase relationship with the RAG context size.

The `extra_buffer` scheduler strategy helps by allowing overlap between prefill recomputation and ongoing decode for other requests, smoothing the sawtooth.

---

## Hardware Limits (A100-SXM4-40GB)

### Bandwidth Math

- A100 HBM2e: **2039 GB/s**
- Model weights per decode step: **~28 GB** (GPTQ) or **~26 GB** (AWQ)
- Theoretical max decode: `2039 / 28 = ~73 tokens/s` at batch=1
- At batch=5: still ~73 per user (weights read once, produce 5 tokens)
- **Observed single user: ~40 TPS** (55% efficiency)
- **Observed 5 users: ~28-32 TPS** (38-44% efficiency)

### Where the Efficiency Goes

| Overhead | Estimated Impact |
|----------|-----------------|
| GPTQ dequantization (Marlin kernel) | ~15-20% loss |
| GDN state read/update/write (48 layers) | ~10-15% loss |
| Kernel launch & scheduling overhead | ~5-10% loss |
| L2 cache thrashing (64 layers × weight reads) | ~5-10% loss |
| Python/scheduling overhead | ~2-5% loss |

### KV Cache is NOT the Bottleneck

Only 16 out of 64 layers have KV cache. At 5 users with 1000 tokens each: ~328 MB read (1.1% of weight reads). Even fp8 KV only saves ~164 MB. **Don't waste time optimizing KV cache.**

### The GDN State IS a Bottleneck

48 GDN layers × per-request state of `[48_heads, 128, 128]` elements:
- float32: ~152 MB per request (2.53 GB for 17 cache slots)
- float16: ~76 MB per request (1.27 GB for 17 slots → fits 33+ slots)
- Always use `--mamba-ssm-dtype float16`

### Realistic TPS Ceiling

At ~45% practical efficiency on A100:
- GPTQ (28 GB weights): ~31 TPS/user at batch=5
- AWQ (26 GB weights): ~33 TPS/user at batch=5
- With all optimizations: we're at **82-87% of the realistic ceiling**

To go significantly higher you need:
1. A fully INT4-quantized model (~14 GB) — blocked by Marlin alignment bug
2. An H100/H200 with FP8 tensor cores
3. Multiple GPUs with tensor parallelism

---

## The Config Evolution (What We Tried, In Order)

| Phase | Key Change | TTFT | TPS | Lesson |
|-------|-----------|------|-----|--------|
| Baseline | Starting config | 486ms | 22.6 | Everything bad |
| +radix cache | Remove --disable-radix-cache | 456ms | 21.4 | Barely helps (tiny system prompt) |
| +chunked prefill 512 | --chunked-prefill-size 512 | 414ms | 20.4 | Made TPS worse |
| +max-running=5 | --max-running-requests 5 | 572ms | 24.2 | Better TPS, worse TTFT |
| +float16 SSM | --mamba-ssm-dtype float16 | 470ms | 22.9 | Doubled cache slots, marginal perf |
| **+extra_buffer** | **--mamba-scheduler-strategy extra_buffer** | **250ms** | **29.7** | **THE BREAKTHROUGH** |
| +mem=0.91 | --mem-fraction-static 0.91 | 188ms | 30.9 | Sweet spot found |
| +RAG 200 words | Realistic workload | 477ms | 25.8 | Everything regressed |
| +torch compile | --enable-torch-compile | 436ms | 25.5 | +2-3 TPS |
| +interval sweep | --mamba-track-interval 384 | 377ms | 28.0 | P95 improved |
| +max-running=6 | --max-running-requests 6 | 333ms | 31.6 | Best spike control |
| **+AWQ model** | **PR #20370 fix** | **429ms** | **32.2** | **Best overall** |

---

## Quick Reference: Best Config

```bash
# 1. Clone the PR fix
git clone --depth 1 --branch bug/qwen3-5-marlin-repack \
    https://github.com/blazingbhavneek/sglang.git /tmp/sglang-pr20370

# 2. Run
docker run -d --name sglang-qwen --gpus all \
    -p 8000:30000 --ipc=host \
    -v /path/to/Qwen3.5-27B-AWQ-BF16-INT4:/model \
    -v /tmp/sglang-pr20370/python/sglang/srt/models/qwen3_5.py:/sgl-workspace/sglang/python/sglang/srt/models/qwen3_5.py:ro \
    lmsysorg/sglang:latest \
    python -m sglang.launch_server \
        --model-path /model \
        --context-length 12000 \
        --max-running-requests 6 \
        --reasoning-parser qwen3 \
        --tool-call-parser qwen3_coder \
        --mem-fraction-static 0.91 \
        --mamba-ssm-dtype float16 \
        --mamba-scheduler-strategy extra_buffer \
        --page-size 128 \
        --mamba-track-interval 384 \
        --enable-torch-compile \
        --enable-piecewise-cuda-graph \
        --host 0.0.0.0 \
        --port 30000
```

### API Requests Must Include:
```json
{
    "chat_template_kwargs": {"enable_thinking": false}
}
```
Without this, the model enters thinking mode and generates much longer responses.

---

## Tuning for Different Hardware

### More VRAM (48GB, 80GB)
- Increase `--mem-fraction-static` (0.93-0.95)
- Increase `--max-running-requests` (8-12 for more concurrent users)
- Try the fully-quantized `cyankiwi/Qwen3.5-27B-AWQ-4bit` (~14 GB) once Marlin fix lands

### Less VRAM (24GB — RTX 3090/4090)
- Lower `--mem-fraction-static` to 0.80-0.85
- Remove `--enable-torch-compile` (saves ~1 GB during compilation)
- Reduce `--max-running-requests` to 3-4
- Reduce `--context-length` to 8000 or less
- Consider `--mamba-ssm-dtype float16` (essential at 24GB)
- May need to remove `--enable-piecewise-cuda-graph`

### H100/H200 (FP8 tensor cores)
- Try `Qwen/Qwen3.5-27B-FP8` — native FP8 support should be much faster
- FP8 KV cache would actually help on H100 (unlike A100)
- NEXTN speculative might work better with more VRAM headroom

### Multiple GPUs
- Add `--tp-size 2` (or 4) for tensor parallelism
- `--enable-prefill-delayer` becomes available with `--enable-dp-attention`
- Watch for garbled output with TP>1 (known bug #20763)

---

## Useful Diagnostic Commands

```bash
# Check model memory allocation
docker logs sglang-qwen 2>&1 | grep "Mamba Cache\|KV Cache\|cuda graph\|Load weight"

# Check what's happening during serving
docker logs sglang-qwen 2>&1 | grep "Prefill batch\|Decode batch" | tail -20

# Key things to look for in logs:
# - "mamba usage: X.XX" — how full the GDN state cache is
# - "#cached-token: N" — prefix cache hits (0 = no cache hit)
# - "cuda graph: True/False" — whether CUDA graphs are being used
# - "gen throughput (token/s): N" — total decode throughput

# VRAM check
nvidia-smi --query-gpu=memory.used,memory.total --format=csv

# Benchmark
python3 bench.py -n 5 -d 60 --rag-words 200
```

---

## Key GitHub Issues to Watch

| Issue | What | Impact |
|-------|------|--------|
| [#20370](https://github.com/sgl-project/sglang/pull/20370) | Marlin alignment fix for Qwen3.5 AWQ | **Blocks using AWQ model without mount hack** |
| [#20721](https://github.com/sgl-project/sglang/issues/20721) | NGRAM speculative topk crash | Blocks NGRAM speculative decoding |
| [#19406](https://github.com/sgl-project/sglang/issues/19406) | AWQ Marlin repack alignment | Root issue for the AWQ crash |
| [#20550](https://github.com/sgl-project/sglang/issues/20550) | Empty/null responses | May affect some workloads |
| [#20640](https://github.com/sgl-project/sglang/issues/20640) | extra_buffer VRAM leak with JSON | Affects structured JSON output |
| [#18590](https://github.com/sgl-project/sglang/issues/18590) | Qwen3.5 optimization tracking | Master tracking issue |
