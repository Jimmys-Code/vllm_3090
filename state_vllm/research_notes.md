# RESEARCH NOTES

## Finding 1: max-num-batched-tokens is the TTFT killer

With `max-num-batched-tokens=1568` and a 7k system prompt:
- 7000/1568 = ~5 chunked prefill passes
- Each pass ~200-300ms on RTX 3090 with 27B AWQ model
- Total: 1000-1500ms — matches our observed 1300ms exactly

**Fix: Set max-num-batched-tokens >= 7168 (ideally 8192) for single-pass prefill.**

The 81ms TTFT at max-model-len=9000 was likely a prefix cache HIT (not cold start). The 1300ms is the COLD START cost of chunked prefill.

## Finding 2: Qwen3.5 Mamba + Prefix Caching is EXPERIMENTAL

- Prefix caching for hybrid Mamba+Attention models is experimental in vLLM
- GitHub tracking issue #26201 — several work items incomplete
- Even with attention KV cache hit, Mamba state may need recomputation
- Mamba cache uses "align" mode by default with prefix caching
- This means prefix caching provides LESS benefit than pure transformer models
- First request is always slow (cold start), subsequent with same system prompt should be faster

## Finding 3: VRAM tradeoff with higher max-num-batched-tokens

Increasing max-num-batched-tokens from 1568 to 8192:
- Uses more activation memory during profiling phase
- Leaves fewer KV cache blocks available
- May need to lower gpu-memory-utilization to compensate

## Finding 4: Other parameters affecting TTFT

| Parameter | Effect |
|-----------|--------|
| max-num-batched-tokens | PRIMARY knob — higher = fewer chunks = lower TTFT |
| enable-prefix-caching | Eliminates attention prefill on cache hit (but not Mamba) |
| enforce-eager | Disables CUDA graphs — may help if graph capture interferes |
| gpu-memory-utilization | More memory = more KV blocks = less prefix eviction |
| cpu-offload-gb | Offloads weights to CPU, frees GPU for KV cache, slight TTFT increase |
| long-prefill-token-threshold | May help for scheduling |

## Recommendations from research:
1. max-num-batched-tokens=8192 (single change should drop TTFT from 1300ms to 200-300ms)
2. If VRAM too tight: try 7168 (smallest that fits 7k prompt in one pass)
3. Keep max-num-seqs=2 to minimize KV cache reservation
4. Consider gpu-memory-utilization=0.93 to maximize KV cache blocks for prefix caching
5. First request will always be slow; subsequent with same prompt should be fast

## Sources:
- vLLM docs: optimization and tuning
- GitHub #26201: prefix caching for hybrid models
- GitHub #8223: poor TTFT with chunked-prefill + prefix-caching
- GitHub #25677: chunked prefill 10x slower for Qwen3-30B-A3B
- vLLM Qwen3.5 recipe docs

---

## DEEP RESEARCH: Block Size, Prefix Caching, and Mamba Alignment (2026-03-02)

### Q1: Can the Mamba-forced block size be reduced below 1568?

**NO.** The 1568 is a HARD FLOOR determined by physics/math, not a tunable parameter.

The Mamba GDN (Gated DeltaNet) state per layer for Qwen3.5-27B:
- conv_state: (3, 10240) in float16 = 60 KB
- temporal_state: (48, 128, 128) in float32 = 3,072 KB
- Total per layer: 3,132 KB

The attention KV cache per layer per token (fp8):
- 2 * 4 heads * 256 dim * 1 byte = 2,048 bytes/token

To match 3,132 KB mamba state with attention pages:
- 3,207,168 bytes / 2,048 bytes/token = 1,566 tokens
- Rounded up to nearest multiple of 16 (FlashAttention requirement) = 1,568

This is the MINIMUM block_size that makes attention page >= mamba page.
The mamba page is then padded by 0.13% to exactly equal the attention page
(both become 3,136 KB = 1568 * 2048).

Source: `/usr/local/lib/python3.12/dist-packages/vllm/model_executor/models/config.py`
lines 390-530, class `HybridAttentionMambaModelConfig`.

Setting `--mamba-block-size` to smaller values (8, 16, 32) does NOT help.
In "all" mode, the formula is:
  chunk = lcm(mamba_block_size, 16)
  attn_block_size = chunk * ceil(1566 / chunk)
Even with mamba_block_size=8, attn_block_size=1568 (same result).
Smaller mamba_block_size only helps if it's smaller than the attention
block size (which it can't be for this model).

### Q2: Can prefix cache blocks be pinned/locked?

**NO (not yet).** GitHub issue #8333 proposed "Pinned Caching" with TTL-based
retention, but the PR (#8334) is still in draft and never merged. Standard LRU
eviction is the only option.

### Q3: Separate attention blocks from Mamba alignment?

**NO.** vLLM requires uniform page size across ALL KV cache groups. This is a
fundamental architectural constraint (see kv_cache_utils.py line 993):
> "Physical memory per block: Must be the same across all KV cache groups."

The attention layers get their block_size inflated to match the mamba page size.
There is no way to use small attention blocks while keeping large mamba blocks.

### Q4: fp8_e4m3 vs fp8 for KV cache — impact?

**NONE for memory.** In vLLM, `fp8` is an alias for `fp8_e4m3`. They are
identical. `fp8_e5m2` would also be 1 byte per element, same memory.

More importantly: **KV cache dtype does NOT change memory usage for this model**
because the mamba state dominates. With fp16 (2 bytes), block_size becomes 784
instead of 1568, but the page size stays 3,136 KB because the mamba state
(3,132 KB) is the same. You get half the tokens per block but the same total
memory per block.

**CRITICAL BUG (GitHub #26646):** KV cache quantization (fp8) for Qwen3-Next/
Qwen3.5 hybrid models has a known bug. The error says "type fp8e4nv not
supported in this architecture." The workaround is to use `--kv-cache-dtype auto`
(which uses the model's native dtype, bf16/fp16). However, since memory is the
same either way for this model, this only affects whether fp8 rounding errors
accumulate.

**Your server IS using fp8 successfully** (no crash), so this bug may be fixed
in your vLLM build (0.16.0rc2.dev496).

### Q5: Environment variables for Mamba page/block sizing?

**NONE found.** The relevant parameters are all in the CacheConfig:
- `--mamba-block-size`: Override mamba block size (only with prefix caching)
- `--mamba-cache-mode`: "none" | "all" | "align"
- `--mamba-cache-dtype`: Override mamba state dtype (auto/float32/float16)
- `--mamba-ssm-cache-dtype`: Override SSM state dtype independently

No env vars like VLLM_MAMBA_* exist for this purpose.

One potentially useful option: `--mamba-ssm-cache-dtype float16` could cut the
temporal_state from 3,072 KB (float32) to 1,536 KB (float16). This would reduce
the mamba page size from 3,132 KB to 1,596 KB, which would cut the block_size
from 1568 to ~784 tokens. BUT there's a quality risk: the SSM state is computed
in float32 for numerical stability, and float16 may cause degradation.

### Q6: Should prefix caching be disabled?

**ALREADY DISABLED.** Your current container log shows `enable_prefix_caching=False`.
When you pass `--enable-prefix-caching`, vLLM detects the hybrid model with
mamba cache mode "none" and silently keeps prefix caching off for the mamba layers.

The overhead of prefix caching with "none" mode is essentially zero because it
only affects hash computation, not memory allocation. The V1 engine has "zero
overhead prefix caching."

**However:** Enabling prefix caching with `--mamba-cache-mode align` would
enable actual mamba state caching (experimental). This would:
- Cache the mamba state at block boundaries
- Avoid full mamba recomputation on prefix cache hit
- Potentially reduce TTFT from ~1300ms to much less on cache-warm requests

**The problem is still memory:** With only 6 blocks, ALL blocks are needed for
a single request (5 prompt + 1 generation). There are no spare blocks to keep
as cached prefix. The prefix will always be evicted.

### Q7: max-num-seqs=1 to reduce KV reservation?

**PARTIAL HELP.** With max-num-seqs=2, vLLM reserves KV blocks for 2 concurrent
sequences. Each sequence can use up to ceil(max_model_len/block_size) =
ceil(12000/1568) = 8 blocks. With 6 total blocks and 2 sequences, that's tight.

With max-num-seqs=1, only 1 sequence is supported, so all 6 blocks are
available for it. But this eliminates concurrency entirely (fails the 2-user
requirement).

### FUNDAMENTAL CONSTRAINT: VRAM IS THE BOTTLENECK

The real problem is simple math:
- Model weights: ~17.65 GiB (fixed, AWQ 4-bit)
- CUDA graphs: ~2.87 GiB (needed for 40 TPS)
- Total: ~20.52 GiB
- At gpu-mem=0.91: 21.84 GiB budget -> 1.32 GiB for KV cache
- Each KV block: ~201 MB (3.136 MB * 64 layers)
- Blocks available: 6 (9,408 tokens)
- 7k prompt = 5 blocks -> 1 block left for generation

**There is NO configuration change that can make prefix caching effective
with only 6 blocks.** The prefix needs 5 blocks, generation needs 1, and
there are no remaining blocks to cache for the next request.

### POTENTIAL SOLUTIONS (ordered by likelihood of success)

1. **--mamba-ssm-cache-dtype float16**: Cuts temporal state from float32 to float16.
   Reduces mamba page from 3,132 KB to 1,596 KB.
   Block size drops from 1568 to ~784.
   Blocks approximately double (12 instead of 6).
   RISK: Quality degradation in SSM state.

2. **Increase gpu-memory-utilization** to 0.93-0.95:
   0.93 -> ~1.80 GiB -> 9 blocks (14,112 tokens)
   0.95 -> ~2.28 GiB -> 11 blocks (17,248 tokens)
   But VRAM target is <20.5 GB, and at 0.91 it's already 21.34 GB.
   Going higher makes VRAM target impossible.

3. **Accept TTFT ~1300ms**: The mamba state recomputation is inherent to
   the architecture. Pure transformer models don't have this problem.
   For Qwen3.5, the mamba layers must process the full prompt sequentially
   even with a prefix cache hit (unless mamba_cache_mode="align" is used).

4. **Try --mamba-cache-mode align with --enable-prefix-caching**:
   This is the only path to actually caching mamba states.
   But memory is so tight that the hit rate will be ~0%.
   Would need 7+ blocks to retain even one cached prefix (5 blocks for
   prefix + 1 for generation + 1 spare).

5. **Reduce max-model-len**: Going from 12000 to, say, 10000 doesn't free
   KV blocks because the block_size is 1568 (not related to max-model-len).
   max-model-len only affects the max blocks PER SEQUENCE: ceil(12000/1568)=8.
   With 6 blocks total, this doesn't change.

6. **KV cache offloading to CPU**: The `--kv-offloading-size` option could
   extend KV cache to CPU RAM, but adds latency. Worth testing for TTFT
   improvement if prefix can be kept in CPU and transferred on demand.

### Sources:
- vLLM source code (v0.16.0rc2.dev496) in docker image vllm/vllm-openai:working
- GitHub #26201: Prefix Caching for Hybrid Models (tracking issue)
- GitHub #26646: KV cache can't be quantized for Qwen3-Next
- GitHub #8333: Pinned Caching RFC (unmerged)
- vLLM docs: Hybrid KV Cache Manager design
- vLLM docs: Automatic Prefix Caching
- PyTorch blog: Hybrid Models as First-Class Citizens in vLLM
- vLLM blog: Qwen3-Next support
