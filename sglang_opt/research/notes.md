# SGLang Research Notes

Findings from research, documentation, GitHub issues, and experiments.

---

## Finding 0: Model architecture context (from vLLM research) — 2026-03-19

Qwen3.5-27B is a **hybrid Mamba + Attention** model. Key properties:

- Mamba state per layer: conv_state (3, 10240) + temporal_state (48, 128, 128)
- In float32, temporal_state alone is 3 MB/layer — dominates KV cache memory
- float16 SSM cache halves this with no observed quality loss
- Prefix caching only helps attention layers natively; Mamba state must be recomputed unless explicitly cached
- Without prefix caching, TTFT for a 7k system prompt was 6.6s (measured on vLLM)
- With prefix caching + float16 mamba cache, single-user TTFT was 190ms on 3090
- Smaller chunked prefill (400 tokens) dramatically improved concurrent TPS on vLLM

**Impact:** Enabling radix cache (SGLang's prefix caching) is likely the single most important change from the starting config. The starting config has `--disable-radix-cache`.

**Source:** vLLM optimization campaign, 24 attempts (see `state_vllm/attempts.md`, `state_vllm/research_notes.md`)

---

## Finding 1: SGLang previously failed on 3090 — 2026-03-19

An earlier test of SGLang on the RTX 3090 (24GB) found:
- No Mamba prefix caching support
- 1.5s TTFT
- 5 TPS concurrent
- 22+ GB VRAM

However, this was an older SGLang version on a much weaker GPU. The A100 has:
- 2x VRAM (40 vs 24 GB)
- 2x memory bandwidth (2 TB/s vs 936 GB/s)
- Much better compute (312 TFLOPS FP16 vs 142 TFLOPS)

SGLang may have also improved hybrid model support since then. Worth testing fresh.

**Impact:** Don't assume SGLang can't work — test from scratch on A100.

**Source:** `legacy/CLAUDEf.md` dead ends list

---

## Finding 2: SGLang server arguments deep dive — 2026-03-19

### Chunked Prefill vs Max Prefill Tokens

- **`--chunked-prefill-size`**: The maximum number of tokens in a single chunk during prefill. If a prompt exceeds this, it's split into chunks processed sequentially. Default: `None` (SGLang auto-selects ~8192). Setting to -1 disables chunked prefill entirely. THIS IS THE EQUIVALENT OF vLLM's `--max-num-batched-tokens` for controlling prefill interleaving. Smaller values (e.g., 512-2048) allow better interleaving between concurrent users at the cost of slightly longer single-user TTFT.
- **`--max-prefill-tokens`**: Legacy parameter for when chunked prefill is disabled. The total tokens that can be prefetched at once. Default: 16384. Less useful than chunked-prefill-size.

**Recommendation:** Use `--chunked-prefill-size` (not `--max-prefill-tokens`) to control prefill granularity. Try values like 512, 1024, 2048, 4096.

### Schedule Policies

Available options via `--schedule-policy`:
- **`lpm`** (Longest Prefix Match): Prioritizes requests with longest prefix match in cache. Best when many requests share prefixes (our case — shared system prompt). DEFAULT in SGLang v0.4.1+.
- **`fcfs`** (First Come First Served): Simple FIFO. Use when no shared prefixes. Can cause TTFT spikes when long-prompt requests block short ones.
- **`random`**: Random selection from waiting queue. For testing only.
- **`dfs-weight`**: Weighted depth-first search on the radix tree.
- **`lof`**: (Longest Output First) — details sparse.
- **`priority`**: Priority-based with arrival time as tiebreaker.
- **`routing-key`**: For load balancing scenarios.

**Recommendation:** Use `lpm` (default) since all our requests share the same system prompt prefix. This maximizes cache hits. FCFS would be worse for TTFT under concurrent load.

### Attention Backend Options

Via `--attention-backend`:
- **`flashinfer`**: Default on NVIDIA GPUs. High performance.
- **`triton`**: Required for AMD GPUs. Also handles hybrid attention layers.
- **`fa3`**: FlashAttention 3 — for H100/H200.
- **`fa4`**: FlashAttention 4 — for B200/B300.
- **`torch_native`**: PyTorch native attention.
- **`flex_attention`**: PyTorch flex attention.

**Recommendation:** Use default (flashinfer) on A100. FA3/FA4 require newer hardware.

### Torch Compile

`--enable-torch-compile`: Experimental. Optimizes model with torch.compile. Documented to help "small models on small batch sizes." Known compatibility issues with CUDA graphs (bug in 0.4.9.post1) and with `--enable-dp-attention`. SGLang has torch compile improvements on 2026 Q1 roadmap.

**Recommendation:** Worth testing but may be unstable. Test AFTER finding a good baseline config.

### Radix Cache

`--disable-radix-cache`: Disables the RadixAttention prefix caching system entirely. Our starting config has this flag, which is almost certainly terrible for TTFT since we have a shared system prompt.

SGLang's radix cache is a token-level LRU cache stored in a radix tree. For hybrid models, SGLang now has **MambaRadixCache** which extends prefix caching to Mamba states.

**Recommendation:** REMOVE `--disable-radix-cache` immediately. This is the #1 priority change.

### Mamba-Specific Flags

- **`--mamba-scheduler-strategy`**: Controls Mamba scheduling. Options:
  - `no_buffer` (V1, default): Lower memory usage, no overlap scheduling. Automatically closes overlap schedule.
  - `extra_buffer` (V2): Enables overlap scheduling + branching point caching. Requires `--page-size 64`. Trades higher Mamba state memory for better throughput. Strictly superior in non-KV-cache-bound scenarios.
  - `auto`: Auto-selects (default).

- **`--mamba-full-memory-ratio`**: Ratio of Mamba state memory pool to full KV cache memory pool. Default: 0.9. Controls the split between the dual memory pools (Mamba pool for request-level state, KV cache pool for token-level attention cache).

- **`--max-mamba-cache-size`**: Maximum size of the Mamba cache. Default: None (auto).

**Recommendation:** Start with defaults (`auto`/`no_buffer`). If baseline works, try `extra_buffer` with `--page-size 64` for better throughput.

### Other Performance Flags

- **`--dp-size` / `--data-parallel-size`**: Data parallelism. Default: 1. Not useful on single GPU.
- **`--stream-interval`**: Token streaming buffer size. Default: 1 (stream every token). Larger values = higher throughput, chunkier streaming. Try 2-4 for throughput.
- **`--mem-fraction-static`**: Fraction of GPU memory for static allocation (model weights + KV cache). Default: auto. Current config: 0.85. Can try 0.88-0.92 on A100.
- **`--max-running-requests`**: Max concurrent requests being processed. Current config: 10. May need tuning for 5-user target.

**Source:** SGLang docs (https://docs.sglang.io/advanced_features/server_arguments.html), GitHub discussions, PyTorch blog

---

## Finding 3: MambaRadixCache — SGLang's hybrid prefix caching — 2026-03-19

SGLang has implemented **MambaRadixCache**, a hybrid prefix-tree structure for caching both KV states (attention layers) and SSM states (Mamba layers).

Key technical details:
- **Dual memory pool**: Separate pools for Mamba state (request-level) and KV cache (token-level)
- **Snapshot copying**: Matched SSM states are fully copied (not shared) to prevent interference between concurrent requests
- **Dual-LRU tracking**: Independent eviction policies for KV cache and SSM state
- **State snapshotting**: Addresses Mamba's "non-reversible" limitation where SSM states are updated in-place

Performance impact:
- Prefix matching reduces TTFT to **57.63% of non-cached TTFT** on H200 (measured with Qwen3-Next-80B)
- This means removing `--disable-radix-cache` should roughly halve our TTFT

Two scheduling versions:
- **V1 (`no_buffer`)**: Default. Lower memory. No overlap scheduling.
- **V2 (`extra_buffer`)**: Better throughput via overlap scheduling. Needs `--page-size 64` and FLA kernel backend. Uses 2 extra Mamba state slots per request for ping-pong buffering.

**Impact:** This is the biggest finding. SGLang NOW supports Mamba prefix caching (unlike when we tested on 3090). Removing `--disable-radix-cache` should dramatically improve TTFT.

**Source:** PyTorch blog (https://pytorch.org/blog/hybrid-models-meet-sglang-more-than-full-attention/), Alibaba Cloud blog, SGLang cookbook

---

## Finding 4: Qwen3.5-27B GPTQ known bugs in SGLang — 2026-03-19

### Critical Issues

1. **Marlin repack alignment error (Issue #19406)**: AWQ/INT8 variants fail because attention head dimensions (size_n=48 or 24) don't align with Marlin's hardcoded tile_n_size=64. PR #20370 is under review (opened March 11, 2026). **This may or may not affect GPTQ-Int4** — the issue title mentions AWQ/INT8 specifically but GPTQ uses similar Marlin kernels.

2. **Mamba cache dtype mismatch (Issue #19406)**: When bypassing Marlin, bfloat16 Mamba cache conflicts with float16 input. The `--dtype` CLI flag gets ignored in favor of nested model config settings.

3. **Empty/null responses (Issue #20550)**: Qwen3.5-27B returns HTTP 200 but with null content. Affects SGLang 0.5.6.post2 and 0.5.9. Some reports of garbled output with TP>1. **Unresolved as of March 2026.** tp-size=1 may partially help.

4. **Memory leak (Issue #20069 tracking)**: token_to_kv_pool_allocator memory leak under 20+ concurrent requests. Affects Qwen3.5-27B-FP8.

### Implications for our setup

- We're using GPTQ-Int4 on a single GPU (tp=1), which avoids the TP>1 garbled output issue
- The Marlin alignment issue may or may not hit us — need to test
- If GPTQ fails, fallback options: (a) use the non-quantized BF16 model if it fits in 40GB, (b) try the AWQ variant, (c) use `--quantization gptq` explicitly
- The empty response bug is concerning — may need specific SGLang version

**Impact:** There's a real risk that Qwen3.5-27B-GPTQ-Int4 may not work cleanly on latest SGLang. Have fallback plans ready.

**Source:** GitHub issues #19406, #20550, #20069

---

## Finding 5: Qwen3.5 cookbook recommendations — 2026-03-19

The SGLang Cookbook for Qwen3.5 recommends:
- `--reasoning-parser qwen3` (we already have this)
- `--tool-call-parser qwen3_coder` (we already have this)
- `--mem-fraction-static 0.8` (we have 0.85, could try both)
- Speculative decoding with `--speculative-algo NEXTN --speculative-num-steps 3 --speculative-num-draft-tokens 4` — could significantly reduce latency
- `SGLANG_USE_CUDA_IPC_TRANSPORT=1` for TTFT improvement (but uses more memory)
- Multi-threaded weight loading: `--model-loader-extra-config='{"enable_multithread_load": "true","num_threads": 64}'`

For quantized deployment, they reference: `--quantization moe_wna16` flag. This is interesting — Qwen3.5 uses MoE-like architecture and this flag may be needed for proper GPTQ handling.

**Impact:** The `--quantization moe_wna16` flag might be needed for GPTQ-Int4. Speculative decoding could help TPS significantly but adds complexity.

**Source:** SGLang Cookbook (https://cookbook.sglang.io/autoregressive/Qwen/Qwen3.5)

---

## Finding 6: SGLang Mamba memory layout on A100 (from experiments) — 2026-03-19

From docker logs of Attempt 3:

- **Mamba Cache:** `max_mamba_cache_size: 17`, `conv_state: 0.05GB`, `ssm_state: 2.53GB`
- **KV Cache:** `#tokens: 48633`, `K size: 1.48 GB`, `V size: 1.48 GB`
- **SSM state dtype:** None (defaults to float32)
- **Mamba scheduler strategy:** `no_buffer` — disables overlap scheduling
- **Schedule policy:** `fcfs` (NOT `lpm`) — should switch to `lpm` for shared prefix benefit
- With 5 concurrent users, `mamba usage: 0.59` (10 out of 17 slots)
- Gen throughput: 48-117 tok/s total across all users → ~10-23 TPS per user

`--mamba-ssm-dtype float16` should halve SSM state from 2.53GB to ~1.27GB, potentially doubling cache slots to ~34.

**Source:** `docker logs sglang-qwen` from Attempt 3

---

## Finding 7: Radix cache doesn't help Mamba without extra_buffer — 2026-03-19

Docker logs show `#cached-token: 0` on almost all prefill batches even with radix cache enabled. With `mamba_scheduler_strategy='no_buffer'`, Mamba states are NOT cached between requests.

The `extra_buffer` strategy (V2) with `--page-size 64` is needed for actual Mamba state caching across requests.

**Source:** Experiments Attempts 1-3

---

## Finding 8: Memory Bandwidth Analysis — Theoretical TPS Limits — 2026-03-20

### Model Architecture (from config.json)

- 64 total layers: 48 Gated DeltaNet (linear attention) + 16 full attention (3:1 ratio)
- hidden_size=5120, intermediate_size=17408, head_dim=256
- Full attention: 24 heads, 4 KV heads
- Linear attention: 16 key heads (dim=128), 48 value heads (dim=128)
- GPTQ INT4 quantization with `desc_act=false, group_size=128, sym=true`
- **CRITICAL**: GPTQ `dynamic` config EXCLUDES all attention layers (`-:.*attn.*`), embed_tokens, lm_head, shared_expert, mtp, visual from quantization. Only MLP (gate/up/down projections) is INT4. Everything else is bf16.

### Weight Size Breakdown (per decode step)

| Component | Bytes | % of Total |
|-----------|-------|------------|
| Linear attention layers (48 layers, bf16) | ~13.1 GB | 44% |
| Full attention layers (16 layers, bf16) | ~2.4 GB | 8% |
| MLP layers (64 layers, INT4 GPTQ) | ~8.6 GB | 29% |
| GPTQ scales/zeros overhead | ~0.5 GB | 2% |
| LM head (bf16, unquantized) | ~2.5 GB | 9% |
| Embeddings (token lookup only) | ~0.01 GB | <1% |
| Vision encoder (NOT used for text) | 0 | 0% |
| **Total per decode step** | **~27-28 GB** | **100%** |

On-disk model size: 29 GB. In-GPU weight footprint: ~28 GB (INT4 stays compressed in GPU memory, Marlin/ExLlama dequantizes on-the-fly).

### Bandwidth Math

A100-SXM4-40GB: 2039 GB/s HBM2e bandwidth, 312 TFLOPS FP16.

**Key formula**: At batch_size B, total tokens/s = B * (bandwidth / weight_size), as long as the system is memory-bandwidth bound (arithmetic intensity < roofline crossover).

Roofline crossover: 312 TFLOPS / 2039 GB/s = 153 FLOP/byte. At batch=5 with this model's mix of INT4 (AI=4B) and BF16 (AI=B) weights, effective arithmetic intensity is ~9.6 FLOP/byte — far below the 153 threshold. **The system is firmly memory-bandwidth bound at batch=5.**

| Batch Size | Theoretical Total TPS | Per-User TPS | Bound |
|------------|----------------------|--------------|-------|
| 1 | 69 | 69 | Memory |
| 5 | 344 | 69 | Memory |
| 10 | 689 | 69 | Memory |

### Observed vs Theoretical

| Scenario | Observed TPS/user | Theoretical TPS/user | Efficiency |
|----------|-------------------|---------------------|------------|
| Single user | ~40 | 69 | 58% |
| 5 users (Attempt 11) | 30.9 | 69 | 45% |

The 45% efficiency means ~55% of A100 bandwidth is "lost" to:
1. **Kernel inefficiency** (~15-20%): GPTQ dequantization overhead (Marlin achieves ~80% of peak BW for INT4 matmul), non-coalesced memory access patterns, bank conflicts
2. **Gated DeltaNet state management** (~10-15%): State read + update + write for 48 layers. Each layer's state is (num_heads, d_k, d_v) per sequence, totaling ~72 MB per sequence across all layers (in fp16). For 5 users: 720 MB round-trip per step
3. **Kernel launch & scheduling overhead** (~5-10%): ~192 kernel launches per step at ~7us each = 1.3ms. SGLang scheduler, sampling, token management add ~0.5ms
4. **The ~39% gap** between estimated (19.7ms) and observed (32.4ms) per-step time suggests additional overhead from: CUDA graph capture/replay, SGLang's Python-level scheduling, DeltaNet kernel implementations being less optimized than standard attention kernels

### KV Cache Bandwidth Impact

KV cache bandwidth is **negligible** compared to weight reads:
- 5 users at 1000 tokens each across 16 full attention layers: ~328 MB (1.1% of weight reads)
- Even at 2000 tokens: ~655 MB (2.2% of weight reads)
- Only 16 out of 64 layers have KV cache (the other 48 use DeltaNet state)
- FP8 KV cache would save ~164 MB — completely irrelevant

### DeltaNet State Impact

DeltaNet (Mamba-like) state bandwidth is small but state UPDATE compute is the hidden cost:
- State read+write: ~720 MB for 5 users = 0.35ms at peak BW
- But the delta rule state update involves per-head matmuls that are compute-bound at small batch sizes
- Fused Triton kernels (flash-linear-attention) can keep state in registers/shared memory, reducing HBM round-trips
- The `extra_buffer` scheduler strategy with `--page-size 64` already helps by enabling overlap scheduling

### Realistic Performance Ceiling

At ~55% practical efficiency (accounting for all overhead):
- Batch=5: ~190 total TPS = ~38 TPS/user
- Current best (30.9 TPS/user) is **82% of realistic ceiling**
- Only ~23% improvement room left through pure kernel/scheduling optimization

### Paths to Higher TPS

1. **Speculative decoding (NEXTN)** — HIGHEST IMPACT
   - Qwen3.5-27B has a built-in MTP head (`mtp_num_hidden_layers: 1`)
   - Benchmark data: Qwen3-Next went from 180 -> 305 tok/s with NEXTN (1.7x)
   - Projected: 30.9 * 1.7 = ~52 TPS/user — would CRUSH 40 TPS stretch goal
   - Config: `--speculative-algo NEXTN --speculative-num-steps 3 --speculative-num-draft-tokens 4`

2. **AWQ + Marlin kernel** — MODERATE IMPACT
   - Current GPTQ config IS Marlin-compatible (desc_act=false, group_size=128)
   - Marlin achieves 2.6x speedup for quantized matmul
   - But only MLP is quantized (~30% of weight bytes)
   - Expected overall: ~1.3-1.5x weight read speedup -> ~38 TPS/user
   - HOWEVER: Qwen3.5-27B-AWQ has known Marlin alignment issues (SGLang #19406)

3. **torch.compile** — SMALL IMPACT
   - May improve small-batch decode kernels by 10-20%
   - Known compatibility issues with CUDA graphs and hybrid models

4. **FP8 KV cache** — NEGLIGIBLE IMPACT
   - KV cache is only 1-2% of bandwidth — not worth the effort

5. **Further quantization (W4A4, FP8)** — RISKY
   - Would reduce the bf16 attention layers from ~15.4 GB to ~7.7 GB
   - Total weights: ~28 GB -> ~20 GB, potential ~40% speedup
   - But quality may suffer, and no off-the-shelf quantized model exists

**Source:** Theoretical analysis, A100 specs, config.json examination, benchmark data from Attempts 0-14, SGLang/FlashInfer documentation, Marlin benchmarks, Qwen3.5 architecture papers

---

## Finding 9: The "29 GB Model that Acts Like 50 GB" Problem — 2026-03-20

Single-user TPS of 40 implies an effective weight read of 2039/40 = 51 GB per step, but the model is only ~28 GB of weights per decode step. This 1.8x "bloat factor" indicates massive overhead beyond raw weight reads.

The likely explanation is a combination of:
- GPTQ dequantization requiring extra memory traffic (reading scales/zeros, writing dequantized values to registers)
- Gated DeltaNet kernel implementations not being as optimized as standard transformer kernels (relatively new architecture, Triton-based rather than hand-tuned CUDA)
- Memory access patterns that don't achieve peak coalesced bandwidth (especially for the many small GQA-style attention heads with only 4 KV heads)
- L2 cache pollution from the large number of layers (64 layers means the L2 cache is thrashed repeatedly)

This "bloat factor" is the main reason we're at 45% efficiency rather than 70-80%. Improving kernel quality (especially for DeltaNet layers) would have the largest impact.

**Source:** Derived from bandwidth math vs observed TPS

---

## Finding 10: SGLang Release & Docker Image Status — 2026-03-20

### Current Release: v0.5.9 (Feb 24, 2026)
- This is the LATEST stable release and what `lmsysorg/sglang:latest` points to (pushed Feb 23)
- NO v0.6.x exists yet. No v0.5.10 either.
- Key v0.5.9 features: Qwen3.5 support (#18489, #18926, #18937), Mamba state dtype config (#18532), float16 SSM cache (#18444), Marlin repack kernel JIT migration (#18543 for GPTQ, #18949 for AWQ), FlashInfer 0.6.3

### Nightly Dev Images (MUCH NEWER)
Docker Hub has nightly builds with ~25 days of fixes beyond `latest`:
- `lmsysorg/sglang:dev` — latest nightly (Mar 19, 2026, commit eea9e19c)
- `lmsysorg/sglang:nightly-dev-20260319-eea9e19c` — same, with date+commit pinned
- Nightly builds available daily from Mar 6-19, 2026

### Key fixes in main branch since v0.5.9 (merged Feb 24 - Mar 19):
1. **Mamba radix tree refactor** (#19429, Mar 13) — better KV cache dedup in insert
2. **Mamba slice fix for Qwen3.5** (#20655, Mar 17) — TP prefill/decode mismatch fix
3. **HiMambaRadixCache bugfix** (#20539, Mar 14) — prev_prefix_len parameter fix
4. **Piecewise CUDA graph for hybrid Mamba+Attention** (#19903, Mar 12) — +10.5% throughput for NemotronH (may apply to Qwen3.5)
5. **Return intermediate Mamba states** (#19716, Mar 9)
6. **GDN accuracy fix with extra_buffer** (FlashInfer PR#2810) — fixes accuracy degradation with no_buffer scheduling
7. **Spec V2 fix** (#18958) — out-of-index bug in speculative decoding
8. **Eagle v1 filter mismatch fix** (#18760) — timeout before verify fix

### What the nightly DOES NOT fix:
- NGRAM speculative `topk` crash (#20721) — still OPEN, reported Mar 17
- AWQ Marlin repack alignment (#19406 / PR#20370) — PR still OPEN
- Empty/null responses (#20550) — still OPEN
- extra_buffer VRAM leak with JSON output (#20640 / PR#20697) — PR still OPEN
- GPTQ dtype mismatch for hybrid MoE (#20599 / PR#20601) — PR still OPEN

**Impact:** The `dev` nightly image has ~25 days of Mamba/GDN fixes. The Mamba radix tree refactor (#19429), HiMambaRadixCache bugfix (#20539), and piecewise CUDA graph (#19903) could improve our throughput. Worth trying `lmsysorg/sglang:dev` as the next attempt.

**Risk:** Nightly images are untested. The extra_buffer VRAM leak (#20640) affects us if we use structured JSON output. The GPTQ dtype mismatch (#20599) could cause crashes.

**Source:** Docker Hub API, GitHub releases, merged PRs

---

## Finding 11: Architecture Correction — Qwen3.5 is GatedDeltaNet, NOT Mamba — 2026-03-20

**IMPORTANT CORRECTION:** Qwen3.5-27B uses **Gated Delta Networks (GDN)** + Sparse MoE, NOT Mamba/SSM.

Architecture breakdown:
- **48 GatedDeltaNet layers** (linear attention, recurrent) — 3 per group
- **16 full attention layers** (GQA with 24 Q heads, 4 KV heads) — 1 per group
- **16 groups** of (3 GDN + 1 Attention)
- **MoE FFN** after each layer

GDN vs Mamba:
- Both are recurrent/state-space-like, maintaining hidden states
- GDN uses delta rules with gating — different kernels than Mamba
- SGLang treats them similarly (both use "Mamba" scheduler/cache infra) but kernel paths differ
- FlashInfer has dedicated `gated_delta_rule_decode_pretranspose` kernels for GDN
- Triton FLA (flash-linear-attention) is the reference kernel for GDN

SGLang issue #20791 found that FlashInfer GDN decode kernel has accuracy issues with `no_buffer` scheduling but is fine with `extra_buffer` — validates our use of extra_buffer.

**Source:** Qwen3.5-27B HuggingFace model card, SGLang issue #20791, SGLang tracking issue #18590

---

## Finding 12: Official Qwen3.5-27B-GPTQ-Int4 Serving Recommendations — 2026-03-20

The official HuggingFace model card for Qwen3.5-27B-GPTQ-Int4 provides specific SGLang configs:

### Recommended SGLang command:
```bash
python -m sglang.launch_server \
    --model-path Qwen/Qwen3.5-27B-GPTQ-Int4 \
    --port 8000 \
    --tp-size 4 \
    --mem-fraction-static 0.8 \
    --context-length 262144 \
    --reasoning-parser qwen3 \
    --quantization moe_wna16
```

### Key flags we're MISSING:
1. **`--quantization moe_wna16`** — This is critical! Qwen3.5 uses MoE-like architecture with mixed quantization (some layers INT4, others bf16). The `moe_wna16` flag tells SGLang to handle this properly rather than assuming uniform GPTQ.

### Speculative decoding (MTP) — recommended by Qwen:
```bash
--speculative-algo NEXTN \
--speculative-num-steps 3 \
--speculative-eagle-topk 1 \
--speculative-num-draft-tokens 4
```
The Qwen3.5-27B model has a built-in MTP head (`mtp_num_hidden_layers: 1`). NEXTN speculative decoding uses this for ~1.7x throughput improvement (measured on Qwen3-Next: 180 -> 305 tok/s).

### vLLM text-only mode:
```bash
--language-model-only
```
Saves memory by not loading the vision encoder — we should check if SGLang has an equivalent.

### Sampling parameters:
- Thinking mode: temperature=1.0, top_p=0.95, top_k=20, presence_penalty=1.5
- Instruct mode: temperature=0.7, top_p=0.8, top_k=20, presence_penalty=1.5

**Impact:** Adding `--quantization moe_wna16` could improve kernel selection for the mixed-quantization architecture. NEXTN speculative decoding is the highest-impact optimization remaining.

**Source:** https://huggingface.co/Qwen/Qwen3.5-27B-GPTQ-Int4 model card

---

## Finding 13: Known Bugs Affecting Our Setup — Status as of March 20, 2026

| Bug | Issue | Status | Affects Us? | Workaround |
|-----|-------|--------|------------|------------|
| NGRAM speculative `topk` crash | #20721 | OPEN | Yes if we try NGRAM spec | Use NEXTN instead of NGRAM |
| AWQ Marlin alignment | #19406 | OPEN (PR#20370 pending) | No (we use GPTQ) | N/A |
| Empty/null responses | #20550 | OPEN | Possibly | Use tp=1, may need specific SGLang version |
| extra_buffer VRAM leak w/ JSON | #20640 | OPEN (PR#20697 pending) | Yes if JSON output | Monitor VRAM; avoid structured JSON |
| GPTQ dtype mismatch for MoE | #20599 | OPEN (PR#20601 pending) | Possibly (hybrid MoE) | Cast workaround in PR |
| GDN accuracy w/ no_buffer | #20791 | Fixed (FlashInfer PR) | No (we use extra_buffer) | Use extra_buffer |
| Multi-GPU gibberish | #20763 | OPEN | No (we use tp=1) | Use tp=1 |

**Source:** GitHub issues search, March 2026

---

## Finding 14: Optimization Priorities for Next Attempts — 2026-03-20

Based on all research, ranked by expected impact:

### 1. NEXTN Speculative Decoding (HIGHEST IMPACT)
- Expected: 1.5-1.7x TPS improvement (26 -> 39-44 TPS under RAG)
- Config: `--speculative-algo NEXTN --speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4`
- Risk: May not work with GPTQ-Int4 or extra_buffer; NGRAM crashed, NEXTN might too
- **Try this FIRST**

### 2. Nightly Dev Image (MODERATE IMPACT)
- Expected: Better GDN kernels, Mamba cache fixes, possible throughput gains
- Config: Replace `lmsysorg/sglang:latest` with `lmsysorg/sglang:dev`
- Risk: Nightly instability; VRAM leak bug #20640 if using JSON
- **Try after NEXTN or if current image has bugs**

### 3. `--quantization moe_wna16` flag (UNKNOWN IMPACT)
- The official model card recommends this. May improve kernel selection for mixed-quantization.
- Risk: Might conflict with current GPTQ handling or cause crashes
- **Easy to test — add to next attempt**

### 4. Chunked prefill tuning for RAG (MODERATE IMPACT for TTFT)
- RAG adds ~200 tokens per prefill. Current default chunked-prefill-size is 4096.
- Try 2048 or 1024 to reduce TTFT spikes under RAG load
- May trade throughput for latency

### 5. `--language-model-only` equivalent (SMALL IMPACT)
- Saves VRAM by not loading vision encoder
- More VRAM = more cache = more concurrent requests
- Check if SGLang supports this flag

**Source:** Combined analysis of all findings

---

## Finding 15: Deep Dive — GDN State Checkpointing in SGLang (`mamba_track_interval`) — 2026-03-20

### 1. How GDN State Checkpointing Works

SGLang reuses its Mamba infrastructure for Gated Delta Networks (GDN). Even though GDN is technically a different architecture (linear attention with delta rule rather than SSM), SGLang treats GDN state management identically to Mamba state management — same memory pools, same radix cache, same scheduler strategies.

**The core mechanism:**

During **decode** (token-by-token generation), SGLang computes a boolean mask called `mamba_track_mask`:

```python
self.mamba_track_mask = (
    (self.seq_lens_cpu % mamba_track_interval == 0)
)
```

This mask is True for a request whenever its current sequence length is an exact multiple of `mamba_track_interval` (default=256). When the mask is True, SGLang snapshots the current GDN recurrent state into the MambaRadixCache for that request. Between checkpoints, the state is maintained in a working buffer but NOT saved to the cache.

During **prefill/extend**, the logic is different. In `_mamba_radix_cache_v2_req_prepare_for_extend`, the system:
1. Looks up the MambaRadixCache for the best prefix match with a valid cached GDN state
2. Calculates how many tokens must be recomputed from that checkpoint
3. Processes the prefill, starting from the cached state (or from zero if no cache hit)
4. At the end, saves the new state at the chunk-aligned boundary

The key formula for extend tracking:
```python
mamba_track_seqlen_aligned = (
    len(req.prefix_indices) + (req.extend_input_len // mamba_cache_chunk_size) * mamba_cache_chunk_size
)
req.mamba_last_track_seqlen = mamba_track_seqlen_aligned
```

### 2. The Sawtooth Pattern — YES, It Exists

**This is confirmed by the architecture.** Here is how it works:

When a request is at sequence position N, its GDN state was last checkpointed at position `floor(N / track_interval) * track_interval`. If a new request arrives that shares a prefix with this request up to position N, SGLang must:

1. Load the checkpointed state from position `floor(N / track_interval) * track_interval`
2. Recompute GDN state for the remaining `N % track_interval` tokens

**The recomputation cost increases linearly from 0 to track_interval-1 tokens** as the sequence grows between checkpoints, then drops back to 0 at the next checkpoint boundary. This creates the sawtooth pattern in TTFT.

With `track_interval=256`:
- At position 256: State is freshly checkpointed. Recompute cost = 0 tokens.
- At position 257: Must recompute 1 token from checkpoint at 256.
- At position 383: Must recompute 127 tokens from checkpoint at 256.
- At position 511: Must recompute 255 tokens — WORST CASE.
- At position 512: Fresh checkpoint again. Recompute cost = 0.

With `track_interval=64`:
- Maximum recompute is only 63 tokens instead of 255.
- The sawtooth amplitude is 4x smaller, meaning TTFT variance is 4x lower.

**This is conceptually identical to vLLM's Mamba block-aligned prefix caching**, but SGLang implements it through the MambaRadixCache with configurable `mamba_track_interval` rather than fixed block alignment.

### 3. Relationship Between page_size, track_interval, and FLA_CHUNK_SIZE

Three constraints are enforced by SGLang's validation:

1. **`mamba_track_interval % page_size == 0`** — The track interval must be a multiple of the page size. This ensures checkpoints align with page boundaries in the KV cache pool.

2. **`FLA_CHUNK_SIZE % page_size == 0` OR `page_size % FLA_CHUNK_SIZE == 0`** — The FLA kernel's internal chunk size (fixed at 64 tokens) must align with page size. This is because the GDN kernel processes tokens in chunks of 64.

3. **`mamba_track_interval >= speculative_num_draft_tokens`** — Ensures speculative decoding doesn't cross checkpoint boundaries.

**Practical implications for our config:**
- We use `--page-size 64` (for extra_buffer)
- FLA_CHUNK_SIZE = 64
- So `track_interval` must be a multiple of 64
- Valid values: 64, 128, 192, 256, 320, 384, 448, 512, ...

### 4. Tradeoffs of Different Track Intervals

| Interval | Max Recompute | Checkpoint Frequency | Memory Impact | Best For |
|----------|---------------|---------------------|---------------|----------|
| 64 | 63 tokens | Every 64 tokens | More checkpoints in cache | Low-latency, RAG workloads |
| 128 | 127 tokens | Every 128 tokens | Moderate | Balanced |
| 256 (default) | 255 tokens | Every 256 tokens | Fewer checkpoints | Throughput-focused, long-context |
| 512 | 511 tokens | Every 512 tokens | Fewest checkpoints | Maximum throughput, batch inference |

**For our RAG workload** (each request adds ~250 random tokens to a shared 7k system prompt):
- With `track_interval=256`: If the prefix diverges at token 7000 and the checkpoint was at 6912 (nearest multiple of 256), we recompute 88 tokens. But if it diverges at 7168, we recompute 0. Average recompute: ~128 tokens.
- With `track_interval=64`: Max recompute drops to 63 tokens. Average: ~32 tokens.
- The recompute savings of interval=64 are ~96 tokens on average — at 48 GDN layers, that is significant.

**However**, smaller intervals mean more checkpoints stored in the MambaRadixCache, which consumes more Mamba pool memory and reduces the number of concurrent requests the pool can support. There is also a small per-checkpoint write overhead during decode.

**Recommendation for RAG with 5 concurrent users:** `track_interval=64` is likely optimal. The memory overhead is manageable on A100 (40GB), and the TTFT improvement from less recomputation is substantial. At interval=256, the worst-case recompute of 255 tokens at 48 GDN layers would dominate TTFT.

### 5. GDN State Size and Memory Impact

**Per-layer GDN state dimensions for Qwen3.5-27B:**

```
Recurrent state (S matrix): [num_v_heads, head_k_dim, head_v_dim] = [48, 128, 128]
Conv state: [conv_dim, conv_kernel_size] = [conv_dim, 4]
```

Where:
- num_v_heads = 48 (for the linear attention value heads)
- head_k_dim = 128, head_v_dim = 128
- conv_dim = key_dim * 2 + value_dim = (16*128)*2 + (48*128) = 4096 + 6144 = 10240

**Per-layer state size:**
- Recurrent state: 48 * 128 * 128 = 786,432 elements
- In float32: 786,432 * 4 = 3.0 MB
- In float16: 786,432 * 2 = 1.5 MB
- In bfloat16: 786,432 * 2 = 1.5 MB
- Conv state: ~10,240 * 4 * 4 bytes = ~164 KB (float32) — much smaller

**Across all 48 GDN layers (per request):**

| Dtype | Recurrent State | Conv State | Total Per Request |
|-------|----------------|------------|-------------------|
| float32 (default) | 144 MB | ~7.7 MB | ~152 MB |
| float16/bfloat16 | 72 MB | ~3.8 MB | ~76 MB |

**Total checkpoint overhead at different intervals:**

For Mamba pool with max_mamba_cache_size=N (the number of state slots):
- Each slot holds ONE complete snapshot of all 48 GDN layers
- Total Mamba pool = N * (recurrent_state_per_request + conv_state_per_request)

From Attempt 3 logs: `max_mamba_cache_size: 17`, `ssm_state: 2.53GB`
- 2.53 GB / 17 slots = 149 MB/slot (matches our float32 calculation of ~152 MB)

With `--mamba-ssm-dtype float16`: 17 slots * 76 MB = 1.29 GB (halved)
- This frees ~1.24 GB for more cache slots or KV cache
- Could support ~33 slots instead of 17

**Impact of track_interval on Mamba pool consumption:**

The track_interval does NOT directly affect the number of Mamba pool slots needed for active requests — each active request always needs 1 slot (plus 2 for extra_buffer ping-pong). The interval affects how many CACHED states remain in the MambaRadixCache.

With more frequent checkpointing (interval=64 vs 256):
- More cache entries are created in the MambaRadixCache
- Each entry consumes 1 Mamba pool slot
- So the eviction rate of the Mamba LRU increases
- But since our workload has a shared prefix, most cache entries will be for the same prefix and can be shared

### 6. GDN-Specific Optimizations in SGLang

**Kernel backends for GDN layers:**
- **`--linear-attn-backend triton`** (default): Uses FLA (flash-linear-attention) Triton kernels. The `chunk_gated_delta_rule()` function processes prefill in chunks of 64 tokens. Decode uses `fused_sigmoid_gating_delta_rule_update()` — a fused kernel that combines QKV extraction, gating, and recurrent update.
- **`--linear-attn-backend cutedsl`**: CuTe DSL kernels (CUDA only, decode only). Optimized for SM90 (Hopper) and SM100 (Blackwell). NOT available for A100 (SM80).
- **`--linear-attn-backend flashinfer`**: FlashInfer kernels. Has known accuracy issues with `no_buffer` scheduling (#20791). Works with `extra_buffer`.
- **Phase-specific overrides**: `--linear-attn-decode-backend` and `--linear-attn-prefill-backend` can override independently.

**Key: For A100 (SM80), only `triton` is fully supported for both prefill and decode.** CuTe DSL is SM90+ only.

**mamba_scheduler_strategy interactions:**
- `no_buffer`: Default. No overlap scheduling. Lower memory. FlashInfer GDN decode is INCOMPATIBLE with no_buffer.
- `extra_buffer`: Enables overlap scheduling + branching point caching. Requires `--page-size 64`. Uses ping-pong buffers (2 extra Mamba slots per request). Needed for MambaRadixCache to actually cache states.

**State layout optimization:** PR #18590 changed the GDN state layout from `[N, HV, K, V]` to `[N, HV, V, K]` — this is a memory access pattern optimization that improves cache locality for the Triton decode kernel.

### 7. Qwen3.5-Specific GDN Details

**Layer structure:** 16 groups of (3 GDN + 1 Attention), total 64 layers
- GDN layers: 0,1,2, 4,5,6, 8,9,10, ... (indices 3,7,11,...,63 are attention)
- 75% of layers are GDN, 25% are full attention

**GDN head configuration (Qwen3.5-27B):**
- Key heads: 16, head_k_dim: 128 => key_dim = 2048
- Value heads: 48, head_v_dim: 128 => value_dim = 6144
- K heads are broadcast via repeat_interleave to match V head count (48/16 = 3x)

**Conv1d:** kernel_size=4, processes concatenated Q/K/V (conv_dim = 10240)

**Gate computation:**
```
alpha_t = -exp(A_log) * softplus(a_t + dt_bias)
g_t = exp(alpha_t)  in (0, 1]
```
A_log and dt_bias are per-head learned parameters (stored in float32 regardless of model precision).

**Recurrent update (delta rule):**
```
S_t = g_t * S_{t-1} + k_tilde @ [beta_t * (v_t - (g_t * S_{t-1})^T @ k_tilde)]
o_t = q_tilde^T @ S_t / sqrt(d_k)
```
Where g_t is the gating decay, beta_t is the sigmoid update rate, and k_tilde/q_tilde are L2-normalized.

**Key insight about 3:1 ratio and checkpointing:**
Since only GDN layers maintain recurrent state (attention layers use standard KV cache), checkpointing affects 48 layers. The 16 attention layers use the standard KV cache pool and are unaffected by `mamba_track_interval`. This means the checkpoint overhead is 3x larger per "group" than it would be for a pure attention model — the 3:1 GDN:attention ratio means checkpointing is disproportionately important.

### 8. Summary: Optimal Configuration for Our RAG Workload

Based on this analysis, the optimal GDN state management config for our workload (5 concurrent users, shared 7k system prompt, ~250 token RAG additions) is:

```bash
--mamba-track-interval 64          # Minimize TTFT variance (sawtooth amplitude)
--mamba-scheduler-strategy extra_buffer  # Enable prefix caching + overlap scheduling
--page-size 64                     # Required for extra_buffer, aligns with FLA_CHUNK_SIZE
--mamba-ssm-dtype float16          # Halve state memory (76MB vs 152MB per request)
--mamba-full-memory-ratio 0.9      # Default, good balance for our workload
--linear-attn-backend triton       # Only fully supported backend for A100 (SM80)
```

Expected impacts:
- `track_interval 64`: Reduces max recompute from 255 to 63 tokens, ~4x lower TTFT variance
- `mamba-ssm-dtype float16`: Doubles available Mamba cache slots (17->~33), better cache utilization
- `extra_buffer`: Enables actual prefix caching of GDN states in MambaRadixCache

**Source:** SGLang source code (server_args.py, schedule_batch.py, mamba_radix_cache.py, gdn_backend.py, gdn_triton.py), FLA library (chunk.py for chunk_gated_delta_rule), PyTorch blog (hybrid models + SGLang), Alibaba Cloud blog, Qwen3.5-27B model card/config, SGLang tracking issues #18590 and #20791

---

## Finding 16: Fully-Quantized Qwen3.5-27B — Can ALL Layers Be INT4? — 2026-03-20

### 1. What the Official GPTQ-Int4 Actually Quantizes

The official `Qwen/Qwen3.5-27B-GPTQ-Int4` config (from `/home/a100/vllm_3090/Qwen3.5-27B-GPTQ-Int4/config.json`) has this dynamic exclusion pattern:

```json
"dynamic": {
    "lm_head": {},
    "-:.*attn.*": {},
    "-:.*shared_expert.*": {},
    "-:.*mtp.*": {},
    "-:.*visual.*": {}
}
```

The `-:.*attn.*` regex excludes ALL attention-related modules — both the 16 full attention layers (softmax QKV + output projections) AND the 48 GDN/linear attention layers (in_proj_qkv, in_proj_z, in_proj_b, in_proj_a, in_proj_ba, out_proj). Only MLP layers (gate_proj, up_proj, down_proj) are INT4. Result: 28.16 GB on disk instead of the ~14 GB one would expect from a true INT4 model.

### 2. Why Qwen Excludes Attention Layers — Quality, Not Technical Limitation

This is a **deliberate quality decision** by the Qwen team, not a technical limitation of GPTQ/AWQ:

- **Linear attention (GDN) layers are more sensitive to quantization than MLP layers.** Kaitchup's analysis confirmed: "quantizing linear attention is not a problem for shorter sequences" but "the negative effects of quantizing linear-attention layers only show up when generating long sequences" — especially with thinking/reasoning enabled.
- The GDN delta rule update involves `S_t = g_t * S_{t-1} + k_tilde @ [beta_t * (v_t - (g_t * S_{t-1})^T @ k_tilde)]`. Quantization errors in the gate (g_t), key (k_tilde), and value projections accumulate multiplicatively through the recurrent state across tokens. Unlike MLP layers where each token's computation is independent, GDN errors compound over sequence length.
- Full attention layers are also excluded because they serve as "precision checkpoints" — they attend to all positions with exact scoring, correcting accumulated errors from the GDN layers. Quantizing these removes the error correction mechanism.
- The shared_expert is excluded because it runs on EVERY token (unlike routed experts), making it disproportionately important for quality.

### 3. Community Fully-Quantized Variants — They Exist

**cyankiwi/Qwen3.5-27B-AWQ-4bit** — A community AWQ quantization where ALL layers including linear attention are quantized to INT4.

- Quantization method: `compressed-tensors` (llm-compressor), NOT standard AutoAWQ
- Group size: 32 (vs 128 in official GPTQ), which provides finer granularity to compensate for quantizing sensitive layers
- Observer: MSE-based (better accuracy than min-max for sensitive layers)
- Expected model size: ~14-16 GB (roughly half the official GPTQ)

**cyankiwi/Qwen3.5-27B-AWQ-BF16-INT4** — A variant that quantizes everything EXCEPT linear attention (similar to official GPTQ approach but using AWQ/compressed-tensors). Already downloaded locally at `/home/a100/vllm_3090/Qwen3.5-27B-AWQ-BF16-INT4/` (26.09 GB on disk). Its config explicitly lists every `linear_attn.*` module in the `ignore` list (288 individual layer paths).

### 4. SGLang/vLLM Compatibility — MAJOR BLOCKERS

**The cyankiwi/Qwen3.5-27B-AWQ-4bit CANNOT load in SGLang** due to:
- **Marlin repack alignment error**: Qwen3.5-27B GDN layers have attention head dimensions (size_n=48 or size_n=24) that are not divisible by Marlin's hardcoded tile_n_size=64. This crashes during weight loading with `RuntimeError: size_n = 24 is not divisible by tile_n_size = 64`.
- This is tracked in SGLang issue #19406. PR #20370 is pending but not merged.
- The error occurs specifically for the GDN projection matrices: `in_proj_qkv` has output dim related to (16 K heads * 128 + 48 V heads * 128) = 8192, but `in_proj_a` and `in_proj_b` have output dims of 48 and 24 respectively — these fail Marlin alignment.

**vLLM has the same Marlin issue** plus an additional dtype mismatch: `vllm issue #35238` — DeltaNet layers produce float32 while quantized layers expect float16, causing crashes during torch.compile.

**Workaround possibility**: SGLang/vLLM could fall back to a non-Marlin AWQ kernel (e.g., Triton AWQ) for the misaligned layers, but this is not yet implemented.

### 5. Can We Create Our Own Fully-Quantized GPTQ?

**Yes, technically possible** using GPTQModel (ModelCloud/GPTQModel), but with caveats:

**How to quantize with all layers included:**
```python
from gptqmodel import GPTQModel, QuantizeConfig

# Remove the attention exclusion — quantize EVERYTHING
config = QuantizeConfig(
    bits=4,
    group_size=128,  # or 32 for better accuracy on sensitive layers
    desc_act=False,
    sym=True,
    damp_percent=0.01,
    # NO dynamic exclusions — all Linear layers get quantized
)

model = GPTQModel.from_pretrained(
    "Qwen/Qwen3.5-27B",
    quantize_config=config,
)

# Calibration data — use a diverse text dataset
# WikiText-2 or C4 are standard; 128-256 samples of 2048 tokens each
model.quantize(calibration_dataset, batch_size=2)
model.save_quantized("Qwen3.5-27B-GPTQ-Int4-FullQuant")
```

**Requirements:**
- ~80-100 GB GPU VRAM for quantization (the bf16 model + calibration activations must fit in memory)
- Calibration data: WikiText-2, C4, or Pile — 128-256 samples of 2048+ tokens
- Time: Several hours on an A100-80GB or H100
- GPTQModel v1.4+ with Qwen3.5 model support (added 02/28/2026)

**The problem**: Even if we create the GPTQ, the Marlin alignment issue means SGLang/vLLM cannot serve it. The GDN projection matrices have dimensions that don't align with Marlin's tile size. A non-Marlin fallback kernel would be needed.

### 6. Mixed Quantization — INT4 MLP + INT8 Attention

This is the most promising middle ground:

**Option A: GPTQ with per-module bit configs**
```python
config = QuantizeConfig(
    bits=4,
    group_size=128,
    dynamic={
        "+:.*mlp.*": {"bits": 4},           # MLP stays INT4
        "+:.*attn.*": {"bits": 8},           # Attention gets INT8
        "-:.*visual.*": {},                   # Skip vision
        "-:lm_head": {},                      # Skip LM head
    }
)
```

Weight size estimate with INT8 attention:
- MLP (INT4): ~8.6 GB (same as now)
- GDN layers (INT8): ~6.5 GB (down from ~13.1 GB bf16)
- Full attention (INT8): ~1.2 GB (down from ~2.4 GB bf16)
- LM head + embeds (bf16): ~2.5 GB
- **Total: ~19-20 GB** (down from ~28 GB, a 30% reduction)

**Option B: rmstxrx/vllm-hybrid-quant approach**
Someone achieved GPTQ-INT4 experts + FP8 dense layers on Qwen3.5-122B, getting 15 -> 21.5 tok/s. The same principle could apply: INT4 for MLP, FP8 for attention.

**Option C: Use the existing cyankiwi/Qwen3.5-27B-AWQ-4bit but with non-Marlin kernels**
If SGLang adds Triton AWQ fallback for misaligned dimensions, the fully-quantized model would work immediately. This is the cleanest path.

### 7. The Marlin Alignment Problem — Technical Deep Dive

Marlin is a high-performance CUDA kernel for INT4/INT8 weight-only quantization. It requires weight matrix dimensions to be multiples of its tile size (64 for N dimension). The problematic Qwen3.5-27B GDN projections:

| Projection | Output Dim | Divisible by 64? |
|-----------|-----------|-------------------|
| in_proj_qkv | 8192 | YES |
| in_proj_z | 5120 | YES (80*64) |
| in_proj_b | 48 | NO (48/64 = 0.75) |
| in_proj_a | 48 | NO |
| in_proj_ba | 48 | NO |
| out_proj | 5120 | YES |
| Full attn Q proj | 6144 | YES |
| Full attn K proj | 1024 | YES (16*64) |
| Full attn V proj | 1024 | YES |

Only `in_proj_a`, `in_proj_b`, and `in_proj_ba` fail — these are the gate/beta projections with output dim 48 (= num_linear_value_heads). These are small matrices but they block loading the entire model.

**Solutions:**
1. Pad these matrices to 64 and mask the extra outputs (requires kernel changes)
2. Keep only these 3 projections in bf16 while quantizing everything else (best practical approach)
3. Wait for SGLang PR #20370 which adds padding support

### 8. Practical Recommendation

**For our A100 setup, the highest-impact approach is:**

1. **Short term (no code changes needed):** Try the existing `cyankiwi/Qwen3.5-27B-AWQ-BF16-INT4` model (already downloaded, 26 GB). It uses the same approach as official GPTQ (MLP-only INT4) but with `compressed-tensors` format. Check if SGLang can load it with `--quantization compressed-tensors` or auto-detection.

2. **Medium term (needs PR #20370 merged):** Download `cyankiwi/Qwen3.5-27B-AWQ-4bit` and wait for Marlin alignment fix. This would cut weight reads from ~28 GB to ~14-16 GB per decode step, potentially doubling TPS.

3. **Custom quant (needs 80GB+ GPU):** Create a GPTQ where only `in_proj_a`, `in_proj_b`, `in_proj_ba` stay bf16 (they are tiny — 48 output dims * 5120 input * 2 bytes = 480 KB each, ~70 MB total across 48 layers). Everything else INT4. This would be ~15 GB total and avoid the Marlin alignment issue.

4. **Quality trade-off:** For our use case (instruct mode with thinking disabled, short outputs), Kaitchup's research suggests quantizing linear attention is fine. The quality degradation only matters for long-sequence generation with thinking enabled.

**Source:** Qwen3.5-27B-GPTQ-Int4 config.json, cyankiwi HuggingFace repos, Kaitchup Substack analysis, SGLang issue #19406, vLLM issue #35238, GPTQModel GitHub, NVIDIA forums (rmstxrx/vllm-hybrid-quant)

---

## Finding 17: Complete Survey of Qwen3.5-27B Quantized Variants — 2026-03-20

### Goal: Find a model with LOWER effective weight size than our current GPTQ-Int4 (~28 GB effective weights)

### All Available Quantized Models

| # | Model | Quant Method | Weight Size | Fits A100 40GB? | SGLang Compatible? | Status |
|---|-------|-------------|-------------|-----------------|-------------------|--------|
| 1 | **Qwen/Qwen3.5-27B-FP8** (official) | FP8 (block 128) | ~30.9 GB | Tight (~9 GB left) | YES (official SGLang support) | VIABLE but LARGER than GPTQ |
| 2 | **Qwen/Qwen3.5-27B-GPTQ-Int4** (official, current) | GPTQ INT4 MLP-only | ~30.3 GB disk / ~28 GB effective | YES | YES | CURRENT MODEL |
| 3 | **cyankiwi/Qwen3.5-27B-AWQ-BF16-INT4** | AWQ INT4 MLP-only | ~26 GB | YES | BROKEN (Marlin #19406) | DOWNLOADED LOCALLY |
| 4 | **cyankiwi/Qwen3.5-27B-AWQ-4bit** | AWQ INT4 ALL layers | ~14-16 GB | YES (plenty room) | BROKEN (Marlin #19406) | BEST IF FIX LANDS |
| 5 | **kaitchup/Qwen3.5-27B-NVFP4** | NVFP4 | ~19 GB | YES | NO (requires Blackwell SM120+) | NOT USABLE ON A100 |
| 6 | **surogate/Qwen3.5-27B-NVFP4** | NVFP4 | ~19 GB | YES | NO (requires Blackwell SM120+) | NOT USABLE ON A100 |
| 7 | **bartowski/Qwen_Qwen3.5-27B-GGUF** | GGUF (102 variants) | ~8-28 GB depending on quant | YES | LIMITED (SGLang GGUF support is experimental) | NOT RECOMMENDED |
| 8 | **lmstudio-community/Qwen3.5-27B-GGUF** | GGUF | Various | YES | LIMITED | NOT RECOMMENDED |
| 9 | **mrhuseyn4/qwen3.5-27b-mxfp4** | NF4/bitsandbytes | Unknown | Likely | NO (bitsandbytes not SGLang-compatible) | NOT USABLE |
| 10 | **mlx-community/Qwen3.5-27B-GPTQ-Int4** | MLX format | ~30 GB | N/A | NO (Apple MLX only) | NOT USABLE |

### Key Analysis

**1. Qwen/Qwen3.5-27B-FP8 (official)**
- HuggingFace: `Qwen/Qwen3.5-27B-FP8`
- Method: Fine-grained FP8 quantization with block size 128
- ALL layers quantized uniformly to FP8 (including attention)
- Weight size: ~30.9 GB (LARGER than GPTQ-Int4's 30.3 GB on disk, but similar effective weight reads)
- **Critical issue for A100**: 30.9 GB weights + GDN state (~2.5 GB float32 or ~1.3 GB float16) + KV cache = barely fits 40 GB
- With `--context-length 12000` and 5 concurrent users, KV cache is small (~3 GB), so total ~35-36 GB — fits but very tight
- **ADVANTAGE over GPTQ**: Uniform FP8 means ALL weight reads are 1 byte/param, not the mixed INT4+BF16 of GPTQ. Effective weight reads per decode step would be ~27 GB (all FP8) vs ~28 GB (mixed INT4+BF16)
- **DISADVANTAGE**: Barely any VRAM headroom; less room for cache than GPTQ
- SGLang command: `python -m sglang.launch_server --model-path Qwen/Qwen3.5-27B-FP8 --port 30000 --mem-fraction-static 0.8 --context-length 12000 --reasoning-parser qwen3`
- Download: `huggingface-cli download Qwen/Qwen3.5-27B-FP8 --local-dir /home/a100/vllm_3090/Qwen3.5-27B-FP8`

**2. cyankiwi/Qwen3.5-27B-AWQ-4bit (fully quantized)**
- This is the BEST option if the Marlin bug (#19406) gets fixed
- ALL layers INT4 including GDN attention projections
- ~14-16 GB weights — would leave 20+ GB for KV cache and GDN state
- Effective weight reads per decode: ~14-16 GB (vs 28 GB current) = potential 1.75-2x TPS improvement
- BLOCKED by SGLang Marlin alignment bug (PR #20370 still open as of March 2026)
- vLLM also crashes on this model (issue #35743)
- Download: `huggingface-cli download cyankiwi/Qwen3.5-27B-AWQ-4bit --local-dir /home/a100/vllm_3090/Qwen3.5-27B-AWQ-4bit`

**3. NVFP4 variants (kaitchup, surogate)**
- ~19 GB weights, excellent compression
- **NOT USABLE**: NVFP4 requires Blackwell GPUs (SM120+). A100 is SM80. The FP4 tensor cores are a Blackwell hardware feature.
- SGLang does support NVFP4 but only on Blackwell hardware

**4. GGUF variants**
- SGLang has experimental GGUF support (added in recent PRs) but it's not production-ready
- Would need significant testing and may lack hybrid GDN model support
- Not recommended for our optimization target

**5. No W4A16 compressed-tensors variant exists for Qwen3.5-27B**
- RedHatAI has W4A16 for Qwen3 (8B, 4B) but NOT for Qwen3.5-27B
- llm-compressor could theoretically create one, but nobody has published it
- SGLang supports compressed-tensors format

### Verdict

**None of the available quantized models provide LOWER effective weight size than our current GPTQ-Int4 AND work on SGLang on A100.**

The fundamental problem: our GPTQ-Int4 keeps attention layers (~15.4 GB) in BF16, and the only model that quantizes those layers (cyankiwi AWQ-4bit at ~14-16 GB) is blocked by the Marlin alignment bug in SGLang.

**Ranked options:**

1. **WAIT for SGLang PR #20370** (Marlin alignment fix), then use `cyankiwi/Qwen3.5-27B-AWQ-4bit` (~14-16 GB). This would be transformative — potentially doubling TPS.

2. **Try Qwen/Qwen3.5-27B-FP8** — similar effective weight reads (~27 GB vs ~28 GB) but uniform FP8 may have better kernel efficiency since there's no mixed-precision dequantization overhead. Worth testing for potential ~10-15% TPS improvement from cleaner memory access patterns. Very tight on VRAM though.

3. **Custom re-quantization** — Create a GPTQ where everything is INT4 EXCEPT the 3 tiny gate projections (in_proj_a, in_proj_b, in_proj_ba) that fail Marlin alignment. Total ~15 GB. Requires 80GB+ GPU for quantization.

4. **Stick with current GPTQ-Int4** and focus on speculative decoding (NEXTN) for TPS improvement instead.

**Source:** HuggingFace model search, web search for all quantization variants, SGLang docs, NVIDIA NVFP4 blog, kaitchup Substack, cyankiwi HuggingFace repos, SGLang GitHub issues
