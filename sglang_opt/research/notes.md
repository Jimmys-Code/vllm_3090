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
