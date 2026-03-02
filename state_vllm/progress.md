# CURRENT STATE — vLLM

## Status: PAUSED — Switching to SGLang (alternating strategy)
## Attempt: 15 (next)
## Successes found: 0

## Best results so far:
- Attempt 14 (fp8, 0.88): VRAM 20.46 ✅, TTFT 545ms ❌, TPS 41.2 ✅, conc TPS 28.1 ❌
- Attempt 12 (auto, 0.90): VRAM 20.62, TTFT 195ms ✅, TPS 40.4 ✅, conc TPS 24.8 ❌
- Attempt 11 (fp8, 0.90): VRAM 20.95, TTFT 582ms, TPS 37.3, conc TPS 37.2 ✅

## Key insight: IMPOSSIBLE TRADEOFF
- bf16 KV: TTFT 195ms (PASS) but not enough KV tokens for 2 users
- fp8 KV: enough KV tokens but TTFT 545ms (FAIL, fp8 dequant overhead)
- VRAM: 20.46 at fp8/0.88 or 20.62 at auto/0.90 (both CLOSE/PASS)

## Key constraints:
1. Model weights = 17.65 GiB (FIXED)
2. cpu-offload-gb CRASHES
3. enforce-eager halves TPS — CUDA graphs essential
4. Prefix caching essential (saves 5300ms TTFT)
5. mamba-ssm-cache-dtype float16 halves block size (1568→800), doubles blocks
6. mamba-cache-mode align slightly helps TPS
7. Nightly image has MUCH better concurrent TPS than working
8. bf16 KV cache gives 195ms TTFT (prefix cache efficient)
9. fp8 KV cache adds ~350ms TTFT overhead (dequant during prefix replay)

## Dead ends (DO NOT RETRY):
- gpu-mem=0.87 with working image (starves KV cache)
- cpu-offload-gb (crashes)
- enforce-eager (halves TPS)
- max-num-batched-tokens=8192 (no improvement)
- Disabling prefix caching (5x worse TTFT)
- kv-cache-dtype auto + gpu-mem 0.92 (more VRAM, no help)

## Queue (next vLLM attempts):
- Attempt 15: fp8_e5m2 KV cache (lighter fp8 variant, might reduce dequant overhead)
- Attempt 16: auto KV + gpu-mem=0.95 (max KV tokens with bf16)
- Attempt 17: fp8 KV + gpu-mem=0.89 (between 0.88 and 0.90)
- Attempt 18: num-gpu-blocks-override to manually control KV allocation
- Attempt 19: kv-offloading-size for CPU KV cache spillover
