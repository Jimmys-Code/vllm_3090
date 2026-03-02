# CURRENT STATE

## Status: RUNNING — Attempt 7 starting (mamba-ssm-cache-dtype float16)
## Attempt: 7
## Phase: 2 (START SERVER — waiting for startup)
## Successes found: 0
## Target: 3 successes minimum

## Key constraints discovered:
1. Model weights = 17.65 GiB (FIXED, can't change)
2. cpu-offload-gb CRASHES on this vLLM version for Qwen3.5
3. gpu-mem < 0.90 starves KV cache (only 4 blocks at 0.89, 1 block at 0.87)
4. enforce-eager halves TPS (40→16.8) — CUDA graphs essential
5. Prefix caching saves ~5300ms TTFT on attention layers but Mamba recomputation ~1300ms remains
6. TTFT ~1300ms is caused by Mamba recomputation, NOT chunked prefill
7. Mamba alignment forces block_size=1568, can't reduce it
8. max-num-batched-tokens=8192 vs 1568 makes NO difference to TTFT
9. VRAM at gpu-mem=0.91: ~21.3-22.2 GB (target is 20.5 GB)
10. Disabling prefix caching makes TTFT 5x worse (6600ms vs 1300ms)
11. CRITICAL: Only 6 KV blocks at 0.91. System prompt needs 5. No room for prefix cache retention.

## BREAKTHROUGH RESEARCH FINDINGS:
- `--mamba-ssm-cache-dtype float16` could cut temporal state from float32 (3,072 KB) to float16 (1,536 KB)
- Would reduce block_size from 1568 to ~784, doubling blocks from 6 to ~12
- With 12 blocks: 5 prefix + 5 cached + 2 generation = feasible!
- `--mamba-cache-mode align` could actually cache Mamba states for prefix reuse
- `--kv-offloading-size N` could extend KV cache to CPU RAM

## Dead ends (DO NOT RETRY):
- gpu-memory-utilization=0.87 (1 block), 0.89 (4 blocks) — starves KV cache
- cpu-offload-gb (crashes)
- enforce-eager (halves TPS)
- max-num-batched-tokens=8192 (no TTFT improvement)
- Disabling prefix caching (5x worse TTFT)

## Current attempt:
- Attempt 7: --mamba-ssm-cache-dtype float16 (could double KV blocks!)

## Queue:
- Attempt 8: --mamba-ssm-cache-dtype float16 + --mamba-cache-mode align (cache Mamba state)
- Attempt 9: gpu-mem=0.93 (more KV blocks, but higher VRAM)
- Attempt 10: --kv-offloading-size with CPU KV cache
- Attempt 11: Combinations of above
