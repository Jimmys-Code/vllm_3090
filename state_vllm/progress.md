# CURRENT STATE — vLLM

## Status: BEST CONFIG FOUND — Attempt 18
## Attempt: 24 (next)
## Successes found: 0 (1 CLOSE saved)

## Best result: Attempt 18 (auto KV, batch=400, gpu-mem=0.90)

| Metric | Single | Concurrent | Target | Status |
|--------|--------|-----------|--------|--------|
| VRAM | 20.46 GB | 20.46 GB | <20.5 GB | **PASS** |
| TTFT | 190-203ms | 203-391ms | <300ms | PASS single / CLOSE conc |
| TPS | 40.2-40.7 | 30.7-34.2 | >30 | **PASS** |

### Concurrent TTFT Breakdown:
- UserA_msg1: 306-309ms (6-9ms over target)
- UserB_msg1: 386-391ms (waiting for UserA prefill)
- All subsequent messages: 201-242ms ✅

## KEY FINDINGS (do NOT retry):
1. fp8 KV cache disables prefix caching → 582ms TTFT (dead end)
2. auto/bf16 KV + prefix caching → 195ms TTFT ✅
3. max-num-batched-tokens=400: CRITICAL — fixes concurrent TPS from 24.4 to 32.8+
4. float32 mamba cache: 2x worse TTFT and VRAM (dead end)
5. SGLang: 1.5s TTFT, 5 TPS concurrent (fundamentally unsuitable)
6. compilation level 0/1: crashes or 30% TPS drop (need full compilation)
7. gpu-mem 0.89: too little KV cache (dead end)
8. Concurrent warmup: wastes KV, hurts benchmark

## Remaining ideas to try:
- Attempt 24: Try with a shorter system prompt (~4k tokens instead of 7k)
- Attempt 25: Try different mamba_full_memory_ratio values
- Attempt 26: Try different page_size values
- Attempt 27: Try speculative decoding for TPS boost (may help concurrent)
