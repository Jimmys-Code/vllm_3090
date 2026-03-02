# SGLang Optimization Progress

## Current Status
- **Phase:** 2 — Optimizing performance (server STARTS and RUNS!)
- **Attempt:** 5
- **Blocker:** VRAM 23.2 GB (target <20.5), TTFT 1.5s (target <300ms)
- **Successes found:** 0

## CRITICAL FIXES FOUND:
1. **Marlin repack crash** → Patched compressed_tensors_wNa16.py with per-layer Marlin fallback
2. **conv_states dtype mismatch** → Set `SGLANG_MAMBA_CONV_DTYPE=float16` env var
3. **Model config dtype** → Modified config.json: text_config.dtype=float16, mamba_ssm_dtype=float16
4. **TPS:** 40.1 tok/s single user (PASSES target!)

## What to try NEXT
1. Lower mem-fraction-static (0.88) to reduce VRAM, accept less KV cache
2. Try --disable-radix-cache to see if it frees VRAM
3. Check if repeated requests get radix cache benefit for TTFT
4. Try chunked-prefill-size variations for TTFT
5. Try --disable-cuda-graph to free VRAM (but risk TPS drop)
6. Try MTP (speculative decoding) for higher TPS

## Dead ends (DO NOT RETRY):
- Running without the Marlin patch (crashes)
- Running without SGLANG_MAMBA_CONV_DTYPE=float16 (conv_states crash)
- Running with bfloat16 dtype (conv_states mismatch with AWQ float16 output)
