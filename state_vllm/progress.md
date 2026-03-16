# CURRENT STATE — vLLM

## Status: NEAR-OPTIMAL — 54 attempts completed (+ baseline retest)
## Attempt: 55 (next, if new ideas emerge)
## WARNING: Current nightly (2026-03-10) has ~12% TPS regression vs March 4 nightly
## Successes found: 1 (VRAM PASS at 19.62 GB)

## Best result: Attempt 38 (nightly 2026-03-03 + FULL_AND_PIECEWISE cudagraph)

| Metric | Single | 2-Phone | Target | Status |
|--------|--------|---------|--------|--------|
| VRAM (vLLM) | 19.62 GB | 19.62 GB | <20.5 | **PASS** |
| TTFT | 188ms | 297-375ms | <300ms | **PASS single**, 80ms over conc |
| TPS | 40.8 | 32.9-40.9 | >30 | **PASS** |

### Concurrent TTFT Pattern (confirmed over 4+ runs):
- UserB (first scheduled): 297-305ms (borderline PASS)
- UserA (second scheduled): 375-385ms (~80ms serialized Mamba overhead)
- **This is a fundamental hardware/architecture limit** — no server config can fix it

### Best Docker Command:
```bash
docker run -d --name vllm-bench --gpus all \
    -p 8000:8000 --ipc=host \
    -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    -v ~/.cache/huggingface:/root/.cache/huggingface \
    vllm/vllm-openai:nightly \
    cyankiwi/Qwen3.5-27B-AWQ-4bit \
    --max-model-len 12000 --reasoning-parser qwen3 \
    --enable-auto-tool-choice --tool-call-parser qwen3_coder \
    --gpu-memory-utilization 0.90 --kv-cache-dtype auto \
    --max-num-seqs 2 --language-model-only \
    --enable-prefix-caching --max-num-batched-tokens 400 \
    --mamba-ssm-cache-dtype float16 --mamba-cache-mode align \
    -cc '{"cudagraph_mode": "FULL_AND_PIECEWISE", "inductor_compile_config": {"benchmark_combo_kernel": false, "combo_kernels": false}}'
```

## COMPREHENSIVE EXHAUSTED OPTIONS (Attempts 0-51):

### Server config flags:
- max-num-batched-tokens: 320 crashes, 400 optimal, 448/800 worse TPS, 8192 VRAM+1.4GB auto-chunked, 16384 unusable (2k KV)
- gpu-mem: 0.88 KV too small, 0.89 no improvement, 0.90 optimal, 0.92 more VRAM
- max-num-seqs: 1 (single user), 2 optimal, 3-4 KV too small
- kv-cache-dtype: auto only viable (bf16 crashes, fp8 disables prefix caching)
- dtype float16: worse concurrent TTFT
- generation-config vllm: no effect
- max-model-len 10000: no effect
- scheduling-policy priority: WORSE
- mamba-block-size 8: no effect
- mamba-cache-dtype float16: no effect (already default)
- disable-log-requests: removed in new nightly
- enable-chunked-prefill: WORSE — TPS drops 12%, TTFT increases 40-66ms (batch=400 too small for chunking)

### Compilation/CUDA:
- cudagraph_mode: FULL_AND_PIECEWISE best, FULL kills TPS, PIECEWISE is default
- cudagraph_capture_sizes=[1,2]: no effect
- cudagraph_num_of_warmups=3: kills TPS
- compilation level 0: crashes
- compilation level 1: 30% TPS drop
- enforce-eager: halves TPS

### Environment vars:
- VLLM_ATTENTION_BACKEND: model forces FLASH_ATTN
- VLLM_USE_TRITON_FLASH_ATTN: no effect
- VLLM_WORKER_MULTIPROC_METHOD=spawn: no effect
- TOKENIZERS_PARALLELISM=true: no effect
- OMP_NUM_THREADS/MKL_NUM_THREADS: no effect, kills TPS
- CUDA_ALLOC max_split_size_mb: slightly worse
- async-scheduling: disabled for Mamba prefix caching (PR #33352)

### Dead ends:
- fp8 KV: disables prefix caching
- float32 mamba cache: doubles TTFT and VRAM
- cpu-offload: crashes
- SGLang: no Mamba prefix caching, 1.5s TTFT
- Concurrent warmup: wastes KV cache
- Speculative decoding: eats KV budget

## Only ways to improve further:
1. Wait for vLLM to implement parallel Mamba state computation
2. Wait for vLLM Mamba block eviction policy (issue #26201)
3. Use a faster GPU (RTX 4090/5090)
4. Switch to a non-Mamba model (pure transformer)
5. Reduce system prompt size (shorter prefix = faster Mamba recompute)
