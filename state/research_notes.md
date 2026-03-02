# Research Notes — SGLang conv_states dtype mismatch (Issue #19406)

## Date: 2026-03-03

---

## Issue Summary

GitHub issue: https://github.com/sgl-project/sglang/issues/19406
- **Status: OPEN, 0 comments from maintainers, no fix merged**
- Filed: 2026-02-26
- Last updated: 2026-02-26

The issue reports TWO distinct bugs when loading `cyankiwi/Qwen3.5-27B-AWQ-4bit`:

### Bug 1: Marlin repack alignment error
- `size_n = 48 is not divisible by tile_n_size = 64`
- Happens during weight loading with Marlin backend
- Qwen3.5-27B has attention head dimensions (48, 24) incompatible with Marlin's tile size

### Bug 2: conv_states dtype mismatch (the one we're researching)
- `RuntimeError: Expected conv_states_.scalar_type() == input_type to be true, but got false.`
- Happens in `sgl_kernel.causal_conv1d_fwd` during first token generation
- Root cause: Qwen3.5 has `text_config.dtype: bfloat16` in config.json, while AWQ forces `--dtype float16`

---

## Root Cause Analysis

### How conv_states dtype is determined:
1. `MambaPool.__init__` allocates conv_states with dtype from `cache_params.dtype.conv`
2. `cache_params` comes from `Mamba2CacheParams` constructed in `Qwen3NextConfig.mamba2_cache_params` property
3. The dtype is determined by `mamba2_state_dtype(self)` in `mamba_utils.py`
4. Priority order: (1) env var `SGLANG_MAMBA_SSM_DTYPE`, (2) config's `mamba_ssm_dtype` field, (3) default `float32`

### The model's config.json says:
- `text_config.dtype: "bfloat16"`
- `text_config.mamba_ssm_dtype: "float32"`

### The mismatch happens because:
- When bypassing Marlin by forcing `--quantization awq --dtype float16`, the model weights and activations run in float16
- But `mamba_ssm_dtype` is read from config as `float32` (or defaults to float32)
- The conv_states are allocated in float32
- The input tensor from AWQ-dequantized layers comes in float16
- `causal_conv1d_fwd` CUDA kernel has a hard assert: `conv_states_.scalar_type() == input_type`
- No dtype casting happens before the kernel call

### Key code locations:
- Assert: `sgl-kernel/csrc/mamba/causal_conv1d.cu` — `TORCH_CHECK(conv_states_.scalar_type() == input_type)`
- Conv state allocation: `python/sglang/srt/mem_cache/memory_pool.py` — `MambaPool.__init__`
- Dtype resolution: `python/sglang/srt/configs/mamba_utils.py` — `mamba2_state_dtype()`
- Qwen3.5 config: `python/sglang/srt/configs/qwen3_5.py` — inherits from `Qwen3NextConfig`

---

## Has anyone fixed this?

### NO fix has been merged. Here's what exists:

1. **PR #18532 (MERGED 2026-02-10)**: "fix(config): Support setting Mamba state dtype via config file"
   - This PR improved the dtype resolution priority system
   - It makes `mamba2_state_dtype()` properly read from config files and env vars
   - BUT it does NOT fix the fundamental mismatch when AWQ dequantization produces a different dtype than what the config specifies

2. **PR #18291 (CLOSED, not merged)**: "Fix: ensure q/k/v dtype matches quantized model in forward_decode"
   - Related but for attention q/k/v, not for Mamba conv_states
   - Was closed without merge

3. **No PRs specifically targeting the conv_states dtype mismatch for AWQ models**

### No one has successfully run cyankiwi/Qwen3.5-27B-AWQ-4bit on SGLang
- Issue #19406 is the only report, with 0 maintainer responses
- Issue #19644 reports similar AWQ failure for Qwen3.5-35B-A3B-AWQ (different error, KeyError during weight loading)
- The `lmsysorg/sglang:Qwen3.5-35B-A3B` docker image exists but is for the BF16 model, not AWQ

---

## Potential Workarounds

### 1. Use `--mamba-ssm-dtype float16` with `--dtype float16` (MOST PROMISING)
Since PR #18532 is merged, the `--mamba-ssm-dtype` CLI arg should work. If we force AWQ with float16:
```bash
--quantization awq --dtype float16 --mamba-ssm-dtype float16
```
This should align conv_states (float16) with the AWQ-dequantized activations (float16).

**CAVEAT**: This only fixes Bug 2. Bug 1 (Marlin repack) must be bypassed first.

### 2. Use env var `SGLANG_MAMBA_SSM_DTYPE=float16`
Same effect as above but via environment variable:
```bash
-e SGLANG_MAMBA_SSM_DTYPE=float16
```

### 3. Use `--mamba-ssm-dtype bfloat16` with default dtype
If we can run in bfloat16 (not forcing float16 for AWQ), then:
```bash
--mamba-ssm-dtype bfloat16
```
would match the model's native bfloat16 activations.

### 4. `--json-model-override-args` — LIMITED USE
This only does shallow config updates, so `--json-model-override-args '{"dtype": "float16"}'` would override the top-level config but NOT `text_config.dtype`. It cannot directly fix the nested config mismatch.

### 5. Force causal_conv1d to cast dtypes — NOT POSSIBLE
The CUDA kernel has a hard `TORCH_CHECK` assert. There's no flag or config to make it cast. Would require modifying the kernel source.

### 6. Use the Triton causal_conv1d instead of CUDA kernel
SGLang has `causal_conv1d_triton.py` as an alternative. The Triton version might be more tolerant. However, there's no obvious CLI flag to select it — the code path selection is internal.

---

## Docker Image Status

- `lmsysorg/sglang:dev` — updated daily (latest: 2026-03-02), includes PR #18532
- `lmsysorg/sglang:v0.5.9` — released 2026-02-24, also includes PR #18532
- `lmsysorg/sglang:Qwen3.5-35B-A3B` — Qwen3.5-specific image but for 35B MoE model, NOT for 27B AWQ
- No Qwen3.5-27B-specific docker image exists

---

## Recommended Next Steps

1. **First priority**: Solve Bug 1 (Marlin repack). Try:
   - Modify config.json locally to set `quant_method: awq` and use `--quantization awq`
   - Or try `--disable-cuda-graph` (unlikely to help with weight loading but worth trying)

2. **Then for Bug 2**: Use `--mamba-ssm-dtype float16 --dtype float16` together with the AWQ workaround

3. **Alternative approach**: Try running on vLLM instead — issue reporter says vLLM works for similar AWQ models

4. **Nuclear option**: Use a different quantization format (GPTQ, FP8) or a different model size

---

## Related Issues/PRs Worth Watching

- #19406 — This exact issue (OPEN)
- #19644 — Qwen3.5-35B AWQ fails (OPEN, different error)
- #19291 — Fix missing quant_config in Qwen3VL (OPEN PR)
- #18590 — Tracking: Qwen3.5 optimizations (OPEN)
- #19587 — Qwen3.5-27B NVFP4 fails to load (OPEN)
- #18532 — mamba_ssm_dtype config support (MERGED)

---

# Deep Dive: Marlin Kernel Alignment Issue (2026-03-03)

## Root Cause (Source Code Analysis)

### The Constraint
The Marlin CUDA kernel (`gptq_marlin_repack.cuh`) has hardcoded tile sizes:
```c++
// marlin.cuh
static constexpr int tile_size = 16;
static constexpr int tile_k_size = tile_size;        // = 16
static constexpr int tile_n_size = tile_k_size * 4;  // = 64
```

The repack kernel at line ~309 asserts:
```c++
RuntimeCheck(size_n % device::marlin::tile_n_size == 0, ...)  // size_n must be divisible by 64
```

Qwen3.5-27B has attention head projections where `size_n = 48` (and some with `size_n = 24`), which are NOT divisible by 64.

### Why SGLang Crashes (Missing Fallback)

The file `/sgl-workspace/sglang/python/sglang/srt/layers/quantization/compressed_tensors/schemes/compressed_tensors_wNa16.py` is hardcoded to use Marlin with NO fallback:

1. **`check_marlin_supports_shape()` is called but its return value is IGNORED:**
   ```python
   # Line 220-225 in process_weights_after_loading:
   check_marlin_supports_shape(
       c.partition_weight_shape[1],  # out_features (48 for problematic layers)
       c.partition_weight_shape[0],  # in_features
       c.full_weight_shape[0],
       c.group_size,
   )
   # Return value (False, "error msg") is thrown away!
   ```

2. **Then `gptq_marlin_repack()` is called unconditionally**, which crashes in CUDA.

3. **No alternative kernel backend exists** in SGLang's `CompressedTensorsWNA16`. It ONLY imports Marlin functions.

### Contrast: vLLM Has Proper Kernel Selection

vLLM's version of `compressed_tensors_wNa16.py` uses `choose_mp_linear_kernel()` which can select from:
- `MarlinLinearKernel` (requires dimensions divisible by 64)
- `MacheteLinearKernel` (requires SM90+ / Hopper)
- `ExllamaLinearKernel` (only supports float16)

SGLang forked from vLLM but never ported the multi-kernel selection mechanism.

### Contrast: AWQMarlinConfig HAS Per-Layer Fallback

SGLang's own `awq.py` (line ~308) has the right pattern:
```python
if not check_marlin_supports_layer(layer, self.group_size):
    logger.warning_once("Layer '%s' is not supported by AWQMarlin. Falling back...")
    return AWQConfig.from_config(self.full_config).get_quant_method(layer, prefix)
```
But `compressed_tensors_wNa16.py` does NOT have this.

---

## Search Results Summary

### 1. Merged PRs Fixing Marlin Repack for Non-64-Aligned Dimensions
**NONE found in SGLang.** The issue is OPEN (#19406) with 0 maintainer comments.

In vLLM:
- PR #13119 (merged): Adds per-layer fallback from AWQMarlin to plain AWQ when shapes are incompatible
- PR #13750 (merged): Fixes gptq_marlin for DeepSeek-V3 (different issue, MoE size_k)

### 2. `--quantization` Options That Avoid Marlin
- `--quantization awq` forces AWQ but the model's config.json says `compressed-tensors`, so SGLang ignores the flag and auto-detects
- `--quantization compressed-tensors` is auto-detected anyway, same crash
- There is NO `--quantization w4a16` or similar that would use a non-Marlin kernel for compressed-tensors
- `--quantization gptq` won't work because the model isn't in GPTQ format

### 3. `--json-model-override-args` for Quant Config Override
- The flag exists and does `config.update(json.loads(args))`
- It only updates top-level config fields
- **You COULD try**: `--json-model-override-args '{"quantization_config": {"quant_method": "awq"}}'`
- BUT: The quantization config is deeply nested and parsed by `compressed_tensors` library, not just a simple dict lookup. This is UNLIKELY to work.

### 4. Code Path Without gptq_marlin_repack
**There is NO code path** in `compressed_tensors_wNa16.py` that avoids `gptq_marlin_repack`. The entire class is Marlin-only:
- `create_weights()` creates Marlin-format parameters
- `process_weights_after_loading()` calls `gptq_marlin_repack()` unconditionally
- `apply_weights()` calls `apply_gptq_marlin_linear()` unconditionally

### 5. `--disable-marlin` / Environment Variable
**No such flag exists.** Searched all quantization source files:
- No `DISABLE_MARLIN`, `NO_MARLIN`, `FORCE_AWQ`, or similar env var
- The only Marlin env var is `VLLM_MARLIN_USE_ATOMIC_ADD` (performance tuning, unrelated)

### 6. Patching compressed_tensors_wNa16.py via Docker Mount

**This IS viable** but complex. The fix would need to:

#### Option A: Add Padding (Most Correct Fix)
Pad `size_n` from 48 to 64 before calling `gptq_marlin_repack`, and unpad after inference:
```python
def process_weights_after_loading(self, layer):
    ...
    size_n = c.partition_weight_shape[1]
    TILE_N = 64

    if size_n % TILE_N != 0:
        # Pad weight, scales, zeros to next multiple of 64
        padded_n = ((size_n + TILE_N - 1) // TILE_N) * TILE_N
        # ... pad all weight tensors ...
        # Store original size_n for apply_weights to slice output
        self._original_size_n = size_n
        c.partition_weight_shape = (c.partition_weight_shape[0], padded_n)
```

This is complex because you must pad:
- `weight_packed` (int32, packed format)
- `weight_scale` (per-group scales)
- `weight_zero_point` (if asymmetric)
- And then slice the output in `apply_weights`

#### Option B: Replace Entire Class with AWQ Dequantize (Simpler But Slower)
Replace `process_weights_after_loading` and `apply_weights` to use AWQ's Triton dequantize kernel instead of Marlin. This avoids all alignment issues but is slower (~30-50% slower than Marlin).

#### Option C: Skip Incompatible Layers (Partial)
Only skip Marlin for the specific layers where `size_n % 64 != 0` and use dequantize+matmul for those. This preserves Marlin speed for most layers.

**Mount point:**
```bash
-v /path/to/patched_compressed_tensors_wNa16.py:/sgl-workspace/sglang/python/sglang/srt/layers/quantization/compressed_tensors/schemes/compressed_tensors_wNa16.py
```

---

## Practical Recommendation

**The most viable workaround is Option C: Patch the file to use dequantize+matmul for layers where size_n is not divisible by 64, and keep Marlin for compatible layers.**

However, this still leaves Bug 2 (dtype mismatch). The combined fix would require:
1. Patched `compressed_tensors_wNa16.py` (for Marlin alignment)
2. `--mamba-ssm-dtype float16 --dtype float16` (for dtype matching)
3. `--quantization awq` with modified `config.json` (to use AWQ path instead)

**Alternative: Use a different model format entirely** (e.g., `Qwen/Qwen3.5-27B-FP8` or a GPTQ quant).
