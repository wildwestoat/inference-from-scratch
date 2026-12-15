# Design & roadmap

Status markers: ✅ done · 🚧 in progress · ⬜ not started. Update these as steps complete.

## Roadmap
Order revised 2026-12-11 after checking the real model files (see "Verified facts" below).

| # | Step | Status | Done when |
|---|------|--------|-----------|
| 0 | CMake project builds & runs hello world | ✅ | `./build/inference-from-scratch` prints Hello, World! |
| 1 | Minimal `Tensor` (shape, dtype, data) + `numel`, BF16 conversion, unit tests | ✅ | `test_tensor` passes. `device` field and `Backend` deferred until ops need them (step 4) |
| 2 | **Model loader**: read `model.safetensors` by tensor name (simple copy with `ifstream`) | ✅ | loads all 311 tensors with correct values |
| 3 | **Tokenizer, part 1**: decode, special tokens, ASCII-correct encode | ⏸️ | simple decode (plain English) works. Paused 2026-12-16: the rest waits until after the first prompt runs |
| 4 | Core ops: matmul, rmsnorm, silu, softmax, rope (hand-checked). `dot` and `softmax` work | 🚧 | `test_ops` passes |
| 5 | **Attention**: GQA, QK-norm, RoPE, causal mask. Single-head `attend` on small numbers works | 🚧 | unit tests pass |
| 6 | **Decoder**: layer stack + final norm + lm_head | ⬜ | greedy next token after "The capital of France is" is " Paris"; all values finite |
| 7 | Generation: greedy loop without a KV cache first, then add the KV cache; then encode, sampling, chat template, streaming | ⬜ | first prompt (known token IDs) gives readable text; KV cache gives the same text, faster; then interactive chat |
| 8 | **Serving 1: batching**: `Request`, a `Scheduler` and an engine `step()` loop; continuous batching | ⬜ | requests that start and finish at different times give the same text as running alone |
| 9 | **Serving 2: paged KV cache**: fixed-size blocks, a free list, a block table per request (PagedAttention) | ⬜ | same output as step 8, with less memory reserved |
| 10 | **Serving 3: prefix caching**: requests that start with the same text share blocks | ⬜ | second request skips the shared part |
| 11 | CPU performance: threads, SIMD, quantization | ⬜ | tokens/s benchmark |
| 12 | GPU backend, CUDA (RTX 3080) | ⬜ | same tests pass vs CPU reference |
| 13 | Same source built with HIP (gfx1151) | ⬜ | same tests pass on AMD |
| 14 | GPU optimization: fused kernels, flash-style attention, quantized matmul | ⬜ | benchmarked |
| 15 | Optional: HTTP server; full Unicode tokenizer (NFC, `\p{L}`/`\p{N}` tables) | ⬜ | |

Goal (2026-12-15): understand how a serving engine like vLLM works inside. Steps 1-7 run the model for one request;
steps 8-10 are what makes vLLM vLLM. See [notes/how-vllm-works.md](notes/how-vllm-works.md).

Simple first, improve later (user decision). Postponed: `tests/test_loader.cpp`; `mmap` in the loader (step 11);
reading `config.json` (when step 5 needs it); downloading a model by its Hugging Face name (after step 7, starting with a small `curl` script).

**First milestone: one prompt works.** Use known token IDs, one request, and always pick the most likely next token.

Why this order:
- Loader first means every later step works with real weights and real shapes.
- The tokenizer is split in two because full encode needs Unicode normalization and Unicode category tables (see below).
  ASCII prompts are enough to bring up the model. Note that `decode(encode(s)) == s` is a weak test: it passes even when merges are wrong.
- The KV cache comes after the first working prompt (changed 2026-12-16): simpler first version, and its output is the reference
  for checking the cache. It also shows why the cache is needed.
- Model weights are downloaded outside the engine (curl / git-lfs); the engine only reads a local folder.

## Verified facts: Qwen3-0.6B
Checked 2026-12-11 against `huggingface.co/Qwen/Qwen3-0.6B` (config.json, safetensors header, tokenizer.json)
and transformers v4.51.0 `models/qwen3/modeling_qwen3.py`. Re-check if the model repo changes.

**config.json:** hidden_size 1024 · num_hidden_layers 28 · num_attention_heads 16 · num_key_value_heads 8 ·
head_dim 128 · intermediate_size 3072 · vocab_size 151936 · rope_theta 1000000 · rms_norm_eps 1e-6 ·
tie_word_embeddings true · attention_bias false · torch_dtype bfloat16 · bos 151643 · eos 151645 (`<|im_end|>`).

**Weights:** one file, `model.safetensors` (1.50 GB), 311 tensors, **all BF16**, header 35552 bytes. Layer 0:
```
model.embed_tokens.weight                 [151936, 1024]
model.layers.N.input_layernorm.weight     [1024]
model.layers.N.self_attn.q_proj.weight    [2048, 1024]   ← 16 heads × 128 = 2048, NOT hidden_size
model.layers.N.self_attn.k_proj.weight    [1024, 1024]   ← 8 kv heads × 128
model.layers.N.self_attn.v_proj.weight    [1024, 1024]
model.layers.N.self_attn.q_norm.weight    [128]          ← per-head norm, shared across heads
model.layers.N.self_attn.k_norm.weight    [128]
model.layers.N.self_attn.o_proj.weight    [1024, 2048]
model.layers.N.post_attention_layernorm.weight [1024]
model.layers.N.mlp.gate_proj.weight       [3072, 1024]
model.layers.N.mlp.up_proj.weight         [3072, 1024]
model.layers.N.mlp.down_proj.weight       [1024, 3072]
model.norm.weight                         [1024]
lm_head.weight                            [151936, 1024] ← present despite tie_word_embeddings;
                                                           sampled rows identical to embed_tokens
```
Memory: about 1.5 GB as BF16, about 3 GB if everything is converted to FP32 (the dev laptop has 15 GB total).
Consider keeping weights BF16 and converting inside matmul.

**Reference code (modeling_qwen3.py):**
- RoPE uses `rotate_half`: `cat(-x[d/2:], x[:d/2])`, so dim `i` pairs with `i + d/2`.
- QK-norm: `q_norm`/`k_norm` RMSNorm over head_dim, applied **per head, before RoPE**.
- Attention scale is `head_dim ** -0.5` (head_dim = 128 from config, not hidden/heads).
- GQA via `repeat_kv`: each KV head serves 16/8 = 2 query heads.
- RMSNorm is computed in **float32**, then cast back: `x * rsqrt(mean(x²) + eps)`, then `weight * result`.

**tokenizer.json:**
- BPE, byte-level (GPT-2 byte↔unicode mapping, e.g. space = `Ġ`), byte_fallback false.
- Vocab 151643 + 26 added/special tokens (`<|endoftext|>`, `<|im_start|>`, `<|im_end|>`, …). Special tokens must be matched **before** regex splitting.
- Embedding has 151936 rows, more than 151669 real tokens; the extra rows are padding.
- 151387 merges, stored as pairs `["Ġ","Ġ"]`, applied by rank (lower index = earlier).
- Normalizer: **NFC**. Pre-tokenizer split regex (note case-insensitive contractions, a negative lookahead, and Unicode classes):
  ```
  (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
  ```
  Note `\p{N}` matches **one digit at a time**, so numbers are split per digit.

## Forward pass (Qwen3, decoder-only)
```
x = embed[token]                                  # [M, hidden]
for each layer:
    h = rmsnorm(x, attn_norm)
    q, k, v = h·Wqᵀ, h·Wkᵀ, h·Wvᵀ
    q, k = rmsnorm per head (QK-norm, Qwen3 specific)
    q, k = rope(q, k, pos)
    attn = softmax(q·kᵀ / sqrt(head_dim) + causal_mask) · v   # GQA: KV heads shared by groups of Q heads
    x += attn·Woᵀ
    h = rmsnorm(x, mlp_norm)
    x += Wdown · (silu(h·Wgateᵀ) * (h·Wupᵀ))      # SwiGLU
logits = rmsnorm(x, final_norm) · lm_headᵀ        # lm_head == embed_tokens (tied); file stores both
```
Hyperparameters: **read them from `config.json` at runtime**; the values are recorded under "Verified facts" above for reference.

### Known pitfalls
- **RoPE layout:** Hugging Face uses "rotate_half". Dimension `i` pairs with `i + head_dim/2`, **not** `2i` with `2i+1`.
- **softmax:** subtract the row maximum before `exp`, or it overflows.
- **Linear weights** are stored `[out_features, in_features]`, so `out = x · Wᵀ` (each output is a dot product of contiguous rows).
- **head_dim ≠ hidden/heads in general:** Qwen3-0.6B has 16×128 = 2048 ≠ 1024. Always use config.head_dim.
- **Tokenizer pre-split regex** uses Unicode classes (`\p{L}`, `\p{N}`). `std::regex` can't handle these, so write it by hand.

## Architecture
```
model.cpp ──calls──▶ Backend (abstract interface)
                       ├── CpuBackend   (plain C++, the reference implementation)
                       └── GpuBackend   (one .cu source, built with CUDA or HIP)
```
Principles:
1. **Model code never indexes tensor memory.** Everything goes through `Backend`, so the same model code runs on any device.
2. **Tensors carry `device` and `dtype`** from day one (`Device::{CPU,GPU}`, `DType::{F32,BF16,F16}`), even when only CPU/F32 exist.
3. **matmul takes M rows:** `out[M,d] = x[M,n] · Wᵀ`. M=1 generates one token at a time; M=prompt length processes the whole prompt at once (where GPUs are fast).
4. **No host↔device copies inside the forward pass.** Weights and the KV cache are uploaded or allocated on the device once; only logits (or the chosen token) come back.
5. **Ops are coarse-grained** (rmsnorm, matmul, attention…), not per-element, leaving room for fused kernels later.
6. **Tests take a `Backend&`** and read results via `backend.to_host(...)`, so the same tests check every backend against the CPU.

Suggested layout:
```
src/tensor.h                    Tensor, DType, Device
src/backend.h                   Backend interface
src/backends/cpu/               CPU implementation
src/backends/gpu/               CUDA/HIP kernels (.cu) + compat header
src/model.*  src/loader.*  src/tokenizer.*
tests/
docs/
```

## GPU plan (CUDA + HIP from one source)
- Write kernels once as `.cu`. A compat header maps `cuda*` → `hip*` (e.g. `cudaMalloc` → `hipMalloc`) when building for AMD. llama.cpp uses the same approach.
- CMake options (planned):
  ```bash
  cmake -B build -DENGINE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86       # RTX 3080
  cmake -B build -DENGINE_HIP=ON  -DCMAKE_HIP_ARCHITECTURES=gfx1151   # Strix Halo
  ```
- Bring up on CUDA first (better tools), then compile for HIP.
- Never hard-code warp size 32; use `warpSize` (RDNA and NVIDIA are 32-wide, AMD datacenter GPUs are 64).
- To verify on the remote: that the installed ROCm version supports gfx1151 (`rocminfo`).

## Core ops spec (step 4)
Signatures are suggestions; the user designs the final interface.
- `matmul`: `out[M,d] = x[M,n] · Wᵀ`, W stored `[d, n]`
- `rmsnorm`: `x / sqrt(mean(x²) + eps) * weight`
- `softmax`: in-place, subtract max first
- `silu`: in-place, `x / (1 + exp(-x))`

Expected test values (hand-checked, tolerance 1e-4):
| Op | Input | Expected |
|---|---|---|
| matmul M=1 | x=`[1,2]`, W=`[[1,0],[0,1],[1,1]]` | `[1,2,3]` |
| matmul M=2 | x=`[[1,2],[3,4]]`, same W | `[[1,2,3],[3,4,7]]` |
| rmsnorm | x=`[1,2,3,4]`, weight=1, eps=0 | `[0.3651,0.7303,1.0954,1.4606]` |
| softmax | `[1,2,3]` | `[0.0900,0.2447,0.6652]` |
| softmax | `[1000,1001,1002]` | same as above |
| silu | `1.0` | `0.7311` |

CMake shape for this step: an `engine` library (ops/backends) linked by both the main executable and `test_ops`.
