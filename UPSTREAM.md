# Upstream sources

| Upstream | Revision | Used for | Files here |
| --- | --- | --- | --- |
| [franzmoca/gemma4-gufo-extension](https://github.com/franzmoca/gemma4-gufo-extension) (MIT) | `a71716a9d739a000157202b603dd337272265db5` | `extension.cmake` layout and the `_gemma4_test` helper (here `_gemmascope_test`); the split into a host library and a provider library. Its `config.hpp`/`tokenizer.hpp` were read for structure only (Gemma 4 differs from Gemma 3 in most values; no code copied). `reference.cpp`/`reference.hpp` transferred and adapted to dense Gemma 3 (double-accumulating MatMul, RMSNorm, NEOX rotation, window-masked attention over full K/V, GeGLU, the layer loop and residual trace; dropped: experts, V norm, K=V, layer output scale, softcap, image rows, Q8/half-KV storage modes; OpenMP replaced by a std::thread pool); `tests/reference_probe.cpp` read for the probe pattern; `weights.cpp`/`weights.hpp` read only (GGUF binding, replaced by a safetensors tensor source). The dense HIP path is transferred too: see "gemma4 HIP files" below | `extension.cmake`, `src/reference.*`, `src/hip/*`, `src/device_plan.*` |
| [ConjunctionCreature/pplx-decider-gufo-extension](https://github.com/ConjunctionCreature/pplx-decider-gufo-extension) (MIT) | `e03b0ad1a4778c3ad208364e9a359c723f016073` | decision provider registration (`src/extension.cpp`, `src/provider.cpp`), the runner factory and probe/resolver pattern (`src/runner.cpp`, `src/probe.cpp`), `invalid_argument` for request errors | `src/extension.cpp`, `src/provider.cpp`, `src/runner.*`, `src/probe.*` |
| Gufo fork `feat/gemma` (MIT, gufo contributors) | `83b764b4` (via gemma4's excerpt) | the dense binary16 WMMA GEMM of `src/models/qwen38_flash_next/kernels/rocm/kernels.hip.cpp`, which gemma4 carries as `hip/half_gemm.*` | `src/hip/half_gemm.*` |
| [gufo-org/gufo](https://github.com/gufo-org/gufo) v0.41.0 (MIT) | `06aea4c2a05a199eb053e10a14ec6ee4b858673f` | the SentencePiece-BPE tokenizer of `src/models/embedding_gemma2/tokenizer.cpp` and `tokenizer_loader.cpp` (merge ranks, byte fallback, added-token split) | `src/tokenizer.cpp`, `src/tokenizer_loader.cpp` |
| Hugging Face transformers 5.17.0 (Apache-2.0) | as installed in the reference env | behaviour only, not code: `Gemma3TextConfig` defaults and `layer_types`/`rope_parameters` rules, `apply_chat_template` output, the Gemma 3 forward semantics listed with file:line in docs/GEMMA3-SEMANTICS.md | `src/config.cpp`, `src/chat_template.cpp`, `src/reference.cpp`, goldens |
| Hugging Face tokenizers 0.23.2 (Apache-2.0) | as installed in the reference env | behaviour only: BPE, added tokens, decoder | `src/tokenizer.cpp`, goldens |
| SAELens / Gemma Scope 2 paper | — | behaviour only: JumpReLU `f = ReLU(z) * (z > threshold)`, affine skip for transcoders, FVU definition, special-token masking | `src/sae.cpp` |

## gemma4 HIP files

Every file of gemma4-gufo-extension's `hip/` directory and its engine at
`a71716a9d739a000157202b603dd337272265db5`, read in full or in the parts
named. The registry-reviewed revision `8dcfdbb8fe75cc98e4f44cf739bbb3b49ea41207`
differs from it only in `hip/moe.hip.cpp` and `hip/moe.hpp` (`git diff
8dcfdbb8 a71716a -- hip engine.cpp engine.hpp extension.cmake reference.cpp`),
neither transferred, so every transferred file is the reviewed code. The
donor files carry no per-file licence header; the repository's MIT licence
(Copyright (c) 2026 Francesco Moca) is `LICENSES/gemma4.txt`, and each
transferred file here names its donor file and revision in its header. Every
Gufo include of the donor files used here is public `<gufo/ext/...>`
surface (`experimental/weight_upload.hpp`, `experimental/managed_alloc.hpp`,
`experimental/hip_utils.hpp`, `gguf_reader.hpp` for `GgufMappedRegion`); no
donor kernel needed a private Gufo header.

| Donor file @ a71716a | Here | Change summary |
| --- | --- | --- |
| `hip/kernels.hpp`, `hip/kernels.hip.cpp` | `src/hip/kernels.hpp`, `src/hip/kernels.hip.cpp`, `src/hip/attention.hip.cpp` | Kept: DPP `XorLane`/`WaveSum`/`BlockSum`, `ScaleRmsNorm`, `RmsNorm`, `PostAttentionNorm`, `PostFeedForwardNorm` (register-resident rows, 1024-thread decode blocks), `GeGluValue`, the single-pass `AttentionKernel` with `AttendKeys`, `MergeWaves` and the `RowKeys` window rule. Changed for Gemma 3: no V norm; RoPE angles `position * inv_freq[i]` from host float32 tables (linear scaling folded in) instead of `theta_scale^i / freq_factors`; attention scores times `query_pre_attn_scalar^-0.5` (gemma4: 1); `QkvPost` rewritten for any head width that is a multiple of 64 (128 for the 27B, 256 for the 270M; gemma4: 256/512) and counts K/V values past the binary16 range; no layer output scale; `PostFeedForwardNorm` with a null next norm leaves `h` (the steering path). New: `EmbedRows`, `AddRows`. Dropped: Q8_1 and WMMA-pack outputs of the norms, siblings/drafter/derived keys/key moves, image rows, split (batch-invariant) attention and its merge, `CopyRuns`, candidates. Attention moved to its own file to build with strict floating point |
| `hip/half_store.hpp` | `src/hip/half_store.hpp` | unchanged but for the namespace; used for the binary16 K/V stores |
| `hip/gemv.hpp`, `hip/gemv.hip.cpp` | `src/hip/gemv.hpp`, `src/hip/gemv.hip.cpp` | `HalfGemvKernel`, `ForRows`, `LaunchHalfGemv`, `Bf16ToHalfKernel`, `ConvertBf16ToHalf` unchanged but for the namespace. Dropped: the K-quant/Q4_0/Q8_0 decode GEMVs and the Q8_0 to Q4_K repack |
| `hip/half_gemm.hpp`, `hip/half_gemm.hip.cpp` (gemma4's excerpt of Gufo fork `feat/gemma` 83b764b4) | `src/hip/half_gemm.hpp`, `src/hip/half_gemm.hip.cpp` | `DenseF16GEMMKernel` reduced to its binary16-weight instantiation (row group 1, two K16 chains, swizzled LDS, transposing epilogue as in the donor); `UnquantizedF16Gemm` unchanged; `NarrowActivations` gains an overflow count. Dropped: Q8_0 and grouped layouts, fused GeGLU epilogue, routed expert GEMMs, MTP candidate selection |
| `hip/device_model.hpp`, `hip/device_model.cpp` | `src/hip/device_model.hpp`, `src/hip/device_model.cpp` | Kept: the `Uploader` over Gufo's `WeightUpload` with one `WeightAllocator` placement, the 4 KiB zeroed tails, BF16 to binary16 conversion after `Finish` with a per-tensor overflow count. Changed: tensors from the weight map and the safetensors shards (POSIX descriptors as `GgufMappedRegion`s) instead of a GGUF reader; norms uploaded as float32 `1 + w`; RoPE inverse-frequency tables uploaded. Dropped: prefill weight copies, fused QKV/gate-up views, experts, drafter, vision |
| `hip/executor.hpp`, `hip/executor.cpp` | `src/hip/executor.hpp`, `src/hip/executor.cpp` | Kept: the layer loop (input norm, Q/K/V projections, Q/K/V post-processing, attention, output projection, fused post-attention norm, GeGLU MLP, post-FFN norm fused with the next input norm), per-layer ring caches of sliding layers (`RingSlots`), binary16 GEMV up to 16 rows and the WMMA GEMM on narrowed activations above, the tap point of `hip/executor.cpp:1138` (`tap_sink_` after `PostFeedForwardNorm`), here a device-to-host copy of the requested layers only. New: the steering add (per-layer device vectors uploaded once per request; layers without one keep the fused path), last-row logits for host argmax, two overflow counters checked after each forward. Dropped: HIP graphs, MoE routing, Q8_1 prefill, MTP drafting, verification siblings, prefix snapshots, image rows, sampling on the device |
| `engine.hpp`, `engine.cpp` | `src/hip/engine_hip.*`, `src/engine.hpp` | read for the engine/session split and the tap sink (`engine.hpp:207-213`); the session, sampling, MTP and continuation code is not transferred. `HipEngine` keeps the CPU engine's row semantics |
| `extension.cmake` | `extension.cmake` | the HIP source groups: fast math with finite-math checks for row kernels and the binary16 GEMM; `-fno-fast-math -ffp-contract=off` for the GEMV and attention |
| `hip/attention_wmma.hpp`, `hip/attention_wmma.hip.cpp` | not transferred | read: the WMMA prefill attention takes head_dim 256/512 with even head groups only; the 27B's head_dim is 128. A throughput follow-up (docs/HARDWARE.md) |
| `hip/wmma_gemv.hpp`, `hip/wmma_gemv.hip.cpp`, `hip/wmma_pack.hpp`, `hip/gemv_tasks.hpp` | not transferred | WMMA activation packs and quantized decode tasks; Gemma 3's weights are binary16 here |
| `hip/moe.hpp`, `hip/moe.hip.cpp`, `hip/moe_prefill.hip.cpp` | not transferred | mixture of experts (Gemma 3 is dense) |
| `hip/candidates.hpp`, `hip/candidates.hip.cpp` | not transferred | MTP candidate selection |
| `hip/ggml/*` | not transferred | GGUF quantized kernels (Gemma 3 is loaded from BF16 safetensors) |
| `continuation_adapter.*`, `draft_*`, `mtp_sampling.hpp`, `prompt_lookup.hpp`, `proposal_sampler.hpp`, `sibling_verification.hpp`, `tool_syntax.*`, `vision/*` | not transferred | continuation adapter, drafting, tools and vision |

## Pinned model artifacts

| Artifact | Revision | Notes |
| --- | --- | --- |
| google/gemma-3-27b-it | `005ad3404e59d6023443cb575daa05336842228a` | gated (Gemma Terms of Use) |
| google/gemma-scope-2-27b-it | `5c58dd4cddd52cef653059d85e12a86bf6222a28` | CC-BY-4.0; only the `resid_post` folders the manifest names |
| google/gemma-3-270m-it | `ac82b4e820549b854eebf28ce6dedaf9fdfa17b3` | test tier; gated; acquired from the ungated mirror daniel-dona/gemma-3-270m-it@99073d6b with sha256 proven equal |
| google/gemma-scope-2-270m-it | `49801301620db3e196553c903380aa21f42506fa` | test tier; layer-12 16k small/medium |
