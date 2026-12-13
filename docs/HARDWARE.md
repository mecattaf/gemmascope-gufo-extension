# GPU qualification plan

Version 0.1.0 has a HIP executor for dense Gemma 3 (`src/hip/`, transferred
from gemma4-gufo-extension; UPSTREAM.md). It ran on a gfx1151 device for the
first time on 2026-12-13; docs/STATUS.md ("GPU qualification on gfx1151")
has every result with its kit output directory, and the "Status" column of
the GPU items below summarises them. This file lists the commands and gates.
Every number below is arithmetic from the config files (label: arithmetic)
unless it says measured.

## How the executor works

- **Weights** (`src/hip/device_model.cpp`): the decoder tensors of the weight
  map (`src/weight_map.cpp`, resolved from the safetensors headers) are
  copied from the shard files by Gufo's `WeightUpload` pipeline into one
  `WeightAllocator` placement; BF16 matrices are rewritten in place as
  binary16 (a value past 65504 fails the load, naming the tensor); RMSNorm
  weights are uploaded as float32 `1 + w`; the vision tower is not uploaded.
- **Forward** (`src/hip/executor.cpp`): FP32 residual stream; projections
  read binary16 weights, through the batch-invariant GEMV with FP32
  activations for up to 16 rows (decode) and through the WMMA GEMM with
  binary16 activations for wider prefill chunks (512 rows by default);
  binary16 K/V caches, a 1536-slot ring per sliding layer (window 1024 +
  512 rows) and `max_context` slots per full layer; single-pass attention
  (FP32 softmax, strict floating point).
- **Overflow guards**: a prefill activation narrowed to binary16 past the
  range makes the whole prompt run again in 16-row chunks (FP32
  activations, no narrowing); a K/V value past the range fails the request
  with the positions named. The activation counter is read first: the inf
  it stores turns its residual row into NaN, which the next layer would
  also count as K/V overflow (fixed after the 0.1.0 review; until then the
  rerun could not happen for an overflow before the last layer). G1 forces
  this case. Whether Gemma 3 27B's activations stay inside
  binary16 is **not known** (G2 below measures it).
- **Tap**: after each tapped layer's post-FFN residual add (and steering
  add), the rows are copied to the host. Only the requested layers are
  copied. This is the point the CPU reference taps and gemma4 taps
  (`hip/executor.cpp:1138`), and the SAEs' hook (`model.layers.N.output`).
- **Steering**: each request's per-layer sums of `alpha * W_dec[f]` are
  uploaded once (prompt-row and generated-row vectors, from the same
  `SteerByLayer` the CPU engine applies: a generated row at a layer with
  both `apply_to` kinds takes their sum, rounded once). A layer with a
  vector runs post-FFN norm, add, then the next norm; a layer without one
  keeps the fused post-FFN + next-norm kernel, so `alpha = 0` (an all-zero
  sum is dropped on the host) runs exactly the unsteered kernels.
- **SAE encode stays on the host in v0.1** (`src/sae.cpp`, double
  accumulation over float32 parameters). Cost per prompt token and SAE, at
  the 27B's d_in 5376 (arithmetic; time not measured):

  | Width | Parameters (float32) | Multiply-adds per token | Tap copy per token |
  | --- | --- | --- | --- |
  | 16k | 0.70 GB | 88 M | 21.5 KB |
  | 65k | 2.82 GB | 352 M | 21.5 KB |
  | 262k | 11.28 GB | 1.41 G | 21.5 KB |

  The 262k folders are not in `models[]`. A device encode is a follow-up
  once G1-G4 hold.

## Device memory (arithmetic, `src/device_plan.cpp`)

27B (hidden 5376, 62 layers, 16 KV heads x 128, vocab 262208, window 1024,
tied head), 512-row prefill chunks. `gemmascope.plan` and
`gemmascope.weight_map` check these numbers on the CPU.

| Item | Bytes | Size |
| --- | ---: | --- |
| Weights: 808 tensors, binary16 matrices and float32 norms (+ 4 KiB tail each) | 54,024,711,168 | 54.02 GB (50.31 GiB) |
| RoPE tables (2 x 64 float32) | 8,704 | |
| K/V caches at 8,192 positions (10 full layers x 8,192 slots, 52 sliding x 1,536) | 1,325,400,064 | 1.33 GB |
| K/V caches at 32,768 positions | 3,338,665,984 | 3.34 GB |
| K/V caches at 131,072 positions (the model's limit) | 11,391,729,664 | 11.39 GB |
| Forward scratch at 512 rows | 172,014,080 | 0.17 GB |
| Device total at 8,192 positions | 55,522,134,016 | 55.52 GB |
| Device total at 131,072 positions | 65,588,463,616 | 65.59 GB |
| Host SAE set: four 16k medium (layers 16/31/40/53) | 2,819,182,592 | 2.82 GB |
| Host SAE set: eight 65k (small and medium, four layers) | 22,552,944,640 | 22.55 GB |

The session's positions are `min(--context, 131072)` (the runner's maximum context). On a
Strix Halo the device heap and the host share the same memory; G2 records
what `hipMemGetInfo` reports before and after the load.

270M: 0.54 GB of weights, 0.04 GB of caches at 8,192 positions, 0.02 GB of
scratch.

## GPU items

Each item runs on the gfx1151 build host through the host's GPU job kit,
one device job at a time. G0-G5 ran on 2026-12-13; docs/STATUS.md ("GPU
qualification on gfx1151") has each result and its kit output directory.
Build: the in-tree recipe (`intree.sh build`), which builds
`gemmascope_hip_ops_test`, `gemmascope_hip_parity_270m_test` and
`gemmascope_hip_parity_27b_test`. `$B` is the build directory.

| Item | Command | Gate |
| --- | --- | --- |
| G0 kernels | `ctest --test-dir $B -R '^gemmascope\.hip_ops$' --output-on-failure` | every check of `tests/hip_ops_test.cpp`: norms and adds within 2e-6 relative (ScaleRmsNorm's `h` and the scaled embedding it writes back to `x`), attention (head_dim 128 and 256, ring and window) and GEMV/GEMM within 1e-3/1e-5, overflow counters exact |
| G1 270M parity (T3) | `GUFO_GEMMASCOPE_MODEL=<270M model dir> GUFO_GEMMASCOPE_SAE_DIR=<270M SAE dir> GUFO_GEMMASCOPE_REPORT=hip_parity_270m.json ctest --test-dir $B -R '^gemmascope\.hip_parity_270m$' --output-on-failure` | HIP vs the CPU reference on 17 frozen prompts (one past the 512-row chunk and window): per-token residual cosine >= 0.995 at every layer of the prompts of at most 512 tokens, at most 0.05% of all token-layers under 0.995 and none under 0.95 (revised on 2026-12-13 from ">= 0.995 at every layer of every prompt": docs/EVALUATION.md T3); layer-12 SAEs top-16 Jaccard mean >= 0.95 (after BOS); per-prompt FVU difference <= 0.01. Overflow rerun: with layer 0's pre-FFN norm set to 1e5 (every prefill row's narrowed FFN input past 65504), a 512-row forward throws `ActivationOverflow`, and a prompt of 17 to 512 tokens then prefills without an error, every tap finite and bit-identical to a 16-row-prefill engine, and generates the same tokens |
| G2 27B load and headroom | `gufo decide --model <27B model dir> --engine hip --sae-dir <27B SAE dir>` with a `list` and a 4,096-token `encode` request at layer 31 | loads without a binary16 overflow in any weight; device memory used within 2% of the table above; no K/V overflow; record whether the prefill retried in 16-row chunks (activation overflow) |
| G3 27B parity (T4) | a capture of the 27B on the CPU, `tools/reference/capture_27b.py --precision fp32-stream --max-new-tokens 0` (FP32, one decoder layer read at a time, about 16 GB; the default `bf16` loads the whole model in BF16, 59 GB), of the four prompts of `tests/fixtures/prompts_27b_short.jsonl` at layers 16, 31, 40, 53; then `GUFO_GEMMASCOPE_MODEL=<27B model dir> GUFO_GEMMASCOPE_SAE_DIR=<27B SAE dir> GUFO_GEMMASCOPE_CAPTURES=<capture dir> GUFO_GEMMASCOPE_REPORT=hip_parity_27b.json ctest --test-dir $B -R '^gemmascope\.hip_parity_27b$' --output-on-failure`. The capture's FVU and L0 leave out ids {0, 1, 2, 106}, the runner's mask on the 27B (docs/CONTRACT.md), taken from the top level of `config.json` ([1, 106]) and recorded in `captures.json`. The reference is the FP32 capture since 2026-12-13 (docs/EVALUATION.md T4) | per-token residual cosine >= 0.995 at the four layers; per SAE (16k small/medium at each layer) top-16 Jaccard mean >= 0.95 and FVU difference <= 0.01 against the features of the captured residuals |
| G4 steering | G1's test (steering part) at 270M; at 27B, G3's test (steering part: the first prompt, feature 7 of the layer-31 16k small SAE, taps at layers 30 and 31, then greedy tokens steered with a vector half the median layer-31 row norm) and `generate` requests with `alpha` 0 and 500 at layer 31 through `gufo serve decision` | alpha 0 bit-identical taps and greedy tokens to no steering; the steered layer's tap moves by the vector within 1e-3 relative; layers below it bit-identical; with an `all` and a `generated` entry at layer 12, prompt-row taps bit-identical to the `all` vector alone (greedy tokens of that plan and of a pair cancelling on generated rows are reported against the CPU engine) |
| G5 throughput | `gufo decide` timing of encode (prefill) at 512/2,048/8,192 tokens and of generate (decode) at 27B, page cache warm | recorded only (no gate): prefill tokens/s, decode tokens/s, host SAE encode time per token for 16k and 65k |

Follow-ups after G0-G5 (not in this version): gemma4's WMMA prefill
attention needs a head_dim 128 variant for the 27B; split decode attention
for long contexts; SAE encode on the device; HIP graphs for decode.
