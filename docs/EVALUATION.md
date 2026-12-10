# Evaluation plan and frozen inputs

Tiers follow the design (T0-T4). Gates marked "this version" are enforced
by CTest now; the others wait for the forward pass (wave 2) or the GPU.

## T0: SAE math, no model (this version)

`tools/reference/sae_t0.py` (numpy, seed 20261210) writes a synthetic
JumpReLU SAE (d_in 64, 512 latents) and an affine transcoder (64 in, 256
latents, 48 out, with `affine_skip_connection`) as `params.safetensors` +
`config.json`, with seeded inputs and the expected features, x_hat, FVU and
L0 (float64 numpy, rounded to float32). `gemmascope.sae` loads them with the
C++ loader and requires: identical active sets (latents with |z - threshold|
< 1e-5 excluded; none were), max relative error 1e-5 for activations and
x_hat, equal top-5 ids, FVU and mean L0, and multi-threaded encoding equal to
single-threaded. Plus hand-built edge cases: z equal to the threshold is
inactive, top-k ties go to the lower id, wrong shapes are refused, masks
select the aggregated tokens.

## T1: Gemma 3 270M IT + Gemma Scope 2 270M, layer 12 (partly this version)

Inputs, verified by sha256 against the library-fetch manifests before every
capture:

- google/gemma-3-270m-it @ `ac82b4e820549b854eebf28ce6dedaf9fdfa17b3`
- google/gemma-scope-2-270m-it @ `49801301620db3e196553c903380aa21f42506fa`,
  `resid_post/layer_12_width_16k_l0_{small,medium}` (hook
  `model.layers.12.output`)

Frozen prompt set: `tests/fixtures/prompts_t1.jsonl`, 64 chat prompts
(short, multi-turn, system prompts, English and 16 other languages, code,
markup, whitespace and special-token literals, an assistant prefill, and five
long prompts of 862 to 5306 tokens that cross the 512-token sliding window);
15,331 tokens in all. 11 prompts also get a 32-token greedy continuation.

Reference (`tools/reference/capture_270m.py`, CPU, transformers 5.17.0,
torch 2.14.1, eager attention, float32 weights and activations upcast from
the BF16 checkpoint): forward hooks on the scaled embedding and every
decoder layer's output (18 layers), top-5 logits per position, greedy
continuations; then the SAEs applied to the layer-12 residuals in float64
numpy (SAELens JumpReLU), with per-token active ids, activations,
near-threshold ids (|z - threshold| < 1e-5 max(1, |threshold|)), top-16,
norms, and per-prompt FVU and L0 over tokens other than BOS/EOS/PAD.
Outputs: `residuals.safetensors` (746 MB) and `captures.json` (48 MB), kept
out of the repository (sha256 in `tests/fixtures/t1_270m/summary.json`;
the capture is deterministic on the same environment and takes about two
minutes). The committed summary holds per-prompt token ids, argmax ids,
greedy continuations, FVU and L0, and the BOS measurement.

Gates now (`gemmascope.model_270m`, `gemmascope.tokenizer_model`):

| Gate | Threshold |
| --- | --- |
| Template text equals `apply_chat_template` | 64/64 prompts |
| Token ids equal the reference (hard gate) | 64/64 prompts |
| C++ SAE on the captured residuals: active sets | 0 tokens differ outside near-threshold ids |
| activations | max relative error <= 1e-5 |
| top-16 feature ids per token | Jaccard >= 0.99 (boundary ties excluded) |
| FVU per prompt | abs diff <= 1e-5 |
| L0 mean per prompt | equal |
| Tokenizer vs `tokenizers` on rendered prompts and 24 edge strings, both directions | all equal |

Gates for wave 2 (our forward pass vs the reference): token ids exact;
residual cosine per token >= 0.999 at every layer; top-16 Jaccard >= 0.99;
FVU abs diff <= 0.005; L0 mean within 2%; argmax agreement and greedy
continuations reported.

## T2: Gemma 3 1B tier (wave 2)

Same as T1 on google/gemma-3-1b-it + google/gemma-scope-2-1b-it, when
acquired.

## T3, T4: GPU (not run)

T3: HIP executor vs CPU reference at 270M/1B (residual cosine >= 0.995,
Jaccard >= 0.95, FVU diff <= 0.01). T4: 27B, layers 16/31/40/53, 16k and
65k SAEs, against a transformers BF16 capture (55 GB of weights do not fit
the 12 GiB CPU budget; a GPU capture or a layer-sliced CPU capture is
needed), 128 sequences labelled a smoke test. Nothing here has run on a GPU.
