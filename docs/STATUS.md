# Status

Version 0.0.2, 2026-12-10 (0.0.1 was the device-independent half; 0.0.2
adds the CPU engine). Evidence labels: **written** (code or file
exists, not run), **compiled**, **cpu-tested** (run under CTest on the CPU,
no GPU device visible), **reference-captured** (produced by the transformers
reference), **measured**, **read** (taken from a file or document, not
checked by running), **assumed**. Nothing in this repository has run on a
GPU or NPU. The 27B base has never been loaded (its config, index and shard
headers only were read); the CPU engine refuses it by design.

Environment for every run below: compute-host (AMD Strix Halo, Linux
7.3.4), gufo v0.41.0 `06aea4c2a05a199eb053e10a14ec6ee4b858673f` (extension
API 0.3.76), the `checked` development profile (GCC 16.2.0, CMake 4.4.4,
HIP toolchain for gfx1151), tests under `runtime-test` with
`HIP_VISIBLE_DEVICES=` `ROCR_VISIBLE_DEVICES=` and no `/dev/kfd` or
`/dev/dri`, 12 GiB memory cap. Reference environment: Python 3.13.16,
torch 2.14.1 (CPU), transformers 5.17.0, tokenizers 0.23.2, numpy 2.5.3.

## Done in 0.0.2 (CPU engine)

| Claim | Label | Where |
| --- | --- | --- |
| All 12 CTest tests pass in one run with the 270M data set: `sae`, `contract`, `config`, `chat_template`, `tokenizer`, `tokenizer_model`, `runner`, `model_270m`, `reference_tiny`, `forward_270m` (86 s), `e2e_270m`, `schemas`; 113 s in all | cpu-tested | `docs/evidence/ctest_270m.log` |
| In-tree build of all 12 manifest targets after a fresh configure, `-j16`, no warnings in this repository's sources | compiled | `extension.cmake` |
| SDK route: `gufo extension install` (deployed gufo 0.41.0 and its SDK, fresh store, empty HOME) built and installed `gemmascope 0.0.2` (sha256 a47189fb41bf) | compiled | `docs/evidence/sdk_install.log` |
| Safetensors tensor source (`src/tensor_source.*`): single file or `model.safetensors.index.json` shards, headers through `<gufo/ext/safetensors.hpp>`, BF16/F16/F32 to float32 with `pread` | cpu-tested | `gemmascope.reference_tiny`, `gemmascope.forward_270m` |
| Scalar Gemma 3 reference forward (`src/reference.*`), transferred from gemma4's `reference.cpp` at a71716a; every semantic with its transformers file:line in docs/GEMMA3-SEMANTICS.md | written; cpu-tested by the rows below | `src/reference.cpp` |
| No-weights gate: a seeded random tiny Gemma 3 (query width 128 vs hidden 64, 4 heads on 2 KV heads, query_pre_attn_scalar 24, 6-token window crossed, linear x8 RoPE on the global layer, random (1 + w) norms, BF16 on disk) vs transformers 5.17.0 FP32: residuals of all 4 layers within 2.7e-7 relative (min cosine >= 0.999999), logits within 3.1e-7, argmax 20/20 rows, 12/12 greedy tokens | cpu-tested (fixture reference-captured) | `gemmascope.reference_tiny`, `tools/reference/tiny_gemma3.py`, `tests/fixtures/tiny_gemma3/` |
| Chunked prefill (7+1+5+7 rows, 1 thread) equals one call on 4 threads bit for bit, residuals and logits | cpu-tested | `gemmascope.reference_tiny` |
| T1 token ids: our template and tokenizer give the captured ids, 64/64 prompts (hard gate) | cpu-tested | `gemmascope.forward_270m` |
| T1 residuals: per-token cosine vs the transformers FP32 capture over all 15,331 tokens of the 64 prompts (15 to 5,306 tokens; five cross the 512-token window), BOS included: min 0.99999993 at the SAE layer 12; every layer min >= 0.99999949 (worst: layer 17, `long_600` token 1351); 0 tokens below 0.999 at any layer; max relative error 7.2e-4 at layer 12, 2.2e-3 at layer 17 | cpu-tested | `docs/evidence/forward_270m.json`, `.log` |
| Hook equivalence: our tap (block output after the post-FFN residual add, where gemma4's executor taps) is `model.layers.N.output`, the hook of the captures and of the SAEs | cpu-tested (CPU reference only; gemma4's HIP tap not run) | row above |
| T1 SAE on our layer-12 residuals vs the numpy reference on the captured ones: top-16 Jaccard mean 0.999985 (medium; min 0.882, 2 tokens below 0.99) and 1.0 (small; min 1.0); per-prompt FVU within 3.4e-6 (medium) and 5.4e-6 (small); mean L0 within 5.6e-6 and 1.3e-5 relative; 1 token per SAE with another active set outside the near-threshold ids | cpu-tested | `docs/evidence/forward_270m.json` |
| Argmax of every position of the 55 prompts with at most 64 tokens: 1,190/1,190 equal | cpu-tested | same |
| Greedy continuations: 11/11 equal transformers `generate` token for token (up to 32 tokens, stop at ids 1/106) | cpu-tested | same |
| Contract ops end to end on the CPU engine through the provider factory: list, tokenize, encode (16 rows, top-16 Jaccard 1.0 vs the reference), reconstruct (FVU 0.0654 and L0 17.5, equal to the reference to 3 digits), generate | cpu-tested | `gemmascope.e2e_270m`, `docs/evidence/e2e_270m.json` |
| Steering identity (hard gate): `alpha` 0 through the contract, apply_to `all` and `generated`, gives exactly the unsteered 32 greedy tokens; an explicit zero vector through the engine (not dropped) gives the same tokens (270M) and bit-identical residuals at every layer (tiny model) | cpu-tested | `gemmascope.e2e_270m`, `gemmascope.reference_tiny` |
| Steering delta: `alpha * W_dec[161]` (layer-12 small SAE, the top feature at ' France') at layer 12 moves the layer-12 tap by the vector within 2.35e-5 (alpha 100) and 2.72e-7 (alpha 2000) relative on all 15 tokens; layer 11 bit-identical; layer 13 changed | cpu-tested | `gemmascope.e2e_270m` |
| Steering vs an independent implementation: on the tiny model, transformers with a forward hook adding the same vector at layer 1: steered residuals of every layer within 1.9e-7 relative, 12 steered greedy tokens equal (and different from unsteered) | cpu-tested | `gemmascope.reference_tiny` |
| Recorded steering example (no semantic gate): "Tell me about your favorite place.", feature 161 at layer 12, 24 greedy tokens. alpha 0: "That's a great question! As a large language model, I don't have personal preferences like favorite places." alpha 1000: "Ah, my favorite place! I'm particularly drawn to the feeling of being immersed in a particular setting. The way" alpha 2000: "Ah, my favorite place! I'm particularly fond of the place where I can truly connect with nature. I love" alpha 4000: "As a language model, I don's have a \"favorite place\" ..." alpha 8000 and 16000: degenerate repetition. Layer-12 residual norms are about 1.2e4 and decoder rows unit norm, hence alphas in the thousands | measured | `docs/evidence/e2e_270m.json` |
| End to end through gufo: the installed module under the deployed gufo 0.41.0, on the CPU under `runtime-test` (no GPU device, empty HIP/ROCR visibility), 270M tier: `gufo --version` lists `gemmascope 0.0.2` and `provider gemmascope-sae: available`; `gufo decide --jsonl` answered the 8 valid requests of `tools/smoke/requests_270m.jsonl` (list, tokenize, encode, reconstruct, generate, generate with alpha 0, generate unsteered and steered with alpha 2000) and exited 2 on the 9th (`sae_not_found`, as designed); `gufo serve decision` on 127.0.0.1: health ok, model loaded in 639 ms (page cache warm), HTTP 200 on the 8 valid requests with bodies equal to `gufo decide`'s, HTTP 400 `invalid_request` on the 9th; generate took 0.55-0.73 s for 24-32 tokens | cpu-tested | `tools/smoke/smoke_270m.sh`, `docs/evidence/smoke_270m/` |
| Size guard: the 27B config (27,009 M parameters) is refused from the config alone, before any file is opened; a `gemma3` 27B model folder therefore answers `list`/`tokenize` and reports `not_implemented` for the forward ops | cpu-tested (guard); the 27B folder itself was not opened by a test | `gemmascope.reference_tiny` |
| 27B weight names: `language_model.model.` prefix, no `lm_head.weight` (tied), 1,247 index entries | read (`model.safetensors.index.json`, header only) | docs/GEMMA3-SEMANTICS.md |
| Resources of the T1 pass: 64 prompts in 56 s of forward time on 12 threads (5,306 tokens: 14 s), 50 s to read the BF16 checkpoint from NFS cold; peak RSS 3.2 GB | measured | `docs/evidence/forward_270m.log` |

## Done in 0.0.1 (device-independent half)

| Claim | Label | Where |
| --- | --- | --- |
| All 9 CTest tests of 0.0.1 passed in one run with the 270M data set | cpu-tested | |
| SDK route built and installed `gemmascope 0.0.1` | compiled | |
| `models.lock.json` passes gufo's `tools/models/lock.py --check` (offline) | measured | `models.lock.json` |
| T0: C++ JumpReLU SAE and affine transcoder equal the numpy reference (same active sets, max relative error 1e-5 for activations and x_hat, FVU, L0, top-5), plus edge cases | cpu-tested | `gemmascope.sae` |
| Contract: 46 request goldens (parse and model checks, stable error codes) and 5 response goldens | cpu-tested | `gemmascope.contract` |
| JSON Schemas agree with the goldens (36 request cases, 5 responses, error pattern) | cpu-tested | `gemmascope.schemas`, `schemas/` |
| Gemma 3 config.json reader: 270M (official file), 1B and 27B (ungated mirrors of the same configs), transformers 5.17 defaults, `rope_parameters`, refusals | cpu-tested | `gemmascope.config` |
| Gemma 3 chat template equals `apply_chat_template` on 73 cases (64 frozen prompts and 9 edge cases, 2 of them the template's own errors) | cpu-tested | `gemmascope.chat_template` |
| Tokenizer equals `tokenizers` 0.23.2: tiny synthetic tokenizer (26 encodings, 60 decodings) and the Gemma 3 270M tokenizer.json (176 encodings of the 64 rendered prompts and 24 edge strings with and without special tokens; 364 decodings) | cpu-tested | `gemmascope.tokenizer`, `gemmascope.tokenizer_model` |
| Runner over a fake engine: list, tokenize, encode, reconstruct, steering vectors, finish reasons, limits, request vs server errors; SAE catalog scan and lazy load | cpu-tested | `gemmascope.runner` |
| T1 references on the 270M tier: 64 prompts, 15,331 tokens; residuals of the embedding and all 18 layers, top-5 logits, 11 greedy continuations; layer-12 SAE features (small, medium) in float64 numpy; inputs verified by sha256 first | reference-captured | `tools/reference/capture_270m.py`, `tests/fixtures/t1_270m/summary.json` |
| T1 SAE library on the captured layer-12 residuals equals the numpy reference, both SAEs: 0 of 15,331 tokens with another active set, activations bit-identical, top-16 Jaccard 1.0, FVU within 4.5e-15, L0 equal | cpu-tested | `gemmascope.model_270m` |
| BOS measurement: layer-12 residual at `<bos>` has median norm 7.8x the other tokens'; it fires 140 (small) / 178 (medium) features; hence `include_bos` false by default and BOS/EOS/PAD masked in aggregates | measured | `summary.json` "bos", docs/CONTRACT.md |

## Decisions

- **Checkpoint format: Hugging Face safetensors, not GGUF.** The plan pinned
  a Gemma 3 27B GGUF (`7cd0121f`); the base was acquired from the official
  repository as BF16 safetensors (google/gemma-3-27b-it@005ad340, the same
  layout as the 270M tier), so the provider keys are `safetensors:gemma3`
  (27B, multimodal wrapper: text weights under `language_model.model.`) and
  `safetensors:gemma3_text` (270M/1B). The engine therefore reads a
  safetensors tensor source where gemma4's engine reads GGUF.
- **SAE folders live in the model directory** (every `models[]` component
  installs there), found by name, loaded on first use; `--sae-dir` points
  elsewhere.
- **Hook: `resid_post` = `model.layers.N.output`** (the release's
  `hf_hook_point_in`); the capture hooks exactly that module.
- **BOS** as in docs/CONTRACT.md (measured above).
- **Greedy only** for `generate` (`temperature` must be 0), so steered and
  unsteered runs compare token for token.
- **0.0.2: weights through a safetensors tensor source only.** Wave 1 built
  no GGUF reader, so none is kept; `TensorSource` is the seam for one.
- **0.0.2: the CPU engine is the reference, limited to 2 B parameters.** It
  holds float32 weights (the 270M takes 1.1 GB), so the 27B (27,009 M
  parameters, 108 GB as float32) is refused from the config before any
  read. The 1B tier fits.
- **0.0.2: float32 RoPE angles** as transformers computes them (inv_freq and
  `inv_freq * position` in float32); everything else accumulates in double
  (docs/GEMMA3-SEMANTICS.md).
- **0.0.2: no OpenMP.** gemma4's reference uses `#pragma omp`; this one
  splits loops over a small std::thread pool, and `-ffp-contract=off` with
  fixed per-row reduction order makes results independent of threads,
  batching and the instruction set.
- **0.0.2: top-16 Jaccard gate read as a mean over tokens**, with the
  per-token minimum reported (docs/EVALUATION.md explains why).
- **0.0.2: `apply_to: "generated"`** steers rows whose input token was
  generated, so the first new token comes from the unsteered prompt
  (docs/CONTRACT.md).

## Not done or not established

| Item | Label | Note |
| --- | --- | --- |
| HIP executor (Gemma 3 dense, from gemma4's `hip/`), its tap and steering hook | not written yet | the 27B needs it; the CPU engine refuses models above 2 B parameters |
| T3 (HIP vs CPU reference at 270M/1B), T4 (27B), anything on the GPU or NPU | not run | rule for this phase; no HIP code was executed |
| 27B base loaded or run anywhere | not done | never loaded on the CPU (12 GiB cap; the guard refuses it); only `config.json`, `model.safetensors.index.json` and shard headers were read |
| 27B lock entries (sizes, sha256) | read | copied from the library-fetch manifests (google/gemma-3-27b-it@005ad340, google/gemma-scope-2-27b-it@5c58dd4c); the 27B download was still in progress when this version was written |
| 270M lock entries | measured | every file re-hashed against the manifests by the 0.0.1 capture run |
| T2 (1B tier) | not run | weights not acquired; the CPU engine accepts it (1.0 B parameters) |
| Semantic quality of steering | not claimed | one recorded sweep, no gate; feature 161's meaning is not established (no Neuronpedia labels used) |
| `gufo diagnose` with the installed module; `gufo model install` of the `models[]` entries | not run | |
| Registry entry | written (draft, not submitted) | `registry/gemmascope.json`: revision and digest are placeholders; see `registry/README.md` |
| CPU engine speed | not a goal | scalar double loops on up to 8 threads in the provider; about 20-35 ms per generated token on the 270M (measured from the smoke: 0.55-0.73 s for 24-32 tokens including prefill) |

## Reproduce

Build and CPU tests: the in-tree and SDK recipes of the parity run
(configure, build, `ctest -L cpu -LE 'gpu|hip|npu' -R '^gemmascope\.'`).
The forward fixture: `tools/reference/tiny_gemma3.py --out
tests/fixtures/tiny_gemma3` (transformers 5.17.0, CPU). End to end:
`tools/smoke/smoke_270m.sh` with the installed module (header of the
script). `GUFO_GEMMASCOPE_REPORT=<file>` makes `forward_270m` and
`e2e_270m` write their numbers as JSON; `GUFO_GEMMASCOPE_THREADS` sets
`forward_270m`'s threads (default 8).
Model tests: set `GUFO_GEMMASCOPE_MODEL`, `GUFO_GEMMASCOPE_SAE_DIR` and
`GUFO_GEMMASCOPE_CAPTURES`. Goldens: `tools/reference/sae_t0.py`,
`tools/reference/frontend_goldens.py`, `tools/reference/capture_270m.py`,
`tools/reference/summarize_t1.py`; lock: `tools/models/lock_from_manifests.py`.

The T1 capture the model tests read is kept on the build host at
`/var/tmp/extension-tests/gemmascope-gufo-extension.ref/t1/`
(`residuals.safetensors`, `captures.json`, `receipt.json`; sha256 in
`tests/fixtures/t1_270m/summary.json`). Capture run: 123 s, 10.3 GiB peak
RSS (assumed: mostly the float64 SAE products on the 5,306-token prompt).
