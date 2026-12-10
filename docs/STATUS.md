# Status

Version 0.0.1, 2026-12-10. Evidence labels: **written** (code or file
exists, not run), **compiled**, **cpu-tested** (run under CTest on the CPU,
no GPU device visible), **reference-captured** (produced by the transformers
reference), **measured**, **read** (taken from a file or document, not
checked by running), **assumed**. Nothing in this repository has run on a
GPU or NPU.

Environment for every run below: compute-host (AMD Strix Halo, Linux
7.3.4), gufo v0.41.0 `06aea4c2a05a199eb053e10a14ec6ee4b858673f` (extension
API 0.3.76), the `checked` development profile (GCC 16.2.0, CMake 4.4.4,
HIP toolchain for gfx1151), tests under `runtime-test` with
`HIP_VISIBLE_DEVICES=` `ROCR_VISIBLE_DEVICES=` and no `/dev/kfd` or
`/dev/dri`, 12 GiB memory cap. Reference environment: Python 3.13.16,
torch 2.14.1 (CPU), transformers 5.17.0, tokenizers 0.23.2, numpy 2.5.3.

## Done

| Claim | Label | Where |
| --- | --- | --- |
| All 9 CTest tests pass in one run with the 270M data set (8 binaries plus the schema check) | cpu-tested | `ctest -L cpu -R '^gemmascope\.'` |
| In-tree build of all 9 manifest targets (host library, provider library, 7 test binaries), `-j16`, no warnings in this repository's sources | compiled | `extension.cmake`, `extension.json` |
| SDK route: `gufo extension install` (deployed gufo 0.41.0 and its SDK, fresh store, empty HOME) built and installed `gemmascope 0.0.1` | compiled | |
| `models.lock.json` passes gufo's `tools/models/lock.py --check` (offline) | measured | `models.lock.json` |
| T0: C++ JumpReLU SAE and affine transcoder equal the numpy reference (same active sets, max relative error 1e-5 for activations and x_hat, FVU, L0, top-5), plus edge cases | cpu-tested | `gemmascope.sae` |
| Contract: 46 request goldens (parse and model checks, stable error codes) and 5 response goldens | cpu-tested | `gemmascope.contract` |
| JSON Schemas agree with the goldens (36 request cases, 5 responses, error pattern) | cpu-tested | `gemmascope.schemas`, `schemas/` |
| Gemma 3 config.json reader: 270M (official file), 1B and 27B (ungated mirrors of the same configs), transformers 5.17 defaults, `rope_parameters`, refusals | cpu-tested | `gemmascope.config` |
| Gemma 3 chat template equals `apply_chat_template` on 73 cases (64 frozen prompts and 9 edge cases, 2 of them the template's own errors) | cpu-tested | `gemmascope.chat_template` |
| Tokenizer equals `tokenizers` 0.23.2: tiny synthetic tokenizer (26 encodings, 60 decodings) and the Gemma 3 270M tokenizer.json (176 encodings of the 64 rendered prompts and 24 edge strings with and without special tokens; 364 decodings) | cpu-tested | `gemmascope.tokenizer`, `gemmascope.tokenizer_model` |
| Runner over a fake engine: list, tokenize, encode, reconstruct, steering vectors, finish reasons, limits, request vs server errors; SAE catalog scan and lazy load | cpu-tested | `gemmascope.runner` |
| T1 references on the 270M tier: 64 prompts, 15,331 tokens; residuals of the embedding and all 18 layers, top-5 logits, 11 greedy continuations; layer-12 SAE features (small, medium) in float64 numpy; inputs verified by sha256 first | reference-captured | `tools/reference/capture_270m.py`, `tests/fixtures/t1_270m/summary.json` |
| T1 front end: template and token ids equal the reference on 64/64 prompts (hard gate) | cpu-tested | `gemmascope.model_270m` |
| T1 SAE library on the captured layer-12 residuals equals the numpy reference, both SAEs: 0 of 15,331 tokens with another active set (no boundary exclusions needed), activations bit-identical (max relative error 0), top-16 Jaccard 1.0, FVU within 4.5e-15, L0 equal | cpu-tested | `gemmascope.model_270m` |
| The provider factory opens the 270M model and SAE folders; `list` and `tokenize` answer | cpu-tested | `gemmascope.model_270m` |
| BOS measurement: layer-12 residual at `<bos>` has median norm 7.8x the other tokens'; it fires 140 (small) / 178 (medium) features; hence `include_bos` false by default and BOS/EOS/PAD masked in aggregates | measured | `summary.json` "bos", docs/CONTRACT.md |

## Decisions in this version

- **Checkpoint format: Hugging Face safetensors, not GGUF.** The plan pinned
  a Gemma 3 27B GGUF (`7cd0121f`); the base was acquired from the official
  repository as BF16 safetensors (google/gemma-3-27b-it@005ad340, the same
  layout as the 270M tier), so the provider keys are `safetensors:gemma3`
  (27B, multimodal wrapper: text weights under `language_model.model.`) and
  `safetensors:gemma3_text` (270M/1B). The wave-2 engine needs a
  safetensors tensor source where gemma4's engine reads GGUF.
- **SAE folders live in the model directory** (every `models[]` component
  installs there), found by name, loaded on first use; `--sae-dir` points
  elsewhere.
- **Hook: `resid_post` = `model.layers.N.output`** (the release's
  `hf_hook_point_in`); the capture hooks exactly that module.
- **BOS** as in docs/CONTRACT.md (measured above).
- **Greedy only** for `generate` (`temperature` must be 0), so steered and
  unsteered runs compare token for token.

## Not done or not established

| Item | Label | Note |
| --- | --- | --- |
| Gemma 3 forward pass (CPU reference, then HIP executor from gemma4's engine) | not implemented | `encode`, `reconstruct`, `generate` answer `not_implemented`; `src/engine.hpp` is the seam (wave 2) |
| Hook equivalence: gemma4's layer tap = `model.layers.N.output` | assumed | to be checked against `residuals.safetensors` once our forward runs |
| 27B lock entries (sizes, sha256) | read | copied from the library-fetch manifests for google/gemma-3-27b-it@005ad340 and google/gemma-scope-2-27b-it@5c58dd4c (LFS sha256 from the Hugging Face API; small files hashed by the acquisition); the 27B download and its verification had not finished when this was written |
| 270M lock entries | measured | every file re-hashed against the manifests by the capture run (sha256 equal) |
| T2 (1B tier) | not run | weights not acquired |
| T3, T4, anything on the GPU or NPU | not run | rule for this phase |
| `gufo diagnose` / `gufo decide` with the installed module | not run | left for the GPU phase, as the build recipes do |
| Registry review of the manifest (`gufo extension` lint beyond install) | not run | |

## Reproduce

Build and CPU tests: the in-tree and SDK recipes of the parity run
(configure, build, `ctest -L cpu -LE 'gpu|hip|npu' -R '^gemmascope\.'`).
Model tests: set `GUFO_GEMMASCOPE_MODEL`, `GUFO_GEMMASCOPE_SAE_DIR` and
`GUFO_GEMMASCOPE_CAPTURES`. Goldens: `tools/reference/sae_t0.py`,
`tools/reference/frontend_goldens.py`, `tools/reference/capture_270m.py`,
`tools/reference/summarize_t1.py`; lock: `tools/models/lock_from_manifests.py`.

The T1 capture the model tests read is kept on the build host at
`/var/tmp/extension-tests/gemmascope-gufo-extension.ref/t1/`
(`residuals.safetensors`, `captures.json`, `receipt.json`; sha256 in
`tests/fixtures/t1_270m/summary.json`). Capture run: 123 s, 10.3 GiB peak
RSS (assumed: mostly the float64 SAE products on the 5,306-token prompt).
