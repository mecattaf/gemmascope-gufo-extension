# Review checklist (self-audit, version 0.1.0)

The gufo-extension registry's pull-request template and REVIEW.md
checklist, with this repository's answers. Written from a read-only scoping
summary of that registry (its section 1.4 and the reviewers' notes on
earlier entries), then rechecked read-only against the registry at
`8790aee`. That commit (#71) requires the catalogue fields `base_model`,
`quantization`, `drafting` and `image_input` in every entry and adds them to
the template and the checklist. The registry's own files were not changed.
Nothing has been submitted: the entry is a draft (`gemmascope.json`,
README.md here).

## Pull-request template

| Item | Answer |
| --- | --- |
| Extension and version | `gemmascope` 0.1.0 (new extension) |
| Full commit | the `revision` of `gemmascope.json` (a 40-hex commit of mecattaf/gemmascope-gufo-extension main) |
| Changes since the previous release | new extension |
| Source licence (SPDX) | MIT (`LICENSE`); adapted code from gemma4-gufo-extension, pplx-decider-gufo-extension and gufo, all MIT, texts in `LICENSES/`, inventory in `NOTICE` and `UPSTREAM.md` |
| Model weight licences and how users obtain them | Gemma 3 base: Gemma Terms of Use, gated on Hugging Face (accept the terms, then `gufo model install`); Gemma Scope 2 SAEs: CC-BY-4.0, ungated. `models[].license` is `gemma AND cc-by-4.0`. Weights are never bundled |
| Model sources | official Google repositories only (google/gemma-3-27b-it@005ad340, google/gemma-scope-2-27b-it@5c58dd4c, google/gemma-3-270m-it@ac82b4e8, google/gemma-scope-2-270m-it@49801301); every component pinned per folder with explicit file names (no glob) and every file's size and sha256 in `models.lock.json`, which passes gufo's `tools/models/lock.py --check` and equals the acquisition receipts. The bases this repository was tested with were fetched from pinned ungated mirrors (the official gated repositories refused the build host's token) with every sha256 proven equal to the official files; UPSTREAM.md names the mirrors |
| Maintainers agree to be contacted | `@mecattaf` (repository owner) |
| `base_model`, `quantization`, `drafting`, `image_input` (and `variant_of`) describe what this release serves | `base_model` "Gemma Scope 2" (the Gemma Scope 2 SAEs over Gemma 3 IT, 27B, with the 270M test tier); `quantization` ["BF16"] (the official BF16 safetensors of the base, as README names them; the SAE parameters are float32 as Google releases them, not a quantization choice; the HIP executor converts the BF16 weights to binary16 on the device); `drafting` [] (no `speculative` provider in `extension.json`; `generate` is greedy without drafting); `image_input` false (text only; the 27B's vision tower is never read); no `variant_of` (no core extension or entry serves this model) |
| Builds with `gufo extension install <source>@<commit>` | in-tree build and SDK install (`gufo extension install <dir>`) on Linux with gufo 0.41.0 (`06aea4c2`, API 0.3.76), gfx1151 HIP toolchain; install by URL at the release commit not yet done |
| Evidence | docs/STATUS.md (labelled claims), docs/QUALITY.md, docs/EVALUATION.md; CPU tests only. **The HIP executor has never run**; docs/HARDWARE.md lists the GPU gates still owed |
| `index.json` regenerated, `check` passes | registry side, at submission |

## REVIEW.md checklist

| Item | Answer | How checked |
| --- | --- | --- |
| No code beyond the stated purpose: no network, process launching, telemetry | none in `src/` | `grep` for `getenv`, `popen`, `system(`, `fork(`, `exec*`, `dlopen`, `socket`, `curl` over `src/`: no hits. Tests read `GUFO_GEMMASCOPE_*` variables to find test data (tests only) |
| Files read only from model, cache or user paths | the model directory (`config.json`, tokenizer, safetensors shards, opened read-only by path or by descriptor for the weight upload) and the `--sae-dir` folder | `src/tensor_source.cpp`, `src/hip/device_model.cpp`, `src/sae_catalog.cpp` |
| `extension.cmake` and what it includes | no `execute_process`, `file(DOWNLOAD)`, `FetchContent`, `ExternalProject`, `install(CODE|SCRIPT)`, `try_run`, or custom commands running scripts; one test runs `python3 -I tools/check_schemas.py` (standard library) when an interpreter is found | read in full |
| Compile flags | `-O2 -ffp-contract=off` for host code (reductions independent of the instruction set); HIP: gemma4's `-O3 -ffast-math -fno-finite-math-only` for row kernels and the binary16 GEMM, plus `-fno-fast-math -ffp-contract=off` for GEMV and attention; justified in README "Build and test" | `extension.cmake` |
| No prebuilt binaries or build-time downloads | none. Test fixtures: JSON goldens, configs, a 14 KB random tiny Gemma 3 safetensors pair made by `tools/reference/tiny_gemma3.py` | `tests/fixtures/` |
| Third-party sources pinned with licences | gemma4 @ a71716a (dense files identical at the registry-reviewed 8dcfdbb8), pplx-decider @ e03b0ad, gufo v0.41.0 @ 06aea4c2, Gufo fork feat/gemma @ 83b764b4 (through gemma4) | `UPSTREAM.md` |
| Public surface only | `<gufo/ext/...>` headers and `gufo_ext_runtime`, `gufo_ext_core`, `gufo_ext_hip` targets. Experimental headers, disclosed: `experimental/weight_upload.hpp`, `experimental/managed_alloc.hpp`, `experimental/hip_utils.hpp` (HIP target only). No `families/` header, no `gufo::qwen_family`, no hipBLAS(Lt) | `grep '#include <gufo'` |
| Libraries declared | only Gufo's own targets and `Threads::Threads`; no `packages` needed | `extension.cmake` |
| Truthful metadata | one provider `gemmascope-sae` (decision; keys `safetensors:gemma3`, `safetensors:gemma3_text`; model ids `gemma-scope-2-27b-it`, `gemma-scope-2-270m-it`, not used by other entries known to us); options `--sae-dir`, `--engine` (its help says what the code does: `auto` runs the CPU reference until the HIP executor passes its GPU gates, and `hip` names an executor that has not run; until the second 0.1.0 review the help still described the earlier auto rule); targets as built; `models[]` components equal the lock | `extension.json` against `src/engine_select.cpp` (`kAutoSelectsHip`), `models.lock.json` |
| Truthful catalogue fields | as in the template row above; they match README and `extension.json` | the registry's `validate()` and `drafting_error()` at `8790aee`, run on the entry without adding it: no errors, no warnings |
| `api_version` | floor `>= 0.3.76`, no upper bound (a gufo 0.41.0 client rejects a bounded entry); the experimental headers make that a reviewer note, as on earlier entries | README |
| Weights not bundled | yes | |
| Maintainer reachable, tie to source owner | `@mecattaf` owns the source repository and is the copyright holder in `LICENSE` | |

## Open before a submission

- The GPU gates of docs/HARDWARE.md (G0-G4 at least): the 27B, the
  extension's main model, has never run, and the HIP executor has never
  executed. Until they pass, `--engine auto` stays on the CPU reference;
  after them, set `kAutoSelectsHip` in `src/engine_select.cpp` to true so
  auto picks the executor on a gfx1151 GPU again, and change the `--engine`
  help in `extension.json` with it.
- Install by URL at the release commit into an empty store, and offline
  install; a tag and GitHub release `v0.1.0`.
- Host names and absolute host paths: replaced with placeholders in the
  tree's docs and evidence (docs/evidence/README.md), but earlier commits
  of this repository still contain them. Publishing the repository with its
  history publishes them; whether to publish a fresh history is the owner's
  decision.
- The owner's approval; the registry pull request itself (one entry, the entry
  file and `index.json` only).
