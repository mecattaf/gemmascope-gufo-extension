# gemmascope gufo extension

Reads [Gemma Scope 2](https://huggingface.co/google/gemma-scope-2-27b-it)
sparse autoencoders (SAEs) on Gemma 3 IT models in
[gufo](https://github.com/gufo-org/gufo): which SAE features fire on each
token of a prompt, how well an SAE reconstructs the residual stream, and
greedy generation steered along SAE feature directions. It is a `decision`
provider (`gemmascope-sae`) served at `/v1/systemone` by `gufo decide` and
`gufo serve decision`.

**Status: version 0.1.3. The 0.1.0 GPU engine ran on a gfx1151 device on
2026-12-13: the 270M test tier and the 27B passed their parity gates and
answered requests through `gufo decide` and `gufo serve decision`; results,
the gates as revised, and what did not run are in docs/STATUS.md.** One engine ships: a dense Gemma 3
HIP executor for gfx1151 (binary16 weights, FP32 residual stream, residual
taps and steering adds; transferred from the gemma4 extension's `hip/`). A
scalar Gemma 3 reference forward (double accumulation, float32 weights,
transferred from the gemma4 extension's `reference.cpp`) exists as a test
target only: it is the reference the HIP executor is checked against
(docs/EVALUATION.md, T1) and the provider never falls back to it. GPU qualification plan:
[docs/HARDWARE.md](docs/HARDWARE.md); claims and evidence:
[docs/STATUS.md](docs/STATUS.md).

- **gufo version:** the manifest declares API 0.3.111 or later; later 0.3
  Gufo revisions accept it (0.1.3). Built and benchmarked on Gufo v0.46.0 (API 0.3.154); earlier releases against API 0.3.111
  (`1669d55c`). Use 0.1.0 with Gufo 0.41.0
- **Models:** `gemma-scope-2-27b-it` (Gemma 3 27B IT + Gemma Scope 2 27B
  residual-stream SAEs) and the test tier `gemma-scope-2-270m-it` (Gemma 3
  270M IT + its layer-12 SAEs). Pins and file hashes: `extension.json`,
  `models.lock.json`.
- **Platform:** Linux, AMD gfx1151 (Strix Halo). Built, CPU-tested and
  run on the GPU of one Strix Halo host (Linux 7.4.0-rc6); the 27B needs
  about 56.5 GB of device memory at 8,192 positions.
- **Engine option:** `--engine auto|hip` (`gufo decide`, `gufo serve
  decision`); both run the HIP executor and fail the load when the executor
  or the device is missing (no CPU fallback).

## Models and files

`gufo model install gemma-scope-2-270m-it` (or `gemma-scope-2-27b-it`) puts
the Gemma 3 checkpoint (Hugging Face safetensors, BF16) and the SAE folders
into one directory. The 27B entry has these components:

| Role | Install | What |
| --- | --- | --- |
| `weights` | required | google/gemma-3-27b-it @ `005ad340`, 12 BF16 shards (54.9 GB), gated: accept the Gemma Terms of Use first |
| `sae` | default | `resid_post` layer 31, 16k features, `l0_small` and `l0_medium` (1.4 GB) |
| `sae-depths` | optional | layers 16, 40, 53, 16k, small and medium (4.2 GB) |
| `sae-big` | optional | layers 16, 31, 40, 53, 16k, `l0_big` (2.8 GB) |
| `sae-wide` | optional | layers 16, 31, 40, 53, 65k features, small and medium (22.6 GB) |

On the 27B, parity ran on the `sae` and `sae-depths` folders only; `sae-big` and
`sae-wide` are the same code path but were not run against a reference.

The provider finds SAE folders by name under `--sae-dir` (default: the
model directory): `<site>/layer_<L>_width_<W>_l0_<size>/` with `config.json`
and `params.safetensors`, exactly as the release stores them. Folders load
on first use. A folder is skipped when its `config.json` width differs from
the folder name, its `hf_hook_point_in` names another layer than the folder,
its layer is outside the base, or its `model_name` is not the loaded base
(`google/gemma-3-<size>-it` for the sizes Gemma Scope 2 covers).

## Requests

```sh
gufo serve decision --model gemma-scope-2-270m-it
curl http://127.0.0.1:8080/v1/systemone -H "Content-Type: application/json" \
  -d '{"op":"encode","messages":[{"role":"user","content":"Why is the sky blue?"}],
       "layer":12,"l0":"small","top_k":8}'
```

| `op` | Answers |
| --- | --- |
| `encode` | per token: the active SAE features (top `top_k` by activation; 0 = all) and L0 |
| `reconstruct` | per token: residual norm, reconstruction error norm, L0; overall FVU and mean L0 |
| `generate` | greedy text, optionally with `steer`: `[{layer, feature, alpha, ...}]` adds `alpha * W_dec[feature]` to the residual stream at that layer |
| `list` | the base model and the SAE folders found |
| `tokenize` | the rendered prompt and its tokens |

Full contract, defaults and error codes: [docs/CONTRACT.md](docs/CONTRACT.md);
JSON Schemas: [schemas/](schemas/). How it is checked:
[docs/EVALUATION.md](docs/EVALUATION.md).

## Build and test

In a gufo source tree (as the in-tree extension build does) or with
`gufo extension install <this directory>`. Tests are labelled `cpu`; the CPU
engine is a test target only: the provider refuses `--engine cpu` unless a
test opts in, and `--engine auto` never selects it; the
model-backed ones skip (exit 77) unless `GUFO_GEMMASCOPE_MODEL`,
`GUFO_GEMMASCOPE_SAE_DIR` and `GUFO_GEMMASCOPE_CAPTURES` name the 270M
checkpoint, its SAE folder and a capture made by
`tools/reference/capture_270m.py`. `gemmascope.reference_tiny` checks the
forward pass without any download (a random tiny Gemma 3 and its
transformers outputs are in `tests/fixtures/tiny_gemma3`).

The CPU engine is a reference, not a fast path: it holds float32 weights
(1.1 GB for the 270M) and runs scalar double-precision loops on up to 8
threads.

`gemmascope.weight_map` and `gemmascope.plan` check the HIP executor's host
side without a GPU: the tensor names and shapes it uploads (also against the
27B's shard headers when `GUFO_GEMMASCOPE_27B_MODEL` names the folder), its
memory plan, and steering validation. The GPU tests `gemmascope.hip_ops`,
`gemmascope.hip_parity_270m` and `gemmascope.hip_parity_27b` carry the labels
`gpu;hip;gfx1151`; docs/HARDWARE.md has their commands and gates and
docs/STATUS.md their results on a gfx1151 device. `gemmascope.precision_270m`
(CPU) runs the reference with the executor's binary16 roundings, to tell a
rounding effect from an executor defect (docs/EVALUATION.md, T3).

```sh
ctest --test-dir <build> -L cpu -LE gpu -R '^gemmascope\.'
```

HIP sources keep the gemma4 extension's compile options: `-ffast-math
-fno-finite-math-only` for the row kernels and the binary16 GEMM, and
`-fno-fast-math -ffp-contract=off` for the GEMV and attention, whose results
must not depend on batch width or the rest of the forward. The executor uses
Gufo's experimental `weight_upload.hpp`, `managed_alloc.hpp` and
`hip_utils.hpp` headers (public `<gufo/ext/experimental/...>` surface
without an API promise). The manifest declares only the floor, API 0.3.111;
if a later Gufo changes those headers, a later release fixes the build.

## Licences and credits

MIT (LICENSE). Adapted from
[franzmoca/gemma4-gufo-extension](https://github.com/franzmoca/gemma4-gufo-extension)
(layout, test helper, the scalar reference forward, the dense HIP
executor) and
[ConjunctionCreature/pplx-decider-gufo-extension](https://github.com/ConjunctionCreature/pplx-decider-gufo-extension)
(decision provider), gufo's Gemma tokenizer and the Gufo fork's binary16
GEMM (through gemma4); see NOTICE and UPSTREAM.md.
Gemma 3 weights are under the [Gemma Terms of Use](https://ai.google.dev/gemma/terms);
Gemma Scope 2 is CC-BY-4.0 (Google DeepMind). Weights are not part of this
repository.
