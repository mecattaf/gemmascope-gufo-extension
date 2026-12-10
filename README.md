# gemmascope gufo extension

Reads [Gemma Scope 2](https://huggingface.co/google/gemma-scope-2-27b-it)
sparse autoencoders (SAEs) on Gemma 3 IT models in
[gufo](https://github.com/gufo-org/gufo): which SAE features fire on each
token of a prompt, how well an SAE reconstructs the residual stream, and
greedy generation steered along SAE feature directions. It is a `decision`
provider (`gemmascope-sae`) served at `/v1/systemone` by `gufo decide` and
`gufo serve decision`.

**Status: version 0.0.2 runs on the CPU, for the test tier only.** Its
engine is a scalar Gemma 3 reference forward (double accumulation, float32
weights, transferred from the gemma4 extension's `reference.cpp`): every op
of the contract works end to end on `gemma-scope-2-270m-it`, matching the
transformers FP32 reference (docs/EVALUATION.md, T1). It refuses models
above 2 B parameters, so the 27B entry answers `list` and `tokenize` but
`encode`, `reconstruct` and `generate` report `not_implemented` until the
HIP executor exists (not written yet). Nothing in this repository has run on
a GPU, and the 27B base has never been loaded. See
[docs/STATUS.md](docs/STATUS.md).

- **gufo version:** 0.41.0 (`06aea4c2`), extension API 0.3.76 or newer
- **Models:** `gemma-scope-2-27b-it` (Gemma 3 27B IT + Gemma Scope 2 27B
  residual-stream SAEs) and the test tier `gemma-scope-2-270m-it` (Gemma 3
  270M IT + its layer-12 SAEs). Pins and file hashes: `extension.json`,
  `models.lock.json`.
- **Platform:** Linux. Built and CPU-tested on an AMD Strix Halo host
  (gfx1151 toolchain); GPU execution not tested.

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

The provider finds SAE folders by name under `--sae-dir` (default: the
model directory): `<site>/layer_<L>_width_<W>_l0_<size>/` with `config.json`
and `params.safetensors`, exactly as the release stores them. Folders load
on first use.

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
`gufo extension install <this directory>`. Tests are labelled `cpu`; the
model-backed ones skip (exit 77) unless `GUFO_GEMMASCOPE_MODEL`,
`GUFO_GEMMASCOPE_SAE_DIR` and `GUFO_GEMMASCOPE_CAPTURES` name the 270M
checkpoint, its SAE folder and a capture made by
`tools/reference/capture_270m.py`. `gemmascope.reference_tiny` checks the
forward pass without any download (a random tiny Gemma 3 and its
transformers outputs are in `tests/fixtures/tiny_gemma3`).

The CPU engine is a reference, not a fast path: it holds float32 weights
(1.1 GB for the 270M) and runs scalar double-precision loops on up to 8
threads.

```sh
ctest --test-dir <build> -L cpu -R '^gemmascope\.'
```

## Licences and credits

MIT (LICENSE). Adapted from
[franzmoca/gemma4-gufo-extension](https://github.com/franzmoca/gemma4-gufo-extension)
(layout, test helper, the scalar reference forward) and
[ConjunctionCreature/pplx-decider-gufo-extension](https://github.com/ConjunctionCreature/pplx-decider-gufo-extension)
(decision provider), and gufo's Gemma tokenizer; see NOTICE and UPSTREAM.md.
Gemma 3 weights are under the [Gemma Terms of Use](https://ai.google.dev/gemma/terms);
Gemma Scope 2 is CC-BY-4.0 (Google DeepMind). Weights are not part of this
repository.
