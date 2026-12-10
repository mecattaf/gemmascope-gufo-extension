# The gemmascope/1 contract (`/v1/systemone`)

Normative parsing is `src/contract.cpp`; `schemas/request.schema.json`,
`schemas/response.schema.json` and `schemas/error.schema.json` state the
same shapes, and `tools/check_schemas.py` (CTest `gemmascope.schemas`) keeps
them in step with the goldens in `tests/fixtures/contract/`. Every response
carries `"op"` and `"contract": "gemmascope/1"`; gufo adds `"model"`.

## Input (every op but `list`)

Exactly one of:

- `messages`: 1 to 256 chat messages `{role, content}`, `role` one of
  `system`, `user`, `assistant`; `content` a string or a list of
  `{"type":"text","text":...}` parts (images are refused: the provider reads
  text only). Only the first message may be `system`; then `user` and
  `assistant` alternate, starting with `user` (the Gemma 3 template raises
  otherwise). Rendered with the Gemma 3 template (`src/chat_template.cpp`,
  equal to `apply_chat_template` on 73 golden cases). `add_generation_prompt`
  (default false; true for `generate`) appends `<start_of_turn>model\n`.
- `text`: a raw string, read after `<bos>`.

**BOS policy.** The model always reads `<bos>` first: chat prompts get it from
the template and are tokenized without the post-processor (as
`apply_chat_template` does); raw text gets it from the tokenizer's
post-processor. Token rows of `encode` and `reconstruct` leave out `<bos>`
unless `include_bos` is true. Aggregates (`l0_mean`, `fvu`,
`counted_tokens`) always leave out BOS, EOS and PAD tokens (ids from
config.json), as the Gemma Scope 2 metrics mask special tokens. Measured on
the 270M tier (tests/fixtures/t1_270m/summary.json, "bos"): the layer-12
residual at `<bos>` has a median norm 7.8 times the other tokens' and fires
140 (small) to 178 (medium) features where the release's mean L0 is 20 and
60, so including it would dominate every aggregate.

## Ops

| op | members (defaults) |
| --- | --- |
| `encode` | input; `layer` (required); `site` (`resid_post`); `width` (`16k`); `l0` (`medium`); `top_k` 0..256 (16; 0 = all active features); `include_bos` (false) |
| `reconstruct` | input; `layer` (required); `site`, `width`, `l0` as above; `include_bos` (false) |
| `generate` | input; `max_tokens` 1..4096 (128); `temperature` must be 0 (greedy only); `steer`: up to 16 `{layer, feature, alpha, site?, width?, l0?, apply_to? ("all" or "generated")}` |
| `list` | nothing else |
| `tokenize` | input |

`model` (a string) is accepted on every op and not otherwise read: the host
selects the model.

An SAE is named by `site`/`layer`/`width`/`l0`, the release's folder name
`<site>/layer_<L>_width_<W>_l0_<size>`. Version 0.0.x serves `resid_post`
only. The provider lists only folders whose `config.json` agrees with the
name (width, and the layer in `hf_hook_point_in`) and with the loaded base
(the layer exists; `model_name` is `google/gemma-3-<size>-it` for a size
Gemma Scope 2 covers); other folders are skipped, so a request for them is
`sae_not_found`.

**Steering.** For each layer named in `steer`, the provider adds
`sum(alpha * W_dec[feature])` (the decoder rows of the named SAEs, summed in
double and rounded once to float32) to the residual stream at that layer's
output (`model.layers.N.output`, before layer N+1 reads it), on every
position (`all`) or on generated positions only (`generated`). A generated
position is a row whose input token the model generated, so with
`generated` the first new token is still predicted from the unsteered
prompt. Vectors that sum to zero (for example `alpha` 0) are dropped; with
none left the request runs the unsteered path, so `alpha` 0 gives exactly
the unsteered tokens (cpu-tested, docs/EVALUATION.md).

## Responses

- `encode`: `sae` (site, layer, width, l0, d_sae, l0_value from the release
  config, hook, folder), `token_ids` (every token, BOS included), `tokens`
  `[{index, id, text, l0, features: [{id, act}]}]` (features largest first,
  ties to the lower id), `l0_mean`, `usage`.
- `reconstruct`: `sae`, `token_ids`, `tokens` `[{index, id, text, l0, norm,
  error_norm}]`, `fvu` (sum of squared errors over the sum of squared
  deviations from the counted tokens' mean), `l0_mean`, `counted_tokens`,
  `usage`.
- `generate`: `text` (special tokens left out), `token_ids`,
  `finish_reason` (`stop` or `length`), `steer` (as applied, with defaults
  filled in), `usage` (`input_tokens`, `output_tokens`).
- `list`: `base` `{id, layers, hidden_size, max_context}`, `sites`, `saes`
  (as `sae` above plus `loaded`).
- `tokenize`: `prompt` (the rendered text), `token_ids`, `tokens`
  `[{index, id, text}]`, `usage`.

Numbers: activations are written with the shortest spelling of their
float32 value, metrics with 6 significant digits, NaN as `null`.

## Errors

Request errors are `std::invalid_argument`, which gufo answers with HTTP 400
`invalid_request`; the message is `<code>: <reason>`:

| code | when |
| --- | --- |
| `bad_request` | the body is not an object, or has a member its op does not take |
| `bad_op` | `op` missing or unknown |
| `bad_field` | `model` not a string, a flag not a boolean |
| `bad_input` | not exactly one of `messages` and `text`; `add_generation_prompt` with `text` |
| `bad_messages` | message shape, roles, order, image parts |
| `bad_site`, `bad_width`, `bad_l0`, `bad_layer`, `bad_top_k`, `bad_max_tokens`, `bad_temperature` | the member's value |
| `bad_steer` | a steer entry's shape, a feature outside its SAE, or an `alpha` so large that a layer's summed vector leaves the float32 range (the contract bounds `alpha` only by finiteness; the provider refuses such a vector before either engine runs) |
| `unsupported_site` | a site other than `resid_post` |
| `sae_not_found` | no such SAE folder under `--sae-dir` (op `list` shows the installed ones) |
| `too_long` | the prompt exceeds the context (`--context`, at most the model's) or leaves no room to generate |

Other failures are server errors (HTTP 500 `decision_failed`), among them
`not_implemented: ...` for `encode`, `reconstruct` and `generate` when no
engine could open the model. With `--engine auto` (the default) the CPU
reference is used until the HIP executor passes the GPU gates of
docs/HARDWARE.md (auto does not query the HIP runtime meanwhile); it refuses
models above 2 B parameters (the 27B then answers `not_implemented: the CPU
reference holds float32 weights and takes at most 2000M parameters; this
model has 27009M; run it with the HIP engine on a gfx1151 GPU (--engine
hip) [--engine auto does not pick the HIP executor until it passes the GPU
gates of docs/HARDWARE.md; --engine hip runs it]`). `--engine cpu` or
`--engine hip` that cannot open the model fails the load instead. `list` and
`tokenize` work for every model. The HIP executor has not run yet
(docs/HARDWARE.md).
