# Gemma 3 text decoder: semantics the CPU reference implements

Every row below was read in the transformers source the T1 captures ran
(transformers 5.17.0 in the parity run's CPU environment,
`/var/tmp/extension-tests/venv/python/lib/python3.13/site-packages/transformers/`
on the build host) and checked against the checkpoint's own `config.json`.
Nothing here is from memory. Line numbers refer to these files:

| File | sha256 |
| --- | --- |
| `models/gemma3/modeling_gemma3.py` | `db8fa09902358b1c209d01af6727ee1b223928c5fea163946360573ca16696c7` |
| `models/gemma3/configuration_gemma3.py` | `0d8ae326766161f38d211397d70ba422ce77a0dc69db85c2338f8c5d4260d993` |
| `modeling_rope_utils.py` | `fd7407b2dc3e16de2507e8619906ff9f84fdda65d49c67a41db4974fd6982a47` |
| `masking_utils.py` | `50a737f63d8c778a5597fa34ac139049af921f44958205e3e1c29fe2bae77254` |
| `activations.py` | `5b20c0a3625edc0001a98f09ce3c6b5baa1100e1d7ad8dee649e4d45c8468665` |

Checkpoints: google/gemma-3-270m-it @ `ac82b4e8` (`config.json`, read) and
google/gemma-3-27b-it @ `005ad340` (`config.json` and
`model.safetensors.index.json`, read; no weight of it was loaded).
Code: `src/reference.cpp` (the forward), `src/config.cpp` (the config
reader). Evidence that the code matches: `gemmascope.reference_tiny`
(cpu-tested against a transformers capture of a random tiny Gemma 3) and
`gemmascope.forward_270m` (cpu-tested against the 270M T1 captures); see
docs/STATUS.md.

## Semantics

| Semantic | Gemma 3 (transformers 5.17.0) | Source | 270M / 27B config | Reference (`src/reference.cpp`) |
| --- | --- | --- | --- | --- |
| Embedding scale | Rows of `embed_tokens` times `hidden_size ** 0.5`, the scale held as a float32 tensor and cast to the weight dtype before the multiply ("Gemma3 downcasts the below to bfloat16"). In FP32 the product is float32. | `modeling_gemma3.py:106-117` (`Gemma3TextScaledWordEmbedding.forward`: `super().forward(input_ids) * self.embed_scale.to(self.weight.dtype)`), `:494-497` | hidden 640 / 5376 | `row[i] * float(sqrt(hidden))` in float |
| Layer types | `layer_types` from the file; if absent, layer `i` is `sliding_attention` unless `(i + 1) % sliding_window_pattern == 0` (pattern default 6) | `configuration_gemma3.py:108-115` | 270M lists 18 types (layers 5, 11, 17 full); the 27B file has no list, pattern default 6 (layers 5, 11, ..., 59 full) | `src/config.cpp` (`layer_types`, else the pattern) |
| Sliding window | A sliding layer's query at position q sees keys `q - window < k <= q` (the last `window` positions, itself included); full layers are causal | `masking_utils.py:77-81` (`kv_idx <= q_idx`), `:93-102` (`kv_idx > q_idx - sliding_window`), `:135-139`; per layer type `modeling_gemma3.py:552-555, 563-567`; window per layer `:335` | 512 / 1024 | `lo = pos + 1 - window` when `pos + 1 > window` |
| RoPE bases | Full layers: `rope_theta` (default 1e6) with `rope_scaling`; sliding layers: `rope_local_base_freq` (default 1e4), never scaled | `configuration_gemma3.py:102, 136-163` (`rope_scaling` updates `full_attention` only, `:146-147`) | 270M: 1e6 / 1e4, no scaling; 27B: 1e6 with `{"rope_type": "linear", "factor": 8.0}` / 1e4 | `rope_full`, `rope_sliding` in `src/config.cpp` |
| RoPE frequencies | `inv_freq = 1 / (base ** (arange(0, dim, 2) / dim))` in float32; linear scaling divides `inv_freq` by `factor` | `modeling_gemma3.py:198-204`; `modeling_rope_utils.py:184-189` | head_dim 256 / 128 | `InverseFrequencies`, float32 |
| RoPE application | Angle `inv_freq @ position` in float32, `emb = cat(freqs, freqs)`, `cos`/`sin` times `attention_scaling` (1.0 for default and linear); `q * cos + rotate_half(q) * sin`, `rotate_half = cat(-x2, x1)` (NEOX halves) | `modeling_gemma3.py:208-225, 228-232, 236-258`; scaling 1.0 at `:201` and `modeling_rope_utils.py:181` | | `Rotate`: float32 angle, cos/sin in double rounded to float |
| Attention scale | `query_pre_attn_scalar ** -0.5`, not `head_dim ** -0.5` | `modeling_gemma3.py:318`, used at `:290` | 256 / 168 (head_dim 128) | `TextConfig::AttentionScale()` |
| Grouped K/V | `num_attention_heads / num_key_value_heads` query heads share a K/V head (`repeat_kv`) | `modeling_gemma3.py:261-270, 317` | 4 / 1 heads; 32 / 16 | `kvh = h / group` |
| Projections | `q_proj`, `k_proj`, `v_proj`, `o_proj`, `nn.Linear`, bias `attention_bias` (false) | `modeling_gemma3.py:322-333`, default `configuration_gemma3.py:94` | false | bias refused by `src/config.cpp` |
| q/k norm | `Gemma3RMSNorm(head_dim)` on every query and key head, after the projection and before RoPE; **no V norm** | `modeling_gemma3.py:338-339, 356-360` | | `RmsNorm(head, q_norm / k_norm)`, then `Rotate` |
| RMSNorm | `x * rsqrt(mean(x^2) + eps)` in float32, then times `(1 + weight)` (weights stored zero-centred) | `modeling_gemma3.py:136-150` (`(1.0 + self.weight.float())` at `:149`), zero init `:140` | eps 1e-6 | weights loaded as `1.0f + w` (float32), norm in double |
| Four norms per layer | `input_layernorm` -> attention -> `post_attention_layernorm` -> residual add; `pre_feedforward_layernorm` -> MLP -> `post_feedforward_layernorm` -> residual add | `modeling_gemma3.py:394-397, 408-429` | | same order |
| Activation | MLP `down(act(gate(x)) * up(x))`, `act = gelu_pytorch_tanh` = `gelu(x, approximate="tanh")` | `modeling_gemma3.py:120-133`; `activations.py:45, 330` | `gelu_pytorch_tanh` | `GeluTanh` in double; other activations refused by `src/config.cpp` |
| Softcapping | None. `Gemma3Attention.forward` passes no `softcap` to the attention function (so `attn_logit_softcapping` is ignored even if set); the final logits are capped only when `final_logit_softcapping` is not None | `modeling_gemma3.py:369-379` (no softcap argument), `:292-295` (unused branch), `:644-647`; defaults None `configuration_gemma3.py:99-100` | null / absent (default None) | no cap; a non-null value is refused by `src/config.cpp` |
| Experts | None: `Gemma3MLP` is one dense gated MLP; the decoder layer has no router | `modeling_gemma3.py:120-133, 386-397` | | dense only (gemma4's `Experts` dropped) |
| Layer output scale | None: the block returns `residual + post_feedforward_layernorm(mlp(...))` with no scale | `modeling_gemma3.py:423-429` | | no scale (gemma4's `output_scale` dropped) |
| Final norm and head | `model.norm` (Gemma3RMSNorm), then `lm_head`, tied to `embed_tokens` (`_tied_weights_keys`); `tie_word_embeddings` default true | `modeling_gemma3.py:573, 583, 643`; `configuration_gemma3.py:92` | tied; no `lm_head.weight` in either checkpoint (read: 270M header, 27B index) | `Head()` = embedding unless untied |
| Residual hook | `model.layers.N` returns the post-MLP residual; the capture's forward hook and Gemma Scope 2's `hf_hook_point_in` `model.layers.N.output` read exactly this tensor | `modeling_gemma3.py:427-429`; `tools/reference/capture_270m.py` hook; SAE `config.json` | | taps copy `x` after the layer's residual add and any steering add |
| Weight names | `model.` (Gemma3ForCausalLM: 270M, 1B) or `language_model.model.` (Gemma3ForConditionalGeneration: 27B) | 270M safetensors header and 27B `model.safetensors.index.json` (read 2026-12-10: 1247 entries, e.g. `language_model.model.layers.0.self_attn.q_norm.weight`) | | `TextConfig::WeightPrefix()` |

## Precision choices of the reference

- Every matrix product, norm, softmax and attention sum accumulates in double
  and rounds once to float32, as gemma4's `reference.cpp` does. Residual adds
  are float32 adds, as in transformers' FP32 run.
- RoPE angles are float32 products (`inv_freq * position`), as transformers
  computes them; at position 5,000 a float32 angle differs from the exact one
  by up to about 3e-4 rad, and matching it keeps the reference comparable
  with the captures. The rotation itself runs in double.
- Weights are the checkpoint's BF16 values widened to float32 (exact), the
  same values transformers uses with `dtype=torch.float32`.
- Each row's reductions run in a fixed order whatever the batch, chunking or
  thread count (`-ffp-contract=off`; four-row blocking keeps four separate
  sums), so chunked prefill and one-token decode agree bit for bit with a
  single call (`gemmascope.reference_tiny`).
- Full K/V for every position is kept (no ring buffer for sliding layers);
  the window is applied by the mask. The reference only suits the test tiers:
  it holds float32 weights and refuses models above 2 B parameters before
  reading anything, so the 27B is never loaded on the CPU.

## Precision choices of the HIP executor (written, not run)

The executor (`src/hip/`, docs/HARDWARE.md) implements the same semantics
with the gemma4 extension's precision:

- Weights are BF16 rewritten as binary16 on the device (exact for
  magnitudes from 2^-17 to 65504; smaller values lose bits; a value past
  65504 fails the load). RMSNorm weights are float32 `1 + w`.
- Residual stream, norms, softmax and accumulations are float32 (not
  double). Projections of up to 16 rows read FP32 activations; wider
  prefill projections narrow the activations to binary16 (an overflow
  reruns the prompt in 16-row chunks). K and V are cached in binary16.
- The embedding scale is `float(sqrt(hidden))`, as the FP32 reference;
  RoPE angles are float32 products of the same host-built `inv_freq` table
  (`RopeInverseFrequencies`), with full-accuracy OCML `cos`/`sin`.
- Sliding layers keep a ring of `window + 512` slots rounded to 256; the
  window rule is the reference's (`lo = pos + 1 - window`).
- Attention scores are scaled by `query_pre_attn_scalar ** -0.5` before an
  online FP32 softmax (no softcap).

Gates for the difference from the reference are T3 of docs/EVALUATION.md
(`gemmascope.hip_parity_270m`), not yet run.

## Not covered

Image tokens (Gemma3ForConditionalGeneration's vision tower, bidirectional
image blocks: `modeling_gemma3.py:698-760`) and
`use_bidirectional_attention` (refused by `src/config.cpp`) are not
implemented: the extension reads text prompts only.
