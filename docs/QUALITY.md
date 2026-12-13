# Qualification evidence

What was measured, on what, and what was not. Pins, environment and the
full claim list with evidence labels are in [STATUS.md](STATUS.md); gate
definitions in [EVALUATION.md](EVALUATION.md); GPU commands in
[HARDWARE.md](HARDWARE.md).

## On the GPU (gfx1151, 2026-12-13)

The shipped engine is the HIP executor. Every row ran on the build host's
gfx1151 device through its GPU job kit; the last column is the kit output
directory (a scrubbed copy is under `docs/evidence/gpu/`). Label: measured.

Speed note: the 270M G1 job and the two 27B jobs `gs-gpu-27b-all` and
`gs-gpu-27b-fp32` ran while a CPU-only job shared the host (the kit marks
this with an `overlap` file), so their load times and speed figures (4.3
tokens/s generate, 112-133 tokens/s encode) are not clean; parity is
unaffected. The cosine gate at 270M was revised after its first run, and the
27B reference was switched from BF16 to FP32 after the BF16 comparison missed
one FVU gate; both changes and the numbers are stated below.

| Gate | Result | Kit output directory |
| --- | --- | --- |
| G0 kernels against double-precision host formulas | 108/108 checks pass | `gs-gpu-270m-g0-20261212T235909Z` |
| T3 residual cosine, HIP vs the CPU reference, 270M, 17 prompts (12 to 5,306 tokens), all 18 layers | prompts of at most 512 tokens: min 0.999986 (gate 0.995); all prompts: 0.030% of 101,268 token-layers under 0.995 (gate 0.05%), min 0.981 (gate 0.95). The first gate, 0.995 at every token-layer, failed at one token-layer of the 5,306-token prompt; the CPU reference with exactly the executor's binary16 roundings fails it too (min 0.975; `gemmascope.precision_270m`, docs/EVALUATION.md T3) | `gs-gpu-270m-g1e2e-20261213T004828Z` (first), `gs-gpu-270m-g1e2e-20261213T014044Z` |
| T3 SAE features at layer 12, 270M | top-16 Jaccard mean 0.993 (16k medium) and 0.992 (small), gate 0.95; per-prompt FVU difference max 8.6e-5 and 3.4e-4, gate 0.01 | `gs-gpu-270m-g1e2e-20261213T014044Z` |
| Greedy generation, 270M | 4/4 continuations (32 tokens) equal to the CPU engine's | same |
| Steering on the device, 270M (G4) | alpha 0 bit-identical; layers below the steered one unchanged; the tap moves by alpha * W_dec within 3.8e-4; mixed `apply_to` plans as specified; steered greedy tokens equal to the CPU engine's (2/2) | same |
| Activation-overflow rerun | forced overflow reruns in 16-row chunks, bit-identical to a 16-row engine | same |
| End to end, 270M, installed module | `gufo decide` and `gufo serve decision` with `--engine hip` and with the default engine; 8/8 valid requests answered (HTTP 200), the invalid one refused (HTTP 400); generate answers equal to the CPU engine's 0.1.0 smoke | same (`e2e/`) |

27B (the four prompts of `tests/fixtures/prompts_27b_short.jsonl`, 85
tokens; layers 16/31/40/53; 16k small and medium SAEs):

| Gate | Result | Kit output directory |
| --- | --- | --- |
| T4 against the FP32 capture (the reference since 2026-12-13, docs/EVALUATION.md T4) | residual cosine min 0.99999976 (gate 0.995); top-16 Jaccard means 0.9985 to 1.0 (gate 0.95); per-prompt FVU difference at most 9.97e-5 (gate 0.01): passed | `gs-gpu-27b-fp32-20261213T035251Z` (`parity-fp32/`) |
| T4 against the BF16 capture (the design's reference) | cosine min 0.99973, Jaccard 0.967 to 0.988, FVU difference at most 0.0024 for seven SAEs and 0.0153 for layer 31 16k medium (gate 0.01): failed on that SAE. The BF16 capture differs from the FP32 capture by the same 0.0153 there (`docs/evidence/cpu/ref-27b-capture-fp32-20261213T032246Z/compare_bf16_fp32.json`) | `gs-gpu-27b-all-20261213T022925Z` (`parity/`) |
| Greedy generation | 8/8 tokens equal to the BF16 capture's on 4/4 prompts; 32 tokens through `gufo serve decision`: "The sky is blue because of a phenomenon called **Rayleigh scattering**. ..." | `gs-gpu-27b-all-20261213T022925Z` |
| Steering on the device, 27B (G4) | alpha 0 bit-identical; layer 30 unchanged by a layer-31 add; the layer-31 tap moves by alpha * W_dec within 1.08e-6; a zero generated-row plan keeps the greedy tokens; at alpha 20,350 along feature 7 the 16 greedy tokens all change | `gs-gpu-27b-g4-20261213T050820Z` |
| Load and requests through `gufo serve decision --engine hip` | 6/6 HTTP 200 at 8,192 positions, including a 3,601-token encode past the 1,024-token window (no reference for that one); 7/7 at 16,384 positions, encodes up to 5,930 tokens | `gs-gpu-27b-all-20261213T022925Z` (`serve-load/`), `gs-gpu-27b-fp32-20261213T035251Z` (`serve-perf/`) |

Memory and speed on the device (no gate; docs/STATUS.md has every figure):

| Tier | Device memory (GTT) | Speed | Kit output directory |
| --- | --- | --- | --- |
| 270M | 1.05 GB peak in the end-to-end run | encode of 16 tokens 35.6 ms; generate of 32 tokens 141 ms with the prefill | `gs-gpu-270m-g1e2e-20261213T014044Z` |
| 27B | 56.49 GB at 8,192 positions, 57.16 GB at 16,384 (plan +1.7% at both) | `encode` at layer 31 (prefill plus the host SAE encode) 112 to 133 tokens/s from 424 to 5,930 tokens; generate of 64 tokens 4.3 tokens/s with the 15-token prefill; load 617 s to 1,278 s, bound by reading 54 GB from a network weight library | `gs-gpu-27b-all-20261213T022925Z`, `gs-gpu-27b-fp32-20261213T035251Z` |

## On the CPU (the reference, 0.1.0, 2026-12-10)

Everything in this section ran on the CPU of the build host (no GPU device
visible). These rows are the CPU reference, the oracle the HIP executor is
held to.

| Gate | Result | Label |
| --- | --- | --- |
| T0: SAE library vs numpy (synthetic SAE and affine transcoder) | identical active sets, activations and x_hat within 1e-5 | cpu-tested |
| T1 front end: template and token ids vs transformers on 64 frozen prompts | 64/64 equal | cpu-tested |
| T1 SAE library on the captured layer-12 residuals (15,331 tokens, both SAEs) | bit-identical activations, top-16 Jaccard 1.0 on every token | cpu-tested |
| Forward, no weights: CPU reference vs transformers FP32 on a seeded random tiny Gemma 3 (GQA, query width != hidden, window crossed, linear RoPE, BF16 on disk) | residuals of every layer and logits within 3.1e-7 relative, argmax 20/20 rows, 12/12 greedy tokens, steered residuals within 1.9e-7, steered greedy equal. Both greedy sequences are constant (12 x token 195, the last prompt token; steered 12 x token 77, the steer token), so the greedy rows are a weak check; the residuals and logits are the evidence here | cpu-tested |
| Forward, T1: CPU reference vs the 270M transformers FP32 capture, every token of 64 prompts (15 to 5,306 tokens; five cross the 512-token window), all 18 layers | min per-token residual cosine 0.99999993 at layer 12 and 0.99999949 at worst (layer 17); 0 of 15,331 tokens below 0.999 at any layer; max relative error 7.2e-4 at layer 12, 2.2e-3 at layer 17 | cpu-tested |
| T1 SAE on our layer-12 residuals vs the reference features | top-16 Jaccard mean 0.999985 (medium; min 0.88 on 2 tokens) and 1.0 (small); per-prompt FVU within 5.4e-6, mean L0 within 1.4e-5 relative; 1 token per SAE with another active set outside the near-threshold ids | cpu-tested |
| Logits | argmax equal on 1,190/1,190 rows of the 55 prompts of at most 64 tokens (a gate since the 0.1.0 review) | cpu-tested |
| Greedy generation | 11/11 continuations (up to 32 tokens) equal transformers `generate` token for token (a gate since the 0.1.0 review) | cpu-tested |
| Steering identity | alpha 0 gives exactly the unsteered greedy tokens (contract, apply_to all and generated; and a zero vector through the engine, which drops it as the HIP engine does); on the tiny model an explicit zero add in the reference (not dropped) gives bit-identical residuals, logits and tokens | cpu-tested |
| Steering with both apply_to kinds at one layer (tiny model, since the second 0.1.0 review) | prompt-row taps bit-identical to the `all` vector alone; the engine's greedy tokens equal the reference's with one rounded add per generated row, and with none for a pair cancelling on generated rows (`all` 2^30, `generated` -2^30), where two float32 adds give other tokens | cpu-tested |
| Steering delta | alpha x W_dec[161] at layer 12 moves the layer-12 tap by the vector within 2.4e-5 (alpha 100) and 2.7e-7 (alpha 2000) relative on every token; layer 11 bit-identical, layer 13 changed | cpu-tested |
| Steered generate through the contract | alpha 2000 x W_dec[161] at layer 12: the contract's 24 tokens equal the engine's with the vector built in the test, and differ from unsteered | cpu-tested (since the 0.1.0 review) |
| Host side of the HIP executor: weight map against the 270M file and the 27B's 12 shard headers, memory plan, layer pattern, steering validation | all checks pass (808 27B decoder tensors located; 55.52 GB device plan at 8,192 positions) | cpu-tested (header reads only) |
| End to end through gufo (installed 0.1.0 module, deployed gufo 0.41.0, CPU, no GPU device; `--engine cpu` and the default `auto`) | `gufo decide --jsonl`: 8 valid requests answered, the 9th refused (`sae_not_found`, exit 2); `gufo serve decision`: HTTP 200 on the 8 with bodies equal to `gufo decide`'s apart from the `model` field the server adds, HTTP 400 on the 9th; `gemmascope-sae: available`; decide output identical for `cpu` and `auto` and to the 0.0.2 run | cpu-tested (`docs/evidence/smoke_270m_0.1.0/`; 0.0.2 run: `docs/evidence/smoke_270m/`) |

Speed is not a goal of the CPU reference: the 64-prompt pass took 56 s of
forward time on 12 threads (5,306 tokens: 14 s), plus 50 s to read the BF16
checkpoint from NFS into float32; peak RSS 3.2 GB (measured,
`docs/evidence/forward_270m.log`).

The match is a fidelity result against transformers FP32, the same oracle
the frozen captures come from. It says the reference implements Gemma 3 as
transformers does, including its float32 RoPE angles; it says nothing about
GPU kernels (T3), the 27B (T4) or what any SAE feature means. The
T1 gates were rechecked at 0.1.0, after the reference moved onto the shared
weight map: `forward_270m`, `model_270m` and `e2e_270m` pass
(`docs/evidence/ctest_cpu_0.1.0.log`). After the 0.1.0 review the argmax and
greedy rows became gates and the steered-generate row was added; all pass
(`docs/evidence/ctest_cpu_0.1.0_review.log`). The numbers above were first
printed by the 0.0.2 run. A rerun at 0.1.0 after the review (497d0a5)
wrote the JSON reports again, and every gated number equals the 0.0.2
report (`docs/evidence/forward_270m_0.1.0.json`,
`docs/evidence/e2e_270m_0.1.0.json`). The end-to-end smoke was also
repeated with the installed 0.1.0 module (docs/STATUS.md, "End to end rerun
at 0.1.0"). At 8bd1303 the HIP package's checks were rerun: a fresh build of
every target, the HIP target included; all 14 CPU tests; and the SDK
install. All pass (`docs/evidence/hip_rerun_0.1.0/`; docs/STATUS.md, "HIP
package acceptance rerun at 0.1.0"). After the second review the CPU
engine applies steering through the HIP engine's `SteerByLayer`. The config
test now reads the official 27B `config.json`, and the tiny model gained the
mixed-plan steering rows. A fresh build and all 14 CPU tests pass again
(`docs/evidence/review2_0.1.0/`; docs/STATUS.md, "Fixed after the second
0.1.0 review").
