# Status

## GPU qualification on gfx1151 (2026-12-13)

The HIP executor ran on the device for the first time on 2026-12-13. Host:
the build host (AMD Strix Halo, gfx1151, unified memory), Linux 7.4.0-rc6,
gufo 0.41.0 (`06aea4c`). Every device job went through the host's GPU job
kit, one device job at a time; each claim below names the kit output
directory, and a scrubbed copy of what that job wrote is under
`docs/evidence/gpu/<kit output directory>/` (CPU runs under
`docs/evidence/cpu/`). Label: **measured** unless a row says otherwise. The
head under test is the commit whose tree was staged and built for the job
(`staged-head.txt` in each directory).

No CPU provider ships (night ruling of 2026-12-13): `--engine auto` and
`--engine hip` both run the HIP executor and fail the load without a
gfx1151 device; the CPU reference is a test target (`--engine cpu` is
accepted for the tests only and is not in the manifest help). The sections
after this one describe 0.1.0 as reviewed on 2026-12-10, when `auto` still
ran the CPU reference.

### 270M tier (test tier)

| Item | Result | Head | Kit output directory |
| --- | --- | --- | --- |
| G0 kernels, `gemmascope.hip_ops` | passed, 108 checks in 16.8 s: norms and adds within 1.3e-7 relative, GeGLU 4.2e-7, embedding gather exact, QkvPost and attention at head_dim 128 (27B shapes, window 1024 over a wrapped 1536-slot ring, and full causal) and 256 (270M shapes) within 5.4e-5, GEMV within 1.3e-7 and binary16 GEMM within 8.8e-6 of the host, overflow counters exact | `b6f18f9` | `gs-gpu-270m-g0-20261212T235909Z` |
| G1, first run, `gemmascope.hip_parity_270m` | every check passed except the design cosine gate: min 0.981 at one token-layer of the 5,306-token prompt (layer 7, token 4427) against 0.995; the 16 short prompts min 0.999986 | `b6f18f9` | `gs-gpu-270m-g1e2e-20261213T004828Z` |
| Binary16 precision study, `gemmascope.precision_270m` (CPU) | the CPU reference with the executor's binary16 roundings, against float32, on the same 17 prompts (101,268 token-layers): matrices alone min cosine 0.999999998; K/V cache alone 0.990 (5 token-layers under 0.995); prefill activations alone 0.996 (0); all three 0.975 (11 under 0.995, 4 under 0.99), all on the 5,306-token prompt. The design gate cannot hold for binary16 caches and activations on that prompt; the gate was revised (docs/EVALUATION.md, T3) before the second run | `80c8d74` | cpu-tested; `docs/evidence/cpu/precision_270m_80c8d74/` |
| G1, revised gate | passed. Prompts of at most 512 tokens: min cosine 0.999986 (gate 0.995). All prompts: 30 of 101,268 token-layers under 0.995 = 0.030% (gate 0.05%), 4 under 0.99, min 0.981 (gate 0.95). Layer-12 SAEs: top-16 Jaccard mean 0.993 (16k medium) and 0.992 (16k small) (gate 0.95), per-prompt FVU difference max 8.6e-5 and 3.4e-4 (gate 0.01). The longest prompt through a 16-row-prefill engine (FP32 projection inputs, binary16 matrices and K/V): min 0.991, 5 under 0.995, worst at layer 7 token 3656, where the CPU emulation of binary16 matrices and K/V also has its second-lowest value (0.9915). Greedy continuations equal to the CPU engine's on 4/4 prompts (32 tokens). Steering: an all-zero plan gives bit-identical taps; layers below 12 unchanged; the layer-12 tap moves by alpha * W_dec within 3.8e-4 relative; with both `apply_to` kinds at one layer the prompt taps are bit-identical to the `all` vector alone; mixed and cancelling plans give the CPU engine's greedy tokens (2/2). Activation-overflow guard: a wide forward with layer 0's pre-FFN norm at 1e5 throws `ActivationOverflow`; the engine reruns the prompt in 16-row chunks, bit-identical to a 16-row engine, and generates the same tokens. 90.6 s | `ec8194d` | `gs-gpu-270m-g1e2e-20261213T014044Z` (`g1/`) |
| End to end through gufo (evidence b) | the installed module (`gufo extension install` of the staged tree into a fresh store, sha256 c4b4c4ee7a61) on the deployed gufo 0.41.0: `gemmascope-sae: available`; `gufo decide --engine hip --jsonl` over `tools/smoke/requests_270m.jsonl` answered 8 requests and refused the 9th (`sae_not_found`, exit 2, as designed); `gufo serve decision --engine hip`: HTTP 200 on the 8 with bodies equal to `gufo decide`'s apart from the `model` field, HTTP 400 on the 9th. `gufo decide` with no `--engine` gave the same answers to the 5 requests it was sent (the default runs HIP). Against the CPU engine's 0.1.0 smoke: the 4 `generate` answers (2 steered) are equal token for token; `encode` and `reconstruct` give the same feature ids on 15/15 tokens, activations within 0.14% relative, FVU 0.0423854 against 0.0423882 | `ec8194d` | `gs-gpu-270m-g1e2e-20261213T014044Z` (`e2e/`) |
| Memory and speed (evidence c) | GTT peak 1.05 GB during the end-to-end run (plan: 0.54 GB weights, 0.04 GB caches, 0.02 GB scratch); 1.39 GB peak over the G1 job. Per request after the load (`decide.stderr`): encode of 16 tokens 35.6 ms, reconstruct 99.8 ms (the SAE runs on the host), generate of 32 tokens 141 ms including the prefill (about 227 tokens/s), 24 tokens 105 ms. The G1 job overlapped a CPU job on the host, so its 90.6 s is not a clean speed figure | `ec8194d` | `gs-gpu-270m-g1e2e-20261213T014044Z` |

### 27B tier

T4 runs on the four prompts of `tests/fixtures/prompts_27b_short.jsonl`
(15, 16, 24 and 30 tokens; 85 in all) at layers 16/31/40/53 with the 16k
small and medium SAEs of those layers.

| Item | Result | Head | Kit output directory |
| --- | --- | --- | --- |
| BF16 reference capture (CPU lane, no GPU) | `capture_27b.py` (transformers 5.17.0, `Gemma3ForConditionalGeneration` in BF16, eager attention): rc 0 in 1,004 s (load 146.6 s; forward 809.4 s, of which the first prefill, 759 s, read the weights from the network weight library); peak RSS 59.1 GB; masked ids {0, 1, 2, 106}; greedy 8 tokens per prompt ("The sky is blue because of a phenomenon", "The capital of France is **Paris**.", ...). Largest |residual| at the captured layers 872,448 (layer 53; 219,136 at layer 16), on the BOS row, far past binary16's 65,504: the HIP residual stream is FP32 | `b6f18f9` | `gs-gpu-27b-capture-20261213T011459Z` (with its `captures.json`) |
| G2 load and requests through gufo (evidence b) | the installed module (sha256 c4b4c4ee7a61, from `ec8194d`) under `gufo serve decision --engine hip --context 8192`: healthy after 616.7 s, reading 54 GB from the network weight library. GTT 56.49 GB after the load against the plan's 55.52 GB (+1.75%, gate 2%); no weight left the binary16 range (the load would have failed). Six requests, all HTTP 200: `list` (62 layers, the resid_post SAEs); `tokenize`; `encode` at layer 31 (16k small, 16 tokens) in 7.2 s and `reconstruct` (16k medium, FVU 0.0750, mean L0 40.4) in 6.8 s, each including the first read of its SAE (0.7 GB) from the library; `encode` of 3,601 tokens at layer 31 (16k medium, mean L0 49.4) in 75.7 s, past the 1,024-token window, with no K/V overflow (it would have failed the request); `generate` of 32 tokens in 9.0 s including the 15-token prefill: "The sky is blue because of a phenomenon called **Rayleigh scattering**. Here's a breakdown of how it works: * **Sunlight is made of", whose first 8 tokens are the BF16 capture's. Serve RSS 1.5 GB with two SAEs read. Whether the 3,601-token prefill reran in 16-row chunks was not recorded (the stderr line for it came later, `231d7bf`) | `ec8194d` (module), `2e9e7ca` (tree) | `gs-gpu-27b-all-20261213T022925Z` (`serve-load/`) |
| G3 against the BF16 capture | 36 of 37 checks pass, one fails. Engine upload 490 s. Residual cosine min 0.99973 (sky, layer 53, token 6; gate 0.995). Top-16 Jaccard means 0.967 to 0.988 (gate 0.95). FVU difference at most 0.0024 for seven SAEs; **0.0153 for layer 31 16k medium (gate 0.01): failed**, with the HIP FVU lower than the capture's on all four prompts (0.0677/0.0750/0.1243/0.1486 against 0.0816/0.0903/0.1356/0.1600). Greedy 8/8 tokens equal to the capture's on 4/4 prompts. Largest HIP |residual| 889,013. Prefill of the 85 tokens 2.36 s. GTT peak 56.38 GB | `2e9e7ca` | `gs-gpu-27b-all-20261213T022925Z` (`parity/`) |
| FP32 reference capture (CPU, reference lock, MemoryMax 16G, no GPU) | `capture_27b.py --precision fp32-stream` (`Gemma3ForCausalLM` from the text config, each decoder layer read from the shards in FP32 before it runs; checked on the 270M against a full FP32 load: every layer and the logits within 6.6e-6 relative per row, argmax 85/85): rc 0 in 1,782 s, of which the one batched prefill took 1,618 s reading the 54 GB of shards from the library (about 33 MB/s); peak RSS 16.4 GB including mapped shard pages; residuals and logits float32 | `b861216` | `docs/evidence/cpu/ref-27b-capture-fp32-20261213T032246Z/` (not a kit job) |
| BF16 capture against the FP32 capture (CPU) | the measures of G3, with the FP32 capture in the HIP executor's place: residual cosine min 0.99973 at the same token (sky, layer 53, token 6); Jaccard means 0.966 to 0.988; FVU difference 0.0153 for layer 31 16k medium and at most 0.0023 for the others; argmax equal on 83 of 85 rows. The BF16 capture differs from FP32 exactly where it differs from the HIP executor: its FVU on that SAE is the outlier, not the executor's. A BF16 load also rounds the embedding scale sqrt(5376) = 73.32 to 73.5 (transformers' own choice, modeling_gemma3.py) | `b861216` | `docs/evidence/cpu/ref-27b-capture-fp32-20261213T032246Z/compare_bf16_fp32.json` |
| G3 against the FP32 capture (evidence a) | passed, 37 of 37 checks. Residual cosine min 0.99999976 (system_brief, layer 53, token 21; gate 0.995). Top-16 Jaccard means 0.9985 to 1.0 (gate 0.95). Per-prompt FVU difference at most 9.97e-5 (gate 0.01); layer 31 16k medium 3.8e-5. Largest HIP |residual| 889,013. Prefill of the 85 tokens 1.47 s. Engine upload 1,193 s (the weights read from the library with the page cache cold). GTT peak 56.38 GB. No activation-overflow rerun (no stderr line). The FP32 capture has no greedy tokens; the BF16 run above has them (8/8 on 4/4) | `b861216` (tree; test binary of `231d7bf`, which differs only outside `src/` and `tests/`) | `gs-gpu-27b-fp32-20261213T035251Z` (`parity-fp32/`) |
| G5 speed and memory (evidence c), G4 through gufo | the installed module (sha256 7b3fdfd86e34, from `231d7bf`) under `gufo serve decision --engine hip --context 16384`: healthy after 1,278 s (the 54 GB read from the library with the page cache cold, about 42 MB/s). GTT 57.16 GB after the load against the plan's 56.19 GB at 16,384 positions (+1.72%); peak 57.18 GB; serve RSS 1.07 GB with one SAE read. Seven requests, all HTTP 200, page cache warm. `encode` at layer 31 (16k small), device prefill plus the SAE encode on the host: 424 tokens in 3.80 s (including the first read of the SAE), 1,695 tokens in 12.75 s, 5,930 tokens in 48.95 s, that is 112, 133 and 121 tokens/s; no activation-overflow rerun (no stderr line) and no K/V overflow up to 5,930 tokens. `generate` of 64 tokens from the 15-token sky prompt in 14.94 s including the prefill (4.3 tokens/s). Steering (G4, greedy tokens only): `alpha` 0 at layer 31 gives the unsteered 64 tokens (14.97 s); `alpha` 500 along feature 7, `apply_to` all (16.28 s) and generated (17.54 s), also gives the unsteered 64 tokens: the layer-31 rows have norms of about 15,000 to 52,000, so that vector is small (the next row). The load run's 3,601-token encode took 75.7 s while CPU jobs of 42 GiB ran beside it; the SAE encode runs on the host, so that figure is not clean | `231d7bf` (module), `b861216` (tree) | `gs-gpu-27b-fp32-20261213T035251Z` (`serve-perf/`) |
| G4 steering on the 27B and G3 rerun | passed, 42 of 42 checks (the 37 above, the layer-31 SAE read, and four steering checks). Steering on the sky prompt along feature 7 of the layer-31 16k small SAE (its decoder row has norm 1.0; the median layer-31 row norm after BOS is 40,700): an all-zero plan gives bit-identical taps at layers 30 and 31; a layer-31 add leaves layer 30 bit-identical and moves the layer-31 tap by the added vector within 1.08e-6 relative (gate 1e-3); a zero generated-row plan keeps the 16 greedy tokens. Reported: with alpha 20,350 (half the median row norm) the 16 greedy tokens all change, from "The sky is blue because of a phenomenon called **Rayleigh scattering**. Here'" to " `$$$$$$ close critical critical critical to to to ( critical"; the serve run's alpha 500 was 1.2% of that row norm. G3 against the FP32 capture gave the same numbers as the run above. Engine upload 10 s with the weights in the page cache; 88 s for the whole test | `4f625d4` | `gs-gpu-27b-g4-20261213T050820Z` (`parity-fp32/`) |

Version 0.1.0, 2026-12-10 (0.0.1 was the device-independent half; 0.0.2
added the CPU engine; 0.1.0 adds the HIP executor, compiled and never run;
the fixes of both reviews below are part of 0.1.0, which has not been
released or tagged). Evidence labels: **written** (code or file
exists, not run), **compiled**, **cpu-tested** (run under CTest on the CPU,
no GPU device visible), **reference-captured** (produced by the transformers
reference), **measured**, **read** (taken from a file or document, not
checked by running), **assumed**, **arithmetic** (computed from config
files, checked by a CPU test). Until 2026-12-13 nothing in this repository
had run on a GPU; the section above has what ran then. The CPU engine
refuses the 27B by design.

Environment for every run below: the build host (an AMD Strix Halo
machine, Linux 7.3.4), gufo v0.41.0 `06aea4c2a05a199eb053e10a14ec6ee4b858673f` (extension
API 0.3.76), the `checked` development profile (GCC 16.2.0, CMake 4.4.4,
HIP toolchain for gfx1151), tests under `runtime-test` with
`HIP_VISIBLE_DEVICES=` `ROCR_VISIBLE_DEVICES=` and no `/dev/kfd` or
`/dev/dri`, 12 GiB memory cap. Reference environment: Python 3.13.16,
torch 2.14.1 (CPU), transformers 5.17.0, tokenizers 0.23.2, numpy 2.5.3.

## Fixed after the second 0.1.0 review (2026-12-10)

A second verifier pass found one major and three minor issues. All four
are fixed as below. Nothing ran on a GPU or NPU; the HIP-side test change
is compiled, not run.

| Finding | Fix | Label | Where |
| --- | --- | --- | --- |
| (major) The manifest's `--engine` help said `auto` picks the HIP executor when it is built and a gfx1151 GPU is visible. Since the first review the code does the opposite (`kAutoSelectsHip = false`) | The help now reads "auto (the CPU reference, which takes bases up to 2 B parameters, until the HIP executor passes its GPU gates), cpu, or hip (the gfx1151 executor, compiled and not yet run on a GPU)". The `kAutoSelectsHip` comment and registry/REVIEW.md say to change the help together with the flag | compiled (the in-tree build and the SDK install generate the option table from it); read against `src/engine_select.cpp` | `extension.json`, `src/engine_select.cpp`, `registry/REVIEW.md` |
| The 27B config the tests parsed was the unsloth mirror's rewrite, not the official `config.json` that `models[]` pins. The official file's EOS ids are the top-level [1, 106]; the mirror's are 106 only. No test asserted the official file's token ids or RoPE values, and the different masks of the two tiers were undocumented | The official file (sha256 `cabd884f...`, equal to the lock; git blob `11752a47`, equal to the official `blobId` at `005ad340` in the saved Hugging Face API response) is now a fixture. `gemmascope.config` asserts the values it parses: vocab 262208, 131072 positions, eps 1e-6, RoPE 1e6 linear x8 on global layers and 1e4 on sliding layers, pattern 6 (layers 5, 11, ..., 59), window 1024, BOS 2, PAD 0, EOS [1, 106]. A second check asserts that the mirror parses to the same values apart from EOS. `plan`, `weight_map`, `reference_tiny` and `e2e_270m` now read the official file. docs/CONTRACT.md lists the masked ids per tier: 270M {0, 1, 2}; 27B {0, 1, 2, 106}, so `<end_of_turn>` is left out of the aggregates on the 27B only. HARDWARE.md G3 and EVALUATION.md T4 require the owed 27B capture to mask {0, 1, 2, 106}. The 0.0.1 row below that called the fixtures "ungated mirrors of the same configs" is corrected | cpu-tested (`gemmascope.config`); fixture provenance measured (sha256, git blob id) | `tests/fixtures/configs/`, `tests/config_test.cpp`, docs/CONTRACT.md |
| With an `apply_to` "all" and a "generated" entry at one layer, the CPU engine added the two vectors to generated rows as two float32 additions. The HIP engine adds their double sum, rounded once, and drops a pair that cancels | The CPU engine now builds its adds from `SteerByLayer`, as the HIP engine does: one vector per layer and row kind, and a zero sum is dropped. docs/CONTRACT.md states the rounding: once per layer and `apply_to` value, then once more for generated rows at a layer with both. `gemmascope.reference_tiny` gains three checks. With `all` v and `generated` -v/2, the prompt-row taps are bit-identical to v alone, and the greedy tokens equal the reference with one rounded add of v/2 per generated row. Two float32 adds give the same tokens there and different last logits. With `all` 2^30 and `generated` -2^30, the tokens equal the reference with no add on generated rows (12 x 198). Two float32 adds, the old CPU behaviour, give 198 159 159 159 159 92 ..., so the check would have failed before the fix. The not-dropped zero-add identity moved from the engine to the reference. G4 in `gemmascope.hip_parity_270m` checks that the prompt taps of a mixed plan are bit-identical to the `all` vector alone, and reports the HIP engine's tokens against the CPU engine's for the mixed and the cancelling plan | cpu-tested (`gemmascope.reference_tiny`, `gemmascope.e2e_270m`); the G4 addition compiled, not run | `src/engine_cpu.cpp`, `tests/reference_tiny_test.cpp`, `tests/hip_parity_270m_test.cpp` |
| Committed docs and evidence named the build host and its absolute paths | Host names and absolute host paths in docs/ and docs/evidence/ are replaced with placeholders: `<build host>`, `<source dir>`, `<build dir>`, `<270M model dir>` and so on (legend in docs/evidence/README.md). Only those strings changed: every rewritten evidence file equals the same substitution applied to its previous version, with the same line count. Earlier commits still contain the originals (registry/REVIEW.md, "Open before a submission") | measured (file comparison) | `docs/`, `docs/evidence/README.md` |

Rerun after the fixes (the build host, same environment and data set as
the earlier runs; `docs/evidence/review2_0.1.0/`). A fresh configure and
build in a new build directory compiled every manifest and test target,
the HIP target and both GPU test binaries included: status 0, configure
6.3 s, build 19 s (compiler cache warm), memory peak 2.81 GB. All 13
warnings come from Gufo's own sources, none from this repository's. All 14
CPU tests pass in one `-V` run under `runtime-test`, with HIP/ROCR/CUDA
visibility empty and `/dev/kfd`, `/dev/dri` and `/dev/accel` absent: 122 s,
`forward_270m` 89 s, `e2e_270m` 10 s, 483 PASS lines, no FAIL. The 27B
header checks of `weight_map` ran against the Library's 12 shards. The SDK
route (`gufo extension install`, fresh store, empty HOME, no GPU visible)
built and installed `gemmascope 0.1.0` in 11 s, with sha256 cbac657225db.
That digest covers the staged tree just before this section and the logs
were added; it equals the registry digest algorithm run on the working tree
at that point. Labels: compiled and cpu-tested. Nothing ran on a GPU.

## Fixed after the 0.1.0 review (2026-12-10)

A verifier read 0.1.0 and found ten issues. Each was fixed as below; the
HIP-side fixes are compiled, not run (no GPU execution in this phase).

| Finding | Fix | Label | Where |
| --- | --- | --- | --- |
| (major) The executor tested the K/V overflow counter before the activation counter. An activation narrowed past 65504 is stored as inf; its GEMM row becomes inf/NaN, the post-FFN norm spreads NaN over the residual row, and the next layer's QkvPost counts those NaN keys/values as K/V overflow. So an activation overflow in any layer but the last ended in the fatal K/V error, and the 16-row FP32 rerun this file, HARDWARE.md and GEMMA3-SEMANTICS.md describe could not happen | `Executor::Forward` reads the activation counter first and throws `ActivationOverflow` before looking at K/V counts. New G1 case in `gemmascope.hip_parity_270m`: layer 0's pre-FFN norm set to 1e5 on every channel forces every narrowed FFN input past 65504; a 512-row forward must throw `ActivationOverflow`, and the engine must then prefill a 17-512-token prompt without an error, all taps finite and bit-identical to a 16-row-prefill engine, and generate the same tokens. `CreateHipEngine` gained an overload over an open `TensorSource` for this | written, compiled; GPU test not run | `src/hip/executor.cpp`, `src/hip/engine_hip.*`, `tests/hip_parity_270m_test.cpp` |
| (major) The 27B base acquisition was misreported as "from the official repository" | Recorded the real route: the official repository refused the token (HTTP 403); all 24 files came from pinned ungated mirrors, every sha256 proven equal to google/gemma-3-27b-it@005ad340 (decision below, UPSTREAM.md "Pinned model artifacts"). The stale "27B download still in progress" row is replaced | read (acquisition receipts); the 13 LFS sha256 of the lock equal the official API's LFS sha256: measured | `docs/STATUS.md`, `UPSTREAM.md` |
| pplx-decider credited at e03b0ad (0.1.2) without saying whether that is the reviewed code | UPSTREAM.md records that the four files used are identical at the registry-reviewed ec304ff6 (0.1.1) | read (`git diff --stat`, empty) | `UPSTREAM.md` |
| A finite but huge `alpha` (for example 1e42) rounded `alpha * W_dec` to an infinite float32 vector; the CPU engine then returned tokens from NaN logits with HTTP 200, and the HIP engine refused without a stable code | The runner checks the plan it built (`CheckSteerPlan`, which now also checks each layer's summed vector as the engines round it) and refuses with `bad_steer` before any engine runs; the CPU engine checks the plan as the HIP engine does. Request golden `generate_steer_alpha_past_float32` (the contract accepts it; the runner refuses it) | cpu-tested (`gemmascope.runner`, `gemmascope.plan`, `gemmascope.contract`, `gemmascope.schemas`) | `src/runner.cpp`, `src/steering.cpp`, `src/engine_cpu.cpp` |
| The SAE catalog checked only the width in `config.json`: a folder under the wrong layer name was applied at that layer, and an SAE of another base failed later as a server error | The scan skips, with a reason in its notes, a folder whose `hf_hook_point_in` names another layer (or none); with the base config (the provider passes it), also a layer outside the base and a `model_name` other than `google/gemma-3-<size>-it` (`TextConfig::BaseModelName`). The real 270M SAE folders pass | cpu-tested (`gemmascope.runner`, `gemmascope.model_270m`, `gemmascope.config`) | `src/sae_catalog.*`, `src/config.*`, `src/runner_factory.cpp` |
| `src/extension.cpp` named the wrong target for the provider registration | names `gufo_gemmascope_decision` | written | `src/extension.cpp` |
| The steered generate through the contract was recorded, not gated; argmax (1,190/1,190) and greedy (11/11) of `forward_270m` were INFO lines | `gemmascope.e2e_270m` gates a contract `generate` with alpha 2000 x W_dec[f] at layer 12 against the engine run with the vector built in the test (equal tokens, and different from unsteered); `gemmascope.forward_270m` gates argmax on every row and 11/11 greedy | cpu-tested | `tests/e2e_270m_test.cpp`, `tests/forward_270m_test.cpp` |
| The tiny fixture's "12/12 greedy tokens" read as strong evidence though both sequences are constant (12 x token 195 unsteered, 12 x token 77 steered) | Said so in this file, QUALITY.md and EVALUATION.md; the fixture is unchanged | read (`tests/fixtures/tiny_gemma3/expected.json`) | docs |
| `hip_ops` checked ScaleRmsNorm's `h` only, not the scaled embedding it writes back into `x` | G0 also compares `x` with `x0 * scale` | written, compiled; GPU test not run | `tests/hip_ops_test.cpp` |
| `--engine auto` (the default) picked the never-run HIP executor whenever it was built and a gfx1151 GPU was visible | Until the GPU gates G0-G4 pass, auto runs the CPU reference and does not query the HIP runtime (`kAutoSelectsHip = false` in `src/engine_select.cpp`; set it to true to restore); the HIP executor runs only with `--engine hip`. The 27B under auto answers `not_implemented` with a reason naming `--engine hip` | cpu-tested (`gemmascope.e2e_270m`, on the 27B config; no 27B file read) | `src/engine_select.cpp`, `src/reference.cpp` |

Rerun after the fixes (the build host, same environment and data set as
below): fresh configure and in-tree build of every manifest and test target
(`-j16`, build.lock, 12 GiB cap; no warnings in this repository's sources;
43 s, memory peak 4.9 GB), including the HIP target and both GPU test
binaries; all 14 CPU tests pass in one run under `runtime-test` with
HIP/ROCR/CUDA visibility empty (213 s; `forward_270m` 160 s, `e2e_270m`
21 s), and again with `-V` for the PASS lines (224 s;
`docs/evidence/ctest_cpu_0.1.0_review.log`; the new gates print there:
`alpha 1e42 ... refused as bad_steer`, the catalog skips, `argmax equal on
1190/1190`, `11/11 continuations`, `the contract's steered tokens (alpha
2000 x W_dec[161] at layer 12, 24 tokens) equal the engine's`, the auto
refusal on the 27B config); the SDK route (`gufo extension
install`, fresh store, empty HOME, no GPU visible) built and installed the
module (`docs/evidence/sdk_install.log`). Labels: compiled and cpu-tested.
Nothing ran on a GPU.

## End to end rerun at 0.1.0 (2026-12-10, after the review fixes)

The CPU end-to-end evidence was last produced by the 0.0.2 module. It was
rerun at 497d0a5 (0.1.0 with the review fixes; the code equals a0b1747) on
the build host with the same environment and data set. Nothing ran on a
GPU: every run was under `runtime-test` with no GPU option (`/dev/kfd` and
`/dev/dri` absent, checked in the smoke log), HIP/ROCR/CUDA visibility
empty, and no line of any log mentions HIP or a device.

| Claim | Label | Where |
| --- | --- | --- |
| Fresh configure and in-tree build of every manifest and test target (build.lock, `-j16`, 12 GiB cap): exit 0, 32 s, memory peak 2.65 GB, no warnings from this repository's sources | compiled | `extension.cmake` |
| `forward_270m` with its JSON report: passes (159 s, 8 threads). Every gated number equals the committed 0.0.2 report `forward_270m.json`: token ids 64/64, per-layer residual cosine and max relative error, top-16 Jaccard (medium mean 0.999985, min 0.882 on 2 tokens; small 1.0), FVU and L0 diffs, argmax 1,190/1,190, greedy 11/11. Only the timings and thread count differ (load 4.9 s with a warm page cache vs 49.6 s cold; forward 133 s on 8 threads vs 56 s on 12) | cpu-tested | `docs/evidence/forward_270m_0.1.0.json`, `docs/evidence/ctest_t1_e2e_0.1.0_rerun.log` |
| `e2e_270m` with its JSON report: passes (22.5 s). Both steering tests pass again: alpha 0 gives exactly the unsteered 32 tokens (apply_to `all` and `generated`, and an explicit zero vector through the engine); alpha x W_dec[161] moves the layer-12 tap within 2.35e-5 (alpha 100) and 2.72e-7 (alpha 2000) relative, layer 11 unchanged, layer 13 changed. The 13 transcript entries of the 0.0.2 report are identical apart from timings, the alpha sweep included. There are 2 new entries: the gated steered generate through the contract and its tokenize | cpu-tested | `docs/evidence/e2e_270m_0.1.0.json`, same log |
| SDK route for the smoke: `gufo extension install` (deployed gufo 0.41.0 SDK, fresh store, empty HOME, no GPU visible) built the module with the HIP executor and installed `gemmascope 0.1.0` (sha256 47f2490a5901, of the staged tree at 497d0a5) | compiled | `docs/evidence/smoke_270m_0.1.0/sdk_install.log` |
| End to end through gufo with the 0.1.0 module. `tools/smoke/smoke_270m.sh` ran twice, once with `--engine cpu` and once with `--engine auto` (the default, which since the review runs the CPU reference without querying the HIP runtime). Results: `gufo --version` lists `gemmascope 0.1.0` and `provider gemmascope-sae: available`. `gufo decide --jsonl` answered the 8 valid requests and exited 2 on the 9th (`sae_not_found`). `gufo serve decision` reported health ok and loaded the model in 1.6 s. It answered HTTP 200 on the 8 valid requests and HTTP 400 `invalid_request` on the 9th. The serve bodies equal `gufo decide`'s apart from the `model` field that `gufo serve` adds (the 0.0.2 transcript has the same field). Decide's output is identical between `cpu` and `auto`, and identical to the 0.0.2 smoke's: same tokens, texts, features and FVU. Generate took 0.95-1.55 s for 24-32 tokens with the host at load about 20 | cpu-tested | `tools/smoke/smoke_270m.sh`, `docs/evidence/smoke_270m_0.1.0/` |

## HIP package acceptance rerun at 0.1.0 (2026-12-10, 8bd1303)

The HIP package's acceptance checks were rerun at 8bd1303. That commit's
code equals a0b1747; it differs from it only in docs and evidence. The runs
were on the build host, with the same environment and data set as the
other runs in this file. Nothing ran on a GPU or NPU. Every test ran under
`runtime-test` with no GPU option (`/dev/kfd` and `/dev/dri` absent, shown
at the top of the test log) and with HIP/ROCR/CUDA visibility empty. The
27B was not loaded: only its config, index and shard headers were read. No
code changed.

| Claim | Label | Where |
| --- | --- | --- |
| Fresh configure (12 s) and in-tree build of every manifest and test target (build.lock, `-j16`, 12 GiB cap): status 0 in 30 s, memory peak 2.73 GB. `gufo_gemmascope_hip` compiled its 4 HIP sources (`attention`, `half_gemm`, `kernels`, `gemv`) and 3 C++ sources for gfx1151, and both GPU test binaries linked. All 13 compiler warnings come from Gufo's own sources; none come from this repository | compiled | `docs/evidence/hip_rerun_0.1.0/build.log` |
| Test properties, listed with `ctest -N` (no test executed): 14 tests carry `cpu`; `gemmascope.hip_ops` and `gemmascope.hip_parity_270m` carry `gpu;hip;gfx1151` with `SKIP_RETURN_CODE 77` | read | `docs/evidence/hip_rerun_0.1.0/test_labels.txt` |
| All 14 CPU tests pass in one run (ref.lock, 270M data set and 27B headers): 186 s in all, `forward_270m` 148 s, `e2e_270m` 12 s. The GPU tests are excluded by label | cpu-tested | `docs/evidence/hip_rerun_0.1.0/ctest_cpu.log` |
| `weight_map` and `plan` with `-V`. The 27B's 12 shard headers give 808 BF16 decoder tensors, 439 vision/projector tensors left unread, byte ranges inside their shards, and 54,021,401,600 device bytes. The 270M gives 236 tensors. Every planner number of docs/HARDWARE.md prints as a PASS line: K/V 1,325,400,064 B at 8,192 positions, scratch 172,014,080 B at 512 rows, SAE 0.70/2.82/11.28 GB, and under 64 GB at 8k. The steering validation and the alpha = 0 identity rules pass too | cpu-tested (header reads only); the 27B numbers are arithmetic | `docs/evidence/hip_rerun_0.1.0/ctest_weight_map_plan.log` |
| SDK route: the deployed gufo 0.41.0 ran `gufo extension install` with a fresh store, an empty HOME and no GPU visible. It compiled the 4 HIP sources and installed `gemmascope 0.1.0` (sha256 83732238c0b9, of the staged tree at 8bd1303) in 91 s, with no warnings from this repository | compiled | `docs/evidence/hip_rerun_0.1.0/sdk_install.log` |
| UPSTREAM.md lists every file of the donor's `hip/` directory at a71716a (`hip/ggml/*` as a group), plus `engine.cpp`, `engine.hpp`, `extension.cmake` and `reference.*`, each with a change summary or a reason it was not transferred | read (file-by-file check against `git ls-files` of the donor) | `UPSTREAM.md` |
| Registry hazards at 8bd1303. `src/` has no `getenv`, process launch, `dlopen`, socket or curl. `extension.cmake` has no `execute_process`, download, `FetchContent`, `ExternalProject`, `install(CODE/SCRIPT)`, `try_run` or `add_custom_command`. The only Gufo includes are `<gufo/ext/...>` (3 experimental, disclosed). There are no long hex or base64 literals | read (`grep`) | `registry/REVIEW.md` |
| `models[]` against the lock and the receipts. 7 components, each pinned at its folder's revision (SAE folders at 5c58dd4c) with explicit file names and no glob. The lock's sources and includes equal the manifest's. All 72 lock files equal the library-fetch manifests in size and sha256. gufo 0.41.0's `tools/models/lock.py --check` passes offline. No acquisition receipt is newer than the lock | measured | `extension.json`, `models.lock.json` |
| Registry draft. `registry/gemmascope.json` names the last commit that changes anything outside `registry/`, which is this rerun's. Its digest is that of a clean clone. That commit's code equals a0b1747. As the convention requires, the follow-up commit changes only `registry/` | measured (digest of two clean GitHub clones) | `registry/gemmascope.json`, `registry/README.md` |
| Registry rule change. Registry #71 (`8790aee`, merged 2026-12-10, after the earlier drafts) requires `base_model`, `quantization`, `drafting` and `image_input` in every entry, and adds them to the PR template and the checklist. The earlier draft lacked them, so the current `validate()` rejected it. The draft now carries `base_model` "Gemma Scope 2", `quantization` ["BF16"], `drafting` [] and `image_input` false, with no `variant_of`; `registry/REVIEW.md` gives the reasons. At `8790aee` it passes `validate()` and `drafting_error()` with no errors or warnings. Validators from before #71 reject the new fields | measured (the registry's own functions, run on the draft from a read-only copy of `8790aee`) | `registry/gemmascope.json`, `registry/REVIEW.md` |

## Done in 0.1.0 (HIP executor, compile-only)

| Claim | Label | Where |
| --- | --- | --- |
| Dense Gemma 3 HIP executor transferred from gemma4-gufo-extension `hip/` at a71716a (identical at the registry-reviewed 8dcfdbb8): kernels, single-pass attention (head_dim 128 and 256), binary16 GEMV and WMMA GEMM, BF16 to binary16 weight upload through Gufo's `WeightUpload`, executor with per-layer ring caches; MoE, MTP/draft, vision, tools, continuation adapter, WMMA prefill attention and quantized kernels dropped; every donor file listed with its change summary | written | `src/hip/`, `UPSTREAM.md` |
| Gemma 3 adaptations as docs/GEMMA3-SEMANTICS.md states them: no V norm, float32 RoPE angles from the same host `inv_freq` tables as the CPU reference (linear x8 on full layers), score scale `query_pre_attn_scalar^-0.5`, no softcap, no layer output scale, window rule `lo = pos + 1 - window`, embedding scale `float(sqrt(hidden))`, norms `1 + w` | written | `src/hip/kernels.hip.cpp`, `src/hip/attention.hip.cpp`, docs/GEMMA3-SEMANTICS.md |
| Residual tap per requested layer set (only requested layers copied), after the post-FFN residual add and any steering add, the CPU reference's and gemma4's (`hip/executor.cpp:1138`) tap point | written | `src/hip/executor.cpp` |
| Steering hook: per-request device vectors uploaded once; a layer with a vector runs post-FFN norm, add, next norm; layers without one keep the fused kernel, and all-zero sums are dropped on the host, so alpha = 0 runs exactly the unsteered kernels | written (host half cpu-tested: `gemmascope.plan`) | `src/hip/executor.cpp`, `src/steering.cpp` |
| Overflow guards: weight conversion past binary16 fails the load naming the tensor; a prefill activation past binary16 reruns the prompt in 16-row FP32-activation chunks (the activation counter is read before the K/V counter since the review fix above); a K/V value past binary16 fails the request | written, compiled; the rerun has a GPU test (G1), not run | `src/hip/device_model.cpp`, `src/hip/executor.cpp`, `src/hip/engine_hip.cpp` |
| Engine selection: `--engine auto` (the CPU reference until the GPU gates pass; see the review fixes), `cpu`, `hip`; the CPU reference still refuses bases over 2 B parameters, now naming `--engine hip` | parse and auto on the 27B config cpu-tested | `src/engine_select.cpp`, `src/runner_factory.cpp` |
| HIP target compiles for gfx1151 (in-tree build, `-j16`, no warnings in this repository's sources): `gufo_gemmascope_hip` (4 HIP sources, 3 C++), the provider linked against it, and the GPU test binaries | compiled | `extension.cmake` |
| SDK route: `gufo extension install` (deployed gufo 0.41.0 SDK, fresh store, empty HOME, no GPU visible) built the module with the HIP executor and installed `gemmascope 0.1.0` (sha256 d26ef40b5387 before the review fixes; 8d14ea35dd04 after them, for the staged tree just before this log and this row were added: the digest covers the docs too) | compiled | `docs/evidence/sdk_install.log` (the post-fix run) |
| Weight map: HF names to executor slots, shapes and types checked from headers; tiny fixture, 270M checkpoint (236 tensors, BF16, one file) and the 27B's 12 shard headers (808 decoder tensors under `language_model.model.`, all BF16, 439 vision/projector tensors left unread, every byte range inside its shard); refusals for a missing tensor, a wrong shape, an unread decoder tensor, an `lm_head` beside a tied config. The CPU reference now loads through the same map | cpu-tested (header reads only) | `gemmascope.weight_map`, `docs/evidence/ctest_plan_weight_map.log` |
| Device memory plan, 27B BF16: weights 54.02 GB (808 tensors + 4 KiB tails), K/V 1.33 GB at 8,192 positions and 11.39 GB at 131,072, scratch 0.17 GB at 512 rows; device total 55.52 GB at 8,192 positions; four 16k SAEs 2.82 GB on the host | arithmetic (checked by `gemmascope.plan`) | docs/HARDWARE.md, `src/device_plan.cpp` |
| Layer-type pattern: 27B full layers 5, 11, ..., 59 (pattern 6, no `layer_types` in the file); 270M full layers 5, 11, 17; ring 1,536 slots on 27B sliding layers | cpu-tested | `gemmascope.plan` |
| Steering request validation (layer range, width, finiteness) and per-layer summing (prompt rows take prompt adds, generated rows every add; zero sums dropped) | cpu-tested | `gemmascope.plan` |
| Host SAE encode cost at d_in 5376: 88 M (16k), 352 M (65k), 1.41 G (262k) multiply-adds per token and SAE; 0.70 / 2.82 / 11.28 GB of float32 parameters | arithmetic; time not measured | docs/HARDWARE.md |
| GPU tests written with labels `gpu;hip;gfx1151` and skip code 77: `gemmascope.hip_ops` (kernels vs double host formulas) and `gemmascope.hip_parity_270m` (HIP vs CPU reference: cosine >= 0.995, Jaccard >= 0.95, FVU diff <= 0.01; steering identity and delta; since the review, the activation-overflow rerun) | written, compiled, not run | `tests/hip_ops_test.cpp`, `tests/hip_parity_270m_test.cpp` |
| CTest at 0.1.0 before the review fixes (rerun after them: see above), one run under `runtime-test` with HIP/ROCR/CUDA visibility empty, 270M data set and 27B headers: all 14 CPU tests pass (`sae`, `contract`, `config`, `chat_template`, `tokenizer`, `tokenizer_model`, `runner`, `model_270m`, `reference_tiny`, `forward_270m` (the T1 residual gate, now with the reference loading through the weight map; 123 s), `e2e_270m` with both steering tests, `weight_map`, `plan`, `schemas`); 180 s in all. The GPU tests are excluded by label | cpu-tested | `docs/evidence/ctest_cpu_0.1.0.log` |
| `models[]`: the 27B base shard glob replaced by the 12 explicit file names; every component pinned per folder; every lock entry's size and sha256 equal to the acquisition provenance (27B: 24 files rehashed on the build host; SAE folders: 41 files, 21 rehashed, 20 size-checked); `tools/models/lock.py --check` passes offline | measured | `extension.json`, `models.lock.json` |

## Done in 0.0.2 (CPU engine)

| Claim | Label | Where |
| --- | --- | --- |
| All 12 CTest tests pass in one run with the 270M data set: `sae`, `contract`, `config`, `chat_template`, `tokenizer`, `tokenizer_model`, `runner`, `model_270m`, `reference_tiny`, `forward_270m` (86 s), `e2e_270m`, `schemas`; 113 s in all | cpu-tested | `docs/evidence/ctest_270m.log` |
| In-tree build of all 12 manifest targets after a fresh configure, `-j16`, no warnings in this repository's sources | compiled | `extension.cmake` |
| SDK route: `gufo extension install` (deployed gufo 0.41.0 and its SDK, fresh store, empty HOME) built and installed `gemmascope 0.0.2` (sha256 a47189fb41bf) | compiled | `docs/evidence/sdk_install.log` at 176360c (replaced by the 0.1.0 log) |
| Safetensors tensor source (`src/tensor_source.*`): single file or `model.safetensors.index.json` shards, headers through `<gufo/ext/safetensors.hpp>`, BF16/F16/F32 to float32 with `pread` | cpu-tested | `gemmascope.reference_tiny`, `gemmascope.forward_270m` |
| Scalar Gemma 3 reference forward (`src/reference.*`), transferred from gemma4's `reference.cpp` at a71716a; every semantic with its transformers file:line in docs/GEMMA3-SEMANTICS.md | written; cpu-tested by the rows below | `src/reference.cpp` |
| No-weights gate: a seeded random tiny Gemma 3 (query width 128 vs hidden 64, 4 heads on 2 KV heads, query_pre_attn_scalar 24, 6-token window crossed, linear x8 RoPE on the global layer, random (1 + w) norms, BF16 on disk) vs transformers 5.17.0 FP32: residuals of all 4 layers within 2.7e-7 relative (min cosine >= 0.999999), logits within 3.1e-7, argmax 20/20 rows, 12/12 greedy tokens. Both greedy sequences are constant (12 x token 195, the last prompt token; steered 12 x token 77, the steer token), so the greedy equality is weak evidence; the residual and logit comparisons are the result | cpu-tested (fixture reference-captured) | `gemmascope.reference_tiny`, `tools/reference/tiny_gemma3.py`, `tests/fixtures/tiny_gemma3/` |
| Chunked prefill (7+1+5+7 rows, 1 thread) equals one call on 4 threads bit for bit, residuals and logits | cpu-tested | `gemmascope.reference_tiny` |
| T1 token ids: our template and tokenizer give the captured ids, 64/64 prompts (hard gate) | cpu-tested | `gemmascope.forward_270m` |
| T1 residuals: per-token cosine vs the transformers FP32 capture over all 15,331 tokens of the 64 prompts (15 to 5,306 tokens; five cross the 512-token window), BOS included: min 0.99999993 at the SAE layer 12; every layer min >= 0.99999949 (worst: layer 17, `long_600` token 1351); 0 tokens below 0.999 at any layer; max relative error 7.2e-4 at layer 12, 2.2e-3 at layer 17 | cpu-tested | `docs/evidence/forward_270m.json`, `.log` |
| Hook equivalence: our tap (block output after the post-FFN residual add, where gemma4's executor taps) is `model.layers.N.output`, the hook of the captures and of the SAEs | cpu-tested (CPU reference only; gemma4's HIP tap not run) | row above |
| T1 SAE on our layer-12 residuals vs the numpy reference on the captured ones: top-16 Jaccard mean 0.999985 (medium; min 0.882, 2 tokens below 0.99) and 1.0 (small; min 1.0); per-prompt FVU within 3.4e-6 (medium) and 5.4e-6 (small); mean L0 within 5.6e-6 and 1.3e-5 relative; 1 token per SAE with another active set outside the near-threshold ids | cpu-tested | `docs/evidence/forward_270m.json` |
| Argmax of every position of the 55 prompts with at most 64 tokens: 1,190/1,190 equal (reported in 0.0.2; a gate since the review) | cpu-tested | same |
| Greedy continuations: 11/11 equal transformers `generate` token for token (up to 32 tokens, stop at ids 1/106; reported in 0.0.2; a gate since the review) | cpu-tested | same |
| Contract ops end to end on the CPU engine through the provider factory: list, tokenize, encode (16 rows, top-16 Jaccard 1.0 vs the reference), reconstruct (FVU 0.0654 and L0 17.5, equal to the reference to 3 digits), generate | cpu-tested | `gemmascope.e2e_270m`, `docs/evidence/e2e_270m.json` |
| Steering identity (hard gate): `alpha` 0 through the contract, apply_to `all` and `generated`, gives exactly the unsteered 32 greedy tokens; an explicit zero vector through the engine (not dropped) gives the same tokens (270M) and bit-identical residuals at every layer (tiny model). Since the second review the CPU engine drops a zero sum as the HIP engine does, and the not-dropped zero add is applied in the reference on the tiny model | cpu-tested | `gemmascope.e2e_270m`, `gemmascope.reference_tiny` |
| Steering delta: `alpha * W_dec[161]` (layer-12 small SAE, the top feature at ' France') at layer 12 moves the layer-12 tap by the vector within 2.35e-5 (alpha 100) and 2.72e-7 (alpha 2000) relative on all 15 tokens; layer 11 bit-identical; layer 13 changed | cpu-tested | `gemmascope.e2e_270m` |
| Steering vs an independent implementation: on the tiny model, transformers with a forward hook adding the same vector at layer 1: steered residuals of every layer within 1.9e-7 relative, 12 steered greedy tokens equal (and different from unsteered; both sequences constant, see above) | cpu-tested | `gemmascope.reference_tiny` |
| Recorded steering example (no semantic gate): "Tell me about your favorite place.", feature 161 at layer 12, 24 greedy tokens. alpha 0: "That's a great question! As a large language model, I don't have personal preferences like favorite places." alpha 1000: "Ah, my favorite place! I'm particularly drawn to the feeling of being immersed in a particular setting. The way" alpha 2000: "Ah, my favorite place! I'm particularly fond of the place where I can truly connect with nature. I love" alpha 4000: "As a language model, I don's have a \"favorite place\" ..." alpha 8000 and 16000: degenerate repetition. Layer-12 residual norms are about 1.2e4 and decoder rows unit norm, hence alphas in the thousands | measured | `docs/evidence/e2e_270m.json` |
| End to end through gufo: the installed module under the deployed gufo 0.41.0, on the CPU under `runtime-test` (no GPU device, empty HIP/ROCR visibility), 270M tier: `gufo --version` lists `gemmascope 0.0.2` and `provider gemmascope-sae: available`; `gufo decide --jsonl` answered the 8 valid requests of `tools/smoke/requests_270m.jsonl` (list, tokenize, encode, reconstruct, generate, generate with alpha 0, generate unsteered and steered with alpha 2000) and exited 2 on the 9th (`sae_not_found`, as designed); `gufo serve decision` on 127.0.0.1: health ok, model loaded in 639 ms (page cache warm), HTTP 200 on the 8 valid requests with bodies equal to `gufo decide`'s apart from the `model` field `gufo serve` adds, HTTP 400 `invalid_request` on the 9th; generate took 0.55-0.73 s for 24-32 tokens (rerun with the 0.1.0 module: see above) | cpu-tested | `tools/smoke/smoke_270m.sh`, `docs/evidence/smoke_270m/` |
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
| Gemma 3 config.json reader: 270M (official file), 1B and 27B (the unsloth mirrors' rewritten files, not the official ones: the 27B rewrite writes out the defaults and sets EOS 106 where the official file has [1, 106]; since the second review the official 27B file is a fixture too, see above), transformers 5.17 defaults, `rope_parameters`, refusals | cpu-tested | `gemmascope.config` |
| Gemma 3 chat template equals `apply_chat_template` on 73 cases (64 frozen prompts and 9 edge cases, 2 of them the template's own errors) | cpu-tested | `gemmascope.chat_template` |
| Tokenizer equals `tokenizers` 0.23.2: tiny synthetic tokenizer (26 encodings, 60 decodings) and the Gemma 3 270M tokenizer.json (176 encodings of the 64 rendered prompts and 24 edge strings with and without special tokens; 364 decodings) | cpu-tested | `gemmascope.tokenizer`, `gemmascope.tokenizer_model` |
| Runner over a fake engine: list, tokenize, encode, reconstruct, steering vectors, finish reasons, limits, request vs server errors; SAE catalog scan and lazy load | cpu-tested | `gemmascope.runner` |
| T1 references on the 270M tier: 64 prompts, 15,331 tokens; residuals of the embedding and all 18 layers, top-5 logits, 11 greedy continuations; layer-12 SAE features (small, medium) in float64 numpy; inputs verified by sha256 first | reference-captured | `tools/reference/capture_270m.py`, `tests/fixtures/t1_270m/summary.json` |
| T1 SAE library on the captured layer-12 residuals equals the numpy reference, both SAEs: 0 of 15,331 tokens with another active set, activations bit-identical, top-16 Jaccard 1.0, FVU within 4.5e-15, L0 equal | cpu-tested | `gemmascope.model_270m` |
| BOS measurement: layer-12 residual at `<bos>` has median norm 7.8x the other tokens'; it fires 140 (small) / 178 (medium) features; hence `include_bos` false by default and BOS/EOS/PAD masked in aggregates | measured | `summary.json` "bos", docs/CONTRACT.md |

## Decisions

- **Checkpoint format: Hugging Face safetensors, not GGUF.** The plan pinned
  a Gemma 3 27B GGUF (`7cd0121f`); the base was acquired as the official
  BF16 safetensors of google/gemma-3-27b-it@005ad340 (the same layout as
  the 270M tier). The official repository refused this run's token (HTTP
  403), so the 24 files came from pinned ungated mirrors:
  unsloth/gemma-3-27b-it@7a5a3053 (shards, index, tokenizer and processor
  files), RedHatAI/gemma-3-27b-it-FP8-dynamic@9276bba7 (generation_config,
  special_tokens_map, tokenizer_config), second-state/gemma-3-27b-it-GGUF@e59c65c1
  (config.json) and Userb1az/gemma-3-27b-it-abliterated-GGUF@d2c4dbfb
  (README.md), each with its sha256 proven equal to the official file's
  (acquisition receipts of the parity run; the 270M tier came the same way
  from daniel-dona/gemma-3-270m-it@99073d6b). The provider keys are `safetensors:gemma3`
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

- **0.1.0: one dense HIP path, gemma4's precision.** Binary16 weights (the
  27B's BF16 converted on the device), FP32 residual stream, binary16 K/V,
  the batch-invariant GEMV for up to 16 rows and the WMMA GEMM for prefill.
  The CPU reference (double accumulation) stays the oracle; T3 bounds the
  difference.
- **0.1.0: single-pass attention only.** gemma4's WMMA prefill attention
  and split decode attention take head_dim 256/512 and gemma4's head
  groups; the 27B has head_dim 128, so they were read, not transferred
  (throughput follow-up), and the 270M test exercises the same kernel as
  the 27B.
- **0.1.0: SAE encode on the host**, as in 0.0.2: only the tapped layers'
  rows are copied from the device (21.5 KB per token per layer at 27B).
- **0.1.0: `--engine auto|cpu|hip`.** Auto keeps a build without HIP, or a
  host without the GPU, working on the CPU reference; the CPU-tier tests
  and the smoke pass `cpu` so they never query the HIP runtime. Since the
  review, auto runs the CPU reference even with HIP built and a GPU
  visible, until G0-G4 pass (`kAutoSelectsHip`); `--engine hip` is the only
  way to run the executor meanwhile.
- **0.1.0: targets.** `gufo_gemmascope` (host), `gufo_gemmascope_cpu` (CPU
  engine and runner), `gufo_gemmascope_hip` (requires `hip`) and the
  provider target `gufo_gemmascope_decision`, which links the HIP target
  when it exists.

## Not done or not established

| Item | Label | Note |
| --- | --- | --- |
| 27B parity past 30 tokens | not run | T4 ran on four prompts of 15 to 30 tokens; the 27B's 1,024-token window, the 512-row prefill chunks and binary16 prefill activations at the 27B were exercised only by `encode` requests (up to 5,930 tokens, answered, no overflow) with no reference to compare against. At 270M the long prompts are where binary16 caches and activations cost cosine (docs/EVALUATION.md T3) |
| T4's 65k SAEs and 128 sequences | not run | the design's full T4; what ran is the 16k small and medium SAEs on 85 tokens |
| T3 at 1B; anything on the NPU | not run | 1B weights not acquired; no NPU path in this extension |
| 27B through `gufo decide` (the CLI) | not run | the 27B ran through `gufo serve decision` and the parity test; the 270M ran through both `gufo decide` and `gufo serve decision` |
| Contexts past 16,384 positions on the device | not run | the 27B's limit is 131,072 (65.59 GB planned) |
| SAE encode on the device | not written | it runs on the host (`src/sae.cpp`); its time is inside the `encode` figures of G5 and was not measured apart |
| 27B decode speed apart from prefill | not measured apart | `generate` figures include the 15-token prefill |
| 27B lock entries (sizes, sha256) | measured | equal to the acquisition receipts (24 base files rehashed on the build host by the acquisition, row "models[]" above); the 13 LFS entries of the base equal the official LFS sha256 of google/gemma-3-27b-it@005ad340 from the Hugging Face API (rechecked at the review) |
| 270M lock entries | measured | every file re-hashed against the manifests by the 0.0.1 capture run |
| T2 (1B tier) | not run | weights not acquired; the CPU engine accepts it (1.0 B parameters) |
| Semantic quality of steering | not claimed | one recorded sweep, no gate; feature 161's meaning is not established (no Neuronpedia labels used) |
| `gufo model install` of the `models[]` entries | not run | the device runs read the files from the weight library; `gufo diagnose --section extensions` with the installed module ran at 270M (`gemmascope-sae: available`) |
| Registry entry | written (draft, not submitted) | `registry/gemmascope.json` names release 0.1.0 with the last commit outside `registry/` (since the second review, the commit with its fixes) and that commit's clean-clone digest; `registry/REVIEW.md` is the reviewer checklist self-audit; see `registry/README.md`. At release it moves to the tagged commit |
| Host names and paths in git history | open (the owner's decision) | the tree's docs and evidence use placeholders since the second review; earlier commits still contain the build host's name and paths, so publishing this history publishes them |
| CPU engine speed | not a goal | scalar double loops on up to 8 threads in the provider; about 20-35 ms per generated token on the 270M (measured from the smoke: 0.55-0.73 s for 24-32 tokens including prefill) |

## Reproduce

Build and CPU tests: the in-tree and SDK recipes of the parity run
(configure, build, `ctest -L cpu -LE 'gpu|hip|npu' -R '^gemmascope\.'`).
`GUFO_GEMMASCOPE_27B_MODEL` names the 27B folder for the header-only checks
of `gemmascope.weight_map`. GPU items: docs/HARDWARE.md.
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
`<reference dir>/t1/`
(`residuals.safetensors`, `captures.json`, `receipt.json`; sha256 in
`tests/fixtures/t1_270m/summary.json`). Capture run: 123 s, 10.3 GiB peak
RSS (assumed: mostly the float64 SAE products on the 5,306-token prompt).
