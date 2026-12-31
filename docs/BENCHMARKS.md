# Gemma Scope 2 270M benchmarks (gemmascope 0.1.3)

The registry benchmark of `gemmascope` 0.1.3 for the model
`gemma-scope-2-270m-it`: Gufo's `model-bench` (`tools/bench/model-bench.py`)
over HTTP (`/v1/systemone`), on one Strix Halo (gfx1151) host. The results are
in [benchmarks.json](benchmarks.json) and the configuration in
[artifacts/bench.json](artifacts/bench.json). **Only the 270M test tier was
measured; `gemma-scope-2-27b-it` was not.**

- **Gufo:** v0.46.0 (`bfb658d4fc406042e2bac270613df935a41678f9`), built with
  Nix with this extension as a module.
- **Extension:** `gemmascope=0.1.3@beedf7c691f4b28900b3584f6fbe3786bb708ba4`.
  The release commit differs from it only in the benchmarks files,
  `artifacts/bench.json` and this Markdown.
- **Host:** AMD Ryzen AI MAX+ 395 with Radeon 8060S (gfx1151, 40 CUs), 125 GiB
  LPDDR5X unified memory, Linux 7.4.0, ROCm 10.1.0.
- **Files:** the Gemma 3 270M IT checkpoint and the two layer-12 16k SAE
  folders of `models.lock.json`, each file checked against its SHA-256. The
  server ran with its default options (`gufo serve decision --model
  <directory>`): context 8,192 tokens, engine `auto` (the HIP executor).
- **Date:** all tables ran on 2026-12-31, one at a time, with no other Gufo or
  llama.cpp server running and no model download in progress. The host also
  ran other jobs on the CPU.

## What was measured

The model has no `noul`, `choice` or `score` questions, so Gufo's canonical decision requests could not be timed, and the requests below (suite `ops`) are the model's own
([docs/CONTRACT.md](CONTRACT.md)), written by `model-bench`'s decision table
runner with a different request body:

| Row | Request |
| --- | --- |
| `encode` | `{"op":"encode","text":<ticket>,"layer":12,"site":"resid_post","width":"16k","l0":"medium","top_k":16}` |
| `reconstruct` | the same with `"op":"reconstruct"` and no `top_k` |
| generate | `{"op":"generate","text":<ticket>,"max_tokens":64,"temperature":0}`, no steering |

`<ticket>` is the invented support ticket of `model-bench`'s decision inputs,
cut to the given number of words, with a ticket number at the start that
differs in every request. Each row is one request at a time, median of 10 after
1 warm-up. `Input tokens per second` is the request's `usage.input_tokens` over
the request time. Every `generate` request produced 64 tokens and stopped
because of the length limit.

<!-- bench:ops -->
| Workload | Words per input | Median request (ms) | Input throughput (tok/s) |
| --- | ---: | ---: | ---: |
| encode | 32 | 28.88 | 1,454 |
| encode | 512 | 289.58 | 1,948 |
| encode | 4,096 | 2,309.17 | 1,931 |
| reconstruct | 512 | 291.61 | 1,934 |
<!-- /bench -->

<!-- bench:generate -->
| Words per input | Output tokens | Median request (ms) |
| ---: | ---: | ---: |
| 32 | 64 | 280.23 |
<!-- /bench -->

## Declined requests

Gufo's canonical decision requests (a ticket text with `noul`, `choice` and `score` questions, a picture, a recording) and the six standard examples are declined: the server refuses each with HTTP 400 (`bad_op`), which the driver checked by sending every request once. They are not timed. The reason is stored with each point and in `samples/samples.json`.

<!-- bench:requests -->
| Workload | Words per input | Questions per request | Median request (ms) | Decisions (decisions/s) | Input throughput (tok/s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| text | 32 | 1 | N/A | N/A | N/A |
| text | 512 | 1 | N/A | N/A | N/A |
| text | 4,096 | 1 | N/A | N/A | N/A |
| text | 512 | 16 | N/A | N/A | N/A |
| image | 32 | 1 | N/A | N/A | N/A |
| audio | 32 | 1 | N/A | N/A | N/A |
<!-- /bench -->

Loading is cold: the file cache was dropped before the launch, and readiness is
HTTP 200 on `/ready`, which the server answers once the model is loaded. The
SAE folders load on the first request that uses them, so they are not part of
this time.

<!-- bench:loading -->
| Variant | Ready (s) |
| --- | ---: |
| Gemma 3 270M IT, BF16 checkpoint, layer-12 16k SAEs | 0.91 |
<!-- /bench -->

Memory is the device-global peak of the server over three requests of the
row's shape (an `encode` of 4,096 words, a `generate` of a 32-word text), minus
the use before the server started. The `encode` row includes the SAE that its
first request loads; `generate` without steering reads no SAE.

<!-- bench:memory -->
| Workload | Peak device memory (GiB) |
| --- | ---: |
| encode | 0.93 |
| generate | 0.92 |
<!-- /bench -->

## What was not measured

- **The 27B model** (`gemma-scope-2-27b-it`).
- **Canonical decision cells and standard examples:** declined (see above), not measured.
- **Other SAEs and ops:** the `l0_small` SAE, other layers and widths, steering,
  `tokenize` and `list`. Concurrency: Gufo serializes the calls of a decision
  model.
- **Longer contexts:** the default context of 8,192 tokens, so the longest
  request is the 4,096-word `encode`.
- **Quality:** no accuracy is reported here; see [QUALITY.md](QUALITY.md) and
  [STATUS.md](STATUS.md).
