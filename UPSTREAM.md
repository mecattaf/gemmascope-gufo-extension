# Upstream sources

| Upstream | Revision | Used for | Files here |
| --- | --- | --- | --- |
| [franzmoca/gemma4-gufo-extension](https://github.com/franzmoca/gemma4-gufo-extension) (MIT) | `a71716a9d739a000157202b603dd337272265db5` | `extension.cmake` layout and the `_gemma4_test` helper (here `_gemmascope_test`); the split into a host library and a provider library. Its `config.hpp`/`tokenizer.hpp` were read for structure only (Gemma 4 differs from Gemma 3 in most values; no code copied). `reference.cpp`/`reference.hpp` transferred and adapted to dense Gemma 3 (double-accumulating MatMul, RMSNorm, NEOX rotation, window-masked attention over full K/V, GeGLU, the layer loop and residual trace; dropped: experts, V norm, K=V, layer output scale, softcap, image rows, Q8/half-KV storage modes; OpenMP replaced by a std::thread pool); `tests/reference_probe.cpp` read for the probe pattern; `weights.cpp`/`weights.hpp` read only (GGUF binding, replaced by a safetensors tensor source). Its HIP executor and layer tap (`hip/executor.cpp:1138`) are not transferred yet | `extension.cmake`, `src/reference.*` |
| [ConjunctionCreature/pplx-decider-gufo-extension](https://github.com/ConjunctionCreature/pplx-decider-gufo-extension) (MIT) | `e03b0ad1a4778c3ad208364e9a359c723f016073` | decision provider registration (`src/extension.cpp`, `src/provider.cpp`), the runner factory and probe/resolver pattern (`src/runner.cpp`, `src/probe.cpp`), `invalid_argument` for request errors | `src/extension.cpp`, `src/provider.cpp`, `src/runner.*`, `src/probe.*` |
| [gufo-org/gufo](https://github.com/gufo-org/gufo) v0.41.0 (MIT) | `06aea4c2a05a199eb053e10a14ec6ee4b858673f` | the SentencePiece-BPE tokenizer of `src/models/embedding_gemma2/tokenizer.cpp` and `tokenizer_loader.cpp` (merge ranks, byte fallback, added-token split) | `src/tokenizer.cpp`, `src/tokenizer_loader.cpp` |
| Hugging Face transformers 5.17.0 (Apache-2.0) | as installed in the reference env | behaviour only, not code: `Gemma3TextConfig` defaults and `layer_types`/`rope_parameters` rules, `apply_chat_template` output, the Gemma 3 forward semantics listed with file:line in docs/GEMMA3-SEMANTICS.md | `src/config.cpp`, `src/chat_template.cpp`, `src/reference.cpp`, goldens |
| Hugging Face tokenizers 0.23.2 (Apache-2.0) | as installed in the reference env | behaviour only: BPE, added tokens, decoder | `src/tokenizer.cpp`, goldens |
| SAELens / Gemma Scope 2 paper | — | behaviour only: JumpReLU `f = ReLU(z) * (z > threshold)`, affine skip for transcoders, FVU definition, special-token masking | `src/sae.cpp` |

## Pinned model artifacts

| Artifact | Revision | Notes |
| --- | --- | --- |
| google/gemma-3-27b-it | `005ad3404e59d6023443cb575daa05336842228a` | gated (Gemma Terms of Use) |
| google/gemma-scope-2-27b-it | `5c58dd4cddd52cef653059d85e12a86bf6222a28` | CC-BY-4.0; only the `resid_post` folders the manifest names |
| google/gemma-3-270m-it | `ac82b4e820549b854eebf28ce6dedaf9fdfa17b3` | test tier; gated; acquired from the ungated mirror daniel-dona/gemma-3-270m-it@99073d6b with sha256 proven equal |
| google/gemma-scope-2-270m-it | `49801301620db3e196553c903380aa21f42506fa` | test tier; layer-12 16k small/medium |
