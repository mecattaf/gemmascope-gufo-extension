# Config fixtures

| File | Source | sha256 | Note |
| --- | --- | --- | --- |
| `gemma-3-270m-it.config.json` | google/gemma-3-270m-it@`ac82b4e8`, the file `models[]` pins | `8983343e5bfbf8e336d222a522a1d781443491e9de2d081b8856f8fd26ab6046` | equal to the `models.lock.json` entry |
| `gemma-3-27b-it.config.json` | google/gemma-3-27b-it@`005ad340`, the file `models[]` pins | `cabd884f5e0d4f01a5bd7fe14bd4bacd0bd83f3725a02acbdc4e72dc001835fa` | equal to the `models.lock.json` entry; git blob id `11752a47dd94ad115fc842aca7d446ccfab0ff76`, the official `blobId` at that revision in the Hugging Face API |
| `gemma-3-27b-it.unsloth-mirror.config.json` | unsloth/gemma-3-27b-it (revision not recorded) | `a7d75383e1089a270c376275ab413cb74052d24041677be7344179c2c5ac17f5` | the mirror's rewrite (`"unsloth_fixed": true`), not the official file: it writes out the defaults the official file leaves to transformers, and sets EOS to 106 where the official file has `[1, 106]`. `gemmascope.config` checks that it parses to the official file's values apart from EOS |
| `gemma-3-1b-it.unsloth-mirror.config.json` | unsloth/gemma-3-1b-it (revision not recorded) | `c5b2136c452797c0c52cba5793ced59d95453dfdc3444433b03e27699ff1c2cd` | the mirror's rewrite; the 1B tier is not pinned in `models[]` and its official file is not here |

The two Google files come from repositories under the Gemma Terms of Use.
