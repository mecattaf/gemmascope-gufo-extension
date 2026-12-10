# Evidence

Logs, test output and JSON reports of the runs docs/STATUS.md cites. All
runs were on one build host, an AMD Strix Halo machine, on the CPU (no GPU
device visible to any test).

Host names and absolute host paths in these files and in docs/ were
replaced with placeholders on 2026-12-10, before any publication; nothing
else in the logs changed. Paths that start at `/nix/store` are kept.

| Placeholder | Meaning |
| --- | --- |
| `<build host>` | the machine every run used |
| `<source dir>` | the staged copy of this repository the build read |
| `<build dir>` | the in-tree build directory (`$B` in docs/HARDWARE.md) |
| `<module dir>` | the fresh `HOME` and extension store of one `gufo extension install` run |
| `<reference dir>` | where the T1 capture is kept (`t1/`), outside the repository |
| `<gufo source>` | the gufo v0.41.0 checkout (`06aea4c2`) the in-tree build compiles against |
| `<gufo>`, `<gufo sdk>` | the deployed gufo 0.41.0 and its SDK |
| `<sdk dir>` | the folder holding the build helper and the cached development profile |
| `<venv dir>` | the Python reference environment (transformers 5.17.0) |
| `<270M model dir>`, `<270M SAE dir>` | google/gemma-3-270m-it and google/gemma-scope-2-270m-it, as `models[]` installs them |
| `<27B model dir>`, `<27B SAE dir>` | google/gemma-3-27b-it and the google/gemma-scope-2-27b-it `resid_post` folders |
