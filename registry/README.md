# Registry entry draft

`gemmascope.json` is the entry this repository would add to
gufo-org/gufo-extension as `extensions/gemmascope.json`. It is a draft and
has not been submitted.

Its release names a commit of this repository (`revision`) and the
`tools/registry.py digest` of a clean clone at that commit (`digest`, what
`gufo extension install` records). A file cannot hold the digest of the tree
that contains it, so the entry names the commit before the one that records
it: the commit that updates `gemmascope.json` changes only this folder's
entry. To check: clone, check out `revision`, run the registry's
`tools/registry.py digest <clone>`, and compare. The entry passes the
registry's entry validator (`validate` in `tools/registry.py`, run on this
file without adding it to the registry) at registry commit `8790aee`. Since
that commit (#71), an entry must carry `base_model`, `quantization`,
`drafting` and `image_input`, so validators from before it reject those
fields.

`REVIEW.md` answers the registry's pull-request template and reviewer
checklist for this version.

Before a submission (docs/STATUS.md, docs/HARDWARE.md): the GPU gates of the
HIP executor (it compiles and has never run), T3/T4 of docs/EVALUATION.md,
install by URL at the release commit, a `v0.1.0` tag and release, and the owner's
approval.
