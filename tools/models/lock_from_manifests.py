#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Writes models.lock.json (gufo's tools/models/lock.py format) from
library-fetch manifests instead of the Hugging Face API.

gufo's lock.py hashes small files by downloading them, which needs a token
for the gated Gemma 3 repositories. The library-fetch manifests used to
acquire the artifacts already record every file's size and SHA-256 (LFS
object ids for large files; for small files, the SHA-256 of the bytes that
library-fetch downloaded and verified). This tool selects each component's
files with the same glob rules as lock.py and copies size and SHA-256 from
the manifests. Afterwards run gufo's offline check:

  python3 -I tools/models/lock_from_manifests.py . <manifest.json>...
  python3 -I <gufo>/tools/models/lock.py --check .

A manifest is a list of {"id", "files": [{"name", "bytes", "oid", "url"}]}
with url = https://huggingface.co/<repo>/resolve/<revision>/<name>.
--tree <repo>@<revision>=<tree.json> adds a Hugging Face tree listing
(api/models/<repo>/tree/<revision>?recursive=true) to check that the globs
select no file the manifests lack.
"""
import argparse
import fnmatch
import json
import re
import sys
from pathlib import Path

RESOLVE = re.compile(r"^https://huggingface\.co/(?P<repo>[^/]+/[^/]+)/resolve/(?P<rev>[0-9a-f]{40})/(?P<path>.+)$")


def matches(path, patterns):
    return any(fnmatch.fnmatchcase(path, p + "*" if p.endswith("/") else p) for p in patterns)


def selected(paths, include, exclude):
    return sorted(p for p in paths if (not include or matches(p, include)) and not matches(p, exclude))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("extension", type=Path)
    ap.add_argument("manifests", nargs="+", type=Path)
    ap.add_argument("--tree", action="append", default=[])
    args = ap.parse_args()

    known = {}  # (repo, revision) -> {path: (size, sha256)}
    for manifest in args.manifests:
        data = json.loads(manifest.read_text())
        for entry in data if isinstance(data, list) else [data]:
            for f in entry["files"]:
                m = RESOLVE.match(f["url"])
                if not m or not re.fullmatch(r"[0-9a-f]{64}", f["oid"]):
                    sys.exit(f"{manifest}: {f['name']}: no Hugging Face URL or SHA-256")
                if m["path"] != f["name"]:
                    sys.exit(f"{manifest}: {f['name']}: URL path differs")
                files = known.setdefault((m["repo"], m["rev"]), {})
                prior = files.get(f["name"])
                if prior and prior != (f["bytes"], f["oid"]):
                    sys.exit(f"{manifest}: {f['name']}: conflicting records")
                files[f["name"]] = (f["bytes"], f["oid"])
    trees = {}
    for spec in args.tree:
        key, path = spec.split("=", 1)
        repo, rev = key.split("@")
        listing = json.loads(Path(path).read_text())
        trees[(repo, rev)] = {e["path"]: e["size"] for e in listing if e.get("type") == "file"}

    manifest = json.loads((args.extension / "extension.json").read_text())
    result = {"schema": 1, "models": {}}
    total = 0
    for model in manifest["models"]:
        components = {}
        for c in model["components"]:
            key = (c["source"]["hf"], c["source"]["revision"])
            include, exclude = c.get("include", []), c.get("exclude", [])
            files = known.get(key, {})
            paths = selected(files, include, exclude)
            name = f"{model['id']}/{c['role']}"
            for pattern in include:
                if not any(matches(p, [pattern]) for p in paths):
                    sys.exit(f"{name}: no manifest file matches {pattern}")
            if key in trees:
                want = selected(trees[key], include, exclude)
                if want != paths:
                    sys.exit(f"{name}: the tree selects {sorted(set(want) ^ set(paths))} differently")
                for p in paths:
                    if trees[key][p] != files[p][0]:
                        sys.exit(f"{name}: {p}: tree size differs")
            entries = [{"path": p, "size": files[p][0], "sha256": files[p][1]} for p in paths]
            total += sum(e["size"] for e in entries)
            components[c["role"]] = {"source": c["source"], "include": include,
                                     "exclude": exclude, "files": entries}
        result["models"][model["id"]] = components
    out = args.extension / "models.lock.json"
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(f"wrote {out}: {len(result['models'])} models, {total / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
