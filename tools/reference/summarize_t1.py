#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Compacts a capture_270m.py output folder into the committed golden
tests/fixtures/t1_270m/summary.json: per-prompt token ids, argmax ids and
greedy continuations, per-SAE FVU and L0, the BOS measurement, and the
sha256 of the full outputs (which stay out of the repository).

  python3 -I tools/reference/summarize_t1.py <capture dir> <summary.json>
"""
import json
import statistics
import sys
from pathlib import Path


def main():
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    captures = json.loads((src / "captures.json").read_text(encoding="utf-8"))
    receipt = json.loads((src / "receipt.json").read_text())
    meta = captures["meta"]
    layer = str(meta["sae_layer"])
    prompts, bos = [], {name: {"norm_ratio": [], "error_ratio": [], "l0": []}
                        for name in meta["sae_names"]}
    for r in captures["prompts"]:
        entry = {"name": r["name"], "n_tokens": r["n_tokens"], "token_ids": r["token_ids"],
                 "argmax": r["argmax"], "sae": {}}
        if "greedy" in r:
            entry["greedy"] = r["greedy"]
        norms = r["residual_norms"][layer]
        for name, s in r["sae"].items():
            entry["sae"][name] = {"fvu": round(s["fvu"], 6) if s["fvu"] is not None else None,
                                  "l0_mean": round(s["l0_mean"], 4) if s["l0_mean"] is not None else None,
                                  "counted": s["counted"]}
            if r["token_ids"][0] == 2 and len(norms) > 2:
                rest_norm = statistics.median(norms[1:])
                rest_err = statistics.median(t["error_norm"] for t in s["tokens"][1:])
                bos[name]["norm_ratio"].append(norms[0] / rest_norm)
                bos[name]["error_ratio"].append(s["tokens"][0]["error_norm"] / rest_err)
                bos[name]["l0"].append(s["tokens"][0]["l0"])
        prompts.append(entry)
    bos_summary = {
        name: {"bos_norm_over_median_other": round(statistics.median(v["norm_ratio"]), 3),
               "bos_error_norm_over_median_other": round(statistics.median(v["error_ratio"]), 3),
               "bos_l0_median": statistics.median(v["l0"]),
               "prompts": len(v["l0"])}
        for name, v in bos.items()}
    out = {
        "meta": {**{k: meta[k] for k in ["model", "saes", "sae_layer", "sae_names", "masked_ids",
                                        "sae_reference"]},
                 "prompts_file": "tests/fixtures/prompts_t1.jsonl",
                 "versions": receipt["versions"], "precision": receipt["precision"],
                 "attn_implementation": receipt["attn_implementation"],
                 "inputs_verified_sha256": all(f["sha256_ok"] for group in receipt["verified"].values()
                                               for f in group),
                 "full_outputs": receipt["outputs"], "seconds": receipt["seconds"],
                 "max_rss_mib": receipt["max_rss_mib"], "tokens": receipt["tokens"]},
        "bos": bos_summary,
        "prompts": prompts,
    }
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")) + "\n",
                   encoding="utf-8")
    print(json.dumps({"bos": bos_summary, "bytes": dst.stat().st_size}))


if __name__ == "__main__":
    main()
