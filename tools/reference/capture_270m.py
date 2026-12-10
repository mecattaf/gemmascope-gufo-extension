#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""T1 reference captures on the 270M tier (docs/EVALUATION.md):
transformers FP32 on the CPU, Gemma 3 270M IT with forward hooks on every
decoder layer (model.layers.N output = the resid_post hook), and the Gemma
Scope 2 SAEs applied to the layer-12 residuals in float64 numpy
(SAELens-equivalent JumpReLU).

  python3 -I tools/reference/capture_270m.py --model <gemma-3-270m-it dir> \
      --saes <gemma-scope-2-270m-it dir> --prompts tests/fixtures/prompts_t1.jsonl \
      --manifest-dir <library-fetch manifests> --out <dir>

Writes <out>/residuals.safetensors (p<i>.embed and p<i>.layer<L>, float32
[tokens, hidden]), <out>/captures.json (token ids, SAE features, metrics,
greedy continuations) and <out>/receipt.json (inputs verified by sha256,
versions, timings). Loads with local_files_only; never trust_remote_code.
"""
import argparse
import hashlib
import json
import os
import platform
import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch
import transformers
from safetensors.numpy import load_file, save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

SAE_LAYER = 12
SPECIAL_MASK_IDS = None  # filled from the config: bos, eos, pad
NEAR = 1e-5


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 22):
            h.update(chunk)
    return h.hexdigest()


def verify(root, manifest_path):
    manifest = json.loads(Path(manifest_path).read_text())
    entries = manifest if isinstance(manifest, list) else [manifest]
    checked = []
    for entry in entries:
        for f in entry["files"]:
            path = Path(root) / f["name"]
            ok = path.stat().st_size == f["bytes"] and sha256(path) == f["oid"]
            checked.append({"file": f["name"], "bytes": f["bytes"], "sha256_ok": ok})
            if not ok:
                sys.exit(f"verification failed: {path}")
    return checked


def sae_reference(params, x, ids, mask_ids):
    """float64 JumpReLU on float32 inputs; activations rounded to float32."""
    w_enc = params["w_enc"].astype(np.float64)
    th = params["threshold"].astype(np.float64)
    z = x.astype(np.float64) @ w_enc + params["b_enc"].astype(np.float64)
    active = (z > th) & (z > 0)
    f32 = np.where(active, z, 0.0).astype(np.float32)
    x_hat = (f32.astype(np.float64) @ params["w_dec"].astype(np.float64)
             + params["b_dec"].astype(np.float64)).astype(np.float32)
    err = ((x.astype(np.float64) - x_hat.astype(np.float64)) ** 2).sum(axis=1)
    counted = np.array([i not in mask_ids for i in ids])
    xs = x.astype(np.float64)[counted]
    var = ((xs - xs.mean(axis=0)) ** 2).sum() if counted.sum() > 1 else float("nan")
    tokens = []
    for t in range(x.shape[0]):
        act_ids = np.nonzero(active[t])[0]
        near = np.nonzero(np.abs(z[t] - th) < NEAR * np.maximum(1.0, np.abs(th)))[0]
        order = sorted(act_ids.tolist(), key=lambda j: (-float(f32[t, j]), j))
        tokens.append({
            "ids": [int(j) for j in act_ids],
            "acts": [float(f32[t, j]) for j in act_ids],
            "near": [int(j) for j in near],
            "top16": order[:16],
            "l0": int(active[t].sum()),
            "norm": float(np.sqrt((x[t].astype(np.float64) ** 2).sum())),
            "error_norm": float(np.sqrt(err[t])),
        })
    return {
        "tokens": tokens,
        "fvu": float(err[counted].sum() / var) if counted.sum() > 1 else None,
        "l0_mean": float(active[counted].sum(axis=1).mean()) if counted.any() else None,
        "counted": int(counted.sum()),
        "threshold_min": float(th.min()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--saes", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--manifest-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-new-tokens", type=int, default=32)
    args = ap.parse_args()
    t0 = time.time()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "8")))

    receipt = {"started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
               "versions": {"python": platform.python_version(), "torch": torch.__version__,
                            "transformers": transformers.__version__, "numpy": np.__version__},
               "precision": "float32 activations and weights (bf16 checkpoint upcast)",
               "attn_implementation": "eager", "device": "cpu"}
    receipt["verified"] = {
        "model": verify(args.model, Path(args.manifest_dir) / "gufoext-gemma-3-270m-it.json"),
        "saes": verify(args.saes, Path(args.manifest_dir) / "gufoext-gemma-scope-2-270m-it.json"),
    }
    receipt["verify_seconds"] = round(time.time() - t0, 1)

    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, dtype=torch.float32, attn_implementation="eager")
    model.eval()
    cfg = model.config
    mask_ids = {cfg.bos_token_id, cfg.pad_token_id}
    eos = cfg.eos_token_id
    mask_ids.update(eos if isinstance(eos, list) else [eos])
    layers = model.model.layers
    captured = {}

    def hook(index):
        def run(module, inputs, output):
            h = output[0] if isinstance(output, tuple) else output
            captured[index] = h[0].detach().to(torch.float32).numpy().copy()
        return run

    handles = [layer.register_forward_hook(hook(i)) for i, layer in enumerate(layers)]
    handles.append(model.model.embed_tokens.register_forward_hook(hook("embed")))

    sae_names = sorted(p.name for p in (Path(args.saes) / "resid_post").iterdir())
    saes = {name: load_file(str(Path(args.saes) / "resid_post" / name / "params.safetensors"))
            for name in sae_names}

    prompts = [json.loads(line) for line in open(args.prompts, encoding="utf-8")]
    tensors, records = {}, []
    t_forward = time.time()
    for i, p in enumerate(prompts):
        rendered = tok.apply_chat_template(p["messages"], tokenize=False,
                                           add_generation_prompt=p["add_generation_prompt"])
        ids = tok(rendered, add_special_tokens=False)["input_ids"]
        captured.clear()
        with torch.no_grad():
            logits = model(torch.tensor([ids])).logits[0].to(torch.float32)
        tensors[f"p{i}.embed"] = captured["embed"]
        for layer in range(len(layers)):
            tensors[f"p{i}.layer{layer}"] = captured[layer]
        top = torch.topk(logits, 5, dim=-1)
        record = {
            "name": p["name"], "rendered": rendered, "token_ids": ids,
            "n_tokens": len(ids),
            "argmax": top.indices[:, 0].tolist(),
            "top5_ids": top.indices.tolist(),
            "top5_logits": [[round(float(v), 4) for v in row] for row in top.values],
            "residual_norms": {str(layer): [round(float(v), 4) for v in
                                            np.linalg.norm(captured[layer], axis=1)]
                               for layer in range(len(layers))},
            "sae": {name: sae_reference(saes[name], captured[SAE_LAYER], ids, mask_ids)
                    for name in sae_names},
        }
        if p.get("generate"):
            with torch.no_grad():
                gen = model.generate(torch.tensor([ids]), do_sample=False,
                                     max_new_tokens=args.max_new_tokens,
                                     eos_token_id=[1, 106], pad_token_id=0)
            new = gen[0, len(ids):].tolist()
            record["greedy"] = {"max_new_tokens": args.max_new_tokens, "ids": new,
                                "text": tok.decode(new, skip_special_tokens=True)}
        records.append(record)
        print(f"{i:2d} {p['name']:<18} tokens={len(ids):5d} "
              + " ".join(f"{n.split('_')[-1]}:L0={r['l0_mean']:.1f},FVU={r['fvu']:.4f}"
                         for n, r in record["sae"].items()), flush=True)
    for h in handles:
        h.remove()
    receipt["forward_seconds"] = round(time.time() - t_forward, 1)

    save_file(tensors, str(out / "residuals.safetensors"),
              metadata={"layers": str(len(layers)), "hook": "model.layers.N output (resid_post)",
                        "dtype": "float32"})
    captures = {
        "meta": {"model": "google/gemma-3-270m-it@ac82b4e820549b854eebf28ce6dedaf9fdfa17b3",
                 "saes": "google/gemma-scope-2-270m-it@49801301620db3e196553c903380aa21f42506fa",
                 "sae_layer": SAE_LAYER, "sae_names": sae_names,
                 "masked_ids": sorted(mask_ids), "near_threshold": NEAR,
                 "sae_reference": "float64 numpy JumpReLU, f = ReLU(z) * (z > threshold)",
                 "prompts": args.prompts},
        "prompts": records,
    }
    (out / "captures.json").write_text(json.dumps(captures, ensure_ascii=False) + "\n",
                                       encoding="utf-8")
    receipt["outputs"] = {name: {"bytes": (out / name).stat().st_size, "sha256": sha256(out / name)}
                          for name in ["residuals.safetensors", "captures.json"]}
    receipt["max_rss_mib"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
    receipt["seconds"] = round(time.time() - t0, 1)
    receipt["prompts"] = len(records)
    receipt["tokens"] = sum(r["n_tokens"] for r in records)
    (out / "receipt.json").write_text(json.dumps(receipt, indent=1) + "\n")
    print(json.dumps({k: receipt[k] for k in ["seconds", "max_rss_mib", "prompts", "tokens"]}))


if __name__ == "__main__":
    main()
