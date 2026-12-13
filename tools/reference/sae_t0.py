#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Writes tests/fixtures/sae_t0: two synthetic Gemma Scope 2-format SAEs and
their float64 numpy reference outputs (tier T0 of docs/EVALUATION.md).

  python3 -I tools/reference/sae_t0.py <repo>/tests/fixtures/sae_t0

The reference follows SAELens' JumpReLU (loaders.py gemma_3 loader;
f = ReLU(z) * (z > threshold), z = x W_enc + b_enc, x_hat = f W_dec + b_dec
[+ x W_skip]) in float64 on float32 parameters. Activations are rounded to
float32 before decoding, as the extension stores them.
"""
import json
import sys
from pathlib import Path

import numpy as np
from safetensors.numpy import save_file

SEED = 20261210


def make(rng, d_in, d_sae, d_out, affine):
    p = {
        "w_enc": (rng.standard_normal((d_in, d_sae)) / np.sqrt(d_in)).astype(np.float32),
        "b_enc": (rng.standard_normal(d_sae) * 0.1 - 0.5).astype(np.float32),
        "threshold": rng.uniform(0.2, 0.8, d_sae).astype(np.float32),
        "w_dec": (rng.standard_normal((d_sae, d_out)) * 0.1).astype(np.float32),
        "b_dec": (rng.standard_normal(d_out) * 0.1).astype(np.float32),
    }
    if affine:
        p["affine_skip_connection"] = (rng.standard_normal((d_in, d_out)) * 0.05).astype(np.float32)
    return p


def reference(p, x, target, affine):
    w_enc = p["w_enc"].astype(np.float64)
    z = x.astype(np.float64) @ w_enc + p["b_enc"].astype(np.float64)
    th = p["threshold"].astype(np.float64)
    active = (z > th) & (z > 0)
    f32 = np.where(active, z, 0.0).astype(np.float32)
    x_hat = f32.astype(np.float64) @ p["w_dec"].astype(np.float64) + p["b_dec"].astype(np.float64)
    if affine:
        x_hat += x.astype(np.float64) @ p["affine_skip_connection"].astype(np.float64)
    x_hat32 = x_hat.astype(np.float32)
    err = ((target.astype(np.float64) - x_hat32.astype(np.float64)) ** 2).sum()
    mean = target.astype(np.float64).mean(axis=0)
    var = ((target.astype(np.float64) - mean) ** 2).sum()
    tokens = []
    for t in range(x.shape[0]):
        ids = np.nonzero(active[t])[0]
        near = np.nonzero(np.abs(z[t] - th) < 1e-5)[0]
        order = sorted(ids.tolist(), key=lambda j: (-float(f32[t, j]), j))
        tokens.append({
            "x": [float(v) for v in x[t]],
            "target": [float(v) for v in target[t]],
            "active": [[int(j), float(f32[t, j])] for j in ids],
            "near_threshold": [int(j) for j in near],
            "x_hat": [float(v) for v in x_hat32[t]],
            "top5": order[:5],
        })
    return {
        "tokens": tokens,
        "fvu": float(err / var),
        "l0_mean": float(active.sum(axis=1).mean()),
        "fp32_path_flips": int(
            (((x @ p["w_enc"] + p["b_enc"]) > p["threshold"]) != (z > th)).sum()),
    }


def main(out):
    out = Path(out)
    rng = np.random.default_rng(SEED)
    cases = {}
    for label, folder, d_in, d_sae, d_out, affine, n in [
        ("sae", "sae", 64, 512, 64, False, 8),
        ("affine_transcoder", "transcoder", 64, 256, 48, True, 6),
    ]:
        p = make(rng, d_in, d_sae, d_out, affine)
        x = (rng.standard_normal((n, d_in)) * 2.0).astype(np.float32)
        target = x if not affine else (rng.standard_normal((n, d_out))).astype(np.float32)
        (out / folder).mkdir(parents=True, exist_ok=True)
        save_file(p, str(out / folder / "params.safetensors"))
        config = {
            "hf_hook_point_in": "synthetic.in",
            "hf_hook_point_out": "synthetic.out",
            "width": d_sae,
            "model_name": "synthetic",
            "architecture": "jump_relu",
            "l0": 0,
            "affine_connection": affine,
            "type": "transcoder" if affine else "sae",
        }
        (out / folder / "config.json").write_text(json.dumps(config, indent=2) + "\n")
        ref = reference(p, x, target, affine)
        ref.update({"folder": folder, "d_in": d_in, "d_sae": d_sae, "d_out": d_out,
                    "affine": affine})
        cases[label] = ref
    meta = {"seed": SEED, "numpy": np.__version__,
            "generator": "tools/reference/sae_t0.py"}
    (out / "expected.json").write_text(json.dumps({"meta": meta, "cases": cases}) + "\n")
    print(json.dumps({k: {"l0_mean": v["l0_mean"], "fvu": v["fvu"],
                          "fp32_path_flips": v["fp32_path_flips"]} for k, v in cases.items()}))


if __name__ == "__main__":
    main(sys.argv[1])
