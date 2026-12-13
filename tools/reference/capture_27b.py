#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""T4 reference capture on the 27B tier (docs/HARDWARE.md, G3): transformers
BF16 on the CPU, Gemma 3 27B IT with forward hooks on the decoder layers
named by --layers (model.layers.N output = the resid_post hook), and the Gemma
Scope 2 16k SAEs of those layers applied to the residuals in float64 numpy
(SAELens-equivalent JumpReLU). Adapted from capture_270m.py.

  python3 -I tools/reference/capture_27b.py --model <gemma-3-27b-it dir> \
      --saes <gemma-scope-2-27b-it dir holding resid_post/> \
      --prompts tests/fixtures/prompts_27b_short.jsonl --out <dir> [--layers 16,31,40,53]

Memory: the BF16 checkpoint is about 54 GB resident, so run it as a kit job
(gpu_job.sh, need about 70 GiB); it uses no GPU.

--precision picks the arithmetic: bf16 (the default; weights and activations
in the checkpoint's own dtype), fp32 (the whole model upcast; 108 GB for the
27B, so only for small models), or fp32-layers: the model is held in BF16, the
embedding, final norm and rotary tables are upcast to FP32, and each decoder
layer is upcast to FP32 just before it runs and cast back after, so the
residual stream and every product are FP32 with one layer's FP32 copy (1.7 GB
for the 27B) at a time. BF16 -> FP32 -> BF16 is exact, so fp32-layers computes
what fp32 computes. Writes <out>/residuals.safetensors
(p<i>.layer<L>, float32 [tokens, hidden]), <out>/captures.json (same shape as the
270M capture: token ids, SAE metrics and top-16 per token, greedy ids) and
<out>/receipt.json. The aggregates leave out ids {0, 1, 2, 106}: BOS 2 and PAD 0
(the defaults, as src/config.cpp reads them) and EOS [1, 106] taken from the TOP
LEVEL of config.json (docs/CONTRACT.md). Loads with local_files_only; never
trust_remote_code.
"""
import argparse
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from capture_270m import sae_reference, sha256  # noqa: E402  (same JumpReLU reference)


def decoder_layers(model):
    """The decoder blocks, wherever this transformers version puts them."""
    best = None
    for _, module in model.named_modules():
        if isinstance(module, torch.nn.ModuleList) and len(module) > 0 \
                and "DecoderLayer" in type(module[0]).__name__:
            if best is None or len(module) > len(best):
                best = module
    if best is None:
        sys.exit("no decoder layer list found")
    return best


def use_fp32_layers(model, layers):
    """FP32 arithmetic for a BF16 model, one decoder layer upcast at a time:
    the text model's other children (embedding, tied to lm_head; final norm;
    rotary tables) are upcast once, and each decoder layer is upcast just
    before it runs and cast back to BF16 after (exact both ways).

    One value is not a weight: the embedding's embed_scale buffer,
    sqrt(hidden_size), is created at load time in the load dtype, so a BF16
    load holds it rounded to BF16 (73.5 for the 27B's sqrt(5376) = 73.32;
    25.25 for the 270M's 25.298). It is recomputed in FP32 here, as an FP32
    load computes it."""
    text_model = next(m for m in model.modules() if getattr(m, "layers", None) is layers)
    for child in text_model.children():
        if child is not layers:
            child.float()
    for module in text_model.modules():
        scale = getattr(module, "embed_scale", None)
        if isinstance(scale, torch.Tensor):
            module.embed_scale = torch.tensor(module.embedding_dim ** 0.5, dtype=torch.float32)
    head = model.get_output_embeddings()
    if head is not None and head.weight.dtype != torch.float32:
        head.float()

    def up(module, inputs):
        module.float()

    def down(module, inputs, output):
        module.to(torch.bfloat16)

    for layer in layers:
        layer.register_forward_pre_hook(up)
        layer.register_forward_hook(down)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--saes", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--layers", default="16,31,40,53")
    ap.add_argument("--widths", default="16k")
    ap.add_argument("--max-new-tokens", type=int, default=8)
    ap.add_argument("--precision", choices=["bf16", "fp32", "fp32-layers"], default="bf16")
    args = ap.parse_args()
    t0 = time.time()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "24")))
    layer_ids = [int(x) for x in args.layers.split(",")]
    widths = args.widths.split(",")

    raw = json.loads((Path(args.model) / "config.json").read_text())
    eos = raw.get("eos_token_id", [1, 106])
    eos = eos if isinstance(eos, list) else [eos]
    mask_ids = {0, 2, *eos}  # PAD 0 and BOS 2 are the defaults; EOS from the top level
    if mask_ids != {0, 1, 2, 106}:
        sys.exit(f"unexpected mask ids {sorted(mask_ids)}; the contract says {{0,1,2,106}}")

    receipt = {"started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
               "versions": {"python": platform.python_version(), "torch": torch.__version__,
                            "transformers": transformers.__version__, "numpy": np.__version__},
               "precision": {
                   "bf16": "bfloat16 weights and activations on the CPU (the checkpoint's own dtype)",
                   "fp32": "float32 weights and activations on the CPU (the whole model upcast)",
                   "fp32-layers": "float32 activations and products on the CPU; the BF16 weights of "
                                  "each decoder layer upcast to float32 just before it runs",
               }[args.precision],
               "attn_implementation": "eager", "device": "cpu", "layers": layer_ids,
               "masked_ids": sorted(mask_ids), "mask_source": "config.json top level eos_token_id"}
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    t_load = time.time()
    model = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True,
        dtype=torch.float32 if args.precision == "fp32" else torch.bfloat16,
        attn_implementation="eager")
    model.eval()
    receipt["load_seconds"] = round(time.time() - t_load, 1)
    receipt["model_class"] = type(model).__name__
    layers = decoder_layers(model)
    n_layers = len(layers)
    captured = {}
    residual_dtypes, logits_dtypes = set(), set()
    if args.precision == "fp32-layers":
        use_fp32_layers(model, layers)

    def hook(index):
        def run(module, inputs, output):
            h = output[0] if isinstance(output, tuple) else output
            residual_dtypes.add(str(h.dtype))
            captured[index] = h[0].detach().to(torch.float32).numpy().copy()
        return run

    handles = [layers[i].register_forward_hook(hook(i)) for i in layer_ids]

    sae_names, saes = [], {}
    root = Path(args.saes) / "resid_post"
    for layer in layer_ids:
        for width in widths:
            for size in ("small", "medium"):
                name = f"layer_{layer}_width_{width}_l0_{size}"
                if (root / name / "params.safetensors").is_file():
                    sae_names.append(name)
                    saes[name] = load_file(str(root / name / "params.safetensors"))
    if not saes:
        sys.exit(f"no SAE folders under {root}")

    prompts = [json.loads(line) for line in open(args.prompts, encoding="utf-8")]
    tensors, records = {}, []
    t_forward = time.time()
    for i, p in enumerate(prompts):
        rendered = tok.apply_chat_template(p["messages"], tokenize=False,
                                           add_generation_prompt=p["add_generation_prompt"])
        ids = tok(rendered, add_special_tokens=False)["input_ids"]
        captured.clear()
        tp = time.time()
        with torch.no_grad():
            raw_logits = model(torch.tensor([ids]), use_cache=False).logits[0]
        logits_dtypes.add(str(raw_logits.dtype))
        logits = raw_logits.to(torch.float32)
        prefill_seconds = time.time() - tp
        for layer in layer_ids:
            tensors[f"p{i}.layer{layer}"] = captured[layer]
        top = torch.topk(logits, 5, dim=-1)
        record = {
            "name": p["name"], "rendered": rendered, "token_ids": ids, "n_tokens": len(ids),
            "prefill_seconds": round(prefill_seconds, 2),
            "argmax": top.indices[:, 0].tolist(),
            "top5_ids": top.indices.tolist(),
            "residual_norms": {str(layer): [round(float(v), 4) for v in
                                            np.linalg.norm(captured[layer], axis=1)]
                               for layer in layer_ids},
            "sae": {name: sae_reference(saes[name], captured[int(name.split("_")[1])], ids, mask_ids)
                    for name in sae_names},
            "max_abs_residual": {str(layer): float(np.abs(captured[layer]).max())
                                 for layer in layer_ids},
        }
        if p.get("generate") and args.max_new_tokens > 0:
            captured.clear()
            with torch.no_grad():
                gen = model.generate(torch.tensor([ids]), do_sample=False,
                                     max_new_tokens=args.max_new_tokens,
                                     eos_token_id=[1, 106], pad_token_id=0)
            new = gen[0, len(ids):].tolist()
            record["greedy"] = {"max_new_tokens": args.max_new_tokens, "ids": new,
                                "text": tok.decode(new, skip_special_tokens=True)}
        records.append(record)
        print(f"{i:2d} {p['name']:<14} tokens={len(ids):4d} prefill={prefill_seconds:6.1f}s "
              + " ".join(f"L{n.split('_')[1]}{n.split('_')[-1][0]}:FVU={r['fvu']:.4f}"
                         for n, r in record["sae"].items() if r["fvu"] is not None), flush=True)
    for h in handles:
        h.remove()
    receipt["forward_seconds"] = round(time.time() - t_forward, 1)
    receipt["residual_dtypes"] = sorted(residual_dtypes)
    receipt["logits_dtypes"] = sorted(logits_dtypes)

    save_file(tensors, str(out / "residuals.safetensors"),
              metadata={"layers": ",".join(map(str, layer_ids)), "num_layers": str(n_layers),
                        "hook": "model.layers.N output (resid_post)", "dtype": "float32"})
    captures = {
        "meta": {"model": "google/gemma-3-27b-it@005ad3404e59d6023443cb575daa05336842228a",
                 "saes": "google/gemma-scope-2-27b-it@5c58dd4cddd52cef653059d85e12a86bf6222a28",
                 "layers": layer_ids, "sae_names": sae_names, "masked_ids": sorted(mask_ids),
                 "sae_reference": "float64 numpy JumpReLU, f = ReLU(z) * (z > threshold)",
                 "precision": args.precision,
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
