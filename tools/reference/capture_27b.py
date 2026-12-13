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
in the checkpoint's own dtype), fp32 (the whole model loaded in FP32; 108 GB
for the 27B, so only for small models), or fp32-stream: FP32 arithmetic
with about 9 GB resident. The text model is built empty (meta device) as
Gemma3ForCausalLM from the text config; the embedding (tied to lm_head) and
final norm are read in FP32, and each decoder layer's weights are read from
the shards in FP32 just before it runs and dropped after. The prompts run as
one right-padded batch (one pass over the shards), so no greedy tokens: use
--max-new-tokens 0. need about 14 GiB.

A BF16 load also rounds a value that is not a weight: the embedding's
embed_scale buffer, sqrt(hidden_size), is created in the load dtype (73.5 for
the 27B's 73.32; 25.25 for the 270M's 25.298; transformers keeps this on
purpose, modeling_gemma3.py). fp32 and fp32-stream use the FP32 value, as the
CPU reference and the HIP executor do. Writes <out>/residuals.safetensors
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


def stream_fp32_model(model_dir):
    """The text model in FP32 with one decoder layer's weights resident at a
    time (--precision fp32-stream). Checkpoint names are matched by suffix,
    so both the 27B's language_model.model.* and the 270M's model.* work."""
    from safetensors import safe_open
    from transformers import AutoConfig
    from transformers.models.gemma3 import modeling_gemma3 as g3

    root = Path(model_dir)
    config = AutoConfig.from_pretrained(model_dir, local_files_only=True)
    text = getattr(config, "text_config", config)
    if getattr(text, "tie_word_embeddings", True) is False:
        sys.exit("fp32-stream expects lm_head tied to the embedding")
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(text, attn_implementation="eager",
                                                 dtype=torch.float32)
    model.eval()
    index = root / "model.safetensors.index.json"
    if index.is_file():
        where = json.loads(index.read_text())["weight_map"]
    else:
        with safe_open(str(root / "model.safetensors"), framework="pt") as f:
            where = {k: "model.safetensors" for k in f.keys()}
    shards = {}

    def read(rel):
        hits = [k for k in where if (k == "model." + rel or k.endswith(".model." + rel))
                and "vision" not in k]
        if len(hits) != 1:
            sys.exit(f"checkpoint names for {rel}: {hits}")
        shard = where[hits[0]]
        if shard not in shards:
            shards[shard] = safe_open(str(root / shard), framework="pt")
        return torch.nn.Parameter(shards[shard].get_tensor(hits[0]).to(torch.float32),
                                  requires_grad=False)

    tm = model.model
    tm.embed_tokens.weight = read("embed_tokens.weight")
    tm.embed_tokens.embed_scale = torch.tensor(text.hidden_size ** 0.5, dtype=torch.float32)
    model.lm_head.weight = tm.embed_tokens.weight
    tm.norm.weight = read("norm.weight")
    tm.rotary_emb = g3.Gemma3RotaryEmbedding(text)  # built on the CPU in FP32
    for i, layer in enumerate(tm.layers):
        if list(layer.buffers()):
            sys.exit("a decoder layer holds buffers; fp32-stream does not rebuild them")

        def load(module, inputs, i=i):
            for name, _ in list(module.named_parameters()):
                owner, _, leaf = name.rpartition(".")
                setattr(module.get_submodule(owner) if owner else module, leaf,
                        read(f"layers.{i}.{name}"))

        def drop(module, inputs, output):
            module.to("meta")

        layer.register_forward_pre_hook(load)
        layer.register_forward_hook(drop)
    leftover = [n for n, p in model.named_parameters() if p.is_meta and ".layers." not in n]
    if leftover:
        sys.exit(f"fp32-stream left parameters unread: {leftover}")
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--saes", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--layers", default="16,31,40,53")
    ap.add_argument("--widths", default="16k")
    ap.add_argument("--max-new-tokens", type=int, default=8)
    ap.add_argument("--precision", choices=["bf16", "fp32", "fp32-stream"], default="bf16")
    args = ap.parse_args()
    stream = args.precision == "fp32-stream"
    if stream and args.max_new_tokens:
        sys.exit("fp32-stream runs one batched prefill; pass --max-new-tokens 0")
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
                   "fp32": "float32 weights and activations on the CPU (the whole model loaded in float32)",
                   "fp32-stream": "float32 weights and activations on the CPU, one decoder layer's "
                                  "weights read at a time; the prompts as one right-padded batch",
               }[args.precision],
               "attn_implementation": "eager", "device": "cpu", "layers": layer_ids,
               "masked_ids": sorted(mask_ids), "mask_source": "config.json top level eos_token_id"}
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    t_load = time.time()
    if stream:
        model = stream_fp32_model(args.model)
    else:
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

    def hook(index):
        def run(module, inputs, output):
            h = output[0] if isinstance(output, tuple) else output
            residual_dtypes.add(str(h.dtype))
            captured[index] = h.detach().to(torch.float32).numpy().copy()  # [batch, tokens, hidden]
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
    if not sae_names:
        sys.exit(f"no SAE folders under {root}")

    def sae(name):
        """Read on first use, so fp32-stream reads them after the model is gone."""
        if name not in saes:
            saes[name] = load_file(str(root / name / "params.safetensors"))
        return saes[name]

    prompts = [json.loads(line) for line in open(args.prompts, encoding="utf-8")]
    tensors, records = {}, []
    t_forward = time.time()
    rendered_all = [tok.apply_chat_template(p["messages"], tokenize=False,
                                            add_generation_prompt=p["add_generation_prompt"])
                    for p in prompts]
    ids_all = [tok(r, add_special_tokens=False)["input_ids"] for r in rendered_all]
    if stream:
        # One right-padded batch: causal attention keeps every real token
        # from the padding after it, and the shards are read once.
        width = max(map(len, ids_all))
        input_ids = torch.zeros((len(ids_all), width), dtype=torch.long)
        attention = torch.zeros_like(input_ids)
        for b, ids in enumerate(ids_all):
            input_ids[b, :len(ids)] = torch.tensor(ids)
            attention[b, :len(ids)] = 1
        captured.clear()
        tp = time.time()
        with torch.no_grad():
            batch_logits = model(input_ids, attention_mask=attention, use_cache=False).logits
        receipt["batch_prefill_seconds"] = round(time.time() - tp, 1)
        logits_dtypes.add(str(batch_logits.dtype))
        batch_rows = dict(captured)
        del model  # the FP32 embedding (5.6 GB for the 27B) goes before the SAEs are read
    for i, p in enumerate(prompts):
        rendered, ids = rendered_all[i], ids_all[i]
        if stream:
            rows = {layer: np.ascontiguousarray(batch_rows[layer][i, :len(ids)])
                    for layer in layer_ids}
            logits = batch_logits[i, :len(ids)].to(torch.float32)
            prefill_seconds = None
        else:
            captured.clear()
            tp = time.time()
            with torch.no_grad():
                raw_logits = model(torch.tensor([ids]), use_cache=False).logits[0]
            logits_dtypes.add(str(raw_logits.dtype))
            logits = raw_logits.to(torch.float32)
            prefill_seconds = round(time.time() - tp, 2)
            rows = {layer: captured[layer][0] for layer in layer_ids}
        for layer in layer_ids:
            tensors[f"p{i}.layer{layer}"] = rows[layer]
        top = torch.topk(logits, 5, dim=-1)
        record = {
            "name": p["name"], "rendered": rendered, "token_ids": ids, "n_tokens": len(ids),
            "prefill_seconds": prefill_seconds,
            "argmax": top.indices[:, 0].tolist(),
            "top5_ids": top.indices.tolist(),
            "residual_norms": {str(layer): [round(float(v), 4) for v in
                                            np.linalg.norm(rows[layer], axis=1)]
                               for layer in layer_ids},
            "sae": {name: sae_reference(sae(name), rows[int(name.split("_")[1])], ids, mask_ids)
                    for name in sae_names},
            "max_abs_residual": {str(layer): float(np.abs(rows[layer]).max())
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
        print(f"{i:2d} {p['name']:<14} tokens={len(ids):4d} "
              + ("batched " if prefill_seconds is None else f"prefill={prefill_seconds:6.1f}s ")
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
