#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""A tiny random Gemma 3 text model and its transformers FP32 outputs: the
no-weights fixture of the CPU reference (tests/reference_tiny_test.cpp).

  python3 -I tools/reference/tiny_gemma3.py --out tests/fixtures/tiny_gemma3

The model exercises what the 270M tier does not: a query width other than
hidden (heads * head_dim = 128 vs 64), grouped K/V (4 heads, 2 KV heads),
query_pre_attn_scalar other than head_dim, linear RoPE scaling on the global
layer (as the 27B has), a 6-token sliding window crossed by a 20-token
prompt, and random (1 + w) norm weights. Weights are seeded, stored as BF16
(like the real checkpoints) and reloaded as float32 for the reference.

Writes config.json and model.safetensors (save_pretrained, transformers 5
config format), expected.safetensors (float32: embed, layer<L>, logits,
steered.layer<L>, steer.vector) and expected.json (prompt, greedy and
steered greedy ids, versions). Steering is a forward hook that adds the
vector to model.layers.STEER_LAYER's output on every row, prompt and
generated (the provider's apply_to "all").
"""
import argparse
import json
import platform
from pathlib import Path

import numpy as np
import torch
import transformers
from safetensors.numpy import save_file
from transformers import Gemma3ForCausalLM, Gemma3TextConfig

SEED = 20261210
PROMPT_LEN = 20
NEW_TOKENS = 12
STEER_LAYER = 1
STEER_TOKEN = 77


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED)

    config = Gemma3TextConfig(
        vocab_size=256, hidden_size=64, intermediate_size=96, num_hidden_layers=4,
        num_attention_heads=4, num_key_value_heads=2, head_dim=32,
        query_pre_attn_scalar=24, sliding_window=6, max_position_embeddings=256,
        layer_types=["sliding_attention", "sliding_attention", "full_attention",
                     "sliding_attention"],
        rope_parameters={
            "full_attention": {"rope_type": "linear", "factor": 8.0, "rope_theta": 1_000_000.0},
            "sliding_attention": {"rope_type": "default", "rope_theta": 10_000.0},
        },
        rms_norm_eps=1e-6, tie_word_embeddings=True, bos_token_id=2, eos_token_id=1,
        pad_token_id=0, attn_implementation="eager")
    model = Gemma3ForCausalLM(config)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith("norm.weight"):
                p.uniform_(-0.5, 0.5)
            elif "embed_tokens" in name:
                # Rows of equal norm, so that no token wins on norm alone.
                p.normal_(0.0, 1.0)
                p.mul_(4.0 / p.norm(dim=1, keepdim=True))
            else:
                p.normal_(0.0, 1.0 / np.sqrt(p.shape[1]))
    model.to(torch.bfloat16).save_pretrained(out, safe_serialization=True)
    for extra in ["generation_config.json"]:
        (out / extra).unlink(missing_ok=True)

    model = Gemma3ForCausalLM.from_pretrained(
        out, local_files_only=True, dtype=torch.float32, attn_implementation="eager")
    model.eval()
    gen = torch.Generator().manual_seed(SEED)
    ids = [2] + torch.randint(3, 256, (PROMPT_LEN - 1,), generator=gen).tolist()
    layers = model.model.layers
    captured = {}

    def hook(index):
        def run(module, inputs, output):
            h = output[0] if isinstance(output, tuple) else output
            captured[index] = h[0].detach().to(torch.float32).numpy().copy()
        return run

    handles = [layer.register_forward_hook(hook(i)) for i, layer in enumerate(layers)]
    handles.append(model.model.embed_tokens.register_forward_hook(hook("embed")))
    tensors = {}
    with torch.no_grad():
        logits = model(torch.tensor([ids])).logits[0].to(torch.float32).numpy()
    tensors["embed"] = captured["embed"]
    for i in range(len(layers)):
        tensors[f"layer{i}"] = captured[i]
    tensors["logits"] = logits.copy()
    with torch.no_grad():
        greedy = model.generate(torch.tensor([ids]), do_sample=False, max_new_tokens=NEW_TOKENS,
                                eos_token_id=[1], pad_token_id=0)[0, len(ids):].tolist()

    # Steering: add a fixed vector to the steered layer's output on every row,
    # along the embedding row of STEER_TOKEN.
    embed = model.model.embed_tokens.weight.detach()
    vector = (embed[STEER_TOKEN] / embed[STEER_TOKEN].norm() * 40.0).to(torch.float32)

    def steer(module, inputs, output):
        if isinstance(output, tuple):
            return (output[0] + vector,) + tuple(output[1:])
        return output + vector

    # Prepended, so the capture hook of the same layer sees the steered output.
    steer_handle = layers[STEER_LAYER].register_forward_hook(steer, prepend=True)
    captured.clear()
    with torch.no_grad():
        model(torch.tensor([ids]))
    for i in range(len(layers)):
        tensors[f"steered.layer{i}"] = captured[i]
    tensors["steer.vector"] = vector.numpy().astype(np.float32)
    with torch.no_grad():
        steered = model.generate(torch.tensor([ids]), do_sample=False, max_new_tokens=NEW_TOKENS,
                                 eos_token_id=[1], pad_token_id=0)[0, len(ids):].tolist()
    steer_handle.remove()
    for h in handles:
        h.remove()

    save_file(tensors, str(out / "expected.safetensors"))
    (out / "expected.json").write_text(json.dumps({
        "seed": SEED, "prompt_ids": ids, "greedy_ids": greedy, "steer_layer": STEER_LAYER, "steer_token": STEER_TOKEN,
        "steered_greedy_ids": steered, "stop_ids": [1],
        "versions": {"python": platform.python_version(), "torch": torch.__version__,
                     "transformers": transformers.__version__, "numpy": np.__version__},
        "precision": "BF16 weights on disk, float32 reload, eager attention, CPU",
    }, indent=1) + "\n")
    print(json.dumps({"greedy": greedy, "steered": steered}))


if __name__ == "__main__":
    main()
