#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Request lines for the 27B end-to-end runs (docs/HARDWARE.md G2, G4, G5), one JSON object per line.

  python3 -I tools/smoke/make_requests_27b.py load > requests_27b_load.jsonl   # G2
  python3 -I tools/smoke/make_requests_27b.py perf > requests_27b_perf.jsonl   # G4 steering, G5 speed

Long inputs are plain text built from a fixed word cycle, so the files are reproducible; the
response's usage.input_tokens says how many tokens each became.
"""
import json
import sys

WORDS = ("the quick brown fox jumps over a lazy dog while seven small birds sing near "
         "an old river bridge and cold rain falls on quiet green hills").split()


def text(words):
    return " ".join(WORDS[i % len(WORDS)] + ("." if i % 17 == 16 else "") for i in range(words))


def line(**kw):
    print(json.dumps(kw, separators=(",", ":")))


def main():
    kind = sys.argv[1] if len(sys.argv) > 1 else "load"
    capital = [{"role": "user", "content": "What is the capital of France?"}]
    sky = [{"role": "user", "content": "Why is the sky blue?"}]
    if kind == "load":
        line(op="list")
        line(op="tokenize", messages=capital)
        line(op="encode", messages=capital, add_generation_prompt=True, layer=31, l0="small", top_k=4)
        line(op="reconstruct", messages=capital, add_generation_prompt=True, layer=31, l0="medium")
        line(op="encode", text=text(3400), layer=31, l0="medium", top_k=16)  # about 4,096 tokens
        line(op="generate", messages=sky, max_tokens=32, temperature=0)
    elif kind == "perf":
        for words in (400, 1600, 5600):  # about 512, 2,048, 8,192 tokens
            line(op="encode", text=text(words), layer=31, l0="small", top_k=16)
        line(op="generate", messages=sky, max_tokens=64, temperature=0)
        line(op="generate", messages=sky, max_tokens=64, temperature=0,
             steer=[{"layer": 31, "l0": "small", "feature": 7, "alpha": 0}])
        line(op="generate", messages=sky, max_tokens=64, temperature=0,
             steer=[{"layer": 31, "l0": "small", "feature": 7, "alpha": 500}])
        line(op="generate", messages=sky, max_tokens=64, temperature=0,
             steer=[{"layer": 31, "l0": "small", "feature": 7, "alpha": 500, "apply_to": "generated"}])
    else:
        sys.exit("usage: make_requests_27b.py load|perf")


if __name__ == "__main__":
    main()
