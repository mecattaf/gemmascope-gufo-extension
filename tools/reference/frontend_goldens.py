#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Writes the front-end goldens from Hugging Face's own implementations:

  tests/fixtures/chat_template_goldens.json  transformers apply_chat_template
  tests/fixtures/tokenizer_goldens.json      tokenizers encode/decode with the
                                             checkpoint's tokenizer.json
  tests/fixtures/tiny_tokenizer/             a small synthetic tokenizer.json
                                             and its tokenizers goldens

  python3 -I tools/reference/frontend_goldens.py --model <gemma-3 dir> \
      --prompts tests/fixtures/prompts_t1.jsonl --out tests/fixtures

Runs offline on the CPU (no weights are read: tokenizer and template only).
"""
import argparse
import json
import platform
from pathlib import Path

import tokenizers
import transformers
from tokenizers import Tokenizer
from transformers import AutoTokenizer

U = lambda t: {"role": "user", "content": t}
A = lambda t: {"role": "assistant", "content": t}
S = lambda t: {"role": "system", "content": t}

EXTRA_TEMPLATE_CASES = [
    ("only_system", [S("Just a system message.")], False),
    ("only_system_gp", [S("Just a system message.")], True),
    ("assistant_first", [A("I speak first.")], False),
    ("two_users", [U("a"), U("b")], False),
    ("model_role_odd", [U("hi"), {"role": "model", "content": "  hello  "}], True),
    ("system_untrimmed", [S("  spaced system  "), U("  spaced user  ")], False),
    ("image_part", [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": " Describe. "}]}], True),
    ("ends_with_assistant", [U("Say hi."), A("Hi!")], False),
    ("empty_system", [S(""), U("x")], True),
]

RAW_STRINGS = [
    "", " ", "  ", "hello world", " leading space", "trailing space ", "a\nb",
    "\n\n\n", "\t\ttabs", "line one\r\nline two", "日本語のテキスト", "😀😀 grin",
    "<bos>", "<start_of_turn>user\nhi<end_of_turn>\n", "x<end_of_turn>y",
    "<unused0> and <mask>", "a" * 300, "The quick brown fox jumps over the lazy dog.",
    "Ünïcödé façade naïve café", "  multiple   spaces   between  ",
    "def f(x):\n    return x * 2\n", "1234567890 3.14159 -42 1e10",
    "　  thin and wide spaces", "ﬁ ligature and ½ fraction",
]


def tiny_tokenizer():
    vocab = {"<pad>": 0, "<eos>": 1, "<bos>": 2, "<unk>": 3,
             "<start_of_turn>": 4, "<end_of_turn>": 5}
    for b in range(256):
        vocab[f"<0x{b:02X}>"] = len(vocab)
    chars = ["▁", "\n"] + [chr(c) for c in range(ord("a"), ord("z") + 1)] + \
            [chr(c) for c in range(ord("A"), ord("Z") + 1)] + list("0123456789.,!?'-:")
    for ch in chars:
        vocab.setdefault(ch, len(vocab))
    merges = []

    def merge(a, b):
        vocab.setdefault(a + b, len(vocab))
        merges.append([a, b])

    for a, b in [("h", "e"), ("l", "l"), ("he", "ll"), ("hell", "o"), ("▁", "w"),
                 ("o", "r"), ("▁w", "or"), ("▁wor", "l"), ("▁worl", "d"),
                 ("u", "s"), ("us", "e"), ("use", "r"), ("m", "o"), ("mo", "d"), ("e", "l"),
                 ("mod", "el"), ("▁", "hello"), ("\n", "\n"), ("e", "r"), ("▁", "t"),
                 ("t", "h"), ("▁t", "he"), ("▁", "a")]:
        merge(a, b)
    added = []
    for content in ["<pad>", "<eos>", "<bos>", "<unk>", "<start_of_turn>", "<end_of_turn>"]:
        added.append({"id": vocab[content], "content": content, "single_word": False,
                      "lstrip": False, "rstrip": False, "normalized": False, "special": True})
    return {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": added,
        "normalizer": {"type": "Replace", "pattern": {"String": " "}, "content": "▁"},
        "pre_tokenizer": {"type": "Split", "pattern": {"String": " "},
                          "behavior": "MergedWithPrevious", "invert": False},
        "post_processor": {
            "type": "TemplateProcessing",
            "single": [{"SpecialToken": {"id": "<bos>", "type_id": 0}},
                       {"Sequence": {"id": "A", "type_id": 0}}],
            "pair": [{"SpecialToken": {"id": "<bos>", "type_id": 0}},
                     {"Sequence": {"id": "A", "type_id": 0}},
                     {"SpecialToken": {"id": "<bos>", "type_id": 1}},
                     {"Sequence": {"id": "B", "type_id": 1}}],
            "special_tokens": {"<bos>": {"id": "<bos>", "ids": [2], "tokens": ["<bos>"]}},
        },
        "decoder": {"type": "Sequence", "decoders": [
            {"type": "Replace", "pattern": {"String": "▁"}, "content": " "},
            {"type": "ByteFallback"}, {"type": "Fuse"}]},
        "model": {"type": "BPE", "dropout": None, "unk_token": "<unk>",
                  "continuing_subword_prefix": None, "end_of_word_suffix": None,
                  "fuse_unk": True, "byte_fallback": True, "ignore_merges": False,
                  "vocab": vocab, "merges": merges},
    }


def goldens(tok, strings, extra_decode):
    encode, decode = [], []
    for i, text in enumerate(strings):
        for special in (False, True):
            ids = tok.encode(text, add_special_tokens=special).ids
            encode.append({"name": f"s{i}_{int(special)}", "text": text,
                           "add_special_tokens": special, "ids": ids})
            for skip in (False, True):
                decode.append({"name": f"s{i}_{int(special)}_{int(skip)}", "ids": ids,
                               "skip_special_tokens": skip,
                               "text": tok.decode(ids, skip_special_tokens=skip)})
    for i, ids in enumerate(extra_decode):
        for skip in (False, True):
            decode.append({"name": f"extra{i}_{int(skip)}", "ids": ids,
                           "skip_special_tokens": skip,
                           "text": tok.decode(ids, skip_special_tokens=skip)})
    return {"encode": encode, "decode": decode}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    model = Path(args.model)
    versions = {"transformers": transformers.__version__, "tokenizers": tokenizers.__version__,
                "python": platform.python_version()}

    hf = AutoTokenizer.from_pretrained(str(model), local_files_only=True)
    raw = Tokenizer.from_file(str(model / "tokenizer.json"))
    prompts = [json.loads(line) for line in open(args.prompts, encoding="utf-8")]

    cases, rendered = [], []
    for p in prompts:
        text = hf.apply_chat_template(p["messages"], tokenize=False,
                                      add_generation_prompt=p["add_generation_prompt"])
        cases.append({"name": p["name"], "messages": p["messages"],
                      "add_generation_prompt": p["add_generation_prompt"], "rendered": text})
        rendered.append(text)
    for name, messages, gp in EXTRA_TEMPLATE_CASES:
        try:
            text = hf.apply_chat_template(messages, tokenize=False, add_generation_prompt=gp)
            cases.append({"name": name, "messages": messages, "add_generation_prompt": gp,
                          "rendered": text})
        except Exception as e:  # the template's raise_exception
            cases.append({"name": name, "messages": messages, "add_generation_prompt": gp,
                          "error": f"{type(e).__name__}: {e}"})
    (out / "chat_template_goldens.json").write_text(json.dumps(
        {"meta": {"source": "apply_chat_template of the checkpoint's template", **versions},
         "cases": cases}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    # Model tokenizer goldens: rendered prompts without the post-processor
    # (as apply_chat_template tokenizes), raw strings both ways.
    mismatch = []
    for p, text in zip(prompts, rendered):
        a = hf.apply_chat_template(p["messages"], tokenize=True,
                                   add_generation_prompt=p["add_generation_prompt"])
        if isinstance(a, dict) or hasattr(a, "keys"):
            a = a["input_ids"]
        b = raw.encode(text, add_special_tokens=False).ids
        if list(a) != list(b):
            mismatch.append(p["name"])
    extra_decode = [[2, 105, 2364, 107, 106, 1], [236, 2, 1], [0, 3, 4, 5, 6],
                    [raw.token_to_id("<0xC3>"), raw.token_to_id("<0xA9>")],
                    [raw.token_to_id("<0xC3>")],
                    [raw.token_to_id("<0xFF>"), raw.token_to_id("<0xFE>"), 506]]
    model_goldens = goldens(raw, rendered + RAW_STRINGS, extra_decode)
    model_goldens["meta"] = {"source": "tokenizers Tokenizer.from_file(tokenizer.json)",
                             "apply_chat_template_vs_tokenizers_mismatch": mismatch,
                             **versions}
    (out / "tokenizer_goldens.json").write_text(
        json.dumps(model_goldens, ensure_ascii=False) + "\n", encoding="utf-8")

    tiny_dir = out / "tiny_tokenizer"
    tiny_dir.mkdir(parents=True, exist_ok=True)
    tiny_json = json.dumps(tiny_tokenizer(), ensure_ascii=False, indent=2)
    (tiny_dir / "tokenizer.json").write_text(tiny_json + "\n", encoding="utf-8")
    tiny = Tokenizer.from_str(tiny_json)
    tiny_strings = ["hello world", "hello", " hello", "the user model", "user\nmodel\n\n",
                    "<bos><start_of_turn>user\nhello world<end_of_turn>\n", "x<eos>y",
                    "Zebra 42!", "café über", "", "  ", "a\n\n\nb", "hello world hello world"]
    tiny_goldens = goldens(tiny, tiny_strings, [[2, 4, 40, 41, 5, 1], [6 + 0xC3, 6 + 0xA9],
                                                [6 + 0xE2], [3, 0]])
    tiny_goldens["meta"] = {"source": "tokenizers Tokenizer.from_str(tokenizer.json)", **versions}
    (tiny_dir / "goldens.json").write_text(json.dumps(tiny_goldens, ensure_ascii=False) + "\n",
                                           encoding="utf-8")
    print(json.dumps({"template_cases": len(cases), "model_encode": len(model_goldens["encode"]),
                      "model_decode": len(model_goldens["decode"]),
                      "apply_chat_template_mismatch": mismatch,
                      "tiny_encode": len(tiny_goldens["encode"]), **versions}))


if __name__ == "__main__":
    main()
