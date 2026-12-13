#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Checks schemas/*.schema.json against the contract goldens, standard
library only (a JSON Schema 2020-12 subset: type, const, enum, properties,
required, additionalProperties false, items, minItems, maxItems, minimum,
maximum, pattern, oneOf, anyOf, not, $ref to #/$defs).

  python3 -I tools/check_schemas.py <repo>

- every request golden that src/contract.cpp parses validates;
- every request golden refused with a shape-level code fails validation
  (ordering rules and model checks are beyond the schema);
- every response golden validates, also with the host's "model" member;
- error messages match error.schema.json's pattern.
"""
import json
import re
import sys
from pathlib import Path

SHAPE_CODES = {"bad_request", "bad_op", "bad_field", "bad_input", "bad_site", "bad_width",
               "bad_l0", "bad_top_k", "bad_max_tokens", "bad_temperature", "bad_layer"}
TYPES = {"object": dict, "array": list, "string": str, "boolean": bool, "null": type(None)}


def is_type(value, name):
    if name == "integer":
        return isinstance(value, (int, float)) and not isinstance(value, bool) and float(value).is_integer()
    if name == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    return isinstance(value, TYPES[name])


def valid(value, schema, root):
    if "$ref" in schema:
        ref = schema["$ref"]
        assert ref.startswith("#/$defs/"), ref
        if not valid(value, root["$defs"][ref[8:]], root):
            return False
    if "type" in schema:
        names = schema["type"] if isinstance(schema["type"], list) else [schema["type"]]
        if not any(is_type(value, n) for n in names):
            return False
    if "const" in schema and value != schema["const"]:
        return False
    if "enum" in schema and value not in schema["enum"]:
        return False
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            return False
        if "maximum" in schema and value > schema["maximum"]:
            return False
    if isinstance(value, str) and "pattern" in schema and not re.search(schema["pattern"], value):
        return False
    if isinstance(value, list):
        if len(value) < schema.get("minItems", 0) or len(value) > schema.get("maxItems", len(value)):
            return False
        if "items" in schema and not all(valid(v, schema["items"], root) for v in value):
            return False
    if isinstance(value, dict):
        props = schema.get("properties", {})
        if any(k not in value for k in schema.get("required", [])):
            return False
        if schema.get("additionalProperties") is False and any(k not in props for k in value):
            return False
        if not all(valid(value[k], s, root) for k, s in props.items() if k in value):
            return False
    if "oneOf" in schema and sum(valid(value, s, root) for s in schema["oneOf"]) != 1:
        return False
    if "anyOf" in schema and not any(valid(value, s, root) for s in schema["anyOf"]):
        return False
    if "not" in schema and valid(value, schema["not"], root):
        return False
    return True


def main():
    repo = Path(sys.argv[1])
    load = lambda p: json.loads((repo / p).read_text(encoding="utf-8"))
    request, response, error = (load(f"schemas/{n}.schema.json") for n in ("request", "response", "error"))
    failures = 0

    def expect(ok, what):
        nonlocal failures
        print(("PASS  " if ok else "FAIL  ") + what)
        failures += 0 if ok else 1

    cases = load("tests/fixtures/contract/requests.json")
    checked = 0
    for c in cases:
        ok = valid(c["body"], request, request)
        if c["parse"] == "ok":
            expect(ok, f"request {c['name']} validates")
            checked += 1
        elif c["parse"] in SHAPE_CODES:
            expect(not ok, f"request {c['name']} ({c['parse']}) fails validation")
            checked += 1
    expect(checked >= 30, f"{checked} request goldens compared")
    for name, body in load("tests/fixtures/contract/responses.json").items():
        expect(valid(body, response, response), f"response {name} validates")
        expect(valid({**body, "model": "gemma-scope-2-270m-it"}, response, response),
               f"response {name} with the host's model member validates")
        expect(not valid({**body, "extra": 1}, response, response), f"response {name} refuses unknown members")
    expect(valid("bad_layer: 'layer' is required", error, error) and
           not valid("not_implemented: no engine", error, error), "error codes")
    print("OK (0 failures)" if not failures else f"FAILED ({failures} failures)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
