#!/bin/sh
# SPDX-License-Identifier: MIT
# End-to-end smoke of the installed module on the CPU with the 270M tier:
# `gufo decide --jsonl` over tools/smoke/requests_270m.jsonl, then
# `gufo serve decision` on localhost with one POST /v1/systemone per line.
# Not part of the build. Run it under runtime-test with no GPU visible:
#   runtime-test -- env HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= \
#     HOME=<scratch> GUFO_EXTENSIONS_DIR=<store> \
#     sh tools/smoke/smoke_270m.sh <gufo> <model dir> <sae dir> <requests> <out dir> [port] [engine]
# The engine defaults to hip (the shipped engine); pass cpu for the CPU test reference.
set -u
gufo=$1 model=$2 sae=$3 requests=$4 out=$5 port=${6:-18431} engine=${7:-hip}
mkdir -p "$out"
echo "== gufo --version"
"$gufo" --version
echo "== gufo decide --jsonl ($(wc -l < "$requests") requests)"
start=$(date +%s)
"$gufo" decide --model "$model" --sae-dir "$sae" --engine "$engine" --jsonl < "$requests" \
  > "$out/decide.jsonl" 2> "$out/decide.stderr"
echo "decide exit=$? seconds=$(( $(date +%s) - start ))"
echo "== gufo serve decision on 127.0.0.1:$port"
"$gufo" serve decision --model "$model" --sae-dir "$sae" --engine "$engine" --host 127.0.0.1 \
  --port "$port" > "$out/serve.stdout" 2> "$out/serve.stderr" &
pid=$!
i=0
until curl -sf "http://127.0.0.1:$port/health" > "$out/health.json"; do
  i=$((i + 1))
  if [ "$i" -gt 240 ] || ! kill -0 "$pid" 2> /dev/null; then
    echo "server did not come up"; kill "$pid" 2> /dev/null; exit 1
  fi
  sleep 0.5
done
echo "health: $(cat "$out/health.json")"
: > "$out/serve.jsonl"
while IFS= read -r line; do
  [ -n "$line" ] || continue
  code=$(printf '%s' "$line" | curl -s -o "$out/one.json" -w '%{http_code}' \
    -H 'Content-Type: application/json' --data-binary @- \
    "http://127.0.0.1:$port/v1/systemone")
  printf '{"http":%s,"body":%s}\n' "$code" "$(cat "$out/one.json")" >> "$out/serve.jsonl"
  echo "POST $(printf '%s' "$line" | cut -c1-60)... -> HTTP $code"
done < "$requests"
rm -f "$out/one.json"
kill "$pid"
wait "$pid" 2> /dev/null
echo "serve stopped"
