#!/bin/zsh
# GPU baseline for Muse Glimmer 1.5 30B INT4 (Meta's Q4_K GGUF) with llama.cpp master (Metal):
#   1) llama-bench: prefill (pp512, pp2048) and decode (tg128), flash attention on
#   2) llama-server, greedy, 4 prompts x 256 tokens: decode tok/s without and with Meta's DFlash drafter
# Writes gpu_bench.json next to this script. Close other apps first.
set -eu
B="/Volumes/MacOS External Drive/dev/llama.cpp-muse/build/bin"
M="/Volumes/MacOS External Drive/muse-models/gguf"
OUTD=${0:A:h}
"$B/llama-bench" -m "$M/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf" -ngl 999 -fa 1 -p 512,2048 -n 128 -r 3 -o json > $OUTD/llama_bench.json
echo "llama-bench done"
run_server() {  # $1 = label, rest = extra server args
  local label=$1; shift
  "$B/llama-server" -m "$M/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf" -ngl 999 -fa on -c 16384 --port 8799 "$@" \
    > ~/muse-work/server_$label.log 2>&1 &
  local pid=$!
  for i in {1..120}; do curl -sf 127.0.0.1:8799/health >/dev/null 2>&1 && break; sleep 2; done
  python3 $OUTD/server_bench.py $label >> $OUTD/server_bench.jsonl
  kill $pid; wait $pid 2>/dev/null || true
}
: > $OUTD/server_bench.jsonl
run_server plain
run_server dflash --model-draft "$M/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf" --spec-type draft-dflash \
  --spec-draft-n-max 15 -ngld 999
echo "server bench done"
