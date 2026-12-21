#!/bin/bash
# kv-gate.sh: the KV-cache quantization gate (docs/kv-quant.md "The gate") for one model, card and split, through the
# program itself (any engine that reads NS_KV_QUANT). Run where the GPUs are (inside the build image), from a work dir:
#   kv-gate.sh gate  CARD MODEL GPUS "MODES"         the exact caches' logits and greedy record, then each mode against them
#   kv-gate.sh noise CARD MODEL GPUS LABEL [VAR=V..]  the EXACT caches run another way (another card, another split:
#                                                     rounding alone) against the gate's exact run - the noise floor
# CARD names the outputs (out/gate-CARD/); MODEL the GGUF (shard 1); GPUS as --gpu takes them; MODES e.g. "tq4 tq6 k6v4".
# Inputs in prompts/: <T>p<N>.ids (the first N - 256 tokens of held-out text) and <T>s<N>.ids (the next 256) for each
# length in KV_GATE_LENS (default "4096 32768 131072"), T = KV_GATE_TEXT (default empty: the docs; "code-": source code,
# the low-entropy text), greedy.txt (a prompt a line: the code and story prompts).
# KV_GATE_REUSE=1: keep an earlier exact run's dumps and greedy record in out/gate-CARD/ (the exact caches are
# deterministic on one card and split) instead of making them again. KV_GATE_BIN: the program (default /app/nextsycl). Prints, per mode and length, `llm generate --ref`'s KL / top-1 /
# perplexity line, and per mode `llm audit-report`'s greedy-match lines; the needles, a tool call and a picture are run
# through a server separately.
set -u
what=$1; C=$2; M=$3; GP=$4; shift 4
B=${KV_GATE_BIN:-/app/nextsycl}; P=prompts; O=out/gate-$C; mkdir -p "$O"
LENS=${KV_GATE_LENS:-4096 32768 131072}; TX=${KV_GATE_TEXT:-}
score() {   # score MODE N ARG... (then the env)
  local mode=$1 n=$2; shift 2
  env "$@" NS_KV_QUANT=$mode $B llm generate "$M" --gpu "$GP" --no-mtp --ctx $((n + 64)) --ids $P/${TX}p$n.ids --score-ids $P/${TX}s$n.ids --score-max 256 $SC 2>&1 \
    | grep -E "caches|^\[against|^\[score|rror|\(layers [0-9]+-" | cut -c1-300
}
if [ "$what" = gate ]; then
  first=off; [ "${KV_GATE_REUSE:-0}" = 1 ] && [ -f $O/greedy-off.rec ] && first=
  for mode in $first $1; do
    for n in $LENS; do
      echo "== $mode $n"
      if [ $mode = off ]; then SC="--dump $O/exact-$n.f32"; else SC="--ref $O/exact-$n.f32"; fi
      score $mode $n
    done
    if [ $mode = off ]; then
      NS_KV_QUANT=off $B llm audit "$M" --prompts $P/greedy.txt --n 256 --gpu "$GP" --no-mtp --out $O/greedy-off.rec 2>&1 | grep -E "rror|tok/s" | cut -c1-200
    else
      NS_KV_QUANT=$mode $B llm audit "$M" --follow $O/greedy-off.rec --gpu "$GP" --no-mtp --out $O/greedy-$mode.rec 2>&1 | grep -E "rror" | cut -c1-200
      echo "== $mode greedy"; $B llm audit-report --ref $O/greedy-off.rec --run $O/greedy-$mode.rec --exact | grep -E "agreement with|greedy text"
    fi
  done
elif [ "$what" = noise ]; then
  L=$1; shift
  for n in $LENS; do
    echo "== noise $L $n"; SC="--ref $O/exact-$n.f32"; score off $n "$@"
  done
  env "$@" NS_KV_QUANT=off $B llm audit "$M" --follow $O/greedy-off.rec --gpu "$GP" --no-mtp --out $O/greedy-noise-$L.rec 2>&1 | grep -E "rror" | cut -c1-200
  echo "== noise $L greedy"; $B llm audit-report --ref $O/greedy-off.rec --run $O/greedy-noise-$L.rec --exact | grep -E "agreement with|greedy text"
else
  echo "kv-gate.sh gate|noise ..." >&2; exit 2
fi
