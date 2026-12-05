#!/bin/bash
# q4-dump.sh DIR PROMPT-FILE [GEN] [CTX] [UB]: llama.cpp (mainline qwen4exp, src/models/qwen4exp.cpp) as the qwen4 engine's
# parity reference for Qwen4-35B-A3B, CPU only, in a container with its memory capped - no GPU is touched. The tool is
# reference/inkling2/ink-dump.cpp (built into the llama.cpp checkout as llama-ink-dump, see reference/ling3/l3-dump.sh build):
# one pass's named tensors as float32 into DIR, then GEN greedy tokens with each one's top-1 / top-2 gap in gen.txt.
#   NS_Q4_REF_LLAMA=~/src/llama.cpp-ling  NS_Q4_REF_MODEL=<shard 1>  NS_Q4_REF_MEM=20g  NS_Q4_REF_THREADS=16
#   reference/qwen4/q4-dump.sh /tmp/q4ref/short prompt.txt 48
#   nextsycl llm check <shard 1> /tmp/q4ref/short      # the engine against it, layer by layer
set -euo pipefail
L=${NS_Q4_REF_LLAMA:-$HOME/src/llama.cpp-ling}
M=${NS_Q4_REF_MODEL:-/var/mnt/4TBSSD/nextsycl-models/qwen4-35b-a3b/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf}
MEM=${NS_Q4_REF_MEM:-20g}
dir=$1; prompt=$2; gen=${3:-0}; ctx=${4:-4096}; ub=${5:-2048}
mkdir -p "$dir"
taps="${taps:-^(inp_embd|model.input_embed|hc_init|hc_mixed-[0-9]+|hc_inject-[0-9]+|linear_attn_out-[0-9]+|attn_output-[0-9]+|indexer_score-[0-9]+|ffn_moe_out-[0-9]+|ffn_shexp_gated-[0-9]+|ffn_out-[0-9]+|ple_gate-[0-9]+|ple_conv_out-[0-9]+|l_last-[0-9]+|result_norm|result_output)\$}"
D=$(dirname "$M")
exec nice podman run --rm --name "q4-refdump-$(basename "$dir")" --memory "$MEM" --security-opt label=disable -e NS_DUMP_DIR=/out -e NS_DUMP_RE="$taps" \
  -e NS_DUMP_GEN="$gen" -e NS_DUMP_PROMPT=/in/prompt.txt -v "$dir":/out -v "$(realpath "$prompt")":/in/prompt.txt:ro -v "$D:$D:ro" -v "$L:$L:ro" \
  localhost/nextsycl-build "$L/build-cpu/bin/llama-ink-dump" -m "$M" -p x --device none -ngl 0 -t "${NS_Q4_REF_THREADS:-16}" -c "$ctx" -b "$ub" -ub "$ub" -fa off
