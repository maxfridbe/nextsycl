#!/bin/bash
# l3-dump.sh build | DIR PROMPT-FILE [GEN] [CTX] [UB]: llama.cpp (mainline, bailingmoe3 since PR 26608) as the ling3 engine's
# parity reference, CPU only, in a container with its memory capped - no GPU is touched. The tool is
# reference/inkling2/ink-dump.cpp (one pass's named tensors as float32, then GEN greedy tokens with each one's top-1 / top-2
# gap in gen.txt): `build` adds it to the llama.cpp checkout's examples and builds it CPU-only (build-cpu).
#   NS_L3_REF_LLAMA=~/src/llama.cpp-ling  NS_L3_REF_MODEL=<shard 1 of the model>  NS_L3_REF_MEM=28g (the cap)  NS_L3_REF_THREADS=16
#   reference/ling3/l3-dump.sh build
#   reference/ling3/l3-dump.sh /tmp/l3ref/short prompt.txt 48
#   nextsycl llm check <shard 1> /tmp/l3ref/short      # the engine against it, layer by layer
set -euo pipefail
L=${NS_L3_REF_LLAMA:-$HOME/src/llama.cpp-ling}
M=${NS_L3_REF_MODEL:-/var/mnt/4TBSSD/nextsycl-models/ling-3.1-flash-1019/Ling-3.1-flash-1019-IQ1_M-00001-of-00004.gguf}
MEM=${NS_L3_REF_MEM:-28g}
HERE=$(cd "$(dirname "$0")/.." && pwd)
if [ "$1" = build ]; then
  cp "$HERE/inkling2/ink-dump.cpp" "$L/examples/eval-callback/"
  grep -q llama-ink-dump "$L/examples/eval-callback/CMakeLists.txt" || cat >> "$L/examples/eval-callback/CMakeLists.txt" <<'EOF'
add_executable(llama-ink-dump ink-dump.cpp)
target_link_libraries(llama-ink-dump PRIVATE llama-common llama ${CMAKE_THREAD_LIBS_INIT})
EOF
  exec podman run --rm --memory 12g --security-opt label=disable -v "$L:$L" -w "$L" localhost/nextsycl-build bash -c \
    "cmake -S . -B build-cpu -DGGML_NATIVE=ON -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DGGML_SYCL=OFF -DCMAKE_BUILD_TYPE=Release >/dev/null && cmake --build build-cpu --target llama-ink-dump -j 8"
fi
dir=$1; prompt=$2; gen=${3:-0}; ctx=${4:-4096}; ub=${5:-2048}
mkdir -p "$dir"
taps="${taps:-^(inp_embd|attn_norm-[0-9]+|kda_gate-[0-9]+|kda_out-[0-9]+|mla_out-[0-9]+|ffn_moe_logits-[0-9]+|ffn_moe_weights_scaled-[0-9]+|ffn_moe_out-[0-9]+|l_out-[0-9]+|result_norm|result_output)\$}"
D=$(dirname "$M")
exec nice podman run --rm --name "l3-refdump-$(basename "$dir")" --memory "$MEM" --security-opt label=disable -e NS_DUMP_DIR=/out -e NS_DUMP_RE="$taps" \
  -e NS_DUMP_GEN="$gen" -e NS_DUMP_PROMPT=/in/prompt.txt -v "$dir":/out -v "$(realpath "$prompt")":/in/prompt.txt:ro -v "$D:$D:ro" -v "$L:$L:ro" \
  localhost/nextsycl-build "$L/build-cpu/bin/llama-ink-dump" -m "$M" -p x --device none -ngl 0 -t "${NS_L3_REF_THREADS:-16}" -c "$ctx" -b "$ub" -ub "$ub" -fa off
