#!/bin/bash
# nc-dump.sh build | DIR PROMPT-FILE [GEN] [CTX] [UB]: llama.cpp (PR 35025's head c6d7b7c: PR 35028's nemochonk arch + the
# GDP recurrent replay) as the nemochonk engine's parity reference, CPU only, in a container with its memory capped - no
# GPU is touched. The tool is reference/inkling2/ink-dump.cpp (one pass's named tensors as float32, then GEN greedy tokens
# with each one's top-1 / top-2 gap in gen.txt): `build` adds it to the checkout's examples and builds it CPU-only.
#   NS_NC_REF_LLAMA=<checkout>  NS_NC_REF_MODEL=<shard 1 of the model>  NS_NC_REF_MEM=28g (the cap)  NS_NC_REF_THREADS=16
#   NS_NC_REF_ARGS="..." (more llama.cpp arguments). The weights stay memory-mapped (--no-repack: a repacked copy would not
#   fit the cap)
#   reference/nemochonk/nc-dump.sh build
#   reference/nemochonk/nc-dump.sh /tmp/ncref/short prompt.txt 48
#   nextsycl llm check <shard 1> /tmp/ncref/short      # the engine against it, layer by layer
set -euo pipefail
L=${NS_NC_REF_LLAMA:-/var/mnt/4TBSSD/nemochonk-work/llama.cpp-nc}
M=${NS_NC_REF_MODEL:-/var/mnt/2TBSSD/nextsycl-models/nemochonk-nano-95b-a7b-uncensored-q4km/NemoChonk-Nano-95B-A7B-Preview-Uncensored-Q4_K_M-00001-of-00002.gguf}
MEM=${NS_NC_REF_MEM:-28g}
HERE=$(cd "$(dirname "$0")/.." && pwd)
if [ "$1" = build ]; then
  # the MXFP4_MOE file carries its MTP block (blk.40) in the one file; PR 35025's loader takes such a file only as a draft
  # model - llama-trunk-only.patch loads it as the trunk with that block's tensors skipped (reference only)
  git -C "$L" apply --check "$HERE/nemochonk/llama-trunk-only.patch" 2>/dev/null && git -C "$L" apply "$HERE/nemochonk/llama-trunk-only.patch"
  cp "$HERE/inkling2/ink-dump.cpp" "$L/examples/eval-callback/"
  grep -q llama-ink-dump "$L/examples/eval-callback/CMakeLists.txt" || cat >> "$L/examples/eval-callback/CMakeLists.txt" <<'EOT'
add_executable(llama-ink-dump ink-dump.cpp)
target_link_libraries(llama-ink-dump PRIVATE llama-common llama ${CMAKE_THREAD_LIBS_INIT})
EOT
  exec podman run --rm --memory 12g --security-opt label=disable -v "$L:$L" -w "$L" localhost/nextsycl-build bash -c \
    "cmake -S . -B build-cpu -DGGML_NATIVE=ON -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DGGML_SYCL=OFF -DCMAKE_BUILD_TYPE=Release >/dev/null && cmake --build build-cpu --target llama-ink-dump llama-perplexity llama-cli llama-server -j 6"
fi
dir=$1; prompt=$2; gen=${3:-0}; ctx=${4:-4096}; ub=${5:-2048}
mkdir -p "$dir"
taps="${taps:-^(inp_embd|attn_norm-[0-9]+|l_out-[0-9]+|result_norm|result_output)\$}"
D=$(dirname "$M")
exec nice podman run --rm --name "nc-refdump-$(basename "$dir")" --memory "$MEM" --security-opt label=disable -e NS_DUMP_DIR=/out -e NS_DUMP_RE="$taps" \
  -e NS_DUMP_GEN="$gen" -e NS_DUMP_PROMPT=/in/prompt.txt -v "$dir":/out -v "$(realpath "$prompt")":/in/prompt.txt:ro -v "$D:$D:ro" -v "$L:$L:ro" \
  localhost/nextsycl-build "$L/build-cpu/bin/llama-ink-dump" -m "$M" -p x --device none -ngl 0 -t "${NS_NC_REF_THREADS:-16}" -c "$ctx" -b "$ub" -ub "$ub" -fa off --no-repack ${NS_NC_REF_ARGS:-}
