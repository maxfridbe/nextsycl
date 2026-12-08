#!/bin/bash
# q4-vis-ref.sh build | DIR IMAGE PROMPT-FILE [GEN] [CTX]: llama.cpp (mtmd + qwen4exp) as the qwen4 engine's vision parity
# reference, CPU only, in a container with its memory capped - no GPU is touched. The tool is reference/qwen4/q4-vis-ref.cpp
# (the picture's rows the projector makes, the prompt's last logits, GEN greedy tokens each with its top-1 / top-2 gap).
# Build it in a COPY of the llama.cpp checkout, not in the one the other references use.
#   q4v_llama=~/src/llama.cpp-q4vis  q4v_model=<shard 1>  q4v_mmproj=<mmproj gguf>  q4v_mem=20g  q4v_threads=16
#   reference/qwen4/q4-vis-ref.sh build
#   reference/qwen4/q4-vis-ref.sh /tmp/q4v/photo photo.png prompt.txt 48
#   (prompt.txt: the chat turn as text, `<__media__>` where the picture goes)
set -euo pipefail
L=${q4v_llama:-$HOME/src/llama.cpp-q4vis}
M=${q4v_model:-/var/mnt/4TBSSD/nextsycl-models/qwen4-35b-a3b/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf}
P=${q4v_mmproj:-/var/mnt/4TBSSD/nextsycl-models/qwen4-35b-a3b/mmproj-F16.gguf}
MEM=${q4v_mem:-20g}
HERE=$(cd "$(dirname "$0")" && pwd)
if [ "$1" = build ]; then
  cp "$HERE/q4-vis-ref.cpp" "$L/tools/mtmd/"
  grep -q llama-q4-vis-ref "$L/tools/mtmd/CMakeLists.txt" || cat >> "$L/tools/mtmd/CMakeLists.txt" <<'CM'
add_executable(llama-q4-vis-ref q4-vis-ref.cpp)
target_link_libraries(llama-q4-vis-ref PRIVATE llama-common mtmd Threads::Threads)
CM
  exec podman run --rm --memory 12g --security-opt label=disable -v "$L:$L" -w "$L" localhost/nextsycl-build bash -c \
    "cmake -S . -B build-cpu -DGGML_NATIVE=ON -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DGGML_SYCL=OFF -DCMAKE_BUILD_TYPE=Release >/dev/null && cmake --build build-cpu --target llama-q4-vis-ref -j 8"
fi
dir=$1; img=$2; prompt=$3; gen=${4:-0}; ctx=${5:-8192}
mkdir -p "$dir"
D=$(dirname "$M")
exec nice podman run --rm --name "q4v-ref-$(basename "$dir")" --memory "$MEM" --security-opt label=disable -e q4v_ref_dir=/out -e q4v_ref_image=/in/image -e q4v_ref_prompt=/in/prompt.txt \
  -e q4v_ref_gen="$gen" -v "$dir":/out -v "$(realpath "$img")":/in/image:ro -v "$(realpath "$prompt")":/in/prompt.txt:ro -v "$D:$D:ro" -v "$(dirname "$P"):$(dirname "$P"):ro" -v "$L:$L:ro" \
  localhost/nextsycl-build "$L/build-cpu/bin/llama-q4-vis-ref" -m "$M" --mmproj "$P" --device none -ngl 0 -t "${q4v_threads:-16}" -c "$ctx" -b 2048 -ub 2048 -fa off \
  --image-max-tokens 4096
