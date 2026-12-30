#!/bin/bash
# l3-vis-ref.sh build | run JOBS [MEM]: llama.cpp-xylo (mtmd's ling3vl tower + bailingmoe3) as the ling3 engine's vision
# parity reference, CPU only, in a container with its memory capped - no GPU is touched. The tool is
# reference/ling3/l3-vis-ref.cpp (jobs, outputs: its header). `build` compiles it OUT of the checkout: a CMake project
# in the build tree that add_subdirectory()s the checkout (mounted read-only: its source is never touched), static.
#   l3v_llama=~/src/llama.cpp-xylo  l3v_build=/var/mnt/4TBSSD/l33-vision/xylo-build  l3v_model=<shard 1>
#   l3v_mmproj=<mmproj gguf>  l3v_threads=16  l3v_tower_only=1 (the vocabulary only: the tower, no trunk - 4 GiB is enough)
#   reference/ling3/l3-vis-ref.sh build
#   reference/ling3/l3-vis-ref.sh run /w/jobs.txt 28g        # the trunk: hold both cards' GPU locks (RAM), as l3-dump.sh
#   l3v_tower_only=1 reference/ling3/l3-vis-ref.sh run /w/tower-jobs.txt 4g
# The job files' paths are seen inside the container: /w is the work dir ($l3v_work, default the build tree's parent).
set -euo pipefail
L=${l3v_llama:-$HOME/src/llama.cpp-xylo}
B=${l3v_build:-/var/mnt/4TBSSD/l33-vision/xylo-build}
W=${l3v_work:-$(dirname "$B")}
M=${l3v_model:-/var/mnt/4TBSSD/nextsycl-models/ling-3.3-flash-abliterated-iq2s/Ling-3.3-flash-abliterated-IQ2_S-00001-of-00004.gguf}
P=${l3v_mmproj:-$(dirname "$M")/mmproj-Ling-3.3-flash-F16.gguf}
HERE=$(cd "$(dirname "$0")" && pwd)
if [ "$1" = build ]; then
  mkdir -p "$B/src"
  cp "$HERE/l3-vis-ref.cpp" "$B/src/"
  cat > "$B/src/CMakeLists.txt" <<CM
cmake_minimum_required(VERSION 3.14)
project(l3visref C CXX)
find_package(Threads REQUIRED)
add_subdirectory($L xylo)
add_executable(llama-l3-vis-ref l3-vis-ref.cpp)
target_include_directories(llama-l3-vis-ref PRIVATE $L/tools/mtmd)
target_link_libraries(llama-l3-vis-ref PRIVATE llama-common mtmd Threads::Threads)
CM
  exec podman run --rm --memory 12g --security-opt label=disable -v "$L:$L:ro" -v "$B:$B" -w "$B" localhost/nextsycl-build bash -c \
    "cmake -S src -B out -DGGML_NATIVE=ON -DBUILD_SHARED_LIBS=OFF -DLLAMA_BUILD_COMMON=ON -DLLAMA_BUILD_MTMD=ON -DLLAMA_BUILD_TOOLS=OFF \
       -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_APP=OFF -DLLAMA_OPENSSL=OFF -DGGML_SYCL=OFF \
       -DCMAKE_BUILD_TYPE=Release > cmake.log 2>&1 && cmake --build out --target llama-l3-vis-ref -j 8"
fi
[ "$1" = run ] || { echo "l3-vis-ref.sh build | run JOBS [MEM]"; exit 2; }
jobs=$2; mem=${3:-28g}
D=$(dirname "$M")
exec nice podman run --rm --name "l3v-ref-$$" --memory "$mem" --security-opt label=disable -e l3v_jobs="$jobs" -e l3v_tower_only="${l3v_tower_only:-0}" \
  -e NS_DUMP_RE="${NS_DUMP_RE:-^(inp_embd|attn_norm-[0-9]+|kda_out-[0-9]+|mla_out-[0-9]+|indexer_k-[0-9]+|indexer_weights-[0-9]+|indexer_score-[0-9]+|kq_mask_dsa-[0-9]+|ffn_moe_logits-[0-9]+|l_out-[0-9]+|result_norm|result_output)\$}" \
  -e l3v_tower_re="${l3v_tower_re:-^(inp_raw_scaled|inp_pos_emb|pos_embed|layer_out-0|layer_out-13|layer_out-26|merger_norm)\$}" \
  -v "$W:/w" -v "$D:$D:ro" -v "$(dirname "$P"):$(dirname "$P"):ro" -v "$B:$B:ro" \
  localhost/nextsycl-build "$B/out/llama-l3-vis-ref" -m "$M" --mmproj "$P" --device none -ngl 0 -t "${l3v_threads:-16}" \
  -c "${l3v_ctx:-8192}" -b "${l3v_ub:-4096}" -ub "${l3v_ub:-4096}" -fa off
