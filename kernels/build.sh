#!/usr/bin/env bash
# kernels/build.sh: the kernel libraries, one a kind - libnextsycl-llm.so, libnextsycl-image.so, libnextsycl-video.so,
# libnextsycl-audio.so, libnextsycl-model3d.so -
# each the shared part (kernels/ns: GPUs, memory, copies, the C ABI's core) and that kind's engines
# (kernels/<kind>/<arch>; qwen4exp and the imported Strata kernels, kernels/strata, apart: libnextsycl-llm-qwen4exp.so). Runs inside the build image (oneAPI
# 2026.1); ../build.sh starts it there.
#   AOT=bmg-g31 (default: the Arc Pro B70 / B65 die; "" = SPIR-V, JIT at first use)   JOBS=8   ONLY="a.dp.cpp b..."
set -eo pipefail
# setvars.sh reads unset variables: sourced before `set -u`, which would end this script silently
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true
set -u
cd "$(dirname "$0")"
AOT=${AOT-bmg-g31}
JOBS=${JOBS:-8}
OUT=../dist
OBJ=../target/kernels
mkdir -p "$OUT" "$OBJ"

S=strata
INC=(-I"$S/include-sycl" -I"$S/include" -I"$S/third_party/ggml" -Ins)
# Strata's port settings (its sycl/CMakeLists.txt): sub-group 32 by default, one device image per kernel,
# precise floating point; position-independent for the shared library
CXXFLAGS=(-fsycl -std=c++20 -O3 -fPIC -fp-model=precise -fsycl-default-sub-group-size=32 -fsycl-device-code-split=per_kernel
          -Wno-unused-parameter -Wno-unused-variable -Wno-deprecated-declarations "${INC[@]}")
if [ -n "$AOT" ]; then
  CXXFLAGS+=(-fsycl-targets=spir64_gen)
  LINK=(-fsycl -fsycl-targets=spir64_gen "-Xsycl-target-backend=spir64_gen" "-device $AOT -options -cl-fp32-correctly-rounded-divide-sqrt")
else
  LINK=(-fsycl "-Xsycl-target-backend=spir64" "-cl-fp32-correctly-rounded-divide-sqrt")
fi
LINK+=(-fsycl-device-code-split=per_kernel -shared -qmkl=sequential)

# the diffusion kernels (diffusion/: H3's, shared by the image and video engines) and those engines' own are built as
# H3 builds them - its flags, oneDNN (the build image's /opt/onednn, H3's patched 3.12) - so their numerics are H3's;
# only the image, video, audio and 3D libraries link oneDNN
DNNL=${DNNL:-/opt/onednn}
DIFFFLAGS=(-fsycl -std=c++20 -O3 -fPIC -Wno-unused-parameter -Wno-unused-variable -Wno-deprecated-declarations -I"$DNNL/include" -Ins -Idiffusion)
[ -f "$DNNL/H3_SDPA_NO_FALLBACK" ] && DIFFFLAGS+=(-DNSD_SDPA_NO_FALLBACK)
[ -n "$AOT" ] && DIFFFLAGS+=(-fsycl-targets=spir64_gen)

# the sources: the shared part (ns/), the imported Strata kernels (strata/), and one directory a kind holding one
# directory an engine (llm/<arch>/, image/<arch>/, video/<arch>/)
KINDS="llm image video audio model3d"
all_sources() {
  ls $S/src/kernels/*.dp.cpp $S/src/prefill/*.dp.cpp ns/*.cpp diffusion/*.cpp 2>/dev/null
  for k in $KINDS; do ls $k/*/*.cpp $k/*/silo/*.cpp $k/*/silo/variants/*/*.cpp 2>/dev/null || true; done   # a kind may have no silo
}
SRCS=${ONLY:-$(all_sources)}
echo "==> compiling $(echo $SRCS | wc -w) sources (AOT ${AOT:-none}, $JOBS at a time)"
fail=0
printf '%s\n' $SRCS | xargs -P "$JOBS" -I{} sh -c '
  o="'$OBJ'/$(echo {} | tr / _).o"
  case {} in diffusion/*|image/*|video/*|audio/*|model3d/*) f="'"${DIFFFLAGS[*]}"'" ;; *) f="'"${CXXFLAGS[*]}"'" ;; esac
  if icpx $f -c {} -o "$o" 2> "$o.log"; then echo "ok   {}"; else echo "FAIL {}"; fi' | sort | tee "$OBJ/compile.txt"
grep -q '^FAIL' "$OBJ/compile.txt" && fail=1
if [ "$fail" = 1 ]; then
  echo "==> failures (first lines of each log):"
  for f in $(grep '^FAIL' "$OBJ/compile.txt" | cut -c6-); do
    echo "--- $f"; grep -m3 'error' "$OBJ/$(echo $f | tr / _).o.log" || true
  done
  [ -n "${LINK_ANYWAY:-}" ] || exit 1
fi
# objects of sources that are gone (moved or removed) would link twice or stale: only the current sources' objects
# (the list is made once and read from a string: `printf | ... | grep -q` under pipefail failed whenever grep's early
# exit cut the pipe, and that deleted a current object - ns_ns.cpp.o went so on 2026-11-06)
KEEP=$(all_sources | tr / _ | sed 's/$/.o/')
for o in "$OBJ"/*.o; do
  grep -qxF "$(basename "$o")" <<< "$KEEP" || rm -f "$o" "$o.log"
done
# one library a kind: the shared part and that kind's engines, so a program of one kind never loads another kind's
# code. Each is linked beside its old self, then renamed over it: a running server keeps the library it mapped (writing
# over a mapped library in place would change the code under it)
for k in $KINDS; do
  # the shared part is in every library: without it the link still succeeds and the library loads nowhere
  nsobjs=$(ls "$OBJ"/ns_*.o)
  # (the llm library without qwen4exp: below)
  objs="$nsobjs $(ls "$OBJ"/${k}_*.o 2>/dev/null | grep -v '_silo_' | grep -v '^.*/llm_qwen4exp_' || true)"
  extra=()
  if [ "$k" != llm ]; then
    objs="$objs $(ls "$OBJ"/diffusion_*.o)"
    extra=(-L"$DNNL/lib" -ldnnl -Wl,-rpath,'$ORIGIN')
  fi
  if [ "$k" = model3d ]; then
    # Direct3D's optional Qwen edit runs on this queue between geometry stages.
    objs="$objs $OBJ/image_qwenimage21_qi21.cpp.o"
  fi
  if [ "$k" = video ]; then
    # H3's stand-in text encoder (crates/h3/src/standin.rs) runs Qwen3.5 on the language kind's qwen35 engine: its
    # kernels and the generic ones it binds (llm/common, llm/glm5next) in the video library too - the engine binds them
    # from the process's library, as it does in the language kind's
    objs="$objs $(ls "$OBJ"/llm_common_*.o "$OBJ"/llm_glm5next_*.o "$OBJ"/llm_qwen35_*.o 2>/dev/null | grep -v '_silo_' || true)"
  fi
  echo "==> linking libnextsycl-$k.so"
  icpx "${LINK[@]}" $objs "${extra[@]}" -o "$OUT/.libnextsycl-$k.so.new" && mv -f "$OUT/.libnextsycl-$k.so.new" "$OUT/libnextsycl-$k.so"
done
# qwen4exp's own library: its engine (kernels/llm/qwen4exp) on the user's Strata port (kernels/strata), the only code
# that uses the imported kernels; opened by the engine after the llm library, whose shared part it resolves against
qwobjs="$(ls "$OBJ"/llm_qwen4exp_*.o 2>/dev/null | grep -v '_silo_' || true)"
if [ -n "$qwobjs" ]; then
  echo "==> linking libnextsycl-llm-qwen4exp.so"
  icpx "${LINK[@]}" $qwobjs $(ls "$OBJ"/strata_*.o) -o "$OUT/.libnextsycl-llm-qwen4exp.so.new" && mv -f "$OUT/.libnextsycl-llm-qwen4exp.so.new" "$OUT/libnextsycl-llm-qwen4exp.so"
fi
# the silos: a model's kernels tuned for it alone (kernels/<kind>/<arch>/silo/) in their own library,
# dist/silo/libnextsycl-<arch>.so, which its engine opens at load (falling back to the shared kernels without it).
# Its undefined symbols (the shared part's) resolve against the kind's library, loaded before it.
mkdir -p "$OUT/silo"
for d in $(ls -d */*/silo 2>/dev/null); do
  arch=$(basename "$(dirname "$d")")
  objs=$(ls "$OBJ"/$(echo "$d" | tr / _)_*.o 2>/dev/null | grep -v '_silo_variants_' || true)
  [ -n "$objs" ] || continue
  # a silo of a kind that links oneDNN (image, video, audio, 3D) may call it too: the copy in dist/, one level up
  extra=()
  case "$d" in llm/*) ;; *) extra=(-L"$DNNL/lib" -ldnnl -Wl,-rpath,'$ORIGIN/..') ;; esac
  echo "==> linking silo/libnextsycl-$arch.so"
  icpx "${LINK[@]}" $objs "${extra[@]}" -o "$OUT/silo/.libnextsycl-$arch.so.new" && mv -f "$OUT/silo/.libnextsycl-$arch.so.new" "$OUT/silo/libnextsycl-$arch.so"
done
# a silo's variants (kernels/<kind>/<arch>/silo/variants/<name>/: its ops tuned for other cards, a delta off the silo):
# dist/silo/libnextsycl-<arch>@<name>.so - only the ops that differ, the silo's ABI - and its manifest beside it
# (libnextsycl-<arch>@<name>.yml: the cards it is for), which the loader reads to pick it a GPU (crates/sys variant.rs).
# -Bsymbolic: its ops have the silo's names, and within it they must call its own
for d in $(ls -d */*/silo/variants/*/ 2>/dev/null); do
  d=${d%/}
  arch=$(basename "$(dirname "$(dirname "$(dirname "$d")")")"); name=$(basename "$d")
  objs=$(ls "$OBJ"/$(echo "$d" | tr / _)_*.o 2>/dev/null || true)
  [ -n "$objs" ] && [ -f "$d/variant.yml" ] || continue
  extra=()
  case "$d" in llm/*) ;; *) extra=(-L"$DNNL/lib" -ldnnl -Wl,-rpath,'$ORIGIN/..') ;; esac
  echo "==> linking silo/libnextsycl-$arch@$name.so"
  icpx "${LINK[@]}" $objs "${extra[@]}" -Wl,-Bsymbolic -o "$OUT/silo/.libnextsycl-$arch@$name.so.new" \
    && cp "$d/variant.yml" "$OUT/silo/libnextsycl-$arch@$name.yml" && mv -f "$OUT/silo/.libnextsycl-$arch@$name.so.new" "$OUT/silo/libnextsycl-$arch@$name.so"
done
# flash attention (diffusion/flash/flash.cpp -> libnextsycl-flash.so, loaded by the diffusion kernels on first use):
# ARK's kernel on sycl-tla, with the flags sycl-tla wants; skipped when the build image lacks the headers or the
# library is newer than its source (a compile of minutes)
TLA=${NS_SYCL_TLA:-/opt/sycl-tla} ARK=${NS_ARK:-/opt/ark/auto_round_kernel}
if [ ! -f "$ARK/wrapper/include/sycl_tla_sdpa.hpp" ]; then
  echo "==> flash: skipped (no sycl-tla / ARK headers in this image)"
elif [ "$OUT/libnextsycl-flash.so" -nt diffusion/flash/flash.cpp ]; then
  echo "==> flash: up to date"
else
  echo "==> flash: libnextsycl-flash.so (sycl-tla, compiled ahead for ${AOT:-bmg-g31}; a few minutes)"
  icpx -O3 -fsycl -fPIC -shared -std=c++17 -fno-sycl-instrument-device-code -w \
       -DARK_XPU=1 -DARK_SYCL_TLA=1 -DCUTLASS_ENABLE_SYCL=1 -DSYCL_INTEL_TARGET=1 \
       -isystem "$TLA/include" -isystem "$TLA/applications" -isystem "$TLA/tools/util/include" \
       -isystem "$TLA/examples/common" -isystem "$TLA/examples/06_bmg_flash_attention" \
       -I"$ARK/wrapper/include" -I"$ARK/bestla" diffusion/flash/flash.cpp \
       -fsycl-targets=spir64_gen -Xsycl-target-backend=spir64_gen "-device ${AOT:-bmg-g31}" -Xspirv-translator \
       -spirv-ext=+SPV_INTEL_split_barrier,+SPV_INTEL_2d_block_io,+SPV_INTEL_subgroup_matrix_multiply_accumulate \
       -o "$OUT/.libnextsycl-flash.so.new" && mv -f "$OUT/.libnextsycl-flash.so.new" "$OUT/libnextsycl-flash.so"
fi
# silos on sycl-tla (kernels/<kind>/<arch>/silo/tla/*.cpp: FlashVSR's attention on ARK's kernels, MiniMax-H3-Image's
# SageAttention): built as flash is - sycl-tla's flags, compiled ahead - on their own (they call nothing of the shared
# part). A silo of sycl-tla code alone is dist/silo/libnextsycl-<arch>.so; one that also has plain sources (silo/*.cpp,
# linked above as libnextsycl-<arch>.so) gets its sycl-tla part as dist/silo/libnextsycl-<arch>-tla.so, which the plain
# library opens itself (dlopen beside it). Skipped without the headers, or when the library is newer than every source
for d in $(ls -d */*/silo/tla 2>/dev/null); do
  arch=$(basename "$(dirname "$(dirname "$d")")")
  if ls "$(dirname "$d")"/*.cpp >/dev/null 2>&1; then
    lib="$OUT/silo/libnextsycl-$arch-tla.so"; deps=("$d")
  else
    lib="$OUT/silo/libnextsycl-$arch.so"; deps=("$d" "$(dirname "$d")")
  fi
  name="silo/$(basename "$lib")"
  if [ ! -f "$ARK/wrapper/include/sycl_tla_sdpa_sparse.hpp" ]; then
    echo "==> $name: skipped (no sycl-tla / ARK headers in this image)"; continue
  fi
  if [ -f "$lib" ] && [ -z "$(find "${deps[@]}" -newer "$lib" \( -name '*.cpp' -o -name '*.h' -o -name '*.hpp' \) 2>/dev/null)" ]; then
    echo "==> $name: up to date"; continue
  fi
  echo "==> $name (sycl-tla, compiled ahead for ${AOT:-bmg-g31}; a few minutes)"
  icpx -O3 -fsycl -fPIC -shared -std=c++17 -fno-sycl-instrument-device-code -w \
       -DARK_XPU=1 -DARK_SYCL_TLA=1 -DCUTLASS_ENABLE_SYCL=1 -DSYCL_INTEL_TARGET=1 \
       -isystem "$TLA/include" -isystem "$TLA/applications" -isystem "$TLA/tools/util/include" \
       -isystem "$TLA/examples/common" -isystem "$TLA/examples/06_bmg_flash_attention" \
       -I"$ARK/wrapper/include" -I"$ARK/bestla" "$d"/*.cpp \
       -fsycl-targets=spir64_gen -Xsycl-target-backend=spir64_gen "-device ${AOT:-bmg-g31}" -Xspirv-translator \
       -spirv-ext=+SPV_INTEL_split_barrier,+SPV_INTEL_2d_block_io,+SPV_INTEL_subgroup_matrix_multiply_accumulate \
       -o "$OUT/silo/.$(basename "$lib").new" && mv -f "$OUT/silo/.$(basename "$lib").new" "$lib"
done
# oneDNN beside the image, video, audio and 3D libraries (they find it there: rpath $ORIGIN)
cp -L "$DNNL/lib/libdnnl.so.3" "$OUT/.libdnnl.so.3.new" && mv -f "$OUT/.libdnnl.so.3.new" "$OUT/libdnnl.so.3"
# the name before the split (libnextsycl.so = the llm library), for runners and services that still name it
ln -sf libnextsycl-llm.so "$OUT/libnextsycl.so"
ls -la "$OUT"/libnextsycl*.so
