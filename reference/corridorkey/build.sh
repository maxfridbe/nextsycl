#!/usr/bin/env bash
# Run from the repository root with oneAPI setvars.sh sourced.
set -eo pipefail
out=.local/ck2
mkdir -p "$out"
core=kernels/ns/ns.cpp
case "$1" in
    cpu)
        # Only the verification library enumerates CPUs. Keep the shared source intact.
        core=$out/ns_cpu.cpp
        sed '/p.get_backend() != sycl::backend::ext_oneapi_level_zero/d;s/device_type::gpu/device_type::cpu/g' kernels/ns/ns.cpp > "$core"
        ;;
    gpu) ;;
    *) echo "usage: $0 cpu|gpu" >&2; exit 2 ;;
esac
icpx -std=c++20 -O2 -fp-model=precise -fsycl -fPIC -shared -qmkl=sequential -Ikernels/ns \
    "$core" kernels/video/corridorkey/corridorkey.cpp -o "$out/libck-$1.so"
