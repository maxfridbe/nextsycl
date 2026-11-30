#!/bin/bash
# run-ref.sh GGUF ANCHOR_DIR OUT_DIR [ref.py's options]: ref.py in a podman container capped at 20 GiB of memory and 8 CPUs
# (the reference venv: torch 2.14 CPU, gguf, safetensors - /var/mnt/2TBSSD/nextsycl-ref/venv on hardac1; the plugin's
# checkout --loop-src). Every path it reads is mounted read-only, OUT_DIR's parent read-write. Comparison only.
set -euo pipefail
G=$1 A=$2 O=$3
shift 3
S=$(cd "$(dirname "$0")" && pwd)
V=${LQ_REF_VENV:-/var/mnt/2TBSSD/nextsycl-ref/venv}
mkdir -p "$O"
mounts=(-v "$S:$S:ro" -v "$V:$V:ro" -v "$(dirname "$G"):$(dirname "$G"):ro" -v "$A:$A:ro" -v "$(dirname "$O"):$(dirname "$O")")
for x in "$@"; do
  case "$x" in /*) [ -e "$x" ] && mounts+=(-v "$(dirname "$x"):$(dirname "$x"):ro") ;; esac
done
exec nice -n 10 podman run --rm --memory 20g --memory-swap 20g --cpus 8 --security-opt label=disable "${mounts[@]}" \
  -e LQ_SCRAMBLE_HEADS -e PYTHONPATH="$(ls -d "$V"/lib*/python3*/site-packages | head -1)" docker.io/library/python:3.14-slim \
  python -u "$S/ref.py" "$G" "$A" "$O" "$@"
