#!/usr/bin/env bash
# Local constant-rate SDR video client. Pass a compiled client and set NEXTSYCL_LIB.
set -euo pipefail
if [[ $# != 4 || ! -f $3 || -e $4 ]]; then
    echo "usage: $0 CLIENT BUNDLE LOCAL_VIDEO NEW_OUT" >&2
    exit 2
fi
client=$1 bundle=$2 src=$3 out=$4
: "${NEXTSYCL_LIB:?Select the intended private library before running}"
rate=$(ffprobe -v error -select_streams v:0 -show_entries stream=avg_frame_rate -of csv=p=0 "$src")
[[ $rate =~ ^[1-9][0-9]*/[1-9][0-9]*$ ]] || { echo "missing frame rate" >&2; exit 1; }
tmp=$(mktemp -d .local/ck2/frames.XXXXXX)
trap 'rm -rf -- "$tmp"' EXIT
ffmpeg -v error -nostdin -xerror -i "$src" -map 0:v:0 -frames:v 257 -fps_mode passthrough -pix_fmt rgb24 "$tmp/%04d.png"
[[ ! -e $tmp/0257.png ]] || { echo "maximum 256 frames" >&2; exit 1; }
"$client" "$bundle" "$out" "$tmp"/*.png
for kind in alpha foreground; do
    ffmpeg -v error -nostdin -n -framerate "$rate" -i "$out/$kind-%04d.png" -c:v ffv1 -level 3 "$out/$kind.mkv"
done
