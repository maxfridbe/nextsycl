#!/usr/bin/env bash
# The web front ends (H3's scheme): TSX on snabbdom, compiled offline - the TypeScript compiler and snabbdom are
# vendored (vendor/), no node_modules, no network; node is only the build's. One app a kind (image/ - and ocr/, the page of an image model that reads; svg/, one that writes SVG; layers/, one that decomposes a picture into layers; ideogram/, one that rewrites its prompt; upscale/, the upscalers; cutout/, the background removers; depth/, the depth model; olmocr/, olmOCR-2; paddleocr/, PaddleOCR-VL; unlimitedocr/, Unlimited-OCR; starvector/, StarVector; unlimitedsvg/, Unlimited-SVG; qwen3vl/, the Qwen3-VL describers; qwenimage/, Qwen-Image 2.1; zimage/, Z-Image-Turbo; hunyuanimage/, HunyuanImage 2.1 -, audio/ - the generic page; qwen3tts/, minimaxmusic3/, whisper/, voiceisolator/, haru/, sophonrealtime/, ... one page a model, built on kit/ -, and cosyvoice3vc/, seedvcsing/, the pages of the two voice converters -, video/);
# kit3d/ is the 3D pages' shared parts (the viewer, the inputs, the history; one page a 3D architecture: trellis2/, pixal3d/, hunyuan3d/, hunyuan3dpaint/, budget3d/, hi3d/, direct3d/, rignet/, unirig/, skintokens/, animateanymesh/, unimate/; model3d/ stays the fallback: docs/wfe-3d-pages.md)
# kit/ is the shared snabbdom TSX controls the per-model audio pages import (../../kit/...): compiled with the apps (type-checked on its own too), served as /ui/kit/, its kit.css appended to the style.css of every app that imports it (docs/wfe-audio-pages.md)
# (home/: the box at a glance, `nextsycl serve`); the result is dist/wfe/: each app's ES modules + index.html + style.css, the shared vendor/ and static/, which the
# kind's server serves as they are (/ui/..., the page at /).
#   ./build.sh [app...]    type-check + compile (default: every app)
#   ./build.sh --check     also a page's smoke test against a running server (NS_WFE=http://host:port: an image or audio one)
#   ./build.sh --test      also the pure logic of the pages that have a test/ (layers/: the zip writer, the compositor, the trail), node --test
# video/ is the H3 studio's front end as it was (its server: nextsycl video serve); roll/ is MovieRoll's page, the studio's too (/roll; cosmos3/ Cosmos3's (/cosmos3);
# through the front door /open/<model>/roll), on the front door's generated client (home/src/gen).
set -euo pipefail
cd "$(dirname "$0")"
NODE="${NODE:-$(command -v node || echo "$HOME/.local/bin/node")}"
[ -x "$NODE" ] || { echo "need node on PATH or at \$NODE (only the build needs it)"; exit 1; }
TSC="vendor/typescript/tsc.js"
OUT=../dist/wfe
check=0; test=0; apps=()
for a in "$@"; do case "$a" in --check) check=1;; --test) test=1;; *) apps+=("$a");; esac; done
[ ${#apps[@]} -eq 0 ] && apps=(home image ocr svg layers ideogram cutout depth jeveration janus mingimage mossimage ph3image minimaxh3 olmocr paddleocr unlimitedocr starvector unlimitedsvg qwenimage zimage hunyuanimage qwen3vl upscale audio qwen3tts minimaxmusic3 breezetts2 omnivoice s2pro acestep yue2 gepard voxtraltts vibevoice auk dotstts fireredtts3 voxcpm2 ming3 zonos3 libratts whisper voiceisolator haru sophonrealtime cosyvoice3vc seedvcsing mosssfx model3d trellis2 pixal3d hunyuan3d hunyuan3dpaint budget3d hi3d direct3d rignet unirig skintokens animateanymesh unimate video roll cosmos3)
mkdir -p "$OUT/vendor" "$OUT/static"
rm -rf build
for app in "${apps[@]}"; do
  echo "==> $app: tsc (strict)"
  "$NODE" "$TSC" -p "$app/tsconfig.json"
  rm -rf "$OUT/$app" && mkdir -p "$OUT/$app"
  cp -r "build/$app/src" "$OUT/$app/"
  cp "$app/index.html" "$app/style.css" "$OUT/$app/"
  # a page built on the kit gets the kit's rules after its own
  if grep -rqs '/kit/' "$app/src" --include='*.ts' --include='*.tsx'; then cat kit/kit.css >> "$OUT/$app/style.css"; fi
  # a 3D page (kit3d/: the viewer, the inputs, the history) also gets the 3D kit's rules
  if grep -rqs '/kit3d/' "$app/src" --include='*.ts' --include='*.tsx'; then cat kit3d/kit3d.css >> "$OUT/$app/style.css"; fi
done
echo "==> kit: tsc (strict)"
"$NODE" "$TSC" -p kit/tsconfig.json
rm -rf "$OUT/kit" && mkdir -p "$OUT/kit"
cp build/kit/*.js "$OUT/kit/"
echo "==> kit3d: tsc (strict)"
"$NODE" "$TSC" -p kit3d/tsconfig.json
rm -rf "$OUT/kit3d" && mkdir -p "$OUT/kit3d"
cp build/kit3d/*.js "$OUT/kit3d/"
if [ "$test" = 1 ]; then
  echo "==> unit tests (node --test on the compiled pure modules)"
  echo '{"type":"module"}' > build/package.json
  # the components a test renders import snabbdom from beside the compiled modules
  mkdir -p build/vendor && cp -r vendor/snabbdom build/vendor/
  "$NODE" --test kit/test/*.test.mjs kit3d/test/*.test.mjs
  for app in "${apps[@]}"; do
    if [ -d "$app/test" ]; then "$NODE" --test "$app"/test/*.test.mjs; fi
  done
fi
cp -r vendor/snabbdom "$OUT/vendor/"
cp -r vendor/pdfjs "$OUT/vendor/"
cp static/* "$OUT/static/"
rm -rf build
if [ "$check" = 1 ]; then
  echo "==> smoke test (every served module parses, the page renders headlessly)"
  "$NODE" check.mjs
fi
echo "==> done: $(find "$OUT" -name '*.js' | wc -l) modules, $(du -sh "$OUT" | cut -f1) in dist/wfe"
