# The Unlimited-SVG reference (baidu/Unlimited-SVG's own code: deepencoder.py, modeling_deepseekv2.py) on the CPU in
# float32, dumping every stage the engine's check (`nextsycl image svg-check`) compares - in the engine's layouts:
#
#   view            [3][2048][2048]  the README's preprocessing: alpha composited onto white, ImageOps.pad to 2048
#                                    (bicubic, grey 127), then (x / 255 - 0.5) / 0.5
#   sam_output      [32][32][1024]   SAM's neck (torch's [C][H][W] moved to rows)
#   layer_out-23    [1025][1024]     CLIP's last block (CLS first)
#   projected       [1024][1280]     the linear projector
#   image_tokens    [1057][1280]     32 rows of 32 + the newline, then the view separator (UnlimitedSVGModel.forward)
#   l_out-L         [T][1280]        each decoder layer's output over the whole prompt
#   result_norm     [1][1280]        the final norm of the last row
#   logits          [1][129280]      the last row's logits
#   tokens.txt      the prompt (BOS, 1057 image tokens, " SVG:"), gen.txt the greedy tokens (KV cache, no repetition
#                   rule - the README's generate: no_repeat_ngram_size 0, repetition_penalty 1), gen_top.tsv each step's
#                   chosen token, its logit and the runner-up's (near ties)
#
#   python -I ref.py --model MODEL_DIR --site SITE_PACKAGES[,MORE] --image PICTURE --out DIR [--gen N]
# MODEL_DIR holds the release's files (config.json, the .py, model-00001-of-000001.safetensors). Runs in podman with a
# memory cap (the decoder in float32 is ~12 GB).
import argparse, os, shutil, sys, tempfile, time

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--site", required=True)
ap.add_argument("--image", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--gen", type=int, default=64)
ap.add_argument("--threads", type=int, default=8)
ap.add_argument("--stages", default="prep,vision,decoder")
a = ap.parse_args()
for s in reversed(a.site.split(",")):
    sys.path.insert(0, s)

import numpy as np
import torch
from PIL import Image, ImageOps

torch.set_num_threads(a.threads)
torch.set_grad_enabled(False)
os.makedirs(a.out, exist_ok=True)
rows = open(os.path.join(a.out, "index.tsv"), "a")


def put(name, x):
    x = np.ascontiguousarray(np.asarray(x, dtype=np.float32))
    x.tofile(os.path.join(a.out, name + ".f32"))
    ne = list(x.shape[::-1]) + [1] * (4 - x.ndim)
    rows.write("%s\tf32\t%d\t%d\t%d\t%d\n" % (name, *ne[:4]))
    rows.flush()


# the release's modules as a package (modeling_unlimitedsvg imports its siblings relatively)
pkg = tempfile.mkdtemp()
os.makedirs(os.path.join(pkg, "usvg"))
for f in ("deepencoder.py", "modeling_deepseekv2.py", "configuration_deepseek_v2.py", "conversation.py"):
    shutil.copy(os.path.join(a.model, f), os.path.join(pkg, "usvg", f))
open(os.path.join(pkg, "usvg", "__init__.py"), "w").close()
sys.path.insert(0, pkg)

# ---- the picture as the README prepares it
def flatten_alpha(image):
    if image.mode not in ("RGBA", "LA", "PA") and "transparency" not in image.info:
        return image.convert("RGB")
    rgba = image.convert("RGBA")
    white = Image.new("RGB", rgba.size, (255, 255, 255))
    white.paste(rgba, mask=rgba.getchannel("A"))
    return white

with Image.open(a.image) as im:
    padded = ImageOps.pad(flatten_alpha(ImageOps.exif_transpose(im)), (2048, 2048), method=Image.Resampling.BICUBIC, color=(127, 127, 127))
# infer() pads once more to image_size (a no-op at 2048) and normalizes: ToTensor, Normalize(0.5, 0.5)
padded = ImageOps.pad(padded, (2048, 2048), color=(127, 127, 127))
view = (np.asarray(padded, dtype=np.float32).transpose(2, 0, 1) / 255.0 - 0.5) / 0.5
put("view", view)
padded.save(os.path.join(a.out, "view.png"))

from safetensors import safe_open
st = safe_open(os.path.join(a.model, "model-00001-of-000001.safetensors"), "pt")

def load(m, prefix):
    sd = {k[len(prefix):]: st.get_tensor(k).float() for k in st.keys() if k.startswith(prefix)}
    missing, unexpected = m.load_state_dict(sd, strict=False)
    print(prefix, "missing", missing[:5], "unexpected", unexpected[:5], flush=True)

img_tokens = None
if "vision" in a.stages:
    from usvg.deepencoder import build_sam_vit_b, build_clip_l, MlpProjector
    import usvg.deepencoder as de
    from easydict import EasyDict as adict

    # SAM's global blocks at 2048 attend over 128 x 128 = 16384 positions: the release's forward makes the bias for all
    # 12 heads at once ([12][16384][16384] floats, 13 GB) and SDPA's scores beside it. The same sum a head and 2048
    # queries at a time (the release's own rel_h / rel_w, softmax(q k^T / sqrt(d) + bias) v), so it fits the CPU's memory
    orig_forward = de.Attention.forward

    def chunked_forward(self, x):
        B, H, W, _ = x.shape
        if not self.use_rel_pos or H * W <= 4096:
            return orig_forward(self, x)
        qkv = self.qkv(x).reshape(B, H * W, 3, self.num_heads, -1).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.reshape(3, B * self.num_heads, H * W, -1).unbind(0)
        rel_h, rel_w = de.add_decomposed_rel_pos(q, self.rel_pos_h, self.rel_pos_w, (H, W), (H, W))   # [BH][N][H][1], [BH][N][1][W]
        out = torch.empty_like(q)
        for bh in range(q.shape[0]):
            for c0 in range(0, H * W, 2048):
                c1 = min(c0 + 2048, H * W)
                bias = (rel_h[bh, c0:c1] + rel_w[bh, c0:c1]).reshape(c1 - c0, H * W)
                s = q[bh, c0:c1] @ k[bh].T * self.scale + bias
                out[bh, c0:c1] = torch.softmax(s, dim=-1) @ v[bh]
        x = out.view(B, self.num_heads, H, W, -1).permute(0, 2, 3, 1, 4).reshape(B, H, W, -1)
        return self.proj(x)

    de.Attention.forward = chunked_forward
    t0 = time.time()
    sam, clip = build_sam_vit_b(), build_clip_l()
    proj = MlpProjector(adict(projector_type="linear", input_dim=2048, n_embed=1280))
    load(sam, "model.sam_model."); load(clip, "model.vision_model."); load(proj, "model.projector.")
    sam.eval(); clip.eval(); proj.eval()
    x = torch.from_numpy(view)[None]
    s = sam(x)                                     # [1][1024][32][32]
    v = clip(x, s)                                 # [1][1025][1024]
    feat = proj(torch.cat((v[:, 1:], s.flatten(2).permute(0, 2, 1)), dim=-1))[0]   # [1024][1280]
    put("sam_output", s[0].permute(1, 2, 0).numpy())
    put("layer_out-23", v[0].numpy())
    put("projected", feat.numpy())
    nl, sep = st.get_tensor("model.image_newline").float(), st.get_tensor("model.view_seperator").float()
    h = w = int(feat.shape[0] ** 0.5)
    g = torch.cat([feat.view(h, w, -1), nl[None, None, :].expand(h, 1, -1)], dim=1).reshape(-1, feat.shape[1])
    img_tokens = torch.cat([g, sep[None, :]], dim=0)
    put("image_tokens", img_tokens.numpy())
    print("vision", tuple(img_tokens.shape), "%.1f s" % (time.time() - t0), flush=True)
    del sam, clip, proj

if "decoder" in a.stages:
    import json
    # transformers 4.46.3 (the release's) pins tokenizers < 0.21 at import; this Python has a newer one, which reads
    # tokenizer.json the same way - the pin is answered as met
    import importlib.metadata as md
    real_version = md.version
    md.version = lambda p: "0.20.3" if p == "tokenizers" else real_version(p)
    from usvg.configuration_deepseek_v2 import DeepseekV2Config
    from usvg.modeling_deepseekv2 import DeepseekV2ForCausalLM
    from transformers import PreTrainedTokenizerFast
    if img_tokens is None:
        img_tokens = torch.from_numpy(np.fromfile(os.path.join(a.out, "image_tokens.f32"), dtype=np.float32).reshape(-1, 1280))
    cfg = json.load(open(os.path.join(a.model, "config.json")))["language_config"]
    cfg.pop("architectures", None); cfg.pop("auto_map", None)
    conf = DeepseekV2Config(**cfg)
    conf._attn_implementation = "eager"
    t0 = time.time()
    # built without its random init (torch.empty pages stay untouched), then each weight set from the file one at a time
    from transformers.modeling_utils import no_init_weights
    with no_init_weights():
        m = DeepseekV2ForCausalLM(conf)
    names = dict(m.named_parameters())
    for k in names:
        names[k].data = st.get_tensor(k).float()
    left = [k for k in st.keys() if (k.startswith("model.layers.") or k in ("model.embed_tokens.weight", "model.norm.weight", "lm_head.weight")) and k not in names]
    print("weights not used:", left[:5], flush=True)
    m.eval()
    print("decoder loaded %.1f s" % (time.time() - t0), flush=True)
    # the prompt as infer() builds it: format 'plain' is the content itself; "<image> SVG:" split at the image
    tok = PreTrainedTokenizerFast(tokenizer_file=os.path.join(a.model, "tokenizer.json"))
    after = tok.encode(" SVG:", add_special_tokens=False)
    n_img = img_tokens.shape[0]
    ids = [0] + [128815] * n_img + after
    with open(os.path.join(a.out, "tokens.txt"), "w") as f:
        f.write("text 0\nimage %d\ntext %s\n" % (n_img, " ".join(map(str, after))))
    emb = m.model.embed_tokens(torch.tensor(ids))
    emb[1:1 + n_img] = img_tokens
    outs = {}
    hooks = [ly.register_forward_hook(lambda mod, inp, out, i=i: outs.__setitem__(i, out[0][0].clone())) for i, ly in enumerate(m.model.layers)]
    hooks.append(m.model.norm.register_forward_hook(lambda mod, inp, out: outs.__setitem__("norm", out[0].clone())))
    t0 = time.time()
    r = m(inputs_embeds=emb[None], use_cache=True)
    print("prompt pass %.1f s" % (time.time() - t0), flush=True)
    for h in hooks:
        h.remove()
    for i in range(len(m.model.layers)):
        put("l_out-%d" % i, outs[i].numpy())
    put("result_norm", outs["norm"][-1:].numpy())
    logits = r.logits[0, -1]
    put("logits", logits[None].numpy())
    past = r.past_key_values
    gen, top = [], []
    t0 = time.time()
    for step in range(a.gen):
        v2, i2 = torch.topk(logits, 2)
        nxt = int(i2[0])
        gen.append(nxt)
        top.append("%d\t%d\t%.5f\t%d\t%.5f" % (step, nxt, float(v2[0]), int(i2[1]), float(v2[1])))
        if nxt == 1:
            break
        pos = torch.tensor([[len(ids) + step]])
        r = m(input_ids=torch.tensor([[nxt]]), past_key_values=past, position_ids=pos, use_cache=True)
        past, logits = r.past_key_values, r.logits[0, -1]
    print("generated %d tokens %.1f s" % (len(gen), time.time() - t0), flush=True)
    open(os.path.join(a.out, "gen.txt"), "w").write("\n".join(map(str, gen)) + "\n")
    open(os.path.join(a.out, "gen_top.tsv"), "w").write("\n".join(top) + "\n")
    open(os.path.join(a.out, "gen.txt.decoded"), "w").write(tok.decode(gen))
rows.close()
print("done", flush=True)
