"""reference/pixal3d/ref_opts.py: Pixal3D's options on the CPU through the official modules (TencentARC/Pixal3D at f7cf384,
valeoai/NAF at 37f2dfc, NATTEN 0.21.7's Python package for NAF's import), dumping what `nextsycl model3d check DIR --model
pixal3d --stages naf|mv|cascade` compares. The CUDA stand-ins and loaders are reference/trellis2/ref.py's and ref.py's.

    python ref_opts.py naf PICTURE OUT --coords512 C512.npy --coords1024 C1024.npy --naf naf_release.pth --naf-src NAF_REPO
                       [--grid-hr 64] [--fov RADIANS] [--flows]
    python ref_opts.py mv VIEWS_DIR OUT --coords512 C512.npy --coords1024 C1024.npy --mv-models DIR [--naf ... --naf-src ...] [--flows]
    python ref_opts.py cascade HR_UP.npy OUT [--res 1536] [--max-tokens 49152]
    python ref_opts.py moge PICTURE OUT --moge model.pt --moge-src MOGE_REPO   (microsoft/MoGe at 7ff472dd)
    python ref_opts.py natten-selftest --natten NATTEN_SRC   (NAF's neighbourhood attention here against NATTEN's own flex backend, small)

NAF needs NATTEN's na2d, a CUDA kernel; on the CPU it is computed here by its definition (`na2d`: each query (i, j) of
dilation group (i mod d, j mod d) attends to the kernel x kernel window of its group, centred on its position in the group
and shifted to stay inside it, NATTEN's window), checked against NATTEN's flex backend on a small case by
`natten-selftest`. NAF's own module (its encoder, rotary embedding, key pooling, nearest-exact resize) runs unchanged.

  naf:     pre.png, px_naf_info.json, and for the stages shape512 (512 px, NAF to 512), shape1024 (1024 px, NAF to 512) and
           tex (1024 px, NAF to 1024): px_<stage>_global / px_<stage>_proj ([low-res | NAF] at the stage's voxels), and
           px_naf_<stage>_pix.npy [P, 2] (pixel rows, columns), _hr.npy [P, 1024] (NAF's map there), _enc.npy [P, 256]
           (its encoder's output there: pooled to the map's size, before the rotary embedding); --flows: the flows' first
           calls on those conditions (px_<stage>_noise / _call0 / _call1 ...), as ref.py dumps them
  mv:      px_mv_info.json (each view's file, fov, distance, azimuth from transforms.json), px_mv_<stage>_global / _proj
           (DinoV3ProjMultiViewFeatureExtractor's "average" fusion), --flows: the _mv flows' first calls (px_mv_<stage>_...)
  cascade: px_cascade.npy [N, 3] and px_cascade.json: Pixal3D's run()'s re-quantization of the upsampled coordinates
  moge:    pre.png (Pixal3D's preprocess_image), moge_in.npy [3, 840, 840] (the picture resized, before the normalisation),
           moge_feat.npy [1024, 60, 60] (the encoder's summed projections), moge_points.npy [3, 960, 960] / moge_mask.npy
           [960, 960] (the heads' outputs before the resize), moge.json (focal, shift, fov from recover_focal_shift on the
           model's own forward, as get_camera_params_wild_moge reads them; float32 on the CPU, where the reference runs
           float16 autocast on CUDA)
"""
import argparse
import json
import math
import os
import sys

import importlib.util

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "trellis2"))
import ref as t2ref                                             # noqa: E402  (reference/trellis2/ref.py: stand-ins, loaders)
# reference/pixal3d/ref.py under another name (its own `import ref` is trellis2's, loaded above)
_spec = importlib.util.spec_from_file_location("pxref", os.path.join(HERE, "ref.py"))
pxref = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pxref)

import numpy as np                                              # noqa: E402
import torch                                                    # noqa: E402
import torch.nn.functional as F                                 # noqa: E402
from PIL import Image                                           # noqa: E402

NAF_STAGES = {
    "shape512": dict(file="shape/slat_flow_img2shape_dit_1_3B_512_bf16", size=512, grid=32, naf=512),
    "shape1024": dict(file="shape/slat_flow_img2shape_dit_1_3B_1024_bf16", size=1024, grid=64, naf=512),
    "tex": dict(file="texture/slat_flow_imgshape2tex_dit_1_3B_1024_bf16", size=1024, grid=64, naf=1024),
}
MV_STAGES = {
    "ss": dict(file="ss_flow_img_dit_1_3B_64_bf16_mv", size=512, grid=16, naf=0),
    "shape512": dict(file="slat_flow_img2shape_dit_1_3B_512_bf16_mv", size=512, grid=32, naf=512),
    "shape1024": dict(file="slat_flow_img2shape_dit_1_3B_1024_bf16_mv", size=1024, grid=64, naf=512),
    "tex": dict(file="slat_flow_imgshape2tex_dit_1_3B_1024_bf16_mv", size=1024, grid=64, naf=1024),
}


def na2d(q, k, v, kernel_size, dilation, stride=1, scale=None, **_):
    """NATTEN's 2-D neighbourhood attention by its definition. q, k [B, H, W, heads, dq], v [B, H, W, heads, dv]"""
    B, H, W, nh, dq = q.shape
    K = kernel_size[0] if isinstance(kernel_size, (tuple, list)) else kernel_size
    dy, dx = dilation if isinstance(dilation, (tuple, list)) else (dilation, dilation)
    scale = dq ** -0.5 if scale is None else scale

    def index(L, d):
        i = torch.arange(L)
        g, pos = i % d, i // d
        lg = (L - g + d - 1) // d                        # the length of each position's dilation group
        start = (pos - K // 2).clamp(min=0)
        start = torch.minimum(start, lg - K)
        return (start[:, None] + torch.arange(K)[None]) * d + g[:, None]     # [L, K] full indices
    ri, ci = index(H, dy), index(W, dx)
    out = torch.empty(B, H, W, nh, v.shape[-1], dtype=q.dtype)
    rows = 8
    for r0 in range(0, H, rows):
        r1 = min(H, r0 + rows)
        kk = k[:, ri[r0:r1]][:, :, :, ci]                # [B, r, K, W, K, nh, dq]
        vv = v[:, ri[r0:r1]][:, :, :, ci]
        qq = q[:, r0:r1]                                 # [B, r, W, nh, dq]
        logits = torch.einsum("zrwhd,zrawchd->zrwhac", qq, kk) * scale
        p = logits.reshape(*logits.shape[:4], K * K).softmax(-1).reshape(logits.shape)
        out[:, r0:r1] = torch.einsum("zrwhac,zrawchd->zrwhd", p, vv)
    return out


def load_naf(path, src):
    """valeoai/NAF's module (NATTEN's import satisfied by its Python package; its na2d replaced by the definition above)"""
    sys.path.insert(0, src)
    import src.layers.attentions as A
    from src.model.naf import NAF
    A.NATTEN_RECENT = True
    A.na2d = na2d
    m = NAF()
    m.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return m.eval()


def natten_selftest():
    import natten
    torch.manual_seed(0)
    B, H, W, nh, dq, dv, K, d = 1, 32, 32, 2, 8, 16, 5, 4
    q, k = torch.randn(B, H, W, nh, dq), torch.randn(B, H, W, nh, dq)
    v = torch.randn(B, H, W, nh, dv)
    v2 = v[..., :dq]
    mine = na2d(q, k, v2, (K, K), (d, d))
    theirs = natten.na2d(q, k, v2, kernel_size=(K, K), dilation=(d, d), backend="flex-fna")
    err = (mine - theirs).abs().max().item()
    t2ref.log("na2d against natten flex: max abs", err)
    assert err < 1e-4


def rgb01(img, size):
    x = np.array(img.resize((size, size), Image.LANCZOS).convert("RGB")).astype(np.float32) / 255
    return torch.from_numpy(x).permute(2, 0, 1)[None]


def probe_pixels(o, n=48, seed=7):
    g = np.random.default_rng(seed)
    pix = np.concatenate([g.integers(0, o, size=(n, 2)), np.array([[0, 0], [o - 1, o - 1], [0, o - 1], [o // 2, o // 2]])])
    return pix


def naf_stage(naf, img01, patches, target, out, name, enc_cache):
    """NAF's map for a stage (as DinoV3ProjFeatureExtractor calls it) and its probes"""
    lr = patches.permute(0, 3, 1, 2)
    with torch.no_grad():
        hr = naf(img01, lr, (target, target))                       # [1, 1024, T, T]
        enc = naf.image_encoder.forward_encoder(img01, (target, target))     # the picture is never over 4 x the map here
    pix = probe_pixels(target)
    t2ref.save(out, f"px_naf_{name}_pix", pix.astype(np.float32))
    t2ref.save(out, f"px_naf_{name}_hr", hr[0][:, pix[:, 0], pix[:, 1]].T)
    t2ref.save(out, f"px_naf_{name}_enc", enc[0][:, pix[:, 0], pix[:, 1]].T)
    return hr


def flows(a, name, st, glob, zp, coords, out, prefix, models_json, models_file, mv=False):
    import pixal3d.models as pm
    from pixal3d.modules.sparse import SparseTensor
    base_json = os.path.join(models_json, st["file"] + ".json")
    cfg = json.load(open(base_json))
    m = getattr(pm, cfg["name"])(**dict(cfg["args"], dtype="float32"))
    own = m.state_dict()
    raw = t2ref.st_state(models_file) if models_file.endswith(".safetensors") else t2ref.gguf_state(models_file)
    sd = {k: (v.reshape(own[k].shape) if k in own and v.shape != own[k].shape and v.numel() == own[k].numel() else v).float() for k, v in raw.items()}
    sd.pop("rope_phases", None)
    missing, unexpected = m.load_state_dict(sd, strict=False)
    t2ref.log(name, "missing", [k for k in missing if "rope" not in k][:5], "unexpected", unexpected[:5])
    m = m.eval().float()
    t = torch.tensor([1000.0])
    if name == "ss":
        x = torch.randn(1, 8, 16, 16, 16)
        t2ref.save(out, f"{prefix}_noise", x[0])
        cond = {"global": glob, "proj": zp[None]}
        neg = {"global": torch.zeros_like(glob), "proj": torch.zeros_like(zp)[None]}
        kw = {}
    else:
        n = coords.shape[0]
        full = torch.cat([torch.zeros(n, 1, dtype=torch.int32), coords], 1)
        x = SparseTensor(feats=torch.randn(n, 32), coords=full)
        t2ref.save(out, f"{prefix}_noise", x.feats)
        cond = {"global": glob, "proj": SparseTensor(feats=zp, coords=full)}
        neg = {"global": torch.zeros_like(glob), "proj": SparseTensor(feats=torch.zeros_like(zp), coords=full)}
        kw = {}
        if name == "tex":
            cc = torch.randn(n, 32)
            t2ref.save(out, f"{prefix}_concat", cc)
            kw = {"concat_cond": SparseTensor(feats=cc, coords=full)}
    rec = t2ref.Rec(m, out, prefix)
    with torch.no_grad():
        rec(x, t, cond, **kw)
        rec(x, t, neg, **kw)
    rec.close()
    t2ref.log(name, "flows done")


def run_naf(a):
    pxref.setup(a.px)
    from pixal3d.trainers.flow_matching.mixins.image_conditioned_proj import ProjGrid
    naf = load_naf(a.naf, a.naf_src)
    R = torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
    gp = (torch.tensor([-1.0, 0.0, 0.0]) @ R.T) / 1.0 / 2
    f_px = float((16.0 / torch.tan(torch.tensor(a.fov / 2.0))) * 512 / 32.0)
    distance = f_px * gp[0].item() / (0 - 256.0) - gp[1].item()
    json.dump({"fov": a.fov, "distance": distance, "grid_hr": a.grid_hr}, open(os.path.join(a.out, "px_naf_info.json"), "w"))
    img = pxref.preprocess(Image.open(a.picture))
    img.save(os.path.join(a.out, "pre.png"))
    tokens = {s: pxref.dino_tokens(a.t2models, img, s) for s in (512, 1024)}
    c512 = torch.from_numpy(np.load(a.coords512)).int()
    c1024 = torch.from_numpy(np.load(a.coords1024)).int()
    t2ref.save(a.out, "px_coords512", c512)
    t2ref.save(a.out, "px_coords1024", c1024)
    torch.manual_seed(a.seed)
    for name, st in NAF_STAGES.items():
        z = tokens[st["size"]]
        np_ = st["size"] // 16
        patches = z[:, 5:].reshape(1, np_, np_, -1)
        grid = st["grid"] if name == "shape512" else a.grid_hr
        pg = ProjGrid(grid_resolution=grid, image_resolution=st["size"])
        fov, dist, scale = torch.tensor([a.fov]), torch.tensor([distance]), torch.tensor([1.0])
        lr = pg(patches, fov, dist, scale)
        hr = naf_stage(naf, rgb01(img, st["size"]), patches, st["naf"], a.out, name, None)
        hrs = pg(hr, fov, dist, scale, BHWC=False)
        proj = torch.cat([lr, hrs], -1)
        coords = c512 if name == "shape512" else c1024
        idx = (coords[:, 0].long() * grid + coords[:, 1].long()) * grid + coords[:, 2].long()
        zp = proj[0, idx]
        glob = z[:, :5]
        t2ref.save(a.out, f"px_{name}_global", glob[0])
        t2ref.save(a.out, f"px_{name}_proj", zp)
        t2ref.log(name, "naf done")
        if a.flows:
            flows(a, name, st, glob, zp, coords, a.out, f"px_{name}", a.models_json, os.path.join(a.models, st["file"] + "_Q8_0.gguf"))
    t2ref.log("done")


def run_mv(a):
    pxref.setup(a.px)
    from pixal3d.trainers.flow_matching.mixins.image_conditioned_proj import ProjGridMV, compute_relative_calc_mat
    naf = load_naf(a.naf, a.naf_src) if a.naf else None
    meta = json.load(open(os.path.join(a.picture, "transforms.json")))
    frames = meta["frames"]
    tm = torch.tensor([fr["transform_matrix"] for fr in frames], dtype=torch.float32)[None]          # [1, V, 4, 4]
    fovs = torch.tensor([float(fr.get("camera_angle_x", meta.get("camera_angle_x"))) for fr in frames])[None]
    dist = torch.norm(tm[:, :, :3, 3], dim=-1)
    V = len(frames)
    # each view's azimuth (its camera position's angle from the front camera's -y, counter-clockwise about z)
    az = [math.degrees(math.atan2(float(tm[0, i, 0, 3]), -float(tm[0, i, 1, 3]))) % 360 for i in range(V)]
    json.dump({"views": [os.path.abspath(os.path.join(a.picture, fr["file_path"])) for fr in frames], "fov": fovs[0].tolist(), "distance": dist[0].tolist(), "azimuth": az,
               "naf": naf is not None}, open(os.path.join(a.out, "px_mv_info.json"), "w"))
    rgba = [Image.open(os.path.join(a.picture, fr["file_path"])).convert("RGBA") for fr in frames]
    rgba[0].convert("RGB").save(os.path.join(a.out, "pre.png"))

    def cond_tensor(im, size):
        im = im.resize((size, size), Image.Resampling.LANCZOS)
        alpha = torch.tensor(np.array(im.getchannel(3))).float() / 255.0
        rgb = torch.tensor(np.array(im.convert("RGB"))).permute(2, 0, 1).float() / 255.0
        return rgb * alpha.unsqueeze(0)

    def tokens(x, size):
        # DinoV3ProjFeatureExtractor.extract_features on the normalized tensor (ref.py's dino_tokens takes a PIL picture)
        from transformers import DINOv3ViTConfig, DINOv3ViTModel
        from safetensors.torch import load_file
        cfg = DINOv3ViTConfig(hidden_size=1024, intermediate_size=4096, num_hidden_layers=24, num_attention_heads=16, patch_size=16,
                              num_register_tokens=4, rope_theta=100.0, layer_norm_eps=1e-5, query_bias=True, key_bias=False,
                              value_bias=True, proj_bias=True, mlp_bias=True, use_gated_mlp=False, hidden_act="gelu",
                              layerscale_value=1.0, image_size=size)
        m = DINOv3ViTModel(cfg)
        sd = load_file(os.path.join(a.t2models, "Vision/dinov3-vitl16-pretrain-lvd1689m.safetensors"))
        pre = "model." if hasattr(m, "model") else ""
        m.load_state_dict({(pre + k if k.startswith("layer.") else k): v for k, v in sd.items()}, strict=True)
        m.eval()
        layers = m.model.layer if hasattr(m, "model") else m.layer
        xn = (x - torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)) / torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        with torch.no_grad():
            h = m.embeddings(xn, bool_masked_pos=None)
            pe = m.rope_embeddings(xn)
            for layer in layers:
                h = layer(h, position_embeddings=pe)
            return F.layer_norm(h, h.shape[-1:])

    imgs = {s: torch.stack([cond_tensor(im, s) for im in rgba]) for s in (512, 1024)}            # [V, 3, s, s]
    toks = {s: tokens(imgs[s], s) for s in (512, 1024)}                                            # [V, 5 + p, 1024]
    c512 = torch.from_numpy(np.load(a.coords512)).int()
    c1024 = torch.from_numpy(np.load(a.coords1024)).int()
    t2ref.save(a.out, "px_coords512", c512)
    t2ref.save(a.out, "px_coords1024", c1024)
    grid16 = torch.stack(torch.meshgrid(*[torch.arange(16)] * 3, indexing="ij"), -1).reshape(-1, 3).int()
    torch.manual_seed(a.seed)
    for name, st in MV_STAGES.items():
        size, grid = st["size"], st["grid"]
        pg = ProjGridMV(grid_resolution=grid, image_resolution=size)
        calc = compute_relative_calc_mat(tm, dist, pg.front_view_transform_matrix)[0]                 # [V, 4, 4]
        z = toks[size]
        np_ = size // 16
        acc = None
        for v in range(V):
            patches = z[v:v + 1, 5:].reshape(1, np_, np_, -1)
            lr = pg(patches, fovs[:, v], dist[:, v], torch.tensor([1.0]), calc[v:v + 1])
            if st["naf"] and naf is not None:
                with torch.no_grad():
                    hr = naf(imgs[size][v:v + 1], patches.permute(0, 3, 1, 2), (st["naf"], st["naf"]))
                one = torch.cat([lr, pg(hr, fovs[:, v], dist[:, v], torch.tensor([1.0]), calc[v:v + 1], BHWC=False)], -1)
            elif st["naf"]:
                one = torch.cat([lr, lr], -1)
            else:
                one = lr
            acc = one if acc is None else acc + one
        proj = acc / V
        glob = z[:, :5].mean(0, keepdim=True)
        coords = grid16 if name == "ss" else (c512 if name == "shape512" else c1024)
        idx = (coords[:, 0].long() * grid + coords[:, 1].long()) * grid + coords[:, 2].long()
        zp = proj[0, idx]
        t2ref.save(a.out, f"px_mv_{name}_global", glob[0])
        t2ref.save(a.out, f"px_mv_{name}_proj", zp)
        t2ref.log(name, "mv cond done")
        if a.flows:
            flows(a, name, st, glob, zp, coords, a.out, f"px_mv_{name}", a.mv_models, os.path.join(a.mv_models, st["file"] + ".safetensors"), mv=True)
    t2ref.log("done")


def run_cascade(a):
    """Pixal3DImageTo3DPipeline.run's re-quantization of the upsampled coordinates (the code, on numbers)"""
    hr = torch.from_numpy(np.load(a.picture)).int()
    if hr.shape[1] == 3:
        hr = torch.cat([torch.zeros(hr.shape[0], 1, dtype=torch.int32), hr], 1)
    lr_resolution, res = 512, a.res
    while True:
        grid_res = res // 16
        q = torch.cat([hr[:, :1], ((hr[:, 1:] + 0.5) / lr_resolution * (grid_res - 1)).round().int()], dim=1)
        u = q.unique(dim=0)
        if u.shape[0] < a.max_tokens or res == 1024:
            break
        res -= 128
    t2ref.save(a.out, "px_cascade", u[:, 1:])
    Image.new("RGB", (4, 4)).save(os.path.join(a.out, "pre.png"))
    json.dump({"hr_up_dir": os.path.dirname(os.path.abspath(a.picture)), "res": res, "asked": a.res, "max_tokens": a.max_tokens, "tokens": int(u.shape[0])}, open(os.path.join(a.out, "px_cascade.json"), "w"))
    t2ref.log("cascade", res, u.shape[0])


def run_moge(a):
    """inference.py's get_camera_params_wild_moge on Pixal3D's preprocessed picture: MoGe-2's forward (float32), its focal"""
    import types
    stub = types.ModuleType("utils3d")                 # only infer() uses it; the forward and recover_focal_shift do not
    stub.pt = types.SimpleNamespace()
    sys.modules["utils3d"] = stub
    sys.path.insert(0, a.moge_src)
    from moge.model.v2 import MoGeModel
    from moge.utils.geometry_torch import recover_focal_shift
    m = MoGeModel.from_pretrained(a.moge).eval().float()
    img = pxref.preprocess(Image.open(a.picture))
    img.save(os.path.join(a.out, "pre.png"))
    x = torch.from_numpy(np.array(img.convert("RGB")).astype(np.float32) / 255.0).permute(2, 0, 1)[None]
    keep = {}
    m.encoder.register_forward_hook(lambda _m, i, o: keep.__setitem__("feat", o[0]))
    m.points_head.register_forward_hook(lambda _m, i, o: keep.__setitem__("points", o[-1]))
    m.mask_head.register_forward_hook(lambda _m, i, o: keep.__setitem__("mask", o[-1]))
    with torch.no_grad():
        image_14 = F.interpolate(x, (840, 840), mode="bilinear", align_corners=False, antialias=True)
        t2ref.save(a.out, "moge_in", image_14[0])
        out = m.forward(x, num_tokens=3600)
    t2ref.save(a.out, "moge_feat", keep["feat"][0])
    t2ref.save(a.out, "moge_points", keep["points"][0])
    t2ref.save(a.out, "moge_mask", keep["mask"][0, 0])
    h, w = x.shape[-2:]
    ar = w / h
    focal, shift = recover_focal_shift(out["points"], out["mask"] > 0.5)
    fx = float(focal) / 2 * (1 + ar ** 2) ** 0.5 / ar
    fov = 2 * math.atan(1 / (2 * fx))
    json.dump({"focal": float(focal), "shift": float(shift), "fov": fov, "fov_deg": math.degrees(fov), "size": [int(w), int(h)]},
              open(os.path.join(a.out, "moge.json"), "w"))
    t2ref.log("moge fov", math.degrees(fov), "focal", float(focal), "shift", float(shift))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["naf", "mv", "cascade", "moge", "natten-selftest"])
    ap.add_argument("picture", nargs="?")
    ap.add_argument("out", nargs="?")
    ap.add_argument("--px", default="/var/mnt/2TBSSD/nextsycl-ref/Pixal3D")
    ap.add_argument("--models", default="/var/mnt/4TBSSD/nextsycl-models/pixal3d")
    ap.add_argument("--models-json", default=os.path.expanduser("~/models/pixal3d"))
    ap.add_argument("--mv-models", default="/var/mnt/4TBSSD/nextsycl-models/pixal3d-opt/mv/ckpts")
    ap.add_argument("--t2models", default="/var/mnt/4TBSSD/nextsycl-models/trellis2")
    ap.add_argument("--naf")
    ap.add_argument("--naf-src")
    ap.add_argument("--natten", help="the directory holding NATTEN's Python package (natten-0.21.7/src)")
    ap.add_argument("--coords512")
    ap.add_argument("--coords1024")
    ap.add_argument("--grid-hr", type=int, default=64)
    ap.add_argument("--fov", type=float, default=0.8575560450553894)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--flows", action="store_true")
    ap.add_argument("--moge")
    ap.add_argument("--moge-src")
    ap.add_argument("--res", type=int, default=1536)
    ap.add_argument("--max-tokens", type=int, default=49152)
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("REF_THREADS", "8")))
    if a.natten:
        sys.path.insert(0, a.natten)
    if a.mode == "natten-selftest":
        return natten_selftest()
    os.makedirs(a.out, exist_ok=True)
    {"naf": run_naf, "mv": run_mv, "cascade": run_cascade, "moge": run_moge}[a.mode](a)


if __name__ == "__main__":
    main()
