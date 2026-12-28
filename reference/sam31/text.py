"""CPU text-detector parity. Run check.py first with the same arguments."""

import sys, types
from pathlib import Path
import torch, numpy as np
from torch import nn
import torch.nn.functional as F

root, checkpoint, out = map(Path, sys.argv[1:])
sam = types.ModuleType("sam3")
sam.__path__ = [str(root / "sam3")]
sys.modules["sam3"] = sam
from sam3.model.text_encoder_ve import TextTransformer
from sam3.model.encoder import TransformerEncoderLayer

# ROI interaction layers are disabled for text-only detection.
roi = types.ModuleType("torchvision.ops.roi_align")
roi.RoIAlign = None
sys.modules[roi.__name__] = roi
if not hasattr(torch.jit, "script"):
    torch.jit.script = lambda fn: fn
from sam3.model.decoder import TransformerDecoderLayer, TransformerDecoder
from sam3.model.model_misc import DotProductScoring, MLP, inverse_sigmoid
from sam3.model.maskformer_segmentation import UniversalSegmentationHead, PixelDecoder
from sam3.model.position_encoding import PositionEmbeddingSine

torch.set_num_threads(4)
torch.set_grad_enabled(False)
w = {
    k.removeprefix("detector."): v
    for k, v in torch.load(
        checkpoint, weights_only=True, map_location="cpu", mmap=True
    ).items()
    if k.startswith("detector.")
}


def load(m, p):
    m.load_state_dict(
        {k[len(p) + 1 :]: v for k, v in w.items() if k.startswith(p + ".")}
    )
    return m.eval()


def dump(name, t):
    t.contiguous().numpy().tofile(out / (name + ".bin"))
    print(name, tuple(t.shape), t.norm().item(), flush=True)


def attn():
    return nn.MultiheadAttention(256, 8)


def layer(geo):
    return TransformerEncoderLayer(
        "relu", attn(), 256, 2048, 0.0, not geo, geo, False, True, attn()
    )


text = load(
    TextTransformer(
        context_length=32,
        vocab_size=49408,
        width=1024,
        heads=16,
        layers=24,
        output_tokens=True,
    ),
    "backbone.language_backbone.encoder",
)
resize = load(nn.Linear(1024, 256), "backbone.language_backbone.resizer")
dec = load(
    TransformerDecoder(
        layer=TransformerDecoderLayer("relu", 256, 2048, 0.0, attn(), 8, True),
        num_layers=6,
        num_queries=200,
        return_intermediate=True,
        box_refine=True,
        dac=True,
        boxRPB="log",
        d_model=256,
        frozen=False,
        interaction_layer=None,
        presence_token=True,
    ),
    "transformer.decoder",
)
score = load(
    DotProductScoring(
        256, 256, MLP(256, 2048, 256, 2, residual=True, out_norm=nn.LayerNorm(256))
    ),
    "dot_prod_scoring",
)
seg = load(
    UniversalSegmentationHead(
        hidden_dim=256,
        upsampling_stages=3,
        aux_masks=False,
        presence_head=False,
        dot_product_scorer=None,
        act_ckpt=False,
        cross_attend_prompt=attn(),
        pixel_decoder=PixelDecoder(
            num_upsampling_stages=3, interpolation_mode="nearest", hidden_dim=256
        ),
    ),
    "segmentation_head",
)
_, t = text(torch.tensor([[49406, 736, 7117, 49407]]))
t = resize(t).transpose(0, 1)
dump("text", t)
x = torch.from_numpy(np.fromfile(out / "trunk.bin", "<f4")).reshape(1, 72, 72, 1024)


def neck(i):
    z = x.permute(0, 3, 1, 2)

    def c(z, name, op=F.conv2d, **args):
        p = f"backbone.vision_backbone.convs.{i}." + name
        return op(z, w[p + ".weight"], w[p + ".bias"], **args)

    if i == 0:
        z = c(
            F.gelu(c(z, "dconv_2x2_0", F.conv_transpose2d, stride=2)),
            "dconv_2x2_1",
            F.conv_transpose2d,
            stride=2,
        )
    if i == 1:
        z = c(z, "dconv_2x2", F.conv_transpose2d, stride=2)
    return c(c(z, "conv_1x1"), "conv_3x3", padding=1)


feats = [neck(i) for i in range(3)]
pos = PositionEmbeddingSine(256, normalize=True)(feats[-1]).flatten(2).permute(2, 0, 1)
im = feats[-1].flatten(2).permute(2, 0, 1)
g = load(nn.LayerNorm(256), "geometry_encoder.norm")(
    load(nn.Linear(256, 256), "geometry_encoder.final_proj")(
        w["geometry_encoder.cls_embed.weight"][None]
    )
)
for i in range(3):
    g = load(layer(True), f"geometry_encoder.encode.{i}")(tgt=g, memory=im, pos=pos)
g = load(nn.LayerNorm(256), "geometry_encoder.encode_norm")(g)
p = torch.cat([t, g])
mask = torch.zeros(1, len(p), dtype=torch.bool)
for i in range(6):
    im = load(layer(False), f"transformer.encoder.layers.{i}")(
        tgt=im, memory=p, query_pos=pos
    )
dump("memory", im)
hs, refs, pres, _ = dec(
    tgt=dec.query_embed.weight[:, None],
    memory=im,
    pos=pos,
    spatial_shapes=torch.tensor([[72, 72]]),
    valid_ratios=torch.ones(1, 1, 2),
    memory_text=p,
    text_attention_mask=mask,
    apply_dac=False,
)
hs = hs.transpose(1, 2)
scores = score(hs, p, mask)[-1].flatten().sigmoid() * pres[-1].sigmoid().flatten()
dump("scores", scores)
print(scores.topk(4))
m = seg(feats, hs, torch.tensor([0]), im, p, mask)["pred_masks"]
dump("best", m[0, scores.argmax()])

# Independently sample one negative point and a positive box. The 36-pixel
# region needs ceil(36/7) samples per bin with torchvision's adaptive ROIAlign.
geo = "geometry_encoder."
features = load(nn.LayerNorm(256), geo + "img_pre_norm")(
    feats[-1].permute(0, 2, 3, 1)
).permute(0, 3, 1, 2)
coords = torch.tensor([[0.875, 0.125]])
box = torch.tensor([[0.5, 0.5, 0.5, 0.5]])
point_sample = F.grid_sample(
    features, (coords * 2 - 1).view(1, 1, 1, 2), align_corners=False
).flatten(1)
ticks = (18 + (torch.arange(42) + 0.5) * 36 / 42 + 0.5) / 36 - 1
yy, xx = torch.meshgrid(ticks, ticks, indexing="ij")
samples = F.grid_sample(features, torch.stack([xx, yy], -1)[None], align_corners=False)
pooled = F.avg_pool2d(samples, 6)
posenc = PositionEmbeddingSine(256, normalize=True)
p_pos = torch.cat(posenc._encode_xy(*coords.unbind(1)), dim=1)
b_pos = posenc.encode_boxes(*box.unbind(1))


def encode(kind, x, pos, pooled, label):
    p = geo + kind + "_"
    direct = load(nn.Linear(x.shape[1], 256), p + "direct_project")(x)
    pooling = nn.Linear(256, 256) if kind == "points" else nn.Conv2d(256, 256, 7)
    region = load(pooling, p + "pool_project")(pooled).flatten(1)
    position = load(nn.Linear(pos.shape[1], 256), p + "pos_enc_project")(pos)
    return direct + region + position + w[geo + "label_embed.weight"][label]


dump(
    "examples",
    torch.cat(
        [
            encode("points", coords, p_pos, point_sample, 0),
            encode("boxes", box, b_pos, pooled, 1),
            w[geo + "cls_embed.weight"],
        ]
    ),
)
