"""One conditioning frame followed by the same frame. Run check.py first."""

import sys, types
from pathlib import Path
import torch, numpy as np
from torch import nn
import torch.nn.functional as F

root, checkpoint, out = map(Path, sys.argv[1:])
sam = types.ModuleType("sam3")
sam.__path__ = [str(root / "sam3")]
sys.modules["sam3"] = sam
# ROI interaction layers are disabled for text-only detection.
roi = types.ModuleType("torchvision.ops.roi_align")
roi.RoIAlign = None
sys.modules[roi.__name__] = roi
if not hasattr(torch.jit, "script"):
    torch.jit.script = lambda fn: fn
from sam3.model.decoder import (
    SimpleRoPEAttention,
    DecoupledTransformerDecoderLayerv2,
    TransformerEncoderDecoupledCrossAttention,
)
from sam3.model.position_encoding import PositionEmbeddingSine
from sam3.model.multiplex_mask_decoder import MultiplexMaskDecoder
from sam3.sam import MaskDecoder, PromptEncoder, TwoWayTransformer
from sam3.sam.prompt_encoder import PositionEmbeddingRandom

# The reference fuser has stochastic depth disabled.
layers = types.ModuleType("timm.layers")
layers.DropPath = None
sys.modules[layers.__name__] = layers
from sam3.model.memory import (
    SimpleMaskEncoder,
    SimpleMaskDownSampler,
    CXBlock,
    SimpleFuser,
)

torch.set_num_threads(4)
torch.set_grad_enabled(False)
w = torch.load(checkpoint, weights_only=True, map_location="cpu", mmap=True)


def load(m, p):
    p = "tracker.model." + p + "."
    m.load_state_dict({k[len(p) :]: v for k, v in w.items() if k.startswith(p)})
    return m.eval()


def dump(name, v):
    v.contiguous().numpy().tofile(out / (name + ".bin"))
    print(name, v.shape, v.norm().item(), flush=True)


def seq(v):
    return v.flatten(2).permute(2, 0, 1)


x = torch.from_numpy(np.fromfile(out / "trunk.bin", "<f4")).reshape(1, 72, 72, 1024)


def neck(i, branch="propagation_convs"):
    z = x.permute(0, 3, 1, 2)

    def c(z, name, op=F.conv2d, **args):
        p = f"detector.backbone.vision_backbone.{branch}.{i}." + name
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


im = neck(2)
mask = torch.from_numpy(np.fromfile(out / "masks.bin", "<f4")).reshape(1, 4, 288, 288)[
    :, 2:3
]
mask = (F.interpolate(mask, 1008, mode="bilinear", align_corners=False) > 0).float()
packed = torch.zeros(1, 32, 1008, 1008)
packed[:, 0] = mask * 2 - 1
packed[:, 16] = 1
pe = PositionEmbeddingSine(256, normalize=True)
mem = load(
    SimpleMaskEncoder(
        out_dim=256,
        position_encoding=pe,
        mask_downsampler=SimpleMaskDownSampler(
            kernel_size=3,
            stride=2,
            padding=1,
            interpol_size=[1152, 1152],
            multiplex_count=16,
            starting_out_chan=4,
            input_channel_multiplier=2,
        ),
        fuser=SimpleFuser(
            layer=CXBlock(
                dim=256,
                kernel_size=7,
                padding=3,
                layer_scale_init_value=1e-6,
                use_dwconv=True,
            ),
            num_layers=2,
        ),
    ),
    "maskmem_backbone",
)
memory = seq(mem(im, packed, skip_mask_sigmoid=True)["vision_features"]) + w[
    "tracker.model.no_obj_embed_spatial"
][1:].sum(0)
dump("spatial", memory)
prompt = load(
    PromptEncoder(256, (72, 72), (1008, 1008), 16), "interactive_sam_prompt_encoder"
)
dec = load(
    MaskDecoder(
        transformer_dim=256,
        transformer=TwoWayTransformer(2, 256, 8, 2048),
        use_high_res_features=True,
        pred_obj_scores=True,
        pred_obj_scores_mlp=True,
    ),
    "interactive_sam_mask_decoder",
)
low = load(nn.Conv2d(1, 1, 4, stride=4), "interactive_mask_downsample")(mask)
s, d = prompt(
    (torch.zeros(1, 1, 2), -torch.ones(1, 1, dtype=torch.int32)),
    None,
    F.interpolate(low, 288, mode="bilinear", align_corners=False),
)
image = neck(2, "interactive_convs") + w[
    "tracker.model.interactivity_no_mem_embed"
].view(1, 256, 1, 1)
_, _, tokens, _ = dec.predict_masks(
    image,
    prompt.get_dense_pe(),
    s,
    d,
    False,
    [
        dec.conv_s0(neck(0, "interactive_convs")),
        dec.conv_s1(neck(1, "interactive_convs")),
    ],
)
ptr = tokens[:, 0]
for i in range(3):
    ptr = load(nn.Linear(256, 256), f"interactive_obj_ptr_proj.layers.{i}")(ptr)
    if i < 2:
        ptr = F.relu(ptr)
ptr = F.pad(ptr, (0, 0, 0, 15))[:, None]
dump("pointers", ptr)
freq = 10000 ** (torch.arange(128) // 2 / 64)
time = load(nn.Linear(256, 256), "obj_ptr_tpos_proj")(
    torch.cat([(1 / freq).sin(), (1 / freq).cos()])
)


def rope(repeat):
    return SimpleRoPEAttention(
        d_model=256,
        num_heads=8,
        dropout_p=0.1,
        rope_theta=10000.0,
        feat_sizes=[72, 72],
        rope_k_repeat=repeat,
    )


layer = DecoupledTransformerDecoderLayerv2(
    activation="gelu",
    d_model=256,
    num_heads=8,
    dropout=0.1,
    dim_feedforward=2048,
    pos_enc_at_attn=False,
    pre_norm=True,
    pos_enc_at_cross_attn_keys=True,
    pos_enc_at_cross_attn_queries=False,
    self_attention_rope=rope(False),
    cross_attention_rope=rope(True),
)
encoder = load(
    TransformerEncoderDecoupledCrossAttention(
        d_model=256,
        frozen=False,
        pos_enc_at_input=True,
        use_image_in_output=False,
        layer=layer,
        num_layers=4,
        use_act_checkpoint=False,
        batch_first=True,
    ),
    "transformer.encoder",
)
pos = seq(pe(im))
mp = pos + w["tracker.model.maskmem_tpos_enc"][5]
z = encoder(
    image=seq(im),
    src=seq(im),
    memory_image=seq(im),
    memory=torch.cat([memory, ptr]),
    src_pos=pos,
    memory_image_pos=mp,
    memory_pos=torch.cat([mp, time.expand(16, 1, 256)]),
    num_obj_ptr_tokens=16,
)["memory"]
dump("observed", z)
head = load(
    MultiplexMaskDecoder(
        transformer_dim=256,
        transformer=TwoWayTransformer(2, 256, 8, 2048),
        multiplex_count=16,
        use_high_res_features=True,
        pred_obj_scores=True,
        pred_obj_scores_mlp=True,
        use_multimask_token_for_obj_ptr=True,
        multimask_outputs_only=True,
    ),
    "sam_mask_decoder",
)
valid = torch.cat(
    [
        w["tracker.model.output_valid_embed"][:1],
        w["tracker.model.output_invalid_embed"][1:],
    ]
)
res = head.predict_masks(
    image_embeddings=z.permute(1, 2, 0).reshape_as(im),
    image_pe=load(PositionEmbeddingRandom(128), "image_pe_layer")((72, 72))[None],
    high_res_features=[head.conv_s0(neck(0)), head.conv_s1(neck(1))],
    extra_per_object_embeddings=valid[None],
)
dump("propagated", res["masks"][0, 0, res["iou_pred"][0, 0].argmax()])
