"""CPU parity fixture. Arguments: Meta source checkout, official checkpoint, output directory."""

import sys
from pathlib import Path
import types
import torch
import torch.nn.functional as F

root, checkpoint, out = map(Path, sys.argv[1:])
# Load the upstream interactive modules without importing the CUDA video runner.
sam = types.ModuleType("sam3")
sam.__path__ = [str(root / "sam3")]
sys.modules["sam3"] = sam
from sam3.sam import MaskDecoder, PromptEncoder, TwoWayTransformer

torch.set_num_threads(4)
torch.set_grad_enabled(False)
w = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
vision = "detector.backbone.vision_backbone."
trunk = vision + "trunk."
tracker = "tracker.model."
dec = tracker + "interactive_sam_mask_decoder."


def load(module, prefix):
    module.load_state_dict(
        {k[len(prefix) :]: v for k, v in w.items() if k.startswith(prefix)}
    )
    return module.eval()


prompt = load(
    PromptEncoder(256, (72, 72), (1008, 1008), 16),
    tracker + "interactive_sam_prompt_encoder.",
)
decoder = load(
    MaskDecoder(
        dynamic_multimask_via_stability=True,
        transformer_dim=256,
        transformer=TwoWayTransformer(2, 256, 8, 2048),
        use_high_res_features=True,
        pred_obj_scores=True,
        pred_obj_scores_mlp=True,
    ),
    dec,
)
out.mkdir(exist_ok=True, parents=True)
y, x = torch.meshgrid(torch.arange(1008), torch.arange(1008), indexing="ij")
rgb = torch.zeros(1008, 1008, 3, dtype=torch.uint8) + 48
rgb[(x - 480) ** 2 + (y - 500) ** 2 < 270**2] = torch.tensor(
    [226, 70, 33], dtype=torch.uint8
)
rgb[100:300, 800:950] = 210
(out / "input.ppm").write_bytes(b"P6\n1008 1008\n255\n" + rgb.numpy().tobytes())
x = F.conv2d(
    (rgb.permute(2, 0, 1)[None].float() / 127.5 - 1),
    w[trunk + "patch_embed.proj.weight"],
    stride=14,
).permute(0, 2, 3, 1)
x = x + w[trunk + "pos_embed"][:, 1:].reshape(1, 24, 24, 1024).repeat(1, 3, 3, 1)


def norm(x, p):
    return F.layer_norm(x, (1024,), w[p + ".weight"], w[p + ".bias"])


def linear(x, p):
    return F.linear(x, w[p + ".weight"], w[p + ".bias"])


x = norm(x, trunk + "ln_pre")
for i in range(32):
    p = trunk + f"blocks.{i}."
    side = 72 if i % 8 == 7 else 24
    b = 72 // side
    h = (
        norm(x, p + "norm1")
        .reshape(b, side, b, side, 1024)
        .transpose(1, 2)
        .reshape(b * b, side * side, 1024)
    )
    q, k, v = (
        linear(h, p + "attn.qkv").reshape(b * b, -1, 3, 16, 64).permute(2, 0, 3, 1, 4)
    )

    def rotate(t):
        return torch.view_as_real(
            torch.view_as_complex(t.reshape(*t.shape[:-1], 32, 2))
            * w[p + "attn.freqs_cis"]
        ).flatten(-2)

    a = (
        F.scaled_dot_product_attention(rotate(q), rotate(k), v)
        .transpose(1, 2)
        .reshape(b, b, side, side, 1024)
    )
    x = x + linear(a.transpose(1, 2).reshape_as(x), p + "attn.proj")
    x = x + linear(F.gelu(linear(norm(x, p + "norm2"), p + "mlp.fc1")), p + "mlp.fc2")
    print(i, x.norm().item(), flush=True)
x.numpy().tofile(out / "trunk.bin")


def neck(i):
    z = x.permute(0, 3, 1, 2)

    def conv(z, name, op=F.conv2d, **args):
        p = vision + f"interactive_convs.{i}." + name
        return op(z, w[p + ".weight"], w[p + ".bias"], **args)

    if i == 0:
        z = conv(
            F.gelu(conv(z, "dconv_2x2_0", F.conv_transpose2d, stride=2)),
            "dconv_2x2_1",
            F.conv_transpose2d,
            stride=2,
        )
    if i == 1:
        z = conv(z, "dconv_2x2", F.conv_transpose2d, stride=2)
    return conv(conv(z, "conv_1x1"), "conv_3x3", padding=1)


hi = [decoder.conv_s0(neck(0)), decoder.conv_s1(neck(1))]
im = neck(2) + w[tracker + "interactivity_no_mem_embed"].reshape(1, 256, 1, 1)
s, d = prompt((torch.tensor([[[480.0, 500.0]]]), torch.tensor([[1]])), None, None)
m, iou, _, obj = decoder.predict_masks(im, prompt.get_dense_pe(), s, d, False, hi)
print(iou, obj)
m.numpy().tofile(out / "masks.bin")
s, d = prompt(
    (torch.tensor([[[855.0, 180.0], [480.0, 500.0]]]), torch.tensor([[1, 0]])),
    None,
    None,
)
m, iou, _, obj = decoder.predict_masks(im, prompt.get_dense_pe(), s, d, False, hi)
print(iou, obj)
m.numpy().tofile(out / "second.bin")
# Verify the actual single-output stability fallback independently of raw candidates.
selected, _, _, _ = decoder(im, prompt.get_dense_pe(), s, d, False, False, hi)
selected.numpy().tofile(out / "selected.bin")
print("selected", (m == selected).flatten(2).all(-1).nonzero().tolist())
