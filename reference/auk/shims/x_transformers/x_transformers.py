"""The two pieces of x_transformers (lucidrains, MIT, v2.33.1) AuK imports - RotaryEmbedding (no xpos) and
apply_rotary_pos_emb - copied so the reference runs without the package: GPT-J style rotation of the pairs (2i, 2i+1)."""
import torch
from einops import rearrange
from torch import arange, cat, nn, stack


class RotaryEmbedding(nn.Module):
    def __init__(self, dim, base=10000):
        super().__init__()
        inv_freq = 1.0 / (base ** (arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq)

    def forward_from_seq_len(self, seq_len):
        t = arange(seq_len, device=self.inv_freq.device)
        t = rearrange(t, "n -> 1 n")
        freqs = torch.einsum("b i , j -> b i j", t.type_as(self.inv_freq), self.inv_freq)
        freqs = stack((freqs, freqs), dim=-1)
        freqs = rearrange(freqs, "... d r -> ... (d r)")
        return freqs, 1.0


def rotate_half(x):
    x = rearrange(x, "... (d r) -> ... d r", r=2)
    x1, x2 = x.unbind(dim=-1)
    x = stack((-x2, x1), dim=-1)
    return rearrange(x, "... d r -> ... (d r)")


def apply_rotary_pos_emb(t, freqs, scale=1):
    rot_dim, seq_len, orig_dtype = freqs.shape[-1], t.shape[-2], t.dtype
    freqs = freqs[:, -seq_len:, :]
    if t.ndim == 4 and freqs.ndim == 3:
        freqs = rearrange(freqs, "b n d -> b 1 n d")
    t, t_unrotated = t[..., :rot_dim], t[..., rot_dim:]
    cos, sin = freqs.cos() * scale, freqs.sin() * scale
    t = (t * cos) + (rotate_half(t) * sin)
    return cat((t, t_unrotated), dim=-1).type(orig_dtype)
