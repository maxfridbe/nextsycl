#!/usr/bin/env python3
"""RMBG-3.0's reference (offline only: nextsycl itself runs no Python): diffusers' BriaFibo2Pipeline, stage by stage, its
tensors as .npy for `nextsycl image remove-background --model rmbg-3.0 --check DIR`. nextcuda's script, and its run of it
(on two CUDA cards): the dumps are data, the engine is checked against them on an Arc card.

  ref.py OUT PICTURE --dit DIR --comfy DIR --vae DIR --processor DIR --scheduler DIR [--int8] [--seed 0] [--size WxH] [--f32] [--light]

--dit: briaai/RMBG-3.0's transformer/ (bf16). --comfy: briaai/RMBG-3.0-Comfy (the text encoder, the VAE, the int8 files).
--vae, --scheduler: FLUX.2-klein's directories, for their configs alone; --processor: Qwen3-VL-4B's.
--int8: every matrix of the transformer and the encoder as the int8 files have it, its products as ComfyUI's int8_convrot
defines them (inputs rotated by the Hadamard matrix, quantized a row at a time), in float32: what the engine computes.

The transformer's blocks are split over two cards (16 GB of bf16); the encoder, the VAE and the transformer run in turn.
--f32: every product and the stream between the blocks in float32 over the same bf16 weights (the arithmetic's own error
left out: what the engine is checked against; without it the pipeline's own bf16). --light: only the final tensors.
Needs: torch with CUDA, transformers >= 5, diffusers >= 0.42 (PYTHONPATH), torchvision."""
import argparse, gc, json, os, re, time
import numpy as np, torch
from PIL import Image
from safetensors import safe_open
from safetensors.torch import load_file

INSTRUCTION = ("Generate a detailed grayscale alpha matte. Map the opaque foreground to white and the background to black. "
               "Produce soft, anti-aliased grayscale gradients at the edges of the subject to represent fine details and transparency.")
PROMPT = json.dumps({"edit_instruction": INSTRUCTION})

ap = argparse.ArgumentParser()
ap.add_argument("out"); ap.add_argument("picture")
for n in ("dit", "comfy", "vae", "processor", "scheduler"):
    ap.add_argument("--" + n, required=True)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--size")
ap.add_argument("--steps", type=int, default=4)
ap.add_argument("--f32", action="store_true")
ap.add_argument("--int8", action="store_true")
ap.add_argument("--light", action="store_true")
a = ap.parse_args()
a.f32 |= a.int8
os.makedirs(a.out, exist_ok=True)


def save(name, t, always=False):
    if a.light and not always:
        return
    t = t.detach().float().cpu().numpy() if torch.is_tensor(t) else np.asarray(t)
    np.save(os.path.join(a.out, name + ".npy"), t.astype(np.int32 if t.dtype.kind in "iu" else np.float32))


from diffusers import AutoencoderKLFlux2, BriaFibo2Pipeline, FlowMatchEulerDiscreteScheduler
from diffusers.models.transformers.transformer_bria_fibo2 import BriaFibo2Transformer2DModel
from diffusers.pipelines.bria_fibo2.image_processor import BriaFibo2ImageProcessor
from transformers import Qwen3VLForConditionalGeneration, Qwen3VLProcessor

torch.set_grad_enabled(False)
BF = torch.bfloat16


def f32_linears(m):
    """Every linear's product in float32 over its bf16 weight, everything else (norms, gates, the timestep's embedder) in
    float32 itself: the stream stays float32"""
    for s in m.modules():
        if not isinstance(s, torch.nn.Linear):
            for q in s.parameters(recurse=False):
                q.data = q.data.float()
        if type(s).__name__ == "TimestepEmbedder":
            s.float()
    def fwd(self, x):
        return torch.nn.functional.linear(x.float(), self.weight.float(), None if self.bias is None else self.bias.float())
    for s in m.modules():
        if isinstance(s, torch.nn.Linear):
            s.forward = fwd.__get__(s)


H4 = torch.tensor([[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]], dtype=torch.float32)
H256 = torch.kron(torch.kron(torch.kron(H4, H4), H4), H4) / 16


def rotate(x):
    return (x.unflatten(-1, (-1, 256)) @ H256.to(x.device)).flatten(-2)


def int8_linear(m, w, scale):
    """m's product as int8_convrot's: w int8 [n, k] (k may be padded past m's inputs), a scale a row"""
    dev = m.weight.device
    w, scale = w.to(dev), scale.to(dev).flatten()
    m.weight = torch.nn.Parameter(torch.zeros(1, device=dev, dtype=BF), requires_grad=False)
    def fwd(self, x):
        x = x.float()
        x = rotate(torch.nn.functional.pad(x, (0, w.shape[1] - x.shape[-1])))
        s = x.abs().amax(-1, keepdim=True).clamp_min(127e-30) / 127
        y = torch.round(x / s).clamp(-128, 127) @ w.float().T
        return y * s * scale + (0 if self.bias is None else self.bias.float())
    m.forward = fwd.__get__(m)


def fused(name):
    """Where the int8 file keeps a diffusers linear of the transformer: (its matrix, the rows), None: kept in bf16"""
    D, F, P = 3584, 9536, 9728
    for a_, b_ in ((".attention.to_q", 0), (".attention.to_k", 1), (".attention.to_v", 2)):
        if name.endswith(a_):
            return name[:-5] + ".qkv", slice(b_ * D, (b_ + 1) * D)
    if name.endswith(".attention.to_out.0"):
        return name[:-9] + ".out", slice(None)
    for a_, b_ in ((".to_k", 0), (".to_v", 1)):
        if name.endswith(a_):
            return name[:-5] + ".to_kv", slice(b_ * D, (b_ + 1) * D)
    if name.endswith((".to_q", ".w2")):
        return name, slice(None)
    if name.endswith(".to_out.0"):
        return name[:-2], slice(None)
    if name.endswith(".w1"):
        return name[:-1] + "13", slice(0, F)
    if name.endswith(".w3"):
        return name[:-1] + "13", slice(P, P + F)
    return None


def load_encoder():
    """Qwen3-VL-4B from Bria's repack: its bf16 file, with --int8 the language model's matrices from the int8 one"""
    from transformers import AutoConfig
    from accelerate import init_empty_weights
    cfg = AutoConfig.from_pretrained(a.processor)
    with init_empty_weights(include_buffers=False):
        m = Qwen3VLForConditionalGeneration(cfg)
    sd = {} if a.int8 else load_file(os.path.join(a.comfy, "text_encoders/qwen3vl_4b_bf16.safetensors"))
    if a.int8:
        f = safe_open(os.path.join(a.comfy, "text_encoders/qwen3vl_4b_int8_convrot.safetensors"), "pt")
        q = {k[:-13] for k in f.keys() if k.endswith(".weight_scale")}
        emb = "model.language_model.embed_tokens"
        for k in f.keys():
            if not k.endswith((".weight_scale", ".comfy_quant")) and k.removesuffix(".weight") not in q:
                sd[k] = f.get_tensor(k)
        sd[emb + ".weight"] = rotate(f.get_tensor(emb + ".weight").float() * f.get_tensor(emb + ".weight_scale")).to(BF)
    missing, unexpected = m.load_state_dict(sd, strict=False, assign=True)
    assert not unexpected, unexpected[:5]
    m.tie_weights()
    if a.int8:
        for n, l in m.model.language_model.named_modules(prefix="model.language_model"):
            if n in q and isinstance(l, torch.nn.Linear):
                l.weight = torch.nn.Parameter(torch.zeros(1, device="cuda:0"), requires_grad=False)
    else:
        assert all(k.startswith("lm_head") for k in missing), missing[:5]
    m = m.to("cuda:0").eval()
    if a.f32:
        m.model.visual.float()
        f32_linears(m.model.language_model)
    if a.int8:
        for n, l in m.model.language_model.named_modules(prefix="model.language_model"):
            if n in q and isinstance(l, torch.nn.Linear):
                int8_linear(l, f.get_tensor(n + ".weight"), f.get_tensor(n + ".weight_scale"))
    return m


def vae_names(k):
    """FLUX.2's own tensor names as diffusers'"""
    if k.startswith("bn."):
        return k
    k = re.sub(r"^(en|de)coder\.(post_)?quant_conv", lambda m: (m[2] or "") + "quant_conv", k)
    k = re.sub(r"\.down\.(\d)\.block\.(\d)", r".down_blocks.\1.resnets.\2", k)
    k = re.sub(r"\.up\.(\d)\.block\.(\d)", lambda m: f".up_blocks.{3 - int(m[1])}.resnets.{m[2]}", k)
    k = re.sub(r"\.down\.(\d)\.downsample", r".down_blocks.\1.downsamplers.0", k)
    k = re.sub(r"\.up\.(\d)\.upsample", lambda m: f".up_blocks.{3 - int(m[1])}.upsamplers.0", k)
    k = re.sub(r"\.mid\.block_(\d)", lambda m: f".mid_block.resnets.{int(m[1]) - 1}", k)
    for x, y in ((".mid.attn_1.norm", ".mid_block.attentions.0.group_norm"), (".mid.attn_1.proj_out", ".mid_block.attentions.0.to_out.0"),
                 (".mid.attn_1.", ".mid_block.attentions.0.to_"), ("nin_shortcut", "conv_shortcut"), (".norm_out", ".conv_norm_out")):
        k = k.replace(x, y)
    return k


def load_vae():
    v = AutoencoderKLFlux2.from_config(AutoencoderKLFlux2.load_config(a.vae))
    sd = {vae_names(k): t for k, t in load_file(os.path.join(a.comfy, "vae/flux2-vae.safetensors")).items()}
    want = v.state_dict()
    v.load_state_dict({k: t.reshape(want[k].shape) for k, t in sd.items()}, strict=True)
    return v.to("cuda:0", torch.float32 if a.f32 else BF).eval()


src = Image.open(a.picture).convert("RGB")
ip = BriaFibo2ImageProcessor(vae_scale_factor=16)
w, h = map(int, a.size.split("x")) if a.size else ip.get_image_size(src.width / src.height)
src.save(os.path.join(a.out, "picture.png"))
crops, te_pics = ip.preprocess([src], height=h, width=w)
save("vae_in", crops[0][0]); save("te_pic", np.asarray(te_pics[0], dtype=np.uint8).astype(np.int32))
timing = {"size": [w, h], "picture": list(src.size)}

# --- the encoder
t0 = time.time()
proc = Qwen3VLProcessor.from_pretrained(a.processor)
te = load_encoder()
text = BriaFibo2Pipeline._get_edit_prompt(PROMPT, 1)
open(os.path.join(a.out, "prompt.txt"), "w").write(text)
inp = proc(text=["<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n".format(text)], images=te_pics, return_tensors="pt")
save("ids", inp["input_ids"][0], True); save("patches", inp["pixel_values"]); save("grid", inp["image_grid_thw"][0])
torch.cuda.synchronize(); t1 = time.time()
emb, mask = BriaFibo2Pipeline._get_qwen_prompt_embeds(te, proc, PROMPT, image=te_pics, device="cuda:0")
torch.cuda.synchronize(); timing["te_s"] = time.time() - t1
assert mask.all()
# the twelve layers the six bundles are made of: [layer] = its place in the stack
LAYERS = ((9, 20, 31), (5, 16, 27), (7, 18, 29), (9, 20, 31), (11, 22, 33), (13, 24, 35))
for b, ls in enumerate(LAYERS[1:], 1):
    for i, l in enumerate(ls):
        save(f"te_{l:02d}", emb[0, b, :, i * 2560:(i + 1) * 2560], True)
del te; gc.collect(); torch.cuda.empty_cache()

# --- the VAE's encoder
vae = load_vae()
pipe = BriaFibo2Pipeline.__new__(BriaFibo2Pipeline)
object.__setattr__(pipe, "vae", vae)
t1 = time.time()
ctx = BriaFibo2Pipeline.prepare_image_latents(pipe, crops, 1, "cuda:0", torch.float32)[0]
torch.cuda.synchronize(); timing["vae_encode_s"] = time.time() - t1
save("ctx", ctx[0], True)
vae.to("cpu"); gc.collect(); torch.cuda.empty_cache()

# --- the transformer, half its blocks a card
dm = {"x_embedder": 0, "t_embedder": 0, "noise_refiner": 0, "perceiver": 0, "final_layer": 0}
dm.update({f"layers.{i}": 0 if i < 21 else 1 for i in range(44)})
dit = BriaFibo2Transformer2DModel.from_pretrained(a.dit, torch_dtype=BF, device_map=dm)
if a.f32:
    f32_linears(dit)
if a.int8:
    f = safe_open(os.path.join(a.comfy, "diffusion_models/rmbg3_int8_convrot.safetensors"), "pt")
    worst = (0, "")
    for n, l in dit.named_modules():
        at = fused(n) if isinstance(l, torch.nn.Linear) else None
        if at:
            iw, sc = f.get_slice(at[0] + ".weight")[at[1]], f.get_tensor(at[0] + ".weight_scale")[at[1]]
            # the scheme itself: the int8 rows turned back are the bf16 weights
            back, real = rotate(iw.to(l.weight.device).float() * sc.to(l.weight.device)), l.weight.float()
            worst = max(worst, (((back[:, :real.shape[1]] - real).norm() / real.norm()).item(), n))
            int8_linear(l, iw, sc)
    timing["int8_weights_worst_rel"] = worst
    gc.collect(); torch.cuda.empty_cache()
timing["load_s"] = time.time() - t0
grabs = {}
def grab(name):
    def hook(_m, _i, o):
        if name not in grabs:
            grabs[name] = o.detach().float().cpu()
    return hook
if not a.light:
    dit.noise_refiner[1].register_forward_hook(grab("nr_out"))
    dit.perceiver.register_forward_hook(grab("gist"))
    for i in (0, 5, 6, 14, 30, 43):
        dit.layers[i].register_forward_hook(grab(f"l{i:02d}_out"))
sch = FlowMatchEulerDiscreteScheduler.from_pretrained(a.scheduler)
lat = torch.randn((1, 32, h // 8, w // 8), generator=torch.Generator("cpu").manual_seed(a.seed), dtype=torch.float32).to("cuda:0")
save("lat_0", lat[0], True)
c = sch.config
n_img = (h // 16) * (w // 16)
m = (c.max_shift - c.base_shift) / (c.max_image_seq_len - c.base_image_seq_len)
sch.set_timesteps(device="cuda:0", sigmas=np.linspace(1.0, 1 / a.steps, a.steps), mu=n_img * m + c.base_shift - m * c.base_image_seq_len)
save("sigmas", sch.sigmas, True)
DT = torch.float32 if a.f32 else BF
steps = []
for i, t in enumerate(sch.timesteps):
    t1 = time.time()
    v = dit(hidden_states=lat.to(DT), timestep=t.expand(1) / 1000, encoder_hidden_states=emb.to(DT), context_latents=[ctx.to(DT)], return_dict=False)[0].float()
    torch.cuda.synchronize(); steps.append(time.time() - t1)
    save(f"vel_{i}", v[0])
    lat = sch.step(v, t, lat, return_dict=False)[0]
    save(f"lat_{i + 1}", lat[0])
timing["steps_s"] = steps
for k, v in grabs.items():
    save(k, v[0])
save("lat_final", lat[0], True)
timing["peak_gib"] = [torch.cuda.max_memory_allocated(i) / 2**30 for i in (0, 1)]
del dit; gc.collect(); torch.cuda.empty_cache()

# --- the VAE's decoder and the matte
vae.to("cuda:0")
P, U = BriaFibo2Pipeline._patchify_latents, BriaFibo2Pipeline._unpatchify_latents
mean = vae.bn.running_mean.view(1, -1, 1, 1).float()
std = torch.sqrt(vae.bn.running_var.float() + vae.config.batch_norm_eps).view(1, -1, 1, 1)
t1 = time.time()
rgb = vae.decode(U(P(lat) * std + mean).to(vae.dtype), return_dict=False)[0].float()
torch.cuda.synchronize(); timing["vae_decode_s"] = time.time() - t1
save("rgb", rgb[0], True)
pic = ip.postprocess(rgb, output_type="pil")[0]
pic.save(os.path.join(a.out, "raw.png"))
matte = pic.convert("L").resize(src.size, Image.LANCZOS)
matte.save(os.path.join(a.out, "matte.png"))
json.dump(timing, open(os.path.join(a.out, "timing.json"), "w"), indent=1)
print(json.dumps(timing))
