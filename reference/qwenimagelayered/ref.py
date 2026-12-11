"""reference/qwenimagelayered/ref.py: Qwen-Image-Layered on the CPU through diffusers' own modules (QwenImageLayeredPipeline's
transformer / VAE / scheduler / pipeline helpers from diffusers main, transformers' Qwen2_5_VLForConditionalGeneration),
dumping every stage the engine is checked against.

    python ref.py mkimg --out DIR --size 256                   a synthetic RGBA test scene (input.png, no photo, no character)
    python ref.py te    --cfg MODEL_DIR --prompt TEXT --out DIR [--name embeds]   text encoder: tokens, embeds [S, 3584]
    python ref.py vae   --cfg MODEL_DIR --image PNG --size 256 --out DIR           VAE: RGBA -> latents (mean, normalized) -> RGBA
    python ref.py caption --cfg MODEL_DIR --image PNG --res 640 --out DIR [--max-new 24] [--lang en|cn]
                        the pipeline's automatic caption (get_image_caption): vision tokens, first logits, greedy tokens
    python ref.py run   --cfg MODEL_DIR --image PNG --size 256 --layers 2 --steps 2 --seed 7 --out DIR [--cfg-scale 4]
                        the pipeline's denoising loop with embeds from DIR (te --name embeds / neg_embeds): noise, image latents,
                        sigmas, block 0's output, every step's cond / uncond / combined prediction and latents, the decoded layers

MODEL_DIR is the layout nextsycl pulls (diffusion_models/qwen-image-layered-Q8_0.gguf, text_encoder/, vae/, processor/,
transformer-config.json, scheduler_config.json). The transformer is the SAME Q8_0 GGUF the engine reads: its matrices stay
int8 + scale (BF16 ones bf16) and are expanded to float32 a layer at a time, so the weights are exact and the activations
float32 - a difference from the engine is the engine's, not the reference's rounding. Text encoder and VAE: bf16 files read as float32.
"""
import argparse, json, math, os, sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_grad_enabled(False)
TEMPLATE = ("<|im_start|>system\nDescribe the image by detailing the color, shape, size, texture, quantity, text, spatial relationships "
            "of the objects and background:<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n")
DROP = 34


def save(out, name, a):
    os.makedirs(out, exist_ok=True)
    np.save(os.path.join(out, name + ".npy"), a.detach().float().cpu().numpy() if torch.is_tensor(a) else np.asarray(a))


def mkimg(size):
    """A made-up scene: a sky-to-ground gradient, a disc, a translucent rectangle, a stripe pattern; alpha < 1 at the corners"""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / size
    img = np.zeros((size, size, 4), np.float32)
    img[..., 0] = 0.3 + 0.4 * (1 - yy); img[..., 1] = 0.5 + 0.3 * (1 - yy); img[..., 2] = 0.9 - 0.5 * yy; img[..., 3] = 1
    d = (xx - 0.35) ** 2 + (yy - 0.4) ** 2 < 0.04
    img[d] = [0.9, 0.2, 0.15, 1]
    r = (xx > 0.55) & (xx < 0.9) & (yy > 0.5) & (yy < 0.85)
    img[r] = img[r] * 0.4 + np.array([0.1, 0.6, 0.2, 1]) * 0.6
    st = (((xx * 12).astype(int) % 2) == 0) & (yy > 0.85)
    img[st] = [0.95, 0.9, 0.2, 1]
    img[..., 3] *= np.clip(1.6 - 1.2 * np.sqrt((xx - 0.5) ** 2 + (yy - 0.5) ** 2) * 1.2, 0, 1)
    return (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)


class QLin(nn.Module):
    """A linear whose weight stays as stored (Q8_0 blocks: f16 scale + 32 int8; or bf16) and is expanded to float32 per call"""
    def __init__(self, raw, ty, n, k, bias):
        super().__init__()
        self.raw, self.ty, self.n, self.k = raw, ty, n, k
        self.bias = bias
    def weight(self):
        if self.ty == "Q8_0":
            b = self.raw.view(self.n, self.k // 32, 34)
            s = b[..., :2].contiguous().view(torch.float16).float()
            q = b[..., 2:].contiguous().view(torch.int8).float()
            return (q * s).reshape(self.n, self.k)
        return self.raw.float()
    def forward(self, x):
        return F.linear(x, self.weight(), self.bias)


def load_dit(cfg):
    from gguf import GGUFReader
    from diffusers import QwenImageTransformer2DModel
    r = GGUFReader(os.path.join(cfg, "diffusion_models", "qwen-image-layered-Q8_0.gguf"))
    T = {t.name: t for t in r.tensors}
    with torch.device("meta"):
        m = QwenImageTransformer2DModel.from_config(json.load(open(os.path.join(cfg, "transformer-config.json"))))
    def tens(name, dtype=torch.float32):
        t = T[name]; ty = t.tensor_type.name
        d = torch.from_numpy(np.array(t.data))
        if ty == "F32": return d.float().reshape([int(x) for x in reversed(t.shape)]).to(dtype)
        if ty == "BF16": return d.view(torch.bfloat16).reshape([int(x) for x in reversed(t.shape)]).to(dtype)
        raise ValueError(ty)
    for name, mod in list(m.named_modules()):
        for cn, child in list(mod.named_children()):
            full = f"{name}.{cn}" if name else cn
            if isinstance(child, nn.Linear):
                t = T[full + ".weight"]; ty = t.tensor_type.name
                n, k = child.out_features, child.in_features
                raw = torch.from_numpy(np.array(t.data))
                if ty == "BF16": raw = raw.view(torch.bfloat16).reshape(n, k)
                else: raw = raw.reshape(n, -1)
                setattr(mod, cn, QLin(raw, ty, n, k, tens(full + ".bias")))
    for name, p in list(m.named_parameters()) + list(m.named_buffers()):
        pass
    sd = {}
    for name, p in m.named_parameters():
        if p.device.type == "meta": sd[name] = tens(name)
    m.load_state_dict(sd, strict=False, assign=True)
    left = [n for n, p in m.named_parameters() if p.device.type == "meta"]
    assert not left, left[:5]
    m.pos_embed = type(m.pos_embed)(theta=10000, axes_dim=[16, 56, 56], scale_rope=True)  # plain tensors, made on the meta device above
    return m.eval()


def tokenizer(cfg):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(os.path.join(cfg, "processor"))


def load_te(cfg):
    from transformers import Qwen2_5_VLForConditionalGeneration
    return Qwen2_5_VLForConditionalGeneration.from_pretrained(os.path.join(cfg, "text_encoder"), dtype=torch.float32, use_kernels=False).eval()


def stage_te(a):
    tok, te = tokenizer(a.cfg), load_te(a.cfg)
    ids = tok([TEMPLATE.format(a.prompt)], return_tensors="pt")
    hs = te(input_ids=ids.input_ids, attention_mask=ids.attention_mask, output_hidden_states=True).hidden_states[-1][0]
    save(a.out, a.name, hs[DROP:])
    json.dump({"prompt": a.prompt, "ids": ids.input_ids[0].tolist()}, open(os.path.join(a.out, a.name + "-tokens.json"), "w"))
    print(a.name, tuple(hs[DROP:].shape))


def load_vae(cfg):
    from diffusers import AutoencoderKLQwenImage
    return AutoencoderKLQwenImage.from_pretrained(os.path.join(cfg, "vae"), torch_dtype=torch.float32).eval()


def pic(path, size):
    from PIL import Image
    im = Image.open(path).convert("RGBA")
    if im.size != (size, size): im = im.resize((size, size), Image.BICUBIC)
    return im


def stage_vae(a):
    vae = load_vae(a.cfg)
    im = pic(a.image, a.size)
    x = torch.from_numpy(np.asarray(im).astype(np.float32) / 127.5 - 1).permute(2, 0, 1)[None, :, None]  # [1, 4, 1, H, W]
    save(a.out, "vae_in", x[0, :, 0].permute(1, 2, 0))
    z = vae.encode(x).latent_dist.mode()
    mean = torch.tensor(vae.config.latents_mean).view(1, 16, 1, 1, 1); std = torch.tensor(vae.config.latents_std).view(1, 16, 1, 1, 1)
    zn = (z - mean) / std
    save(a.out, "vae_latents", zn[0, :, 0].permute(1, 2, 0))        # [h, w, 16], normalized
    y = vae.decode(z, return_dict=False)[0]                         # decode what the encoder made
    save(a.out, "vae_out", y[0, :, 0].permute(1, 2, 0))             # [H, W, 4] in [-1, 1]
    print("latents", tuple(zn.shape), "out", tuple(y.shape))


def caption_prompt(lang):
    """The pipeline's caption prompt as its source spells it (image_caption_prompt_en / _cn): a triple-quoted string whose
    line breaks are part of it, "\\n" escapes and real newlines both"""
    from diffusers.pipelines.qwenimage.pipeline_qwenimage_layered import QwenImageLayeredPipeline as P
    import inspect, re
    src = inspect.getsource(P.__init__)
    return re.search(r'self.image_caption_prompt_%s = """(.*?)"""' % lang, src, re.S).group(1).replace("\\n", "\n")


class F32Lin(nn.Module):
    """A linear whose bf16 weight stays bf16 in memory and is expanded to float32 per call: exact weights, float32 activations,
    half the memory of a float32 model (the 8B model fits a 36 GB container)"""
    def __init__(self, lin):
        super().__init__()
        self.w = lin.weight.detach()
        self.b = None if lin.bias is None else lin.bias.detach().float()
        self.in_features, self.out_features = lin.in_features, lin.out_features
    def forward(self, x):
        return F.linear(x.float(), self.w.float(), self.b)


def load_te_f32(cfg):
    """Qwen2_5_VLForConditionalGeneration from the bf16 files: matrices kept bf16 and expanded per call (F32Lin), every
    other weight (norms, embeddings, the patch convolution) float32"""
    from transformers import Qwen2_5_VLForConditionalGeneration
    m = Qwen2_5_VLForConditionalGeneration.from_pretrained(os.path.join(cfg, "text_encoder"), dtype=torch.bfloat16, use_kernels=False).eval()
    for name, mod in list(m.named_modules()):
        for cn, child in list(mod.named_children()):
            if isinstance(child, nn.Linear):
                setattr(mod, cn, F32Lin(child))
    for p in m.parameters():
        p.data = p.data.float()
    for b in m.buffers():
        if b.is_floating_point():
            b.data = b.data.float()
    m.config.torch_dtype = torch.float32
    return m


def stage_caption(a):
    """The pipeline's get_image_caption on CPU: the picture resized to the working size as __call__ does (calculate_dimensions,
    VaeImageProcessor.resize: PIL lanczos), the Qwen2-VL processor (its PIL backend - this container has no torchvision -,
    which composites RGBA over white), the caption prompt with <|image_pad|> expanded, greedy generation (generate's
    defaults: no generation_config.json beside the text encoder, eos <|im_end|>). Dumps: caption_input.png (the working-size
    RGBA the engine reads), caption_pixel_values, caption-in.json (ids, grid), caption_vision (the image tokens after the merger,
    row order), caption_logits0 (the first written token's logits), caption-out.json (each step's token, its top 5 and their
    logits, the text)"""
    from PIL import Image
    from transformers import AutoTokenizer
    from transformers.models.qwen2_vl.image_processing_pil_qwen2_vl import Qwen2VLImageProcessorPil
    from transformers.image_transforms import convert_to_rgb
    from diffusers.pipelines.qwenimage.pipeline_qwenimage_layered import calculate_dimensions
    from diffusers.image_processor import VaeImageProcessor
    im = Image.open(a.image).convert("RGBA")
    cw, ch = calculate_dimensions(a.res * a.res, im.size[0] / im.size[1])
    im = VaeImageProcessor(vae_scale_factor=16).resize(im, ch, cw)
    os.makedirs(a.out, exist_ok=True)
    im.save(os.path.join(a.out, "caption_input.png"))
    rgb = convert_to_rgb(im, return_numpy=True)
    pc = json.load(open(os.path.join(a.cfg, "processor", "preprocessor_config.json")))
    ip = Qwen2VLImageProcessorPil(min_pixels=pc["min_pixels"], max_pixels=pc["max_pixels"], image_mean=pc["image_mean"], image_std=pc["image_std"],
                                  patch_size=pc["patch_size"], temporal_patch_size=pc["temporal_patch_size"], merge_size=pc["merge_size"])
    px = ip(images=[rgb], return_tensors="pt")
    pv, grid = px["pixel_values"].float(), px["image_grid_thw"]
    n_img = int(grid.prod()) // 4
    prompt = caption_prompt(a.lang)
    tok = AutoTokenizer.from_pretrained(os.path.join(a.cfg, "processor"))
    pre, post = prompt.split("<|image_pad|>")
    ids = tok(pre, add_special_tokens=False).input_ids + [151655] * n_img + tok(post, add_special_tokens=False).input_ids
    # the processor's own expansion, for the record: the same ids
    full = tok(prompt.replace("<|image_pad|>", "<|image_pad|>" * n_img), add_special_tokens=False).input_ids
    assert full == ids, "split tokenization differs from the processor's"
    save(a.out, "caption_pixel_values", pv)
    json.dump({"ids": ids, "grid": grid.tolist(), "prompt": prompt, "size": [cw, ch]}, open(os.path.join(a.out, "caption-in.json"), "w"))
    print("working size", cw, ch, "grid", grid.tolist(), "image tokens", n_img, "prompt tokens", len(ids), flush=True)
    te = load_te_f32(a.cfg)
    cap = {}
    def hook(m, i, o):
        cap["vis"] = o
    te.model.visual.register_forward_hook(hook)
    input_ids = torch.tensor([ids])
    mask = torch.ones_like(input_ids)
    # the processor's mm_token_type_ids (image 1): without them the model cannot build the 3D positions and falls back to 1D ones
    mm = (input_ids == 151655).int()
    import time
    t0 = time.time()
    out = te(input_ids=input_ids, attention_mask=mask, mm_token_type_ids=mm, pixel_values=pv, image_grid_thw=grid)
    v = cap["vis"]
    cands = [v] if torch.is_tensor(v) else [x for x in (getattr(v, "pooler_output", None), getattr(v, "last_hidden_state", None)) if x is not None]
    cands = [torch.cat(list(x), 0) if isinstance(x, (tuple, list)) else x for x in cands]  # the model splits pooler_output per image in place
    vis = next(x for x in cands if x.shape[-1] == 3584 and x.shape[0] == n_img)
    save(a.out, "caption_vision", vis)
    save(a.out, "caption_logits0", out.logits[0, -1])
    print("prompt pass", round(time.time() - t0, 1), "s; vision", tuple(vis.shape), vis.dtype, flush=True)
    del out
    te.model.rope_deltas = None
    g = te.generate(input_ids=input_ids, attention_mask=mask, mm_token_type_ids=mm, pixel_values=pv, image_grid_thw=grid, max_new_tokens=a.max_new, do_sample=False,
                    temperature=None, top_p=None, top_k=None, repetition_penalty=1.0, return_dict_in_generate=True, output_logits=True)
    new = g.sequences[0][len(ids):]
    steps = []
    for lg in g.logits:
        top = torch.topk(lg[0].float(), 5)
        steps.append({"ids": top.indices.tolist(), "logits": top.values.tolist()})
    text = tok.decode(new, skip_special_tokens=True, clean_up_tokenization_spaces=False).strip()
    json.dump({"tokens": new.tolist(), "steps": steps, "text": text, "seconds": time.time() - t0}, open(os.path.join(a.out, "caption-out.json"), "w"), ensure_ascii=False)
    print(text)


def stage_run(a):
    from diffusers import FlowMatchEulerDiscreteScheduler
    from diffusers.pipelines.qwenimage.pipeline_qwenimage_layered import QwenImageLayeredPipeline as P
    vae = load_vae(a.cfg)
    sched = FlowMatchEulerDiscreteScheduler.from_config(json.load(open(os.path.join(a.cfg, "scheduler_config.json"))))
    pipe = P.__new__(P)  # only its helpers: _pack_latents, _unpack_latents, prepare_latents (they read vae_scale_factor / latent_channels)
    pipe.vae_scale_factor, pipe.latent_channels = 8, 16
    pipe.vae = vae
    from diffusers.image_processor import VaeImageProcessor
    pipe.image_processor = VaeImageProcessor(vae_scale_factor=16)
    size, L = a.size, a.layers
    im = pic(a.image, size)
    image = pipe.image_processor.preprocess(im, size, size).unsqueeze(2)   # [1, 4, 1, H, W] in [-1, 1]
    pe = torch.from_numpy(np.load(os.path.join(a.out, "embeds.npy")))[None]
    ne = torch.from_numpy(np.load(os.path.join(a.out, "neg_embeds.npy")))[None]
    gen = torch.Generator(device="cpu").manual_seed(a.seed)
    latents, image_latents = pipe.prepare_latents(image, 1, 16, size, size, L, torch.float32, torch.device("cpu"), gen)
    save(a.out, "noise_packed", latents[0]); save(a.out, "image_latents_packed", image_latents[0])
    img_shapes = [[*[(1, size // 16, size // 16) for _ in range(L + 1)], (1, size // 16, size // 16)]]
    sigmas = np.linspace(1.0, 0, a.steps + 1)[:-1]
    mu = (image_latents.shape[1] / (256 * 256 / 16 / 16)) ** 0.5
    sched.set_timesteps(a.steps, device="cpu", sigmas=sigmas, mu=mu)
    save(a.out, "sigmas", sched.sigmas); save(a.out, "timesteps", sched.timesteps)
    sched.set_begin_index(0)
    del vae
    dit = load_dit(a.cfg)
    cap = {}
    def hook(m, i, o):  # records block 0's output; returns None (a returned value would replace the output)
        if "b0" not in cap:
            cap["b0"] = (o[0].clone(), o[1].clone())
    dit.transformer_blocks[0].register_forward_hook(hook)
    blk = dit.transformer_blocks[0]
    def put(name):
        def f(m, i, o=None):
            if name not in cap:
                v = o if o is not None else i[0]
                cap[name] = v.detach().clone()
        return f
    def pre(m, args, kwargs):
        if "mod_img" not in cap:
            cap["mod_img"] = kwargs["hidden_states"].detach().clone(); cap["mod_txt"] = kwargs["encoder_hidden_states"].detach().clone()
            fi, ft = kwargs["image_rotary_emb"]
            cap["rope_img"] = torch.view_as_real(fi).detach().clone(); cap["rope_txt"] = torch.view_as_real(ft).detach().clone()
    blk.attn.register_forward_pre_hook(pre, with_kwargs=True)
    for nm, mod in [("q_img", blk.attn.to_q), ("k_img", blk.attn.to_k), ("v_img", blk.attn.to_v), ("q_txt", blk.attn.add_q_proj), ("k_txt", blk.attn.add_k_proj), ("v_txt", blk.attn.add_v_proj),
                    ("nq_img", blk.attn.norm_q), ("nk_img", blk.attn.norm_k)]:
        mod.register_forward_hook(put(nm))
    blk.attn.to_out[0].register_forward_pre_hook(lambda m, i: put("att_img")(m, i))
    blk.attn.to_add_out.register_forward_pre_hook(lambda m, i: put("att_txt")(m, i))
    def ahook(m, i, o):  # attention outputs (image, text), after the output projections
        cap.setdefault("attn", (o[0].clone(), o[1].clone()))
    dit.transformer_blocks[0].attn.register_forward_hook(ahook)
    dit.transformer_blocks[0].img_mlp.register_forward_hook(lambda m, i, o: cap.setdefault("img_mlp", o.clone()))
    dit.transformer_blocks[0].txt_mlp.register_forward_hook(lambda m, i, o: cap.setdefault("txt_mlp", o.clone()))
    is_rgb = torch.tensor([0], dtype=torch.long)
    for i, t in enumerate(sched.timesteps):
        inp = torch.cat([latents, image_latents], dim=1)
        ts = t.expand(1).to(torch.float32)
        cap.clear()
        c = dit(hidden_states=inp, timestep=ts / 1000, encoder_hidden_states=pe, encoder_hidden_states_mask=None, img_shapes=img_shapes, additional_t_cond=is_rgb, return_dict=False)[0][:, :latents.size(1)]
        if i == 0:
            save(a.out, "block0_txt", cap["b0"][0][0]); save(a.out, "block0_img", cap["b0"][1][0])
            save(a.out, "block0_img_attn_out", cap["attn"][0][0]); save(a.out, "block0_txt_attn_out", cap["attn"][1][0])
            save(a.out, "block0_img_mlp_out", cap["img_mlp"][0]); save(a.out, "block0_txt_mlp_out", cap["txt_mlp"][0])
            for k in ["mod_img", "mod_txt", "rope_img", "rope_txt", "q_img", "k_img", "v_img", "q_txt", "k_txt", "v_txt", "nq_img", "nk_img", "att_img", "att_txt"]:
                save(a.out, "block0_" + k, cap[k][0] if cap[k].dim() > 2 and k not in ("rope_img", "rope_txt") else cap[k])
            if os.environ.get("QIL_BLOCK0_ONLY"): print("block 0 dumps done", flush=True); return
        u = dit(hidden_states=inp, timestep=ts / 1000, encoder_hidden_states=ne, encoder_hidden_states_mask=None, img_shapes=img_shapes, additional_t_cond=is_rgb, return_dict=False)[0][:, :latents.size(1)]
        comb = u + a.cfg_scale * (c - u)
        if a.cfg_normalize:
            comb = comb * (torch.norm(c, dim=-1, keepdim=True) / torch.norm(comb, dim=-1, keepdim=True))
        save(a.out, f"pred_cond_{i}", c[0]); save(a.out, f"pred_uncond_{i}", u[0]); save(a.out, f"pred_{i}", comb[0])
        latents = sched.step(comb, t, latents, return_dict=False)[0]
        save(a.out, f"latents_{i}", latents[0])
        print("step", i, "done", flush=True)
    del dit
    vae = load_vae(a.cfg)
    lat = pipe._unpack_latents(latents, size, size, L, 8)
    mean = torch.tensor(vae.config.latents_mean).view(1, 16, 1, 1, 1); std = 1.0 / torch.tensor(vae.config.latents_std).view(1, 16, 1, 1, 1)
    lat = lat / std + mean
    b, c, f, hh, ww = lat.shape
    lat = lat[:, :, 1:].permute(0, 2, 1, 3, 4).reshape(-1, c, 1, hh, ww)
    out = vae.decode(lat, return_dict=False)[0].squeeze(2)   # [L, 4, H, W] in [-1, 1]
    save(a.out, "layers", out.permute(0, 2, 3, 1))
    print("layers", tuple(out.shape))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage"); ap.add_argument("--cfg"); ap.add_argument("--out", required=True)
    ap.add_argument("--prompt", default=""); ap.add_argument("--name", default="embeds")
    ap.add_argument("--image"); ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--layers", type=int, default=2); ap.add_argument("--steps", type=int, default=2); ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--cfg-scale", type=float, default=4.0); ap.add_argument("--cfg-normalize", action="store_true")
    ap.add_argument("--max-new", type=int, default=24)
    ap.add_argument("--res", type=int, default=640); ap.add_argument("--lang", default="en")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.stage == "mkimg":
        from PIL import Image
        Image.fromarray(mkimg(a.size), "RGBA").save(os.path.join(a.out, "input.png"))
    else:
        {"te": stage_te, "vae": stage_vae, "caption": stage_caption, "run": stage_run}[a.stage](a)


if __name__ == "__main__":
    main()
