# MiniMax H3 MoE: blocks 15-34 on a shared expert + 8 routed experts

[← video](../video.md)

**What it is.** Agnes-AI's "E8T1 + shared expert" conversion of MiniMax H3 FL2VA
(huggingface.co/Agnes-AI/Agnes-Video-H3-MoE: `init.json`, `step-60.safetensors`, the reference loader
`deploy/code/shared_moe.py`), built into one int8 ConvRot file per base by Winnougan's ComfyUI-H3-MoE
(github.com/Winnougan/ComfyUI-H3-MoE: `h3_moe_convert.py`, `h3_moe_apply.py`; files at
huggingface.co/Winnougan/MiniMax-H3-MoE-Experts, revision 100a79f2). In blocks 15-34 the dense MLP (14,336 neurons) is
replaced by one always-on shared expert (3,072 neurons) plus one of eight private experts (6,144 each), picked per token
by a learned router: 9,216 neurons a token run instead of 14,336.

In nextsycl it is the H3 engine with an `experts` file (`crates/h3/src/moe.rs`; its kernels in the H3 video silo,
`kernels/video/h3/silo/tla/moe.cpp`) and two model cards, `minimax-h3-moe` and `minimax-h3-ref2va-moe`.

**In short** (hardac1, Arc Pro B70; the measurements below):

| | |
|---|---|
| exact? | yes: every token's expert the reference's (100% of 966 tokens in blocks 15, 25, 34), the router's scores rel 2.4e-7, each MoE block's MLP rel 8e-3 and its update rel 2.9e-2 against the node pack's arithmetic on the CPU - the same as the dense blocks' own error against their reference (2.9e-2) |
| the files | both match our bases: rebuilt from our int8 FL2VA / Ref2VA + init.json + step-60, 99.9996% of the int8 values equal (the rest 1 step off) |
| speed | a step -0.9% to -1.6% from 15k to 73k tokens (bench), a 1344x768 5 s clip's sampling -1.1%, 832x480 5 s even; **+16% a step on a 384x288 clip** (the experts stream over PCIe). The arithmetic allows -5.5% at most at 15k tokens: 20 of 50 blocks, and attention is half a step or more |
| memory | the experts are 16.9 GB for the 4.6 GB of MLP they replace: kept in pinned host memory and streamed, the card holds 2.7 GiB less than dense, the host 15.7 GiB more |
| quality | a different model, not a copy: velocity cosine 0.972 (video) / 0.982 (audio) against dense at the first step; finished latents cosine 0.74-0.82 against the dense clip of the same seed. The clips looked at have no artifacts; the MoE's sound carries a louder broadband bed |
| composes with | stand-in text encoders, frames, references, guides, the ControlNet; not with pi-H3 (refused), nor with a LoRA's fc1 / fc2 on blocks 15-34 (skipped, as ComfyUI does) |

## The mechanism, exactly

Read from the code, not the cards (`h3_moe_apply.py` H3MoEMLP.forward, `shared_moe.py` SharedE8T1MLP.forward,
`h3_moe_convert.py` build_experts, Agnes's modified `deploy/diffsynth/models/minimax_h3_dit.py`):

```text
block b in 15..34, after attention:
  h      = norm2(x) * (1 + scale_m[row]) + shift_m[row]            the dense block's MLP input, unchanged
  e      = argmax_e  normalize(h) . router_b[e]                     router float32 [8, 5376]; top-1 per token
  out    = shared_b(h) + expert_{b,e}(h)                            plain sum: no softmax weight on the expert
  x     += out * gate_m[row]                                        the dense block's gate, unchanged
each expert a SwiGLU MLP like the dense one: fc2(silu(u) * w), [u | w] = fc1(h)
  shared: fc1 [6144, 5376], fc2 [5376, 3072]        expert: fc1 [12288, 5376], fc2 [5376, 6144]
```

- **Router input**: the MLP's own input (after norm2 and the AdaLN scale/shift), as the dense MLP sees it.
- **Top-1 vs weights**: at inference the chosen expert's output is added with weight 1. The softmax over the 8 scores
  only exists in training (a straight-through `1 + p - p.detach()` factor, the balance loss). `normalize` and the
  router's `temperature` scale a token's 8 scores by one positive number, so they never change the argmax: the engine
  scores `h . router` without them.
- **Shared + routed are summed**, then the block's MLP gate applies to the sum.
- **Which blocks**: 15-34 (20 of 50), fixed by Agnes's code (`apply_shared_e8t1` refuses others). Attention, AdaLN and
  every other block are the base model's.
- **The experts are slices of the dense MLP.** `init.json` lists, per block, the 3,072 shared neurons and 8 x 6,144
  private ones. The shared ones never appear in a private expert; the private experts overlap heavily (8 x 6,144 =
  49,152 slots over 11,042-11,211 distinct neurons; in block 15 a private neuron sits in 1 to 8 experts, 4.4 on
  average, and two experts share 3,287-3,972 neurons). 14,114-14,283 of the 14,336 dense neurons are used somewhere; the
  rest are dropped. Expert fc1 rows are `[W1[ids]; W1[14336 + ids]]` (gate rows, then up
  rows - the dense fc1's own halves), fc2 columns `W2[:, ids]`. The step-60 LoRA (rank 64, alpha 64, scale 1) is merged
  into each expert's fc1 and fc2 (`W + B A`), and the result quantized again as the base is (Hadamard groups of 256, a
  scale a row, round to [-127, 127]). So **at run time the experts file alone is the MoE**; `init.json` and step-60 are
  needed only to build or check it.
- **LoRAs**: a request's LoRA on `mlp.fc1` / `mlp.fc2` of blocks 15-34 has no matrix to act on (ComfyUI-H3-MoE skips
  them the same way); its other layers apply. The node pack can bake up to four LoRAs into a new experts file; that is
  a build-time step (`h3_moe_convert.py --extra-lora`), not a runtime one.

## The files: which base, checked

| Experts file (16.86 GB each) | its metadata's `base_file` | our base (card) | rebuilt from our base + init.json + step-60 |
|---|---|---|---|
| `h3_moe_minimax_h3_fl2va_pruned_int8.safetensors` (sha256 0e0744d0...) | minimax_h3_fl2va_pruned_int8_convrot.safetensors | `minimax-h3` (e889202c...) | blocks 15, 25, 34: **99.9996%** of the 842,268,672 int8 values equal, the rest 1 step off; scales rel 1.5e-6; routers = step-60's |
| `h3_moe_minimax-h3_ref2va_pruned_int8_convrot.safetensors` (3675595...) | minimax_h3_ref2va_pruned_int8_convrot.safetensors | `minimax-h3-ref2va` (9255f52b...) | blocks 15, 25, 34: **99.9996%** equal, the rest 1 step; scales rel 1.4e-6 |
| (control) the Ref2VA experts against the FL2VA base | | | block 15: 44.25% equal, up to 12 steps off, scales 5% - the check tells the bases apart |

`reference/h3-moe/ref.py --verify-build` rebuilds a block with `h3_moe_convert.py`'s arithmetic on the CPU (float32)
and compares; the 1-step differences are the converter's float32 sums on a GPU against ours on the CPU landing on the
other side of a rounding boundary. init.json and step-60.safetensors match Agnes-AI's manifest hashes (c31fbb8f...,
be9d41e2...). On hardac1 the four files are in `/var/mnt/4TBSSD/nextsycl-models/minimax-h3-moe/` (`SHA256SUMS` beside
them).

**The community merges** in the same repository (Sulphur3, 10Eros Max, Singularity, TriPRISM, TurboFusion ...) were
not downloaded. Each works only with its own base, which we do not serve. Serving one would need: that base as an
int8 ConvRot denoiser card (its file, its license), the experts file beside it in a card of the same shape as
`minimax-h3-moe`, and `ref.py --verify-build` against that base (the experts file names it in its metadata). No code:
the engine takes any experts file whose shapes fit (`moe.rs` checks each block's matrices, the quantization record and
the router, and warns when the metadata's base is not the denoiser's file).

## License

The experts files are derived works: MiniMax H3's dense MLP neurons (the MiniMax H3 Community License - not licensed in
the EU, the UK, the Republic of Korea or the USA; written authorization above US$20M yearly revenue; "Powered by MiniMax
H3"; its Acceptable Use Policy; outputs may not improve another model) with Agnes-AI's partition, router and LoRA merged
in. The task brief said the Agnes parts are Apache-2.0; Agnes-AI's own model card says otherwise: the repository is
`license: other`, the MiniMax H3 Community License, and only its bundled DiffSynth code snapshot is Apache-2.0 (its
`NOTICE`, `deploy/LICENSE`). Winnougan's card repeats "Apache 2.0" for the Agnes parts; the node pack's code is MIT. The
cards carry the MiniMax H3 Community License for the whole (`license_note`).

## In nextsycl

### The cards: new ones, not an option on the old

`minimax-h3-moe` (the `minimax-h3` card's files plus `experts`: the FL2VA experts file) and `minimax-h3-ref2va-moe`
(the `minimax-h3-ref2va` card's plus the Ref2VA one). Why cards: an experts file is tied to one base file, and a card is
the scheme's way to pair files by role - the pi-H3 adapters are cards for the same reason. An option on the existing
cards would have to carry a file path and could pair the Ref2VA experts with the FL2VA denoiser silently; a card can't.
Every other file is a key reference to the base card's entry (nothing downloaded twice). The engine option `moe=0`
(`H3_MOE=0`) runs a MoE card's base model with its dense MLP - the same files, an A/B without a second registry entry.

### How a block runs

`Blocks::block_split` runs the MoE's MLP (`Experts::mlp`) in place of the dense one for blocks 15-34:

```text
1. scores   the router's scores h . router [S, 8] in float32 (silo: ns_video_h3_silo_moe_logits), read back to the host
2. route    argmax per token (the first highest, as torch.argmax); tokens grouped by expert, in token order; each
            expert's rows padded to a multiple of 128 (PAD: the padding repeats a real token, its results unused) -
            the int8 GEMM sees few row counts, so oneDNN keeps a few primitives instead of one per clip and block
3. gather   one indexed copy of h's rows into expert order (the silo's gather, MPEG-Diffusion's) - into the qkv buffer,
            which attention is done with ([S, 3 x 7168] holds 2 x [S + padding, 5376]); a short sequence gets a buffer
4. shared   the shared expert on every row, in place into h (int8 products, the base's int8 ConvRot kernels)
5. experts  per expert one fc1 / SwiGLU / fc2 on its own contiguous rows (int8 products on the matrix engine)
6. add back h[token] += expert_rows[its row] (silo: ns_video_h3_silo_moe_scatter_add, bfloat16, float32 sum)
```

Without the silo (`NS_SILO=0`, no file) the scores are the shared bfloat16 linear and rows move a run of consecutive
tokens at a time with plain copies - slower, and ~1% of the tokens take another expert (the router's weights in
bfloat16: Parity).

### Memory: the experts stay in host memory

The dense MLP of blocks 15-34 is 4.62 GB of int8; the experts that replace it are 16.86 GB (the shared expert 0.05 GB
and eight private ones 0.79 GB a block). 20.97 GB of base - 4.62 + 16.86 = 33.2 GB: more than a 32 GB card, before a
single activation. So the dense MLP of those blocks is dropped at load and each MoE block's experts (0.79 GiB, laid out
with every matrix and scale 256-byte aligned) sit in pinned host memory; two card slots take turns: while block b runs,
block b+1's experts go up on the copy queue (`Experts::stage`, at the start of each block, after the card has finished
the block that last read that slot). `moe-resident=N` keeps the first N MoE blocks on the card instead.

| Memory (B70, `minimax-h3-moe`) | dense (`moe=0`) | MoE, all streamed (default) | MoE, every block on the card |
|---|---|---|---|
| denoiser weights on the card (the kernels' book after load) | 17.97 GiB | **15.24 GiB** (-4.30 dense MLP + 1.57 two slots) | 15.24 - 1.57 + 15.70 = 29.4 GiB: does not leave room for a clip (the card's cap is 30.39) |
| pinned host memory | 0 | **15.70 GiB** (16.86 GB) | 0 |
| a clip's peak (832x480, 5 s: the book after the clip) | 18.95 GiB | 16.22 GiB | - |
| the files | 20.97 GB | 20.97 + 16.86 GB | |

The experts replace 4.30 GiB of int8 MLP with 15.70 GiB: 3.6x the bytes for 64% of the work a token. Card memory goes
down only because the experts live in host memory and stream - which the dense blocks could do too
(`resident-blocks`).

### What composes

| With | Composes? |
|---|---|
| the stand-in text encoders (`te_key`, `te_donor`, `te_quant`) | yes: they replace the text encoder, which the MoE does not touch |
| first / last frame, references (the Ref2VA card), guide clips, sound keyframes, the ControlNet, embeddings | yes: all of it is rows of the sequence or the text, the same blocks run them |
| a request's LoRAs | their attention, AdaLN and blocks 0-14 / 35-49 parts yes; their `mlp.fc1` / `mlp.fc2` on blocks 15-34 are skipped (no matrix) - bake them into an experts file with the node pack's builder |
| pi-H3 (2 / 4 steps, DWD) | **no**, refused at load: the adapter's rank-64 LoRAs on every block's fc1 / fc2 were distilled on the dense MLP the experts replace. It could be made to run (slice each LoRA's B rows / A columns by init.json's neuron ids, per expert), but neither the distillation nor the router saw that model |
| `resident-blocks` (dense blocks streamed from the file) | no: the MoE blocks must be on the card (refused) |
| MPEG-Diffusion, regen2k, the pixel / latent upscaler | not tried; nothing in them touches the MLP |

## Parity

`reference/h3-moe/ref.py` is the reference, on the CPU (torch 2.15, float32 activations; the int8 products exact in
float64, comfy-kitchen's arithmetic), written from the node pack's H3MoEMLP and ComfyUI's block - read, not imported. It
replays a **trace** of the engine's first denoiser call (`nextsycl video job denoise --dump DUMP --trace FILE
--trace_blocks 15,25,34 --here`: each token's table row, its positions, the timestep embeddings, the stream before every
block and after the last, the stages of blocks 15, 25 and 34, each MoE block's expert per token): teacher-forced, the
reference starts from the engine's own inputs. The input: pi-H3's base-model dump (`/var/mnt/4TBSSD/nsref-pih3/out/
base2.safetensors`: the fox prompt's conditioning, 448x256, 22 frames, 966 tokens, seed 42; the first call at sigma
0.9938), the B70. The same harness on the dense engine (`--opt-moe 0`, the same card) is the control: it shows what the
H3 port's own bfloat16 arithmetic costs, which the MoE should match, not beat.

| Stage (B70, 966 tokens) | MoE engine against the MoE reference | dense engine against the dense reference (control) |
|---|---|---|
| block 15 / 25 / 34: the router's scores `h . router` | rel 2.3e-7 / 2.4e-7 / 2.3e-7 | - |
| the experts chosen | **the same for 100%** of the tokens in all three blocks | - |
| the shared expert | rel 8.4e-3 / 7.4e-3 / 8.0e-3 | - |
| the block's MLP, from the engine's own h2 | rel **8.4e-3 / 7.9e-3 / 8.7e-3** (cosine 0.99996) | rel 7.4e-3 / 7.8e-3 / 8.8e-3 |
| every block teacher-forced (the block's update): blocks 0-14 | rel 2.56e-2 mean, 5.1e-2 worst | the same blocks: identical |
| blocks 15-34 (the MoE blocks) | rel **2.92e-2** mean, 7.9e-2 worst (cosine >= 0.99689) | rel 2.89e-2 mean, 8.4e-2 worst (>= 0.99649) |
| blocks 35-49 | rel 2.05e-2 mean | rel 2.07e-2 mean |
| one full call free-running (50 blocks from the engine's stream before block 0): after block 34 | rel 7.8e-2, cosine 0.99699 | rel 6.1e-2, cosine 0.99821 |
| after block 49 | rel 6.1e-2, **cosine 0.99815** | rel 4.7e-2, cosine 0.99890 |

- **The MoE is applied as the node pack applies it**: the scores to float32 rounding, every token's expert the
  reference's, and each MoE block's MLP and whole update within the same error as the dense blocks' (the bfloat16
  stream and activations against float32: the H3 port's own level - docs/ports/pi-h3.md's base-model control is 6.4e-3
  after block 0 against LakonLab's float32 model, 4.9e-3 here).
- The free run drifts a little more than the dense model's (cosine 0.99815 against 0.99890 after 50 blocks): a top-1
  router is a discontinuity - a token whose two best scores are close can take another expert once the stream has
  moved by the bfloat16 error, and the MoE's output is not continuous across that. No token's choice differed in the
  teacher-forced checks.
- Without the silo (`NS_SILO=0`): the scores on the shared bfloat16 linear (the router's weights rounded to bfloat16)
  are rel 1.6-1.8e-3 off, and that is enough to move **1.0% of the tokens** to another expert (their two best scores
  within 0.03-0.12): the MoE MLP is then rel 2.6e-2 / 4.3e-2 / 6.6e-2 off in blocks 15 / 25 / 34, the call's velocity
  cosine 0.99935 against the silo's. ComfyUI keeps the router in float32 for this reason; the silo's float32 scores are
  the port, the shared-kernel path only a way to run without the silo.

### What the MoE changes (quality against dense)

The same inputs, the MoE against the dense model:

| Where (966 tokens, sigma 0.9938) | MoE against dense |
|---|---|
| block 15 / 25 / 34's MLP output on the same h2 (reference) | cosine 0.954 / 0.933 / 0.900 (rel 0.30 / 0.36 / 0.44) |
| the same, after the block's gate (what goes into the stream) | cosine 0.976 / 0.954 / 0.951 |
| the stream after block 34, both engines from the same input | cosine 0.919 (rel 0.40) |
| the stream after block 49 | cosine 0.976 (rel 0.22) |
| the call's velocity, video / audio (engine against engine) | cosine **0.972 / 0.982** (rel 0.24 / 0.20) |
| the denoised estimate against the dense LakonLab reference (`denoise` job, base2 dump), step 1 / step 2 | MoE 0.961 / 0.941; the dense engine 0.99979 / 0.99795 |

So the MoE is a different model, not a cheaper copy of the dense one: its velocity is 24% away from the dense model's in
relative error at the first step, ~13x the dense engine's own velocity error against the float32 reference (1.9e-2).
That is what 60 steps of router and LoRA training on 128 clips buy back from removing 36% of the MLP: whether it is
*worse* is a question of clips, not of cosines (below).

Routing is far from balanced on real tokens: in this call block 15 sent its 966 tokens as [0, 74, 108, 0, 510, 0, 274, 0]
(four experts unused), block 25 [74, 302, 0, 351, 3, 0, 0, 236], block 34 [169, 0, 338, 158, 74, 150, 0, 77]. Agnes's
card says the same: "near-uniform average Router probabilities but ... no stable expert specialization".

## Speed

### Arithmetic: what the MoE can save at most

Per token (multiply-adds x 2), hidden 5,376, 56 heads of 128:

| Part of a block | FLOPs a token | share of a dense block at 14,952 tokens | at 73,494 tokens |
|---|---|---|---|
| q, k, v (5,376 -> 21,504) | 231.2 M | 19.3% | 8.0% |
| attention (q k^T and p v: 4 x 7,168 x S) | 428.7 M at S = 14,952; 2,107 M at 73,494 | 35.7% | 73.2% |
| attention out (7,168 -> 5,376) | 77.1 M | 6.4% | 2.7% |
| dense MLP (5,376 -> 28,672 -> 14,336 -> 5,376) | 462.4 M | **38.6%** | 16.1% |
| MoE MLP: shared 99.1 M + one expert 198.2 M + router 0.09 M | 297.4 M (**64.3%** of the dense MLP) | 24.8% | 10.3% |

A MoE block costs 13.8% fewer FLOPs than a dense one at 14,952 tokens (5.7% at 73,494); 20 of the 50 blocks are MoE
blocks, so a step at most **5.5% fewer** (2.3% at 73,494) - the most any implementation on any GPU can save, before
the router, the gather and the padding. Attention, which grows with the sequence, is untouched.

### Measured: a step on the B70

`nextsycl video job bench-blocks --tokens N` (made-up tokens, the 50 blocks once, a wait between blocks; then again with
a wait after every stage for the split), the MoE card and the same card with `--opt-moe 0`, hardac1's B70, one run each:

| Tokens (what clip) | dense step | MoE step | a MoE block / a dense block (the same run) | MLP of a MoE block / the dense MLP | card in use |
|---|---|---|---|---|---|
| 14,952 (832x480, 5 s) | 5.55 s | **5.46 s (-1.6%)** | 107.0 / 110.8 ms (-3.4%) | 24.0 / 28.6 ms (-16%) | 18.4 / 21.1 GiB |
| 31,000 | 16.27 s | **16.08 s (-1.2%)** | 315.5 / 325.7 ms (-3.1%) | 50.8 / 60.4 ms (-16%) | 21.6 / 24.3 GiB |
| 73,494 (1344x768, 10 s; MLP in 8,192-row chunks) | 69.94 s | **69.30 s (-0.9%)** | 1,369 / 1,397 ms (-2.0%) | 117.6 / 147.3 ms (-20%) | 25.0 / 27.7 GiB |

Where a MoE block's MLP goes at 14,952 tokens (ms per MoE block, the profile pass): router scores and the read-back
1.75; index lists, gather and the shared expert 8.25; the eight experts 13.0; the rows added back 1.05 - 24.0 against
the dense MLP's 16.3 (fc1) + 12.3 (SwiGLU + fc2) = 28.6. The int8 products run at ~280 TOPS on the dense MLP's
[28,672 x 5,376] matrix (4.6 TFLOP in 16.3 ms), ~180-230 on the experts' smaller ones (the shared expert's fc2 has
K = 3,072, an expert sees ~1,900 rows at 15k tokens, plus up to 127 rows of padding each): 36% fewer FLOPs become 16-20%
less time. Attention takes 51% of a step at 14,952 tokens and 81% at 73,494, which the MoE does not touch.

Real clips (the fox prompt, seed 7, 15 steps, `video job generate --here`, one run each, the B70; the sampling's time
from the job's log, each step's time in brackets):

| Clip | tokens | dense: sampling (a step) | MoE: sampling (a step) | MoE, `moe-resident=8` |
|---|---|---|---|---|
| 384x288, 5 s | 4,518 | 21.1 s (1.40) | 24.6 s (1.62: **+16%**) | 23.0 s (1.52: +9%) |
| 832x480, 5 s | 14,952 | 87.1 s (5.78-5.90) | 87.8 s (5.70; the first 7.46) | - |
| 1344x768, 5 s | 37,818 | 339.7 s (22.65) | 336.0 s (22.40: **-1.1%**) | - |

At 832x480 the steady step is 1.6% faster and the first 1.6 s slower (each expert's new row counts make new oneDNN
primitives, and the first block's experts are copied before it can run), so the clip comes out even. Whole clips (text
encoder, decoders, mp4 included): 119.1 / 112.7 s at 832x480, 376.8 / 372.3 s at 1344x768 - the text encoder's
2.6-12.3 s (read from the file each time here, H3_TE_PIN=0) moves those more than the MoE does.

**Short sequences are slower**: each MoE block's 0.79 GiB of experts crosses PCIe (the B70's link runs Gen5 x8) every
step; at 966 tokens (448x256, 22 frames) a step takes 0.86 s against the dense 0.30 s - the copies, not the products,
set the time. `moe-resident=N` keeps N MoE blocks on the card for such clips (384x288, 5 s: 8 of 20 on the card, 1.52 s
a step against 1.62 all streamed and 1.40 dense; all 20 do not fit beside a clip).

## The clips: MoE against dense, by eye

The fox prompt (`~/src/pih3/prompt1.txt`: a red fox trotting through a snowy pine forest at dawn, the camera tracking
from the side), seed 7, 15 steps, `video job generate --here` on the B70, the `minimax-h3-moe` card with and without
`moe=0`. Frames 0 / 40 / 82 / 123 side by side (MoE left) and 2x crops of the fox in `hardac1:~/src/moe-out/frames/`:
`cmp-832x480-{1..4}.png`, `crop-{moe,dense}-832x480-{1,2}.png` (frames 40, 123), `cmp-1344x768-{1..3}.png` (frames 0,
62, 123), `crop-{moe,dense}-1344x768-62.png`, `cmp-384x288.png` (a 3-row sheet), `spec-832x480.png` (the sound's
spectrogram, MoE above). The clips are `fox-{moe,dense}-{384x288,832x480,1344x768}-5s.mp4` beside them.

- **No artifacts in any MoE frame looked at**: fur, eyes, ears, legs and paws whole; the snow, the trees, the light
  clean; no blocks, banding, smears or colour shifts at 2x. Motion is a fox's walk in all three sizes.
- **A different sample, not a degraded one.** The finished latents against dense, the same seed: video cosine 0.737
  (832x480) / 0.816 (1344x768), audio 0.981 / 0.978 (two runs of the dense model: 0.9988 at 8 steps, docs/ports/pi-h3.md
  - H3 is not bit-reproducible). At 832x480 the MoE's fox turns its head to the camera through most of the clip, where
  the dense fox stays in profile as the prompt asks ("the camera tracks the fox from the side"); at 1344x768 and 384x288
  both keep the profile. The MoE's frames are a little warmer and lower in contrast; the composition and the background
  trees differ as two seeds would.
- **The sound**: the same chirps and footsteps; the MoE's track has a louder broadband bed under them (its spectrogram
  is brighter between the events; both tracks are normalized to -3 dBFS, the MoE's raw peak -35.5 dBFS against -34.3
  at 832x480).

One prompt, one seed, three sizes: enough to say the port runs the model cleanly and that the model is not the dense
one; not enough to rank them. Agnes-AI and Winnougan say the same ("Generation can contain visual or audio artifacts";
"Some merges show visible artifacts").

## Serving: the studio, the door, host memory

**Engine names.** The studio and `video.generate` name the two cards `MOE` (`minimax-h3-moe`) and `REF2VA-MOE`
(`minimax-h3-ref2va-moe`). `quant_of` reads them by their whole id: their last part, `moe`, is no denoiser form (before
this both read as `INT8`). `MOE` takes what `INT8` takes (the ControlNet too); its reference pictures and clips go to
`REF2VA-MOE`, as `INT8`'s go to `REF2VA`, and `REF2VA-MOE` takes what `REF2VA` takes. The door's `clip_model` finds each
by its exact name, and a plain `REF2VA`, `INT8` or a clip without an engine never lands on a MoE card
(glue/serve/src/home/backplane.rs, glue/serve/src/video/studio/queue.rs; tests `the_moe_cards_have_their_own_engines`,
`a_clip_row_names_its_engine`). The daemon's worker loads a card by its registry id with all its files, so the experts
come with it; `nextsycl video mounts` and the daemon's container take every file of an entry (the experts folder
included): nothing to add there. `models pull minimax-h3-moe` registers from the files in place (the experts under
`<models>/minimax-h3-moe/`). To serve: pull both cards, add them to `NS_VIDEO_ENGINES` (or enable them); the daemon is
made again when idle (its mounts).

**Host memory, measured on hardac1** (2026-12-01; `video job generate` 384x288 2 s with the text encoder pinned as
production pins it, MemAvailable sampled every second, the box otherwise idle):

| | MemAvailable |
|---|---|
| the box idle | 57.1-57.4 GiB available (61.4 GiB total) |
| a dense H3 worker (`moe=0`: its pinned text encoder, 14.4 GiB, and the process) | **-15.8 GiB** |
| a MoE worker (the same and the pinned experts) | **-31.3 GiB** (the cards say `ram_gib: 31`) |

One MoE worker fits beside one dense H3 worker on the other card (57.1 - 15.8 - ~16.9: its text encoder then streams,
the other worker holding the one pinned copy; ~24 GiB left), or beside a chat model whose host share is under ~18 GiB;
not beside a chat model with large pinned host tiers (minimax-m3.1's cards say 46-48 GiB).

**The guard**: before it takes any pinned memory or drops a dense matrix, the engine checks the streamed experts against
the host's room - MemAvailable, and under a cgroup memory limit that limit less what the group holds - leaving 8 GiB
(`moe::check_host`, the studio's floor for a further worker). A worker that does not fit fails at load with the reason
and what to do, no allocation tried. Checked: a 20 GiB container refused it ("the experts of the streamed blocks need
15.7 GiB of pinned host memory and 8.0 GiB must stay free, but the host has 19.7 GiB available now ..."). What it cannot
cover: a model that loads *after* the MoE worker and pins host memory without declaring `ram_gib` (the door checks only
those that do). Chat cards that pin host memory and declare no `ram_gib` yet (a follow-up, left alone here): the
deepseek-r1, deepseek-v4 and deepseek-v4.1 cards, glm-5.3-flash-reap50's and nemotron-3.5-super-iq1m's.

**The studio's slot rule** counts each worker at its model's drop: the registry entry's `ram_gib`, else its card's (the
studio reads both at its start: `slots::ram_table`), else the flat 15 GiB. A worker still loading counts at its model's
figure, and the further clips at theirs, in the queue's order - including the second of two clips that would start
together on an idle box, which the old rule let through unchecked. So two MoE workers (31 + 31 + 8 GiB floor) never start
together on hardac1 (~57 GiB available), a MoE and a dense one do (31 + 15 + 8), and a MoE clip waits beside a running
MoE worker until the host has its 31 GiB (test `a_worker_counts_at_its_models_ram`).

**`moe-resident` stays 0.** Short clips pay for the copies: at 2,131 tokens (384x288, 2 s) a step takes 1.09 s against the
dense 0.64 (+70%), at 4,518 tokens +16%, with 8 blocks resident still +9%. All 20 do not fit the card (29.4 GiB), so no
resident count removes the cost, and each resident block takes 0.79 GiB of the room every clip on that worker needs (a
1344x768 10 s clip needs ~11.6 GiB beside the model) - a worker does not know its next clip's length at load. A per-clip
cache (a short clip's spare room filled with blocks for that clip) would recover part of it: not cheap, not done.

## Checks on the other paths

- **The Ref2VA MoE card** (`minimax-h3-ref2va-moe`): loads its own experts file (the Ref2VA build) and runs - the fox
  prompt, text only, 384x288, 2 s, 15 steps: 17.2 s of sampling, a clean clip (`cmp-ref2vamoe-standin.png`, left).
  Not checked with reference pictures: Agnes-AI trained the router and the LoRA on FL2VA, so on Ref2VA they meet a
  model they have not seen; a Ref2VA reference shot should be compared with the dense Ref2VA before the card is used.
- **A stand-in text encoder on the MoE card** (`te_key ridge`, `te_donor 0.8b`, `te_quant q8_0`): the same fox prompt,
  384x288, 2 s: encoded by the stand-in in 1.2 s, sampled in 16.6 s, a clean clip (right) - composes, as expected (the
  stand-in replaces the text encoder; the MoE is inside the denoiser).
- **No silo**: above (1% of the tokens on another expert).
- **The unit tests** (`crates/h3/src/moe.rs`): the routing (the first highest score on a tie, as torch.argmax; the tokens
  grouped in token order; each expert's rows padded with its own first token; an expert without tokens takes no rows;
  every token added back once from its own row), the padding bound, the row runs, the copy's alignment. `cargo clippy
  --all-targets -D warnings` and `cargo test` clean on the build copy.

## For nextcuda: what the MoE buys, in numbers to reuse

The peer asked what the MoE would let a CUDA runtime do. In hardware-free terms first, then what the B70 showed.

**Per token, per MoE block** (blocks 15-34; hidden 5,376):

| | dense MLP | MoE MLP |
|---|---|---|
| neurons run | 14,336 | 9,216 (3,072 shared + 6,144 routed) |
| FLOPs | 462.4 M | 297.4 M (-35.7%) + a [5,376 x 8] router |
| weights read per block (int8) | 231 MB, all of it, once per step | 842 MB stored; 50 MB shared + 99 MB per expert used - all 8 experts are used once a clip has more than a few thousand tokens |
| in the whole step (50 blocks) | | at most -5.5% FLOPs at 14,952 tokens, -2.3% at 73,494: attention grows with the sequence and the MoE leaves it alone |

**What we measured on the B70** (int8 W8A8 products on oneDNN's matrix engine kernels, SageAttention):

- **Time**: a step -1.6% at 14,952 tokens, -1.2% at 31,000, -0.9% at 73,494 (bench above); the MoE blocks' MLP 16-20%
  faster than the dense MLP for 36% fewer FLOPs - the experts' smaller products run at ~65-80% of the dense product's
  rate, and the router read-back, the gather and up to 127 padding rows an expert cost the rest. Real clips: 384x288 5 s
  **+16%** a step (the experts' copies), 832x480 5 s even (-1.6% a step, +1.6 s first-step setup), 1344x768 5 s
  **-1.1%**.
- **Memory**: the experts are 3.6x the bytes of the MLP they replace (16.86 GB against 4.62 GB). Resident, base +
  experts = 33.2 GB: past a 32 GB card. Streamed from pinned host memory two blocks deep, the card holds 2.7 GiB *less*
  than dense (15.24 against 17.97 GiB of weights) and the host 15.7 GiB more; the copies (0.79 GiB a MoE block, a step
  15.7 GiB over the B70's PCIe Gen5 x8) hide behind the blocks at 14,952 tokens and up and set the time below (4,518
  tokens: a step +16%; 966 tokens: 0.86 s against 0.30).
- **Quality**: not the dense model. Velocity cosine 0.972 (video) / 0.982 (audio) against dense at the first step;
  the clips (below) are a different, clean sample of the same prompt.

**What nextcuda can take from this:**

1. **Don't expect speed from it at H3's sequence lengths.** The ceiling is the FLOP share above (5.5% / 2.3%); a GPU
   whose grouped GEMMs reach the dense GEMM's rate gets close to it, ours got a third of it. If nextcuda wants a faster
   H3, attention is 51-81% of a step.
2. **It is a memory trade, the wrong way round for a 24-32 GB card**: 12.2 GB more weights for 36% fewer MLP FLOPs in
   20 blocks. Only a box with host RAM and PCIe to spare should serve it, streaming the experts as we do.
3. **If you implement it**: the exact semantics are in "The mechanism" (top-1 on `normalize(h) . router`, which is the
   argmax of `h . router`; out = shared + expert, weight 1; the MLP gate after the sum; blocks 15-34 only). Group the
   tokens by expert, pad each group's rows to a multiple of what your GEMM likes (we use 128: a handful of shapes, the
   primitive caches stay small), one gather, one product pair per expert, one scatter-add. The files are ComfyUI int8
   ConvRot (Hadamard groups of 256, a scale a row) - the same format as the base, so your int8 path takes them as is.
4. **Checks you can reuse**: `reference/h3-moe/ref.py` is runtime-free (torch on the CPU); give it a trace in its
   format (the stream before each block, the rows, positions, timestep embeddings) and it reports every stage as
   above. `--verify-build` proves an experts file was built from a given base (99.9996% of int8 values equal for the
   right base, 44% for the wrong one).
5. **Routing is unbalanced on real tokens** (four of eight experts idle in a block of the 966-token call): size
   per-expert buffers for the worst case (all tokens to one expert), not S / 8.
