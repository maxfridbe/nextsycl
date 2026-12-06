# Speech engine optimization: the strategy, and what it bought

Written 2026-12-04 so another backplane (nextcuda) can repeat the method. On 2026-12-04 three new speech
engines were ported and tuned: Ming-3.0-tts, AuK and FireRedTTS3. Speaker encoders moved to the card, and Qwen3-TTS
had a second round. All numbers are from hardac1 (Arc Pro B70 and B65, 32 GB each).

The method is hardware-neutral. Where this doc says:

| here | read on CUDA |
|---|---|
| silo (`kernels/<kind>/<arch>/silo`, a per-model kernel library) | your per-model kernels |
| SYCL command graph | CUDA Graphs |
| XMX / joint_matrix | tensor cores / WMMA / MMA |
| oneDNN / oneMKL | cuBLAS / cuBLASLt / cuDNN |
| sub-group | warp |

Each engine's details are in its port record: docs/ports/ming3-tts.md, auk.md, fireredtts3.md, libra-tts.md; docs/audio.md.

## 1. The order of work

1. **Port for correctness first; no tuning.** Dump every stage from the reference (PyTorch, float32, CPU) and compare
   stage by stage (`nextsycl audio check`):
   - front-end token ids identical;
   - speaker embedding;
   - codec/VAE encoder;
   - prompt rows;
   - teacher-forced steps (feed the reference's own outputs back, so the comparison doesn't drift);
   - stop logits;
   - decoder output from the reference's latents.

   Only then free-run. Free-running output drifts at half-precision noise through feedback and ODE steps (cos
   0.998–0.999), which is fine. Teacher-forced stages are the real gate.
2. **Keep a clone-quality gate**:
   - 4 LibriSpeech speakers × 2 new sentences;
   - WavLM speaker-verification likeness against a held-out clip of the same speaker;
   - Whisper WER (reference/libratts/score.py).

   Every later change must keep likeness within ~0.005 and WER unchanged.
3. **Profile before changing anything.** Time each op with a sync around it, and per step. The first question is
   whether the step is bound by launches, by memory bandwidth, or by compute. The answer picks the tool (section 2).
4. **One change at a time, measured on both cards, cold and warm, short and long text.** Keep what pays, revert what
   doesn't, and write down both (section 5).
5. **The default path stays as exact as before.** Any lower-precision speed-up is opt-in, behind a switch and a
   separate card, with its own quality numbers.
6. **Every change has an off switch** (`NS_SILO=0`, per-feature env vars) that falls back to the shared path. The
   check must still pass with it off.

## 2. Diagnose first: launch-bound, bandwidth-bound or compute-bound

| symptom | bound by | what works |
|---|---|---|
| thousands of tiny kernels per step; GPU idle between them; host enqueue time ≈ step time | launches | fuse ops; record the step as one graph |
| kernels at 70–90% of peak bytes/s; step time ≈ weight bytes ÷ bandwidth | memory | read weights once (fusion, batching rows), smaller weights (int8), nothing else helps |
| big products at high TFLOPS; host enqueue small | compute | better products (tensor cores), fewer steps; batching does NOT help |

Examples from today:

- **FireRedTTS3 (launches):**
  - before: about 3,000 kernels per audio patch;
  - after fusion: 5 launches per layer, and each patch is 2 replayed graphs;
  - 21 → 53 patches/s on the B70.

  Now a flow pass takes about 1.1 ms against a weight-read floor of about 0.8 ms, so it is near memory-bound.
  Further work is small.
- **Ming-3.0-tts (instruction-bound gemv):**
  - graphs alone gave the same speed as direct launch;
  - the gain came from fusing (fused gemv with norm/activation/accumulate flags, fused rope + KV store, fused attention);
  - 49.6 → 88 frames/s on the B70.

  Re-running a gemv with its matrix hot in cache was no faster, which shows the gemv was not memory-bound.
- **AuK (compute):**
  - host enqueue is 4 ms of a 53 ms step, so it is not launch-bound;
  - batching the guided and unguided passes into one gained about 2% (products at 80–107 TFLOPS), so it was dropped;
  - the wins were specific slow kernels (a grouped positional convolution: 54 → 4.6 → 0.8 ms per step) and fusing the
    small element-wise ops.
- **Qwen3-TTS (memory):**
  - a frame reads 5.26 GB in about 12.3 ms, against a floor of about 10 ms;
  - kernel work gained nothing;
  - the gains came from the pipeline around the frame (section 3.5).

## 3. The techniques, and what each bought

### 3.1 Per-model kernels, not shared-kernel tuning
- Tune in the model's silo:
  - its own library;
  - each op gated by a `_supported` check;
  - the shared kernel as the fallback.

  Start a silo kernel as a copy of the shared one, then change the copy. Shared kernels are never tuned, so one
  model's tuning never moves another's numbers.
- Put per-hardware tweaks (B70 vs B65) in a variant directory that holds only the ops that differ.

### 3.2 Fused gemv for decode (1–6 rows)
- Use one kernel with flags for:
  - RMS norm of the input;
  - SwiGLU or GELU on the output;
  - accumulate into the residual.

  Half weights, float32 activations.
- FireRedTTS3 borrowed it from Qwen3-TTS's silo, and Ming wrote its own for 1, 2 and 6 rows.
- Gains:
  - FireRedTTS3: a backbone layer went from many launches to 5;
  - Ming: 440 DiT products per frame, with the surrounding elementwise ops gone.

### 3.3 Command graphs, made reusable
- Record a whole decode step (or a patch) once and replay it.
- To make one recording valid for every step:
  - **positions come from device memory**: the attention / rope kernel reads the step index from a buffer, it is not
    baked in as an argument;
  - **buffers are persistent** (a session kept across fragments), so pointers stay valid between sentences;
  - **no host read-backs inside the graph**: keep the stop decision and the sampling draws on the device, and read
    results a few frames behind (Qwen3-TTS reads its codes 3 frames late).
- Pitfall:
  - a kernel that waits on an event from outside the graph cannot be recorded;
  - AuK's shared attention could not, so AuK has no graph;
  - check every op is recordable before planning around a graph.
- Graphs pay when launch-bound (FireRedTTS3: about 3,000 → 2 launches per patch). They don't when the kernels
  themselves are slow (Ming's graph vs direct launch: same speed).

### 3.4 Fuse the small element-wise ops into neighbours
- AuK fused two pairs:
  - the gated residual add with the next adaptive layer norm (and reading the matmul's half result directly, which
    drops a separate half→float widening pass);
  - q/k RMS norm with rotary for both streams in one launch.
- adaLN + gate add went 0.211 → 0.103 s of the flow.
- Stop when the remaining small ops already run at memory bandwidth (AuK's SwiGLU and modulations did).

### 3.4a The same on an LLM's decode step (Qwen4-35B-A3B, round 4)
- The step was ~2,300 launches a token for ~3 GB of weights: the hyper-connection mixes alone (82 a token, ~6 MB of
  weights in all) took 2.2 ms. Fused (`kernels/llm/qwen4/silo/fuse.cpp`): products that share an input in one launch
  (one quantized input, the rows found in one of up to 4 matrices), each activation quantized in the kernel that makes
  it, a residual update with the next norm, a 5-launch tail in one. ~1,300 launches; tg +11-16% on the B70, +8-14% on
  the B65 (1M-session rows, 2K-200K).
- Bit for bit is possible and worth keeping: copy the plain kernel's statements and its work-group shape for every
  reduction (a 256-item norm stays a 256-item norm), and only move where the values come from. Then the greedy ids
  equal the plain path's on every card, and the switch is a pure speed switch.
- Don't fold a cheap elementwise tail into a reduction kernel with few work-groups (a norm runs 4 of them for a decode
  row): the tail's work was redone a stream at a time by 4 work-groups and the fused launch was slower than two.

### 3.4b Quadratic kernels hide behind a short-context profile (Qwen4's indexer)
- At 8K the indexer's pool scores were 0.4% of a prompt pass; at 32K 15%; at 200K most of the 190 s. Profile at the
  longest context you serve, by sub-part (the attention layer split into its own parts), not only at 2-8K.
- The fix kept the numbers: a tiled kernel where each (row, pool, head) sum is still one work-item's over the inputs in
  order (14x at 32K; pp at 200K 1,074 -> 2,100 on the B70). A selection (top-k) can be rewritten freely as long as it
  finds the same K-th key: the output is the same set.

### 3.5 The pipeline around the model
- **Cache what repeats.** AuK caches a recording's encoder rows and VAE statistics (8 entries), so a saved voice used
  again skips about 1.7 of its 1.8 s of prompt. FireRedTTS3 caches its last 4 prompts and its flow modulation table.
- **Pad to a few fixed lengths and warm them at load.** oneDNN (like cuDNN/cuBLASLt plans) builds a primitive per
  new shape, costing 0.25–1 s the first time each length appears.
  - Qwen3-TTS pads prompt rows to 14 buckets and warms those up to 128 rows at load. Padding is exact for causal
    attention: the last row is unchanged.
  - AuK decodes and encodes its VAE in fixed windows warmed at load.
  - Cost: +0.3 s (Qwen) to +2 s (AuK) at load, and AuK's whole-clip decode is slower on long clips (2.6 vs 1.4 s for
    45 s), so it has a switch.
- **Streaming hand-out schedule.** Qwen3-TTS used to decode each codec chunk's start again at every hand-out, about
  3x the codec work. It now hands out at 8, 32 and 128 frames, then at chunk ends or when under 0.2 s of audio is
  left to play. That saves 7–9% on long streamed text, with identical samples.
  - Watch the short cases: with an in-context recording prefix, a short sentence got ~5% slower.
  - Choose the schedule per mode, and measure every mode (custom, design, x-vector clone, in-context clone) before
    and after. The fix: an in-context clone keeps the codec's own early hand-outs (8 and 25 frames), then switches to
    the new schedule, and the low-buffer rule waits for at least 4 pending frames. After that no mode was slower;
    design long text went 6.25 → 5.49 s on the B70.
- **A faster host resampler** (phase-table windowed sinc) took FireRedTTS3's prompt from 0.5–0.6 to 0.4 s.

### 3.6 Small networks belong on the card too (speaker encoders)
- CAM++ (FireRedTTS3, Ming) and ECAPA-TDNN (Qwen3-TTS Base, Libra, Sophon) ran on the CPU at 50–400 ms per
  recording. Moving them into one shared crate (`crates/speakerenc`, one kernel source, each engine building the plan
  from its own weight format: .pth, ONNX, safetensors) gave:
  - CAM++ 15 s clip: 0.39 s → 0.027 s;
  - ECAPA 15 s clip: 137 → 31 ms.
- Technique:
  - fold batch norms into conv weights at load;
  - apply pre-conv norms (scale, shift, ReLU) while reading the input;
  - do residual, ReLU and the sigmoid gate in the same kernel;
  - split long input-channel sums over 8 lanes and merge in local memory (dense layers 17 → 6 ms);
  - one launch for the statistics pooling;
  - about 330 launches with no host step between them.
- The audio-feature step (fbank) stays on the host in float64, threaded (20 → 3 ms), so its error is unchanged.
- Card vs host: rel 1e-6 to 3e-6, cos 1.000000. Clone likeness unchanged.

### 3.7 Lower precision: opt-in only, with a quality table
- **int8** (Hadamard-rotated groups of 256, one scale per row):
  - AuK `auk-int8` card: flow 10–15% faster, 9.8 → 8.9 GiB, flow v cos 0.99998, likeness 0.9667 vs 0.9665;
  - kept as a separate card, never the default.
- **Find the sensitive layers with a keep-list sweep.** Qwen3-TTS `NS_Q3T_INT8_KEEP` keeps chosen matrices in half:
  - first-logit error 1.9e-2 (plain int8) → 8.7e-3 (down projections kept), at 124 → 109 frames/s;
  - the down and o projections drive most of the first-logit error, and the code predictor most of the residual-code
    error.

  Sweep every matrix family. Don't guess.
- **Tensor-core products with half activations** are a precision change too: an option with its own check, not a
  silent default. Ming round 2 measured both (B70, 32 s text, tg):
  - XMX/DPAS for the flow's 6-row products (`NS_MG3_XMX`): 88 → 110 frames/s, likeness -0.002, every stage as exact
    as the default. What made it pay: pack and norm the activations to half in a separate small prep kernel. The
    first design staged them through local memory inside the product and was slower than the default (56).
  - int8 flow weights on top (`ming3-tts-int8` card): 132 frames/s, likeness -0.004, a 1.6% mean latent error per step.
    It is borderline, so it stays off by default.

### 3.8 A backward pass for voice fitting (Libra-TTS)
- Fitting a 2,048-d voice row with the model frozen needs activation gradients only, not weight gradients.
- Written once over a `Dev` trait (a GPU device and a CPU device). The CPU device backs a finite-difference gradient
  test on a tiny random model.
- It reproduces the PyTorch fit to rel 6e-6 to 1.7e-4. A 15 s voice takes 5.5 s on the B70, against 64–78 s with
  PyTorch on 16 CPU threads.
- The lesson for cloning, though: the row alone cannot carry a new voice when the original voices were trained into
  the weights (Libra's 8 voices came from full fine-tuning of its teacher). Measure clone quality before investing in
  a fitting path. We turned Libra cloning off.

## 4. Results

B70 unless stated. "Real time" is seconds of speech per second of compute.

| engine | before | after | how |
|---|---|---|---|
| FireRedTTS3 | 21 patches/s (3.4x real time); one sentence 2.4 s | 53 patches/s (8.4x); 0.95 s (+0.4 s prompt) | fused gemv backbone, fused flow block, oneDNN products, 2 graphs per patch, prompt cache, resampler |
| FireRedTTS3 prompt, 14.6 s clip | 0.45 s | 0.077 s | CAM++ on the card |
| Ming-3.0-tts | 49.6 frames/s (4.0x); sentence 1.7 s | 88 frames/s (7.0x); 1.0 s | fused gemv/attention/rope, 2 graphs per frame, padded prompt down-projection |
| Ming-3.0-tts, opt-in | 88 frames/s | XMX 110, int8 132 (B65 58 → 87 / 103) | DPAS products with half activations; int8 flow weights |
| AuK, 7.9 s sentence (warm) | 4.0 s | 2.1 s (int8 1.9 s) | grouped conv rewrite ×2, in-place attention, fused element-wise ops, recording cache, warmed VAE windows |
| AuK, 7.9 s sentence (cold) | 6.8 s | 2.5 s | the same, plus warm-up at load |
| AuK, 45 s text | 16.8 s | 7.4 s | the same |
| Qwen3-TTS, long text streamed (custom / design / x-vector / in-context) | 6.72 / 6.25 / 4.72 / 4.65 s | 6.20 / 5.49 / 4.39 / 4.33 s | hand-out schedule (per mode), padded/warmed prefill; no mode slower, short sentences equal or faster |
| Speaker encoders, 15 s clip | CAM++ 0.39 s, ECAPA 137 ms | 0.027 s, 31 ms | shared GPU crate |
| Libra voice fit, 15 s | 64–78 s (CPU) | 5.5 s | backward pass on the card |

Exactness held throughout: every engine's teacher-forced stages are unchanged or better, and clone likeness and WER
are unchanged within noise (Ming 0.952 → 0.953, AuK 0.9665 → 0.9665, FireRedTTS3 0.953 → 0.952, Qwen3-TTS Base
unchanged).

## 5. What did not pay (so you don't repeat it)

- **Guidance batching on a compute-bound flow** (AuK): about 2% on a sentence, nothing on long text, and double the
  buffers.
- **Graphs on an instruction-bound step** (Ming): the same speed as direct launch.
- **Sub-group shape games:**
  - FireRedTTS3: 4 rows per sub-group, nothing; a sub-group-per-row norm was slower, 53 → 45;
  - Ming: 1 or 4 rows, 4 weights per lane, unrolled k loops, other sub-group targets, all within 2% or slower.
- **A software-pipelined gemv** (Qwen3-TTS, measured on the B65 only): no gain.
- **A persistent kernel:** skipped. There is a hang risk, and the graph already hides launch overhead.
- **Cache-hint annotations** (an earlier Qwen3-TTS round): no effect.
- **A custom tensor-core gemm for 24-row products** (FireRedTTS3): estimated at about 5%, not built.
- **Overlapping a sub-group's cells in a split decode attention** (Qwen4, 2 or 4 cells' loads and lane sums at once,
  the softmax updates in order): within noise on both cards. Its part size is per card (B70 64, B65 128 ~5% faster) but
  another part size is another merge order - it flipped a near tie, so the default stayed.
- **A faster top-k for the indexer at prompt time** (Qwen4): exact and 25% faster at decode, nothing at prompt - the
  scores, not the selection, were the cost.
- **A row-blocked attention that changes the sums' order** (Qwen4, 4 rows over their pools' union: pp +5-18%): the
  long-prompt check's greedy ids part at a near tie, so it is an option, not the default.

## 6. Checklist for a new speech engine

1. Stage-by-stage parity against the float32 reference, with teacher forcing.
2. Clone-quality gate: WavLM likeness and Whisper WER on fixed speakers and sentences.
3. Profile one step and classify it as launch-, memory- or compute-bound.
4. Launch-bound: fuse, then graph (device-side positions, persistent buffers, no read-backs).
5. Memory-bound: read weights once; consider int8 as an option.
6. Compute-bound: better products, fewer steps. Don't batch for weight reuse.
7. The pipeline: cache repeated prompts and recordings; pad and warm shapes at load; a streaming schedule that
   doesn't redo codec work; small helper networks (speaker encoders) on the card.
8. Every change: an off switch, both cards, cold and warm, short and long, before and after. Record what didn't pay.

## 7. Big MoE language models: look at the memory plan before the kernels

Added 2026-12-05 from the DeepSeek-V4-Flash-0731 speed round (docs/ports/deepseek-v4-flash-0731.md, "Speed round").
The model's 11,008 routed experts (79 GB) live in three tiers: VRAM, pinned host memory and the file. The engine and
its kernels were the preview's, which had measured pp ~635 at 3.7K; 0731 measured 377, and 337 at 37.5K - less than
at 128K (1,030).

- **Profile with the GPU synced per section first** (`NS_PROFILE=1`): 60.7 s of 93 s went to "expert misses",
  not to any kernel. A prompt pass took each expert only the file held into VRAM, one at a time behind a full GPU
  sync, and dropped another VRAM expert to the file to make room - read again the next chunk. The fix was host-side:
  read such experts with threads into pinned staging slots and use them like host-memory experts. pp at 37.5K went
  336 -> 1,123 from that alone.
- **Check what a slot holds.** One store per GPU had every slot sized for the largest layer's expert. Two layers of
  0731 (IQ2_S / MXFP4) are 30% bigger than the other 16 on the B65, so 23% of that card's VRAM and pinned memory was
  padding, and 302 experts fell to the file. A store per slot size took the B65 from 2,570 to 3,266 experts in VRAM
  and emptied the file tier. That paid for decode too: tg 20.2 -> 24.1 at 3K, because fewer swaps per token come in
  over PCIe.
- **Hand unused budget to the cards that need it.** The pinned-memory budget was split by layer count. The last card
  is now loaded first, and whatever share it does not use goes to the card before it.
- **When the drive is a tier, make host RAM one tier, not two** (deepseek41, 2026-12-05). The pinned tier held a fixed
  set (the expert profile's) and the page cache held whatever the drive last read - often experts already in VRAM or
  pinned memory. An unseen prompt's hot experts came from the drive again and again (35 file reads a token). The pinned
  tier as an LRU of VRAM's victims plus O_DIRECT reads: 26 a token, exact tg 8.0 -> 11.2 with the same text. A copy of
  the shards on a second drive, 30% of the reads, gave +9% tg / +18% pp only once reads skipped the page cache.
  Count the file reads a token (deterministic) rather than trusting single tg runs: a warming page cache moved the same
  run from 6.0 to 8.9 tg over five runs.
- **Trace the misses over time, and check what a prompt pass hands back** (deepseek41 round 2, 2026-12-05). Counting
  decode's file reads per 32 steps showed half of them in the first 64 tokens after an unseen prompt (a warm-up, ~5 a
  token at the end), and that the old per-run count also held the prompt's own reads. The "bigger chunks cost decode"
  trade was placement, not the chunk: the big arena was lent to one store (one group of layers got twice the VRAM
  experts of the others) and every pass over ~1,000 tokens took all of it and the whole reserve back, empty slots
  decode refilled from the drive. Lent to every store by size, taken back only as far as the pass needs, and filled
  from the profile at load: 16K chunks back (pp +23% at 26K) for +3% decode reads at 3K. Seeding decode with the
  prompt's own routing did not pay: ~half of the seeded experts were used, so each one read ahead cost a read.
- **Read a synced profile's small sections as latency, not work** (deepseek41 round 3, 2026-12-05). A GPU sync around
  each section adds the sync and the next launch's latency: "mHC 5-21 ms" was 1.8 ms of device time, "attention 37 ms"
  ~16. A unitrace timeline showed the real launch cost (~13 us gaps where kernels are shorter than the host's launch,
  ~300 us of a 1.1 ms layer); fusing 21 of a layer's 54 kernels (exact) took the gaps to ~140 us but tg only +1-2%: the host
  waited on the routers' logits as long as before, so the step was bound by the expert waits, not the launches. Check that
  wait before building graphs.
- **Then the kernels.** After the placement fixes, decode is GPU-bound. The IQ2_XXS / IQ3_XXS expert products are
  ALU-bound: 310 GB/s on the B70 and 150 GB/s on the B65, about a quarter of the step. Next come the Q8_0 attention
  products (~12 ms a token) and the swap waits (~4.7 ms a token).

  "ALU-bound" was partly register-bound (deepseek41 round 4, 2026-12-06): unitrace's kernel table showed the expert
  kernels spilling 3-5 KB a thread, from activation blocks held in registers for a whole run of rows. Reading them again
  each step (cache hits) took IQ2_XXS / IQ2_S gate products 15-21% faster, bit for bit; cheaper sign handling through
  local-memory tables made them slower. The split attention was 92 us of loads waited on one at a time (a pick, then its
  cell, each cell read twice) and 64-bit remainders; issuing 8 loads before storing any took it to 40 us. Read the spill
  column and the load chains before rewriting the arithmetic.

  The routing turnaround is hidden behind the shared expert, so routing on the card has little to win. The levers
  tried that did not pay are in the port record:
  - the layer split;
  - bigger prompt chunks;
  - more prefetch;
  - the multi-matrix kernel for q_b / o_b;
  - work-group counts.
