# DSpine drafter for Qwen3.8-27B (llm/qwen35)

Tencent's `Qwen3.8-27B-DSpine-b16` (huggingface.co/tencent/Qwen3.8-27B-DSpine-b16, Apache-2.0, 2.03 B parameters in bfloat16,
`DFlashDraftModel`): a speculative-decoding *draft* for the dense Qwen3.8-27B, run by the `qwen35` engine in MTP's place.
Opt-in (`NS_Q35_DSPINE=DIR`), exact (the target's own sampler verifies every draft). With the silo's XMX verify products it beats MTP on code (71 tg
against 59, Q4); on prose and long documents MTP still wins; numbers below. Reference: Tencent's `dspine_mlx` (read, not run); the numpy reference in
`tooling/dspine-ref.py` redoes the draft from the checkpoint and checks the engine's.

Files: `llm/qwen35/src/dspine.rs` (config, weights, tables, pure logic with tests), `llm/qwen35/src/engine.rs`
(`dspine_rows`, `dspine_draft`), `kernels/llm/qwen35/silo/dspine.cpp` (six small silo kernels). The checkpoint's format:
the original safetensors, read directly (a third-party GGUF conversion, aj9o9's, has the same tensors - names mapped, the
zero `out` projection dropped - but its BF16 file is the same size and its Q8_0 file quantizes the bridge's codebook, which the
reference keeps exact; not fetched).

## What it is

- **Context**: for every committed position, `ctx = hidden_norm(fc(concat of the target's residual stream after layers 1,
  16, 31, 46, 61))` (fc 25,600 -> 5,120). Each of the five draft layers keeps k / v of `ctx` (its own k_proj / v_proj, k_norm,
  rotary at the position) in its cache; the engine writes them behind every target pass (prompt chunks and verify rows;
  20 KiB a position, in a ring of the attention window: see "Long context" below).
- **Block**: rows `[anchor, mask, mask, ...]` (the last committed token, not yet fed to the target; mask token 248070) at the
  positions after the context, embedded with the *target's* embedding. Attention: context fully visible (window 8,192), the
  block causal. 32 query / 8 key heads of 128, q / k norm, NeoX rotary at theta 1e7, SwiGLU of 17,408.
- **Code bridge**, after every layer, over the block's rows: `rms = |raw| / sqrt(H)`, `code = sqrt(1024) unit(read_l (raw /
  (rms + eps)))` (row 0: `sqrt(1024) codebook[anchor]`), `packed = [G; Gp; A] code` (q | s | v, rank 512),
  `message[i] = sigmoid(q[i] + s[i-1] + bias) v[i-1]`, `out = raw + rms W_l message` (rows 1..). `out` is the next layer's
  residual stream: a position's predicted feature reaches the next position through depth, so the block's tokens depend
  on each other without being drafted one at a time.
- **Head and refinement**: the final norm, the target's head -> each row's 16 best tokens; then each row's pick among them is
  conditioned on the previous row's pick (the anchor for row 0) through two vocabulary tables built at load from the target's
  head rows and the checkpoint's codebook (`TG` V x 512, `TSV` V x 1,024, half; 0.76 GiB): `score[k] = raw . norm_w .
  head_row[cand k] + rms . m . TG[cand k]`, `m = sigmoid(q + TSV[sender][:512] + bias) TSV[sender][512:]`. The drafts are the
  chain of those picks.
- **Block size**: the block is causal, so drafting `NS_Q35_DRAFTS` (at most 7: a verify pass is at most 8 rows) rows gives those
  rows' values exactly - the reference's 16-row block, cut to what the target verifies. A 16-row verify would leave the
  decode products (at most 8 rows) for the dequantize-to-half GEMM path.
- **Engine**: the layers' products are the engine's own (Q8_0 kept on the GPU: made on the host at load, as EAGLE-4's);
  the attention is the engine's D=128 kernel (it covers one key head a query head: the four query heads of a key head are
  four calls, rope over a strided gather, and the o projection's columns split four ways to match - no new attention
  kernel). The bridge is float32. One GPU only (the aux states come from one device); `steps_together` is false, as EAGLE's.
  GPU memory: 2.58 GiB of weights, tables and bridge (1.71 + 0.76 + 0.1) and a ring cache of 0.31 GiB a session, at any context;
  since 2026-12-03 1.15 GiB (q4_K layers, the tables in host memory: "Standing cost" below).

## Long context: the draft's cache is a ring of the window

The draft attends only the last 8,192 context positions, so it keeps only those (`dspine::Ring`; before, every position: 20 KiB
each, 32K by default, and no drafts past the cache - a 13.6K-token prompt was fine, a 40K one fell back to plain decode).
Position p lives in slot `p % r`, `r = window + 8` = 8,200 (the 8 of slack: a verify pass writes up to 8 rows ahead, and after a
rejected draft the rollback needs the keys those rows overwrote - positions p0 + j - r, all before the first key any rolled-back
position still reads, so the rollback is exact with nothing saved). The attention kernel reads one contiguous run of keys, so the
ring is *mirrored*: every slot is also written at `slot + r`, 2 r slots a head (16,400 positions, 0.31 GiB a session, whatever
the context), and any window (at most r - 1 + 8 keys, from a slot below r) reads straight through the wrap; a write that crosses the
wrap is split in two (`Ring::spans`). Rotary is applied before the store at the absolute position (`r0`), so wrapped slots need
nothing; the context rows' k / v and the block's own keys use the same spans. A session no longer than window + 8 does not wrap (one
flat cache, as before). `NS_Q35_DSPINE_CTX` is gone (the cache is the window); a session's cache copy / checkpoint takes a ring
whole. No kernel changed: the ring is host-side index logic around the same `kv_store` and attention calls.

Exactness (B65, greedy 256 tokens, 7 drafts, Q4_K_M, 32K session so the ring wraps from position 8,200): output byte for byte
the previous flat-cache build's (whose attention was already masked to the same last 8,192 positions) on code, prose, the 13.6K
document (the window slides) and a 20.5K document; drafts accepted identical (200 / 178 / 186 / 198). Unit tests
(`dspine::tests::ring_*`) replay random verify / rollback / block sequences against a model of the cache and check the window read.

## Checked

- Against the numpy reference (`tooling/dspine-ref.py`, float32, from the dumped aux states of a real run, 7 drafts on Q4):
  final rows cosine 0.9998-0.99995, last layer's raw 0.9999, packed 0.99999, the candidates are the logits' top 16 in every
  row, the refinement's picks match in 112 of 112 (row, sender) cases in each of the 7 drafts, and the drafts are the same
  tokens. (The reference's bfloat16 roundings are not copied; ours are float32 with Q8_0 layers.)
- Exactness: greedy output (256 tokens, `--ignore-eos`) with the drafter is byte for byte the plain greedy output, for 3, 5
  and 7 drafts, on code, prose and a 13.6K prompt, Q4_K_M and (code, prose) Q8_0.

## Speed (hardac1, B70, 2026-11-09, greedy 256 tokens; tg tok/s, accepted = drafts kept of drafts compared; tokens per verify round = 256 / (256 - accepted))

UD-Q4_K_M, 32K context, MTP 3 drafts (the default) vs DSpine with 3 / 5 / 7 drafts:

| prompt | plain tg | MTP tg (tokens/round) | DSpine 3 | DSpine 5 | DSpine 7 |
|---|---:|---:|---:|---:|---:|
| code (34 prompt tokens) | 27.3 | **58.5** (3.3) | 56.7 (3.4) | 56.9 (4.1) | 54.6 (4.7) |
| prose (32) | 27.3 | **52.4** (2.9) | 47.7 (2.8) | 41.6 (3.1) | 37.0 (3.3) |
| 13.6K-token document | 24.2 | **49.8** (3.1) | 35.4 (2.8) | 34.6 (3.6) | 33.2 (3.9) |

Prompt reading is unchanged (13.6K tokens: pp 1,043 plain, 1,111 MTP, 1,064-1,126 DSpine: its context rows cost little).
Q8_0 (4,096-token context and draft cache: the file, the draft and the verify snapshots do not fit a B70 with more):

| prompt | plain tg | MTP tg | DSpine 3 | DSpine 5 | DSpine 7 |
|---|---:|---:|---:|---:|---:|
| code | 18.3 | 42.0 / 40.4 (two runs) | 41.3 | **48.2 / 47.9** | 39.3 / 39.7 |
| prose | 18.5 | **36.7** | 33.8 | 33.0 | 27.6 |

### After the XMX verify products (silo, 2026-11-09)

Verdict: no bug in the port (acceptance matches the card: 4.5 tokens a round on code at 7 drafts; the first three drafts are
accepted as often as MTP's). The time was the verify pass: the silo's dp4a decode products are compute-bound from 5 columns
on. `kernels/llm/qwen35/silo/xmm.cpp` now runs Q4_K, Q5_K, Q6_K, IQ4_XS and Q8_0 matrices of 5..8 columns on DPAS (int8
joint_matrix, weights expanded into SLM tiles, work-group shape by matrix size), and a sub-group-a-row Q8_0 kernel serves the
narrow ones (DeltaNet alpha / beta, the draft's k / v / o). 1..4 columns (MTP, 3-draft DSpine) are unchanged. Checked with
`NS_Q35_XMX_CHECK=1` against dp4a: 1e-7 to 1e-6 relative.

UD-Q4_K_M, B70, greedy 256 tokens, 32K context; tg tok/s (tokens a round = 256 / (256 - accepted)); pp is unchanged by this
(34 prompt tokens: pp ~100 in every mode; 13.6K tokens: pp 1,070 plain, 1,110 MTP, 1,125 DSpine):

| prompt | plain tg | MTP tg (tok/round) | DSpine 3 | DSpine 5 | DSpine 7 |
|---|---:|---:|---:|---:|---:|
| code | 27.4 | 58.8 (3.3) | 59.8 (3.4) | 68.5 (4.1) | **71.4** (4.5) |
| prose | 27.4 | 51.9 (2.9) | 47.7 (2.8) | 47.9 (3.0) | **48.2** (3.2) |
| 13.6K document | 23.2 | **49.8** (3.1) | 35.4 (2.8) | 41.5 (3.6) | 37.7 (3.6) |

Before (the table above): code 54.6 / 56.9 / 56.7 at 7 / 5 / 3 drafts, prose 37.0 / 41.6 / 47.7, document 33.2 / 34.6 / 35.4.
So DSpine now beats MTP on code by 21% (7 drafts) and nearly closes prose (48 against 52); on the long document MTP still wins
(the draft's attention over 13.6K positions and the context K/V it writes cost more with context).

Exactness: MTP and 3-draft DSpine stay byte-identical to plain greedy (XMX is off below 5 columns). With 5 or 7 drafts the XMX
products sum floats in a different order than dp4a, so greedy text diverges from plain at a near-tie (byte 585 of 1,041 on code,
394 on prose, 196 on the document); the text is as valid, not the same. `NS_Q35_XMX=0` restores byte-exact output at 7 drafts
(checked on code; tg 51.6); `NS_Q35_XMX=9` also keeps XMX off the verify rows.

Not done: 15 drafts / 16-row verify (the engine's verify pass is capped at 8 rows by the decode products and snapshots; that
cap is engine-wide, not silo) and a confidence cut of the verified rows. What is left is the draft (~11 ms) and the DeltaNet
recurrence at 8 rows (a shared kernel, left alone).

### Long context (ring cache, B70, 2026-11-09)

Greedy 256 tokens, UD-Q4_K_M, 7 DSpine drafts against the live card's MTP (3 drafts); tg tok/s, tokens a verify round in
brackets (256 / (256 - drafts accepted)), pp tok/s. `-f16`: half attention cache, 128K session (what the live MTP card uses);
`-q8`: `NS_Q35_KV=auto` (q8_0), 256K session (the DSpine card):

| prompt | MTP f16 | MTP q8 | DSpine q8 (card) | DSpine f16 |
|---|---:|---:|---:|---:|
| code (34 tokens): tg | 53.7 (3.3) | 55.8 (3.1) | 70.0 (4.4) | **71.4** (4.5) |
| code: pp | 100 | 100 | 102 | 102 |
| prose (32): tg | **50.2** (2.9) | 45.2 (2.6) | 47.9 (3.2) | 48.1 (3.2) |
| 13.6K document: tg | **49.9** (3.1) | 48.9 (3.2) | 40.7 (3.7) | 37.8 (3.6) |
| 13.6K document: pp | 1,114 | 1,061 | 1,077 | 1,125 |
| 69.4K document: tg | 37.7 (3.2) | **38.6** (3.3) | 34.9 (4.1) | 37.9 (4.1) |
| 69.4K document: pp | 550 | 510 | 530 | 593 |

DSpine drafts at 69K (the cache used to stop at 32K: past it, plain decode, tg ~27) and accepts more a round than MTP at
every depth (4.1 against 3.2 at 69K), but a round costs more (an 8-row verify pass against 4, plus the draft's own ~11 ms; not profiled at depth). So on long documents MTP wins or ties (tg 38 against 35-38 at 69K, 50
against 38-41 at 14K); DSpine wins on code (+30%) at any depth short enough to matter. Prompt reading is the same (the draft's context rows cost
~2%). Each figure is one run; run to run tg moves by 1-2 tok/s.

VRAM on the B70 (peak card memory, `system.busy`'s vram_used_mb, 32,768 MB card; the server, both sessions made, 7 drafts):

| ctx (registry form) | KV | VRAM | free |
|---|---|---:|---:|
| 32768 (one generate session) | f16 | 22,688 MB (22.2 GiB) | 10.0 GiB |
| 65536 | f16 | 24,736 MB (24.2 GiB) | 7.8 GiB |
| 131072 | f16 | 28,794 MB (28.1 GiB) | 3.9 GiB |
| `131072,32768` (the live card's form) | f16 | not made: "a session of 32768 tokens needs 2.46 GiB; 3.72 GiB are free (1.5 GiB kept spare)" | - |
| `131072,32768` | q8 (`NS_Q35_KV=auto`) | 26,525 MB (25.9 GiB) | 6.1 GiB |
| `262144,32768` | q8 | 30,877 MB (30.2 GiB) | 1.85 GiB |

A 256K session in q8_0 is the largest that keeps 1.5 GiB (about 11K more tokens would still fit; no tried step between). The
q8_0 cache costs half what half does (34 KiB a token against 64) at KL 0.00024 against half (docs/environment.md, `NS_Q35_KV`);
MTP is a little slower with it on prose (45 against 50) and the same elsewhere. The live MTP card (128K + 32K, half) is 29 GB; the
DSpine card (256K + 32K, q8_0) is 30.2 GiB with the draft's 2.6 GiB and rings of 0.3 GiB a session. Peak memory did not grow with a 69K prompt
(29,348 MB in one 256K generate session before and after).

## Standing cost and the four cuts (docs/drafters.md applied, 2026-12-03)

The method of docs/drafters.md sections 2-4 (MiniMax round 10's cuts, Muse Glimmer's one-card fit), on the B70 with UD-Q4_K_M.
Build copy from main 54dd273; "before" is that build's binary, unchanged qwen35 code.

**Bound first.** The fixed 300-token text fed a token a pass (`NS_SCORE_ROWS=1 --score t300`, 32K context), the drafter loaded
and never drafting, two runs each:

| | no drafter (`--no-mtp`) | before (Q8_0, tables on the GPU) | Q8_0, tables on the host | **q4_K, tables on the host (new)** |
|---|---|---|---|---|
| ms a pass | 37.14, 36.60 | 37.14, 37.12 | 37.09, 37.09 | **36.95, 36.96** |

The standing cost is at most 0.5 ms of a 37 ms pass (~1%, inside the run-to-run spread). The profile agrees: the context rows a
pass feeds (five fc column groups, five k / v pairs, norms, rotary, ring stores) are 0.05-0.06 ms of device time a token. Unlike
MiniMax's DSpark (8 ms of 68), DSpine has no Markov head to run behind every pass and its feed is ~200 MB of products.

**The drafter pass.** New `[drafter: N passes, X ms a pass (wall)]` line in `generate` (and in every engine report). Short
prompts: 9.0 ms Q8_0, 7.7-7.9 ms q4_K, 8.1 ms q5_K. Of the 9.0 ms only ~3 ms is device time (profile: its five layers 1.7 ms
Q8_0 / 1.2 ms q4_K, the target's head for 7 rows 1.1 ms, the bridge 0.2 ms); the rest is ~330 launches, 112 one-row head
expansions (`head_rows_f16`) and two read-backs. **At depth it is the draft's attention**: at an 8K-token prompt the pass is
24.8-26.1 ms, and 17.4 ms of it is the shared D=128 attention kernel (`k.attn`, 20 calls a draft, 868 us each: one call a query
head of every key head, each query row reading the keys again - 39 GB/s of unique key bytes). That, not the weights, is why
DSpine loses on long documents. Not done here (a silo D=128 GQA decode attention, the keys read once for the 8 rows and the 4
query heads; the silo's `flash_decode` is D=256 only): the next step for DSpine on documents.

**The four cuts** (each behind a switch):

| cut | here | kept? |
|---|---|---|
| requantize smaller (`NS_Q35_DSPINE_Q`, default q4_k) | the five layers' q / gate / up / down and fc made q4_K at load from the bfloat16 (ggml's reference quantizer, `nextsycl_gguf::quant`: deterministic, ~1 s on 32 threads, so no file and no card `make` step); k / v / o stay Q8_0 (narrow: the silo's small Q8_0 kernel serves them at 5-8 rows; as q4_K the kernel time was the same and acceptance a little lower: prose 200 against 202 drafts); q5_k offered | **kept**: weights 1.71 -> 0.98 GiB, the drafter pass 9.0 -> 7.8 ms |
| the vocabulary tables on the host (`NS_Q35_DSPINE_TABLES`, default host) | TG + TSV (0.71 GiB of half) stay in host memory; a draft gathers the rows its pick reads (112 candidates' TG and TSV rows, the anchor's TSV row: 0.34 MB) and uploads them, the pick kernel given the identity as its candidates (`dspine::gather_rows`) | **kept**: -0.71 GiB, the same drafts and the same pass time (9.03 against 9.04 ms) |
| lazy cache feed | DSpine drafts after every step (no confidence gate, no backoff) and two sessions step one after another, each drafting, so a fed row is always followed by a drafter pass that needs it | not done: nothing to take back (the feed is <= 1%, and always needed) |
| ring caches | already (8,200 slots, mirrored: 0.31 GiB a session) | already done |
| scratch in the prompt arena | the drafter's aux rows and feed scratch were already arena memory (`arena_of`) | already done |

Together: the draft on the GPU 2.58 -> 1.15 GiB (-1.44 GiB).

Drafts by the drafter's quant (`generate`, 300 tokens, B70, 7 drafts; verify rounds, drafts accepted of proposed in brackets -
these counts are deterministic, unlike tg, which moved 2-5% between runs of the same text and drafts here):

| drafter | code | prose | free prose | sampled | 8K doc | drafter pass (short / 8K) |
|---|---|---|---|---|---|---|
| Q8_0 (before; host or GPU tables alike) | 74 (226/288) | 97 (203/294) | 113 (188/294) | 105 (195/295) | 76 (226/291) | 9.0 / 26.1 ms |
| q4_K everywhere | 72 (228/288) | 100 (200/295) | 113 (188/294) | 111 (189/294) | - | 7.7 ms |
| q5_K everywhere | 71 (229/288) | 99 (201/294) | 113 (188/295) | 107 (193/294) | - | 8.1 ms |
| **q4_K, k / v / o Q8_0 (new)** | **69** (231/288) | 98 (202/295) | 113 (188/294) | 110 (190/294) | 79 (223/291) | **7.8 / 24.8 ms** |

Fewer rounds on code, a few more on sampled prose and the 8K document, the same on free prose; every round 1.2 ms cheaper.

**Through the server** (the build copy's `llm serve`, 127.0.0.1, 2 sessions, the prompt cache cleared and both sessions holding
something else before each request; `dr.py` in `~/src/q35d` on hardac1). tg, drafts accepted / proposed; pp of the 2K / 8K /
20K documents (2,246 / 8,344 / 20,555 tokens, summarized in 200 tokens). Code (LRU cache, 300), prose (Roman history, 300), free
prose (the lighthouse story, greedy, 300), sampled = prose at temperature 1.0 seed 7. "pair": code and prose at once, seconds for
both. VRAM free at peak: gpustat after the load (32,768 MiB card). MemAvailable lows 52.7-57.7 GiB in every run, swap still.

| B70 UD-Q4_K_M | code | prose | free prose | sampled | 2K doc | 8K doc | 20K doc | pp 2K / 8K / 20K | pair (s) | VRAM free |
|---|---|---|---|---|---|---|---|---|---|---|
| MTP card (`qwen3.8-27b-q4`: 128K + 32K, half cache, 3 drafts) | 57.8 (205/250) | **53.3** (195/251) | **49.5** (190/267) | **45.7** (186/266) | 53.2 (136/163) | **55.5** (138/164) | **51.3** (140/162) | 1,159 / 1,102 / 905 | **7.92** | 3,357 MiB |
| DSpine card before (256K + 32K, q8_0 cache, 7 drafts; Q8_0 drafter, tables on the GPU) | 64.6 (228/290) | 49.3 (204/292) | 45.6 (195/296) | 41.9 (190/295) | **63.3** (158/190) | 48.1 (155/198) | 50.5 (157/191) | 1,124 / 1,079 / 873 | 13.88 | 1,780 MiB |
| **DSpine card new** (q4_K drafter, host tables) | **69.9** (232/290) | 49.5 (202/294) | 46.4 (194/296) | 41.4 (186/295) | 59.2 (154/190) | 51.0 (157/198) | 49.3 (157/194) | 1,126 / 1,112 / 876 | 13.82 | **3,257 MiB** |

New against before: code +8%, 8K +6%, prose / free prose / sampled / 20K within +-2.5%, 2K -6% (4 fewer drafts accepted), pp the
same; 1.44 GiB more VRAM free at the card's peak (30,988 -> 29,511 MiB used). Every text is the same md5 as before's (code
cd8c9d57b3, prose 4028d70749, free prose 589d5a310a, sampled 967fe0b35d, 2K b085a34e6e, 8K e5af2253b0, 20K f0ae85191a; the
pair's two as well). Against MTP it is still a code card: code +21%, 2K +11%, but prose -7%, free prose -6%, sampled -9%, 8K -8%,
20K -4%, and two requests at once take 1.7x as long (DSpine steps the sessions one after another, each with its own drafter pass;
MTP verifies both in one pass).

### The Q8_0 model on one card with the draft (the VRAM prize)

Before, Q8_0 + DSpine fitted a B70 only with a 4K context (above). With the draft at 1.15 GiB, the load now plans for it: with
DSpine and one GPU the prompt chunk is the largest of 2048 / 1024 / 512 whose load leaves the sessions the context asks for
(their full-attention caches, every session's DeltaNet states and draft ring; at least two sessions, as `llm serve` passes a count
of one) and the 1.5 GiB spare, before the draft is dropped (`dspine_plan`, `dspine_session_bytes`; the Muse Glimmer pattern). The
spare is never cut. Q8_0, `32768,8192`, q8_0 cache: 7 drafts do not fit even at chunks of 512 (their verify snapshots, 1.0 GiB, are
0.16 GiB too many: the planner drops the draft and the card runs plain); 5 drafts fit at chunks of 512, 30,947 MiB at peak (1.8 GiB
free). Through the server, B70, same suite (no 20K document):

| B70 Q8_0, 32K + 8K | code | prose | free prose | sampled | 2K doc | 8K doc | pp 2K / 8K | pair (s) | VRAM free |
|---|---|---|---|---|---|---|---|---|---|
| plain (chunks 2048) | 18.5 | 18.5 | 18.2 | 17.9 | 17.6 | 17.2 | 1,138 / 1,143 | 18.27 | 3,531 MiB |
| MTP (the `qwen3.8-27b-q8` card: 3 drafts, chunks 1024) | 41.1 (199/253) | **40.3** (197/257) | **35.6** (183/267) | 33.1 (177/264) | 42.4 (138/161) | **43.3** (141/166) | 987 / 914 | **10.13** | 2,208 MiB |
| **DSpine, 5 drafts** (chunks 512; new card `qwen3.8-27b-q8-dspine`) | **53.5** (227/273) | 38.4 (194/284) | 33.9 (180/287) | **37.2** (195/285) | **47.9** (152/181) | 37.4 (145/186) | 807 / 745 | 18.79 | 1,821 MiB |

Against the live Q8_0 MTP card: code +30%, sampled +12%, 2K +13%; prose -5%, free prose -5%, 8K -14%, pp -18% (chunks of 512:
the price of the fit), and two at once no better than plain. The same verdict as the 4-bit card: a separate code card
(`model-cards/llm/qwen3.8-27b-q8-dspine.yml`), the q8 card unchanged.

**Exact.** `generate` (300 tokens, `--ignore-eos`, chunks of 2048, B70): with `NS_Q35_XMX=0` (dp4a verify rows) the new
drafter's text is the plain text byte for byte on code, prose, free prose and prose sampled at temperature 1.0 seed 7 (ids md5
e160e7942e, 34bba71782, 598bb910b6, 7eeba589fb: plain's, and MTP's). With the XMX verify products (the default) 7 drafts
differ from plain at near-ties, as before (dspine.md above): f3d32006f4 / 663ee3d845 / 160c693ed1 / 497375e177, and every
drafter build and mode gives those same four - before, Q8_0 on the GPU or host tables, q4_K, q5_K - so the cuts change no text;
only the drafts accepted move a little with the drafter's quant (below). `spec-check` (code, 64 tokens, the new drafter
loaded): 4-row passes 0 difference; 8-row passes with `NS_Q35_XMX=0` 0 difference; 8-row passes with XMX worst 1.9e-1 of the
largest logit, top-1 the same in all 456 rows.

## Env

`NS_Q35_DSPINE=DIR|auto` (auto: a `dspine/` folder beside the model), `NS_Q35_DSPINE_Q=q4_k|q5_k|q8_0` (the draft's matrices,
default q4_k with k / v / o Q8_0), `NS_Q35_DSPINE_TABLES=host|gpu` (default host), `NS_Q35_DSPINE_DUMP=DIR` (debug dump
for the reference), `NS_Q35_DRAFTS` (the drafts a step, at most 7), and the silo's `NS_Q35_XMX*` (docs/environment.md). The cards `qwen3.8-27b-q4-dspine` and `qwen3.8-27b-q8-dspine` (code) are registered by hand, not defaults.
