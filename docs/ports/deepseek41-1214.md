# DeepSeek-V4.1-Flash-1214 (Unsloth GGUFs): port notes

The same engine as 1017's (`llm/deepseek41`, silo `kernels/llm/deepseek41/silo`): Unsloth's 1214 shards are within a few KB
of 1017's and the GGUF metadata differs only in names (`general.name` / `version` / `base_model`, the imatrix's file and
counts). A 1214 file reaches the engine as `deepseek41.1214` (`llm::engine_arch` reads `general.version`), whose entry
(`nextsycl_llm_deepseek41::kind_1214`) differs in one thing: the prompt (as 0731's entry, it names only its own arch, so a silo
variant's settings, none exist yet, would not apply to it until `variant_settings` is taught the base name).
Cards: `deepseek-v4.1-flash-1214-iq2xxs` and `-fast`.

## The prompt (`crates/tok/src/dsml.rs`)

DeepSeek's reference encoder (MIT, `encoding/encoding.py` of the 1214 repository) written in Rust: system, user, assistant with and
without thinking, tools, parallel tool calls, tool results (merged into the user turn, in the calls' order when the
calls have ids), mid-conversation system messages, a numeric effort budget (`reasoning_effort` 1-100, or low / medium /
high / max = off / 50 / 75 / 100 here), pictures, `latest_reminder` and the task tokens. Its five test cases are in
`crates/tok/testdata/deepseek-dsml/v41/` (the same five as 1017's), and our output is byte-identical to them.

What 1214 changed against 1017 is only in tokenization: a control marker that appears in user, system or tool text
(`<｜User｜>`, `</think>`, `｜DSML｜`, ...) is plain text, not the control token (the reference's `tokenize_prompt`). A prompt
here is a string, so such text is wrapped in the private-use marks `LIT_OPEN` .. `LIT_CLOSE`, which `Tokenizer::encode` reads as
"these characters are text" and never emits (`dsml::literal`). The assistant's own eight grounding markers stay control
tokens, as in the reference. 1017 keeps its old reading (its reference had no such rule).

Tools: the request's tools go in the leading system turn (or an empty one), each schema as `json.dumps` writes it **in the
client's key order** - the server's JSON parse sorts keys, so `chat_with` takes the tools' text from the request body
(`nextsycl_tok::ordered_tools`), and an assistant call's `arguments` text likewise (`ordered_args`). A call's arguments
get `string="true"` from the tool's schema (`type: string`), else from their JSON (a value that parses as a number, a
list, ... is not a string).

Replies: the DSML block in the answer (`nextsycl_tok::dsml_tool_calls`, both dialects) becomes OpenAI `tool_calls`, several
at once, streamed as the other tool engines' are (`CALL_MARKS`); a call cut off before its closing tag is not a call.

Template selection: per model, by its file. `engine_arch` sends a file whose `general.version` is `1214` to `kind_1214`
(chat `deepseek41_1214_chat`), every other deepseek41 file to `kind` (chat `deepseek41_chat`: the plain 1017 prompt, byte for
byte, unless the conversation has tools, tool calls or tool results, then the same reference encoder without the marker rule).

## Left for the GPU bring-up

- `nextsycl llm serve` on shard 1-6 (test in prod, `~/src/waitfor.sh`, never beside the chat container): the second turn's
  request shows `reused` > 0; a tool call round trip (`tools` with two calls; the reply's `tool_calls` in the answer and,
  streamed, in the chunks); `reasoning_effort: 88`.
- The tokenizer check: 129,280 tokens, `<｜System｜>` 128799, `<｜User｜>` 128803, `<｜Assistant｜>` 128804, `<think>` 128821,
  `</think>` 128822, `｜DSML｜` 128825 (type 4), `<｜deepseek_image｜>` 129264: the same as 1017's file.
- Done 2026-12-15 (Speed, below): the replica of shards 2-5 on the 4 TB drive, `NS_DS41_REPLICA` + `NS_DS41_REPLICA_SHARE` 30
  in both cards.
- Vision: Unsloth's `mmproj-F16.gguf` (1.0 GB) is llama.cpp's clip form; the engine's `*.vision.gguf` sidecar is its own
  (`deepseek4.sidecar` = `vision`, tensors under `vision.*`; docs/ports/deepseek41.md, Vision), so it does not read it as it is.
  The 1017 sidecar (the VQ repository's `DeepSeek-V4.1-Flash.vision.gguf`) may serve 1214 if the ViT and aligner are unchanged:
  compare tensors with the mmproj's before relying on it.

## Speed (2026-12-15: the replica, a 1214 expert profile)

Harness (`/var/mnt/4TBSSD/ds1214-work` on hardac1: `batch.sh JOBS`, `sum.py LABELS`, `prof.py`): the build copy of main
(d032f81c) as `llm generate <shard 1> --ctx 131072 --gpu 0,1 --ignore-eos`, greedy, a fresh process a run, the card's env
(exact or `-fast`), each run on a fresh copy of the profile file it names (generate writes its requests into it). Prompts:
short (the lighthouse story, 20 tokens), code (1,634), doc3k (3,924), p8k (11,756: deepseek41-unsloth.md to summarize),
long32k (28,742). "Steady" = decode's ms a token over steps 256-511. pp = prompt tokens/s, tg = generated tokens/s; doc3k is
three runs (the median), the other rungs one run each. Placement and reads are deterministic for an exact card, so runs of
one setting repeat to ~0.5%.

| rung (tokens out) | exact before | exact after | `-fast` before | `-fast` after |
|---|---|---|---|---|
| short (256) | tg 17.50 | tg 19.25 | tg 25.39 | tg 26.87 |
| code, 1,634 (256) | pp 148.8, tg 14.46 | pp 176.0, tg 16.55 | pp 270.6, tg 21.34 | pp 284.8, tg 24.40 |
| doc3k, 3,924 (512), n = 3 | pp 243.2, tg 15.80, steady 54.15 ms | pp 283.1, tg 18.35, steady 50.36 ms | pp 365.1, tg 23.23, steady 37.91 ms | pp 362.4, tg 26.44, steady 35.98 ms |
| p8k, 11,756 (128) | pp 416.0, tg 11.32 | pp 454.0, tg 13.97 | pp 458.8, tg 16.55 | pp 512.1, tg 22.96 |
| long32k, 28,742 (128) | pp 568.9, tg 11.21 | pp 628.4, tg 13.49 | pp 621.3, tg 17.14 | pp 639.4, tg 22.74 |

"Before" = the cards as deployed (no replica) with production's profile file of 2026-12-14 23:12 (12,964 lines, mostly
1017's ranking plus another model's layers 40-44). "After" = both changes below. The exact cards' text is the same md5 at
every rung before and after (doc3k 32930ba1, short 7d43a759, code d7c3082b, p8k ad8a2e49, long32k 82d64dcd).

**The replica** (`NS_DS41_REPLICA=/var/mnt/4TBSSD/nextsycl-models/deepseek-v4.1-flash-1214-unsloth-iq2xxs/replica`,
`NS_DS41_REPLICA_SHARE=30`, with `NS_DS41_SPLIT_READ`'s default 0.4; shards 2-5 copied and sha256-checked against the card):
exact doc3k pp 243.2 -> 278.0, tg 15.80 -> 17.50, steady 54.15 -> 50.44 ms (n = 3 each); p8k pp 416 -> 471, tg 11.3 -> 13.3;
long32k pp 569 -> 615, tg 11.2 -> 13.4; `-fast` doc3k tg 23.23 -> 25.23. In both cards.

**A 1214 expert profile.** Production's profile is a data file the server only reads (`expert-profile-<card id>.txt` in
`~/.cache/nextsycl/prompts`; only `generate` writes one), and the `-fast` card had none (a first load copies the shared
`expert-profile.txt`, another model's). Candidates, each exact with the replica, effort high, 384 tokens, on four prompts no
profile saw (a German how-to, a Go program, a history question, a chat question) and short and code:

| profile | tg h1 / h2 / h3 / h4 / short / code | decode file reads a token (steady) h1 / h2 / h3 / h4 / short / code / doc3k |
|---|---|---|
| production's (1017-like) | 18.06 / 18.19 / 19.70 / 19.67 / 19.64 / 17.45 | 6.16 / 6.39 / 4.48 / 4.60 / 6.22 / 5.37 / 6.41 |
| 14 varied prompts merged (prose, Python, TypeScript, C++, SQL, tech, review, chat, tool calls, zh, fr, ja, es, math; 640 tokens each, effort high), each run the same total weight | 19.47 / 18.88 / 20.42 / 20.24 / 19.65 / 17.77 | 6.05 / 6.45 / 4.58 / 4.83 / 6.60 / 5.45 / 6.52 |
| the same + 1214's bring-up profile x4 | 20.68 / 19.07 / 20.38 / 20.19 / 19.74 / 17.83 | 5.96 / 6.29 / 4.47 / 4.79 / 6.53 / 5.43 / 6.35 |
| **1214's bring-up profile** (the build copy's, 11,271 experts, 1214's own decode requests) | **20.53 / 19.32 / 20.21 / 20.43 / 20.06 / 18.23** | **5.83 / 6.04 / 4.23 / 4.19 / 6.07 / 5.23 / 6.15** |

The bring-up profile has the fewest reads on all seven and the best tg on five; it is installed for both cards (production's
old file kept as `.bak-20261215`). The merged profile covered more of a held-out run's requests in its top 2,340 / 6,600
(leave-one-out 0.40 / 0.71 against production's 0.27 / 0.59) yet read more in steady decode: the tiers follow the text (LRU),
so what persists from a profile is mostly each store's share of VRAM and host slots, not which experts start there.
`-fast` perplexity (teacher-forced, 700 tokens, `--score`) moves with the placement, which decides which cold experts are left
out: score1 / score2 3.752 / 4.228 with production's profile, 3.776 / 4.248 with the new one (+0.6 / +0.5%); exact 3.661 /
4.077.

**A bug on the way:** the stores' fill order sorted by the profile weight cast to an integer, so a profile of small weights
(the merged one normalized to 1,000 a run: most entries 0.1-0.9) ranked nearly every expert 0 and filled VRAM in layer order
(steady reads 7.29 against 6.41 at first). Now compared as floats (`profile_w`, a stable sort; only the placement changes): the same small-weight file then
reads 6.27 a token (7.29 before), and with the installed profile the fixed build gives the same reads (6.15), md5s (exact
doc3k 32930ba1, code d7c3082b; `-fast` doc3k 4a58fe56) and speed (tg 18.35 / 26.29).
glm5next and deepseek4 sort the same way (`as u64`); their profiles are raw counts, so it matters little there.

**Measured and not kept:**

- 1214's read-ahead guess hit rates (`NS_PROFILE=1`, 9,690 decode layers): 0.93 0.85 0.76 0.64 0.52 0.38 0.28 0.19 0.15 0.12
  against `GUESS_HIT`'s 0.97 0.91 0.84 0.71 0.55 0.40 0.26 0.19 (1017). At `NS_DS41_FILE_AHEAD_P` 0.4 the only rank that
  changes side is the 6th (0.40 -> 0.38); `NS_DS41_FILE_AHEAD_P=0.45` (the same as the table recalibrated) read the same
  experts: exact doc3k tg 17.52 against 17.50, steady 50.40 against 50.44 (n = 2-3), `-fast` 24.14 against 25.23 (one run with
  a burst). The table stays.
- `SYCL_UR_USE_LEVEL_ZERO_V2=1` (tricks item 31): exact doc3k tg 17.51 against 17.50, steady 50.42 against 50.44 (n = 2).
- Prompt chunks of 32,768 (the cheap bound for tricks item 1, one MoE pass over the whole 28.7K prompt): the B70 cannot
  hold the pass (a 2.2 GiB allocation failed after load; the process ended cleanly). Item 1 itself (a layer's MoE over a group
  of chunks) stays open: at long32k 20,774 experts were read from the drive in the run (prompt and 128 decode tokens);
  if about half are the second chunk re-reading the first's (not measured apart), the bound is roughly pp 630 -> ~850 at 29K
  tokens, more on longer prompts, nothing below 16K.

## Speed round 2 (2026-12-15): the fourteen tricks

The user's list, each implemented or bounded and timed, kept only if faster beyond the run-to-run spread and exact.
Harness as above (`ds1214-work`: `batch.sh`, and `batch2.sh` / `batch3.sh` with `SPEC=` (spec-check), `KERN=` (`llm kernels`),
`CMD=` and `UT=` (unitrace) runs; `utdiff.py` subtracts two unitrace `-d` tables, a 64- and a 576-token run of one prompt,
into device ms a decode token by kernel). The baseline is main (90f286ec) with the cards' env; every decode decision on
doc3k steady (steps 256-511), interleaved with the baseline in one lock window. Undisturbed runs of one setting repeat to
~0.1-0.3 ms steady here (a busy box adds windows of 70-130 ms: such runs are named and left out).

**Where a steady token goes on 1214** (`NS_DS41_BREAKDOWN=1 NS_PROFILE=gpu`, doc3k, steps 256-511; ms a token):

| | exact B70 | exact B65 | `-fast` B70 | `-fast` B65 |
|---|---:|---:|---:|---:|
| attention half | 11.18 | 7.50 | 8.95 | 6.62 |
| router + VRAM experts + shared | 8.09 | 7.45 | 7.30 | 7.31 |
| read back + host routing (idle) | 0.00 | 0.00 | 0.00 | 0.00 |
| host turn: drive reads, swaps (idle) | 4.93 | 2.26 | 0.95 | 0.74 |
| copy wait (idle) | 4.15 | 1.05 | 0.93 | 0.36 |
| other products + combine | 1.07 | 0.41 | 0.38 | 0.19 |
| card span | 29.57 | 18.77 | 18.64 | 15.31 |
| wall (stamps on) | 52.11 | | 37.70 | |

Kernel time a token from unitrace (both cards, 512 tokens' difference): exact 35.9 ms of kernels (and 30 copies up, 9.6 ms,
30 down, 10.2 ms, on the copy lanes), against 35.8 ms of non-idle segments in the breakdown; `-fast` 31.6 ms against 30.9.
So the compute segments hold no launch gaps worth a graph. Largest kernels, exact: Q8_0 dense products (q80_wide 5.6 ms,
q80_multi 4.3), Q6_K (q6k_wide 4.3, q6k_multi 1.4), the routed experts' split-Q8 products ~10.5, attention 1.6, the routers'
float32 gemv2 1.3; `-fast`: the q4_K dense products 10.7 ms (q4k_rows 8.8 + q4k_rows2 1.95), experts ~9.6.

**The fourteen, in the user's order** (doc3k steady ms, median of n runs, against the baseline's runs of the same window):

1. **Matrix-vector products on the tensor cores (the `-fast` card's q4_K).** Bound (`llm kernels`, `NS_DS41_MMV_BENCH`,
   a layer's dense products at one column): this engine's float32 q4_K kernel is ALU-bound on both cards - cold (8 layers in
   turn) q_b 221 GB/s B70 / 170 B65, Kv 86 / 63, q_a 108 / 122 - and a layer's eight q4_K products take longer than the file's
   Q8_0 ones on the B65 (L20 473 against 422 us) and about as long on the B70 (355 / 342). Unitrace: the q4_K products are
   10.7 ms of the `-fast` card's 31.6 ms of kernels a token. The int8 path that exists (`NS_DS41_Q4K=0`: Q8_1 activations and
   the shared dp4a product, a launch per o_a group): `-fast` doc3k steady 35.95 -> 36.92 ms (n = 3 each), tg 26.42 -> 25.87;
   perplexity score1 / score2 3.785 / 4.249 -> 3.793 / 4.193. Lost. Two more forms, measured end to end
   (doc3k, n = 3 each, `-fast`): the dense matrices left in the file's Q8_0 / Q6_K (`NS_DS41_DENSE_Q4K=0`: the bench's faster
   Q8_0 products, but twice the bytes) 39.11 ms against 35.97, o_a and o_b alone in q4_K 37.12; and the q4_K products on
   this silo's split-Q8 dp4a kernel (mmvq.cpp's WideQ4K, one quantization for q_a + kv and gate + up, o_a's groups as one
   launch's entries; built as `NS_DS41_DENSE_SQ8`, removed) 40.06 ms, without the shared down 42.62 - the one-big-entry table
   spreads a matrix's rows worse than the q4_K kernel's sub-group a row. A DPAS (XMX) form would have to beat the float32
   kernel's 10.7 ms on int8 or fp16 activations - both an approximation the card does not have; with the two int8 forms
   losing, not built. Dropped; the open item stays (the bound: ~10.7 ms of q4_K a token at 120-340 GB/s, the cards' ~500).
2. **A verify pass costing about one token.** The 1214 DSpark drafter exists (Unsloth's `dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf`,
   revision d84dcdef, sha256 adb95a4e...c887 checked; `/var/mnt/2TBSSD/ds1214-dspark/`). Timed: a 2-row pass 89.6 ms, a 3-row
   pass 127.9 ms against 49.1 ms for one token (code, steady): each row brings its experts (reads a pass 11.8 / 28.1 against 6.5
   a token). With item 14 the drafts give the served text exactly; 256 tokens, one run each:

   | | code (1,634): tg, drafts kept | prose (short): tg, drafts kept |
   |---|---|---|
   | plain (served, no towers) | 16.47 | 19.16 |
   | towers loaded, no drafts | 15.26 | 16.14 |
   | 1 draft | 16.63, 122 / 134 | 15.53, 93 / 162 |
   | 2 drafts | 17.69, 163 / 180 | 17.21, 118 / 223 |
   | stop + adaptive, up to 4 (`NS_DS41_DRAFT_STOP=1 NS_DS41_DRAFTS=4`) | **17.89 (+8.6%)**, 158 / 171 | 17.94 (-6.4%), 97 / 167 |

   Every one of these texts is the plain card's md5 (code d7c3082b, short 7d43a759). Not a default (prose loses; the towers take
   6.7 GB of VRAM); a code card could take it (`NS_DS41_MTP=1 NS_DS41_DRAFTER=... NS_DS41_DRAFT_STOP=1 NS_DS41_DRAFTS=4`).
3. **One graph per decode pass.** Bound: the breakdown's compute segments (35.8 ms a token exact, 30.9 `-fast`) equal the
   kernels' own device time from unitrace (35.9 / 31.6 ms): there are no launch gaps for a graph to close, and the host submits
   the attention half in 2.9 / 0.9 ms against its 11.2 / 7.5 ms on the cards. Not built.
4. **Split attention for decode.** Already there (`NS_DS41_ATTN_SPLIT`, the XMX split form with a merge). The attention half
   is flat with context - 18.7 ms (both cards) at 3.9K, 18.7 at 11.8K, 19.0 at 28.7K - and the attention kernel itself 1.6 ms a
   token (unitrace): the indexer's top-k keys bound the cells, so nothing grows to split further. Not changed.
5. **Greedy argmax on the GPU** (`NS_DS41_GPU_ARGMAX=1`): steady 50.16 / 50.21 / 50.24 / 50.21 / 49.81 / 49.91 against base
   50.51 / 50.44 / 50.44 / 50.06 / 49.94 (two windows, five or six runs; one disturbed base run left out): -0.15 to -0.35 ms paired,
   median -0.26 ms, under the 0.5 ms bar. Same text. Off.
6. **A second stream / overlap.** The idle segments are the host turn (drive reads, 4.9 / 2.3 ms) and copy waits (4.2 /
   1.1 ms); as on 1017, nothing routing-independent is left to put there (the routers and guesses already run before the read
   back, which is 0.00 ms idle). Not built.
7. **A pool of free VRAM slots for swaps.** Already there (`NS_DS41_SPARE`, 8 a store). Measured: `SPARE=0` 55.17 ms (+4.7),
   16: 50.79 / 50.61 (+0.2, more reads: 6.26 against 6.15 a token). Kept at 8. The copy wait left (4.2 ms B70) is the up copies'
   own time: 30 a token, 9.6 ms on the lanes.
8. **Radix top-k for the indexer.** Already a radix select below 196K keys (two levels above). Bound: the top-k is 0.21 s of the
   29K prompt's ~80 s of device time (unitrace), and at 32K keys 1.0 ms per 1,024 rows against 7.7 ms of scores (B70;
   `NS_DS41_IDX_BENCH`, now runnable on the Unsloth form); decode 0.23 ms a token. Not changed.
9. **The expert cache following decode.** Decode already swaps every miss into VRAM and the host tier is LRU. One more
   change tried: a prompt pass's experts moved out of the lent slots kept in host memory and copied back up at decode
   (`NS_DS41_RESTORE`): it found 4-8 experts a run to restore (a 16K-chunk pass takes back almost nothing that was in use),
   steady 50.41 against 50.35 ms, `-fast` the same. Reverted.
10. **Host experts copied up during prompts (the staging ring).** There, 24 slots. `NS_DS41_PROMPT_RING=48`: pp 309.7 / 297.2 /
   274.7 against the base's 263-307 (pp spread ~8% run to run), decode slower (50.37 ms: the ring's VRAM is out of the stores,
   reads 6.29 against 6.15); 12: pp 247. The waves are bound by the drive's reads (`NS_DS41_PIPE_LOG=2`: a layer's ~40 VRAM
   experts 20 ms, its ~280 others in 24-28 waves 180-270 ms). Kept at 24.
11. **Grouped tensor-core expert products for prompts.** The Unsloth form's experts are expanded to fp16 and multiplied by
   oneMKL (the XMX product from indices is the VQ file's). Bound: leaving the expansion out (`NS_DS41_BOUND_NODEQ=1`, wrong
   output; prompt only, two runs each) pp doc3k 288 -> 744, p8k 471 -> 749, long32k 626 -> 932. But the expansion is also what
   waits for an expert's staged copy, so that bound holds the prompt's copy waits too. Split them: the expansion kernel
   rewritten (`NS_DS41_DEQ_V=2`: a fixed grid of work-groups, the type's grid into local memory once a work-group instead of
   once per 4 KB of output, 32-bit indices, 16-byte stores; the same values) is 1.8x faster on the device (unitrace at 29K:
   11.0 -> 6.0 s summed over both cards) and moves pp only p8k 454.6 -> 462.3 (medians of 5 / 4), long32k 631 -> 639 (4 each),
   doc3k within its noise: most of the bound is the copies, which the drive's reads set. Kept the faster expansion (exact,
   every md5 the same); the product from the blocks (tricks item 20) not built - its prize is small next to the copies,
   and it would change the prompt's sums (the exact card's text).
12. **2048-row prompt passes** (`NS_PREFILL_CHUNK=2048`): doc3k pp 229 against ~280, p8k pp 271 against 473 (-43%). Dropped.
   (The text differs too: chunking changes the prompt's sums.)
13. **The two-launch mHC read** (`NS_DS41_FUSE2=8`): 50.23 / 50.17 / 50.41 / 49.99 / 49.95 / 49.89 against the base above:
   median -0.25 ms; with the GPU argmax 49.80 / 49.85 / 49.79 (-0.3 against that window's base). Same text. Under the bar, off.
14. **Exact verify rows.** Found and fixed (kept, `NS_DS41_ROW_EXACT`, default on): three things differed with the row
   count - (a) an expert two rows share went to the float32 multi-column kernel instead of the split-Q8 one-column one, (b) the
   router and the next layer's guess (float32) ran as per-row oneMKL GEMMs instead of the one-token `gemv2`, (c) the host's
   routing took sqrt(softplus) from libm where one-token decode routes on the GPU. Now an expert's rows are one-column
   entries, the router pair runs a row at a time on `gemv2`, and the host-routed rows' sqrt(softplus) comes from the GPU
   (`ns_ds41_sqrt_softplus`, route1's expression). spec-check (short prompt, 40 tokens): 2-row passes max |diff| 1.0e-1 of the
   logits and 8 of 78 top-1 flips before, **0 and 0** after; 3-row passes 0 of 114. Batches stay exact and as fast (batch-check
   4 x 64: 18.26 against 18.18 tok/s together). Single-token decode is untouched (every plain md5 the same).

**Kept this round:** `NS_DS41_ROW_EXACT` (item 14, default on; 72bac62c) and `NS_DS41_DEQ_V=2` (item 11's measurement,
default on; 0e63d131). Neither changes a one-token decode or a prompt's numbers: every exact md5 is main's.

| rung (tokens out) | exact, main (this window) | exact, round 2 | `-fast`, main | `-fast`, round 2 |
|---|---|---|---|---|
| short (256) | tg 19.16 | tg 19.19 (7d43a759) | tg 26.87 (round 1) | tg 26.87 |
| code, 1,634 (256) | pp 196.9, tg 16.57 | pp 197.3, tg 16.48 (d7c3082b) | pp 291.1, tg 24.45 | pp 288.9, tg 24.41 |
| doc3k, 3,924 (512) | pp 304.8, tg 18.34, steady 50.35 ms (n = 3) | pp 304.7, tg 18.37, steady 50.34 (n = 3; 32930ba1) | pp 405.6, tg 26.42, steady 35.95 (n = 3) | pp 369-407, tg 26.44, steady 35.98 |
| p8k, 11,756 (128) | pp 454.5, tg 15.03 | pp 459.8, tg 15.04 (ad8a2e49) | pp 512.1, tg 22.96 (round 1) | pp 514.5, tg 22.82 |
| long32k, 28,742 (128) | pp 632.6, tg 15.03 | pp 652.2, tg 14.99 (82d64dcd) | pp 639.4, tg 22.74 (round 1) | pp 676.8, tg 20.52 (one run) |

(The long rungs' tg at 128 tokens moves by ~1 tok/s run to run with the box; the prompt-only medians above are the pp
evidence. The `-fast` long32k tg is a single run beside the round-1 number; not a regression the code could cause - nothing
on its decode path changed.) The drafting option (item 2) is exact now and +8.6% on code, -6.4% on prose.

## Speed round 3: the -fast card's q4_K products on XMX

Round 2's item 1, built (`kernels/llm/deepseek41/silo/q4k.cpp`, `q4k_xmx`; `NS_DS41_Q4K_XMX`, default on). The float32
kernel was not short of bandwidth but of threads and instructions: a sub-group did 4 rows with 16 lanes over K, so q_a + kv
(1,792 rows) launched 448 sub-groups for a card of 2,048 (B70) hardware threads, and q_b's 1,280 inputs (20 quarter-blocks)
left lanes 4-15 idle half the time; every weight cost a shift, a mask, a conversion and an FMA.

**The kernel.** An ESIMD thread takes 16 rows and a slice of the blocks. A block's 16 rows come in as five 2D block loads:
d, dmin and the scales (4 dwords x 16 rows), and the 128 bytes of nibbles as four transposed loads of 8 dwords x 16 rows -
which is already DPAS's packed B operand (a dword a row, 16 rows across), provided each dword's bytes are taken as the pairs
(0, 2) and (1, 3): `(T >> s) & 0x000F000F | 0x64006400` is two halves 1024 + q, exact, for the cost of three vector ops a
dword (no int-to-float conversion). x goes to half once a block (its even values one A operand, its odd the other); a
sub-block is two fp16 DPAS (8 x 1 x 16, RepeatCount = columns), its 1024 x sum(x_half) taken off, times the row's 6-bit scale;
the mins against x's float32 sums. A work-group's threads split a tile's blocks (S of them) and add their partial sums
through local memory in a fixed order. With RepeatCount = the column count a column's sums are the same for 1..8 columns
(checked bit for bit: column 0 of a 3-column product equals the 1-column one on every matrix, both cards), so the verify-row
property `NS_DS41_ROW_EXACT` wants holds for these products too; the exact cards never run them (no `NS_DS41_DENSE_Q4K`).

**Accuracy** (standalone bench on layer 1's q4_K cache files and random blocks, against a float64 product of the same q4_K
weights): float32 kernel rel. rms error 1-3e-7, XMX 1-5e-4 (x's rounding to half; the int8 Q8_1 path of round 2 was ~4e-3,
and q4_K itself against the file's Q8_0 ~4e-3). Splitting x into two halves (hi + lo, twice the DPAS) brought it to ~1-2e-5
for 3-8% more time; not kept. Perplexity (`--score`, 700 tokens, teacher-forced) below.

**Speed, one matrix, cold** (copies past the caches, us; float32 -> XMX at the chosen S):

| product [rows x cols] | B70 float32 | B70 XMX | B65 float32 | B65 XMX |
|---|---:|---:|---:|---:|
| q_a + kv, one launch [1280 + 512 x 5120] | 23.2 | 12.7 (S 4) | 27.5 | 14.9 |
| q_b [32768 x 1280] | 67.4 | 46.6 (S 3) | 99.6 | 49.1 |
| o_a, 8 groups [8192 x 4096] | 44.1 | 42.2 (S 2) | 70.0 | 46.3 |
| o_b [5120 x 8192] | 57.4 | 47.8 (S 2) | 72.9 | 45.5 |
| shared gate + up, one launch [2304 + 2304 x 5120] | 34.8 | 27.6 (S 3) | 46.5 | 30.2 |
| shared down [5120 x 2304] | 21.0 | 15.1 (S 1) | 27.4 | 16.1 |
| a layer | 247.9 | 191.9 | 343.9 | 202.1 |

The XMX form reads at 400-520 GB/s where the float32 one read 190-410. S (threads a tile) is by shape: three for q_b's five
blocks, else ~640 threads with at least 5 blocks a thread (`NS_DS41_Q4K_XMX_S` / `_TT` to override); the sweep's best on
each card is within ~2 us of it except o_a on the B65 (S 1: 42.9). Measured and not kept: the next block's loads issued
before this block's arithmetic (no gain, 2-10% slower on the B65); the hi/lo split above.

**End to end** (`-fast`, doc3k, 512 tokens, interleaved in one lock window, n = 3 each):

| | float32 (`NS_DS41_Q4K_XMX=0`) | XMX |
|---|---|---|
| steady ms a token (steps 256-511) | 35.91 / 35.84 / 35.84 | 33.55 / 33.55 / 33.56 |
| tg | 26.45 / 26.52 / 26.48 | 26.53 / 28.29 / 28.28 |
| pp | 432.3 / 432.4 / 430.7 | 379.0 / 387.9 / 430.2 |

Steady **35.84 -> 33.55 ms (-2.29 ms, -6.4%)**, tg 26.48 -> 28.28 (medians; the first XMX run's tg and the first two
XMX runs' pp carry a disturbed first window, 91 ms, from the box). The kernel table's -56 us (B70) and -142 us (B65) a layer
would be more; the rest of a layer's 31.6 ms of kernels and the copies did not move. Text: `-fast` doc3k md5 4a58fe56 ->
7b35eb59 (an approximation's sums, expected). Perplexity, teacher-forced 700 tokens (`--score`, round 2's corpus):
score1 3.7848 -> 3.7846, score2 4.2492 -> 4.2069 - no loss (the score passes' 8-row q4_K products are faster too: 263 ->
210 ms a pass). The exact card (no q4_K) with the new silo: doc3k md5 32930ba1, unchanged.

A second window (`-fast`, one run each unless n given; float32 -> XMX): doc3k steady 35.86 / 41.16 (a disturbed run: two
56 ms windows) -> 33.58 / 33.51 ms, tg 26.47 -> 28.28 / 28.35; code tg 24.41 -> 26.44 (steady 37.23 -> 33.12); short tg
26.81 -> 29.14 (33.15 -> 30.82 ms); p8k tg 22.67 -> 24.15 (37.50 -> 34.95 ms). pp moved both ways (doc3k 370-432 float32,
348-430 XMX; code 304.8 -> 265.2; p8k 497.5 -> 531.7): a prompt's chunks of 64+ rows never call these kernels (fp16 GEMM),
so that is the box (three agents' runs and reads), not the change - not measured apart.
Not looked at: the other `-fast` products - the router pair and the next layer's guess are float32 `gemv2` (not q4_K), the
experts the split-Q8 / IQ2 kernels; neither has a q4_K form to move onto this kernel.

### Speed round 3: card balance and host routing

Harness: round 2's (`batch.sh`, `sum.py`) in `/var/mnt/4TBSSD/ds1214-r3-decode-work` on hardac1, the cards' env plus the
replica (share 30) and the installed profile, doc3k steady = decode ms a token over steps 256-511; runs of one window
interleaved. Labels: `s1-*` the split sweep, `p1-*`..`p5-*` the host turn.

**1. Card balance (`NS_SPLIT`, the layers on the B70).** The B70's larger share of a token (29.6 against 18.8 ms of card
span) is not a critical path one card waits on: one decode token runs the layers in order, the B70's 0-23 and then the
B65's 24-39, so the token is the sum of the two spans and moving layers only moves their cost. A layer costs about the same
on either card (attention half 0.47 ms a layer on both - latency, not the B70's 256 against 160 units; the experts' part
follows the layer's expert size and its misses). What a split does change is each card's VRAM a layer, so the misses.
Every legal cut near the middle (a part begins at a kv source 14 / 20 or an index source 24 / 28), exact doc3k 512:

| split (B70 layers) | steady ms (n) | file reads a token | md5 |
|---|---|---|---|
| 14 | 56.00 (1 clean of 2) | 7.75 | 68cbbbe1 |
| 20 | 50.82 / 50.88 / 51.04 | 6.44 | 9b83daca |
| **24 (default)** | **50.10 / 50.38** (a third disturbed) | **6.15** | **32930ba1** |
| 28 | 54.15 / 54.21 | 8.29 | 76c6eb09 |

Breakdown at 20 (`NS_DS41_BREAKDOWN`, steps 256-511): spans B70 21.7 / B65 26.5 ms (24: 29.4 / 18.6), the sum 48.2 against
48.0; the B65's 20 layers hold a smaller share of their (larger) experts and read more. 24 stays the default; nothing to
take to p8k / long32k. Every other split also changes the exact card's text (first at the 4th token, "a section-by-section"
against "a detailed, section-by-section"): a layer computed on the other card rounds differently (and at 24 the second card
reads kv source 20's mirrored keys) - a split change is a text change, which the exact card's md5s rule out anyway.
The pinned tier shared by the parts' expert bytes instead of their layer counts (`NS_DS41_PIN_BY=bytes`, built and
measured, removed): 50.38 / 50.48 / 50.81 ms against 50.08 / 49.94, reads 6.59 against 6.15. Dropped.

**2. The host turn.** What the host does a decode layer, per card (host counters, steady doc3k): the routing is the GPU's
(`route1`, its VRAM experts' products queued before the read back; the host's part 0.02 ms a token); the turn is the
misses - waiting for the reads ahead it takes (2.40 experts a token, 1.8 ms), the staged file reads (3.77 a token, 6.3 ms),
then the swaps' submission (24.2 copies up from the pinned tier, 6.2 from staging, 0.43 ms) - and the products then wait
on the device for the last copy up (copy wait 4.16 / 1.06 ms). No sync or lookup is left to move to the GPU: the waits are
the drives'. What could overlap: the misses were swapped in only after the layer's last file read, so the pinned tier's
copies up (which need no drive) and every file expert's copy waited for the slowest read.

`NS_DS41_PIPE_UP` (now default on; 0 the old order): a decode layer's misses from the pinned tier are copied up first (their copies run while the drives
read), the staged reads start at once and the reads ahead are waited for meanwhile, and each file expert's copy up is
queued as soon as its own read is in. Each expert's VRAM slot is fixed up front in the misses' order, so the placement does
not follow the reads' timing. Same experts, same products: md5s unchanged.

| | base | `NS_DS41_PIPE_UP=1` |
|---|---|---|
| exact doc3k steady, 3 windows (n = 3 each) | 50.08 / 50.05 (p1, p3) | 49.31 / 49.38; p2 49.57 (n = 2) |
| exact doc3k tg | 18.41 | 18.72 |
| exact p8k steady (n = 2), tg | 56.05, 14.98 | 55.08, 14.98 |
| exact long32k steady (n = 2), tg | 55.03, 14.39 | 53.88, 15.28 |
| `-fast` doc3k steady (n = 3), tg | 35.89, 26.46 | 35.85, 26.51 |
| `-draft` code tg (n = 1) | 17.83 | 18.51 |

md5s with it: doc3k 32930ba1, short 7d43a759, code d7c3082b, p8k ad8a2e49, long32k 82d64dcd, `-fast` doc3k 4a58fe56, `-draft`
code d7c3082b (the plain card's) - all the baselines'. Breakdown (doc3k): copy wait B70 4.16 -> 3.61, B65 1.06 -> 0.94 ms;
the host turn the same (4.8 / 2.0 ms: the drives). `-fast` reads 1.57 experts a token (cold-skip), so it has little to
overlap. The committed build (18338431), default against `NS_DS41_PIPE_UP=0`: doc3k steady 49.48 / 49.48 against 50.17 / 50.09 ms, tg 18.69 against 18.38; short tg 19.49 (7d43a759). pp is the prompt pass's, which it does not touch: p8k prompt-only 479.0 against 479.2 tok/s (medians of 4, interleaved).

Measured and not kept, with it on: the copies up alternating over both copy lanes (`NS_DS41_UP_LANES=2`, the downs' lane 0
too, a 16-byte join copy for the products' one ticket): 49.42 against 49.38 ms, copy wait 3.61 the same - the copies are not
one queue's limit. The pinned tier's prefetch from the guess (`NS_PREFETCH_P` 0.4 / 0.5 / 0.8 against 0.6, `NS_PREFETCH=16`):
49.73 / 49.84 / 49.29 / 49.67 against 49.57 (n = 2 each), within the noise. Left as they are.

Bound: what is left of the host turn is the drives' time for ~6.2 file experts a token (~10 MB each over the two drives);
fewer misses (more VRAM or host room a layer) or earlier reads (the guess's reads ahead, measured in round 1) are the
only levers, and the copy wait left (3.6 + 0.9 ms) is the copies' own time after the misses are known.

### Speed round 3: prompt passes

Harness: `/var/mnt/4TBSSD/r3p-work` on hardac1 (`batch.sh JOBS`: round 2's form with the replica in both modes, plus a
`/proc/diskstats` sample every 0.25 s of each run - `disk.py` gives each drive's read rate over the prompt; `pp.py` the waits
below), build copy `/var/mnt/4TBSSD/nscopy-r3-prompt`. Prompt-only runs (`--max 1`), exact card unless named.

**Where a prompt's time went** (main, p8k, 11,756 tokens, 24.5 s; the report's host counters): the pass thread waited
8.7 s for the routers' logits (the GPU busy), **9.0 s for drive reads** and 1.6 s for the Engram's rows. The drives were not
the limit: the P41 (6.6 GB/s) averaged 2.7 GB/s over the prompt, the P310 copy (5.1 GB/s) 1.2 GB/s (41% / 23%); long32k
2.95 / 1.28 GB/s with 22.8 s of read waits in 45 s. Two things kept the reads late:

- a layer has ~200-240 experts only the file holds, a half of the pinned prompt slots 160. The next layer's reads filled
  the half; the rest were read on the pass's thread a wave at a time (12 experts, then the GPU's queue ran dry). The layers'
  expert times in round 2's `NS_DS41_PIPE_LOG=2` log grow with that rest: ~210 ms at <= 200 file experts, ~300 at 230.
- the next layer's 160 reads were queued at the start of a layer and in one FIFO, so a layer's own late reads waited behind
  them.

**Kept** (each the same numbers - order of reads and waves only; every exact md5 below unchanged):

1. `NS_DS41_PROMPT_REFILL` (default 1): the rest are read on the reader pool into the pinned slots the layer's own waves
   give up (their copies up done, two waves back), the waves ordered host experts, then the file's being read, then the rest.
2. `NS_DS41_PROMPT_PRIO` (default 1): the reader pool takes a layer's own reads before reads for a later layer. Without it
   the refill reads queue behind the next layer's: p8k 485 against ~575 (one run; refill off 474).
3. `NS_DS41_PROMPT_AHEAD2` (default 1): once a layer's own reads are all started, the slots its waves give up take the
   **layer after next's** reads (the same half), so the drives work through the next layer's attention: long32k pp 765 ->
   788 (n = 4 each), p8k 589 -> 580 (n = 6 each: within the noise; it lowers p8k's read waits 3.1 -> 2.1 s, but p8k is mostly GPU-bound
   by then). The switch is the round-3 build's; off it the other changes give long32k ~765.
4. `NS_DS41_ENGRAM_DEDUP` (default 1): an Engram fetch reads each row once and copies the repeats - 17% / 29% / 31% of
   doc3k's / p8k's / long32k's rows; the Engram wait at p8k 2.8 -> 1.3 s, pp 558 -> 580 (n = 5 / 6).
5. The 1214 cards set `NS_DS41_PROMPT_PREFETCH_MIN=2048` (default 4096 stays for the other deepseek41 files): doc3k
   (3,924 tokens) now reads the next layer while it computes - pp 293 -> 306 (n = 5 each, 1024 in that test), read waits
   7.2 -> 3.1 s. Not lower: the code prompt (1,634 tokens) lost 16% with it (201 -> 168, n = 2, at 512) - a short prompt's
   layer does not use every expert the next-layer read takes.

| prompt (exact, pp; n = 3 each, base and new interleaved in one window) | main | round 3 | |
|---|---|---|---|
| doc3k, 3,924 | 287.5 | 319.1 | +11.0% |
| p8k, 11,756 | 479.9 | 596.0 | +24.2% |
| long32k, 28,742 | 635.3 | 792.6 | +24.8% |
| code, 1,634 | 182.1 | 179.6 | within the noise (n = 9 / 11 over four windows; both builds take 8.2 or 9.2 s - bimodal; nothing on its path changed but a 28-expert refill) |

`-fast` (its env, the same build; n = 2 each): p8k 508.6 -> 620.0 (+22%), long32k 694.1 -> 806.4 (+16%); doc3k 381.9 ->
373.5 with the 2,048 prefetch bar, so the `-fast` card keeps 4096 (its prompt leaves cold experts out, so a next layer read
whole is partly wasted). `-fast` doc3k's text is round 2's (4a58fe56, on this copy's float32 q4_K kernels).

Read waits: p8k 9.0 -> 2.2 s, long32k 22.8 -> 7.1 s, doc3k 7.5 -> 3.1 s; the P41's mean read rate over the prompt p8k
2.68 -> 3.36 GB/s, long32k 2.95 -> 3.71, doc3k 3.47 -> 4.66 (doc3k reads 68 -> 83 GB: the next layer is read whole).

**Measured, not kept:** `NS_DS41_PROMPT_EARLY=1` (a part's first layer read before it runs: the second GPU's while the first
works, a part's first during its last when another chunk follows): p8k 580 on against 596 off (n = 6 / 5), long32k 788 /
785 - left in, default off. `NS_DS41_PROMPT_FILES_FIRST=1` (file waves before host ones): 578 (n = 1). 64 prompt readers
(`NS_DS41_PROMPT_READERS`): 526, `NS_DS41_ENGRAM_READERS=128`: 544, `NS_DS41_REPLICA_SHARE=40`: 508 (each n = 1 against
558-597). A larger pinned tier (`NS_DS41_PIN_GIB` 34 -> 36, ~260 more experts in host memory): p8k 578.5 (n = 2) against 596
(n = 5), long32k 785.6 (n = 2) against 780.5 (n = 5) - no gain, and the memory rule leaves no room: MemAvailable's lowest point
in a run is 11.0-13.5 GiB with the card's 34 GiB (sampled every 0.25 s), 9.0-10.8 GiB with 36.

**What bounds it now:** the GPU. p8k under unitrace: 15.1 s of kernels in the 20.3 s prompt (attention 3.4 s, oneMKL's fp16
GEMMs 4.6 s, the experts' fp16 expansion 2.65 s, 4.1 s other), the copies up 4.5 s on the copy lanes beside them. Running the
expansion twice (`NS_DS41_DEQ_REPEAT=2`, a measurement switch) costs p8k 590 -> 549 (n = 1 / 2), long32k 764 -> 735: the
expansion is on the critical path now, worth at most ~5-7% if it cost nothing.

**Item 2, products from the blocks** (`ns_ds41_std_gemm` in `std.cpp`, `NS_DS41_STD_GEMM=N`: experts of at most N tokens;
default 0). vq_gemm's direct form for the ggml types: a sub-group takes 16 rows of W, each lane decodes 16 values of its row
(two of the type's groups, ggml's formulas, rounded to fp16 as the expansion rounds them) straight into a packed B tile and
multiplies 4 or 8 token tiles of x with it; 4 K slices a work-group. Against the expansion + oneMKL (`llm kernels`,
`NS_DS41_GEMM_BENCH=40,96,128,184,256,512`: an expert's gate|up and down, 8 experts in turn; agreement 2-3e-7 relative):

| a layer's types (gate / up / down) | B70 at 40 tokens | B70 at 184 | B65 at 40 | B65 at 184 |
|---|---|---|---|---|
| IQ1_S / IQ1_S / Q2_K (layer 0) | 288 -> 208 us (-28%) | 304 -> 605 (+99%) | 335 -> 365 (+9%) | 357 -> 1094 (+207%) |
| IQ2_XXS / IQ2_XXS / IQ2_S (10) | 393 -> 246 (-37%) | 404 -> 686 (+70%) | 547 -> 424 (-22%) | 563 -> 1306 (+132%) |
| IQ2_S / IQ2_S / IQ3_XXS (25, the B65's) | 313 -> 263 (-16%) | 330 -> 728 (+121%) | 380 -> 449 (+18%) | 398 -> 1353 (+240%) |

The decode is redone for every 64 tokens and costs more than the expansion's one pass plus oneMKL's GEMM past one tile; a
shared form (S sub-groups by the tokens, a unit decoded once into local memory for all of them) was flat with tokens but
~700 us an expert on the B70 at 96-256 tokens - twice the expansion - and was removed. So it can only pay for experts of a
few tokens, on the B70: at p8k / long32k the mean expert has ~180 / ~260 tokens. End to end with `NS_DS41_STD_GEMM=64`
(round 3's build, n = 2 each, interleaved): doc3k pp 309.4 against 321.2, p8k 581.3 / 585.9, code 181.5 / 200.4 (n = 1),
long32k 808.1 (n = 1) against 754-803 - no gain. **Not a default** (`NS_DS41_STD_GEMM` stays 0; the kernel and
`NS_DS41_GEMM_BENCH` are kept for the next try: the decode must be shared by more tokens without leaving the registers).

Quality (the text changes: the sums' order is not oneMKL's): doc3k as the prompt (its 3,924 tokens through the prompt path,
most experts under 64 tokens), then score1 / score2 teacher-forced after it (700 tokens each, `--score ... --ref` against the
default's dump): perplexity 3.6719 / 3.9786 default, 3.6099 / 3.9229 with `NS_DS41_STD_GEMM=64`, 3.6353 / 3.9509 with every
expert from the blocks; KL 0.010-0.011 a row, top-1 the same 94.4-95.9% - not worse. The default against its own dump: KL 0,
the same perplexity. The exact doc3k text with `NS_DS41_STD_GEMM=64`: md5 f1d59849 (512 tokens; default 32930ba1).

**Left:** at p8k the GPU is ~75% busy (15.1 s of kernels in 20.3 s); what remains of the read waits (2.2 s at p8k, 7.1 at
long32k) is mostly the first layers of each part and chunk, where nothing ran ahead (`NS_DS41_PROMPT_EARLY` did not pay as
built). The expansion is the next GPU item (~5-7% at most); an XMX product from the blocks only pays where an expert has
under ~64 tokens unless its decode is shared across more tokens than a sub-group's registers hold.

### Speed round 4: reviewer's experiments

The external review's "Experiments in priority order" (items 1-3, 5) and its prompt item (4), each bounded before
building; exact doc3k 512 tokens, steady = decode ms a token over steps 256-511, runs of one lock window interleaved.
Harness: `/var/mnt/4TBSSD/r4-speed-work` on hardac1 (round 3's `batch.sh` / `sum.py`, the exact card's env including
`NS_DS41_PROMPT_PREFETCH_MIN=2048`), build copy `/var/mnt/4TBSSD/nscopy-r4-speed`. Two measurement switches kept (884e5e25):
`NS_DS41_TRACE_READS` and `NS_DS41_BD_ATTN` (docs/environment.md). Nothing else kept: every exact md5 is main's.

**1. Finished reads stuck behind slower reads ahead.** `NS_DS41_PIPE_UP` waits for a layer's reads ahead in their listed
order before taking the staged reads' completions. Bound (`NS_DS41_TRACE_READS`, each staged read stamped when it ends and
again when its copy up is queued): **0.031 ms a token** waiting (the per-layer largest, summed: 0.028 ms) - the reads ahead
are not done when taken (5-10% are) and end about when the staged ones do. Built anyway since it was a few lines (a single
completion queue: each read ahead waited on its own thread into the staged reads' channel, `NS_DS41_ONE_QUEUE`): steady
49.88 / 49.86 against 49.71 / 49.75 ms (n = 2 each), md5 32930ba1. Removed.

**2. Lookahead across the card boundary.** The guess for layer l+1 runs only inside a part (`next_main` needs l+1 on the
same card), so layer 24 (the B65's first) and layer 0 get no reads ahead or prefetch. Per layer (`NS_DS41_TRACE_READS`,
a token over the whole 512-token run): layer 24 stages 0.143 file experts with 0.254 ms of file wait, against 0.06-0.10 staged
and 0.20-0.33 ms on layers 25-39 that do get reads ahead; layer 0 0.264 staged, 0.389 ms. Even taking layer 24's whole file
wait plus a share of the B65's copy wait (0.97 ms over 16 layers), the bound is ~0.3-0.4 ms a token, under the 0.5 ms bar,
and the existing guesses show why it would be less: their reads are issued one layer (~1.2 ms) ahead and an expert's read
takes about that long, so taken reads ahead still wait (0.06-0.15 ms a layer). Not built. Layer 0 has no input to guess
from before the token is sampled.
Sizing only, **sessions pipelined across the cards** (the B70 on session B's layers 0-23 while the B65 runs session A's
24-39): with the breakdown's spans (B70 30.0, B65 19.0 ms of a 49.7 ms token) the aggregate is bounded by the B70's stage,
~1.6x one session's tg (~30 against ~20 tok/s for two users), the drives' ~6 file experts a token a session fitting (7.2 ms
of host-turn reads a token). It needs a host thread a part, a scheduler handing sessions between the cards, and the expert
stores' tickets shared across two sessions in flight; batching rows already gives some of it (batch-check, 4 short
conversations: 18.3 against 14.7 tok/s). Not built.

**3. The exact attention path by shape** (`NS_DS41_BD_ATTN`, ms a token, the parts between stamps; with the stamps the
token is ~3.5 ms slower):

| card | Engram + mixes | q_a + kv | post | compressor | indexer | q_b | attend | o_a | o_b | rest (mirror, FFN mixes) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B70 (24 layers) | 1.05 | 0.65 | 0.17 | 0.32 | 0.46 | 2.16 | 1.37 | 1.89 | 2.19 | 0.86 |
| B65 (16 layers) | 0.37 | 0.54 | 0.13 | - | 0.48 | 1.81 | 0.98 | 1.36 | 1.43 | 0.40 |

The most expensive shapes are the dense Q8_0 / Q6_K products q_b, o_b, o_a (B70: 90 / 91 / 79 us a layer = ~490 / 490 /
450 GB/s). Cold kernel bench (`llm kernels`, 8 layers' matrices in turn): the shared wide kernels already read q_b and o_b at
561 / 546 GB/s (B70); the B65 at 436 / 458 (Q8_0) and 294 / 395 (Q6_K, layers 27+). Two exact forms built and timed, both
bit-identical (0 of every output differ; doc3k md5 32930ba1):
- **R rows a sub-group** (the reviewer's paired rows; `ns_ds41_q80_multi` / `q6k_multi` with each lane's R rows' blocks
  loaded before the products and the activation block loaded once; each row's lane sums and butterfly unchanged), the single
  products (q_b, o_b, shared down) routed onto it: B70 cold q_b 79.5 (shared) / 85.4 (R 1) / 83.9 (R 2) / 89.1 (R 4) us,
  o_b 81.7 / 85.6 / 98.4 / 84.8, Q6_K q_b 69.7 / 76.5 / 79.9 / 115.4; the B65 a few us better at R 2 on q_a and Q8_0 o_b only.
  End to end, steady: base 49.75 / 49.69, R 1 50.11, R 2 50.30 / 50.34, R 4 52.02 / 52.02 ms. Removed.
- **2-byte weight loads** instead of `load16_a2`'s two aligned loads and selects (the IQ3_XXS kernel's lesson): 3-6x slower
  on every shape, both cards (q_b B70 297 against 79 us). Removed.
The fused o_a / q_a + kv kernels (the silo's copy of the shared kernel's body) run 5-8% slower than the shared kernel on a
single matrix in the bench; the fusion's saved launches were measured worth more in round 1. What is left is the attention
kernel (attend 57 us a layer on the B70) and the B65's Q6_K products' arithmetic; no exact form found here.

**4. Prompt: expanded fragments reused across 64-token tiles.** The products from the blocks change a prompt's sums (round 3:
doc3k md5 f1d59849), so this is a `-fast`-only change behind the perplexity gate. Bound: the expansion on the critical path
is ~5-7% of pp at p8k / long32k (round 3's `NS_DS41_DEQ_REPEAT=2`), and only the B70's 24 layers would take it - at most ~3-4%
pp, from which the decode's own cost (now redone each 64 tokens: B70 IQ2_XXS layer at 184 tokens 686 us from the blocks
against 404 expansion + oneMKL) must still be recovered; round 3 measured two forms with no end-to-end gain. Not built.

**5. Exact IQ kernels.** The expert kernels already take two rows a sub-group and are bound by their arithmetic (the B65 / B70
time ratio ~1.6 = their units). Only the integer values' construction may change (the int8 dots are exact in any order). Tried
the signs' byte masks from a table in local memory (IQ2_XXS / IQ2_S / IQ3_XXS, `NS_DS41_SIGN_TAB`): a lookup instead of
the popcount and two multiplies a group. Slower everywhere: B70 IQ2_S down 79.0 -> 117.8 us, IQ3_XXS 74.7 -> 89.4, B65 IQ2_S
131.9 -> 202.2; exact doc3k steady 51.49 against 49.83 ms (md5 32930ba1). Removed. Not tried: q4k.cpp's aligned 2D block loads
(these blocks are 66 / 82 / 98 bytes, 2-byte aligned, and the dense kernels' 2-byte loads above lost badly).


### Review fixes (reviewer-suggester, 40224db9)

An outside review of 8d33ec45..40224db9 (source findings, nothing reproduced there) named eight correctness and cleanup
items. Each was checked against the code first, reproduced by a test where real (CPU unit tests with latches and hooks, no
sleeps, in `engine.rs`'s `reader_tests` / `store_tests` / `held_tests`, `lib.rs`'s `drafter_tests`, `ffi.rs`'s tests;
the GPU where it had to be), then fixed. Harness: `/var/mnt/4TBSSD/fx-work` on hardac1 (`batch.sh JOBS`: the cards' env at
40224db9, modes exact / fast / draft), build copy `/var/mnt/4TBSSD/nscopy-r4-fixes` (`dist-base` = 40224db9, `dist-fx` = the
fixes).

| # | finding | real? | test | fix |
|---|---|---|---|---|
| 1 | an unused prompt read (the next layer's guess its routing did not pick) still queued when its pinned slot is read into again | yes: nothing waited for it, and the readers take a layer's own reads before an older read for a later layer, so it could land after the newer one | `an_unused_later_read_never_lands_over_a_newer_one` (one reader held at a blocker; A later-queued into slot 0, B urgent into slot 0: without the fix the slot ends with A's bytes), `a_busy_slot_is_avoided_and_claimed_only_after_its_read` | the pinned prompt slots keep the read last writing each (`PStage`'s 4th part); `claim_slot` gives up its parts not started and waits for those under way (`RDone::quiesce`) before a new read is queued; free slots are taken first (`idle_first`); a failed submission ends every part (`send_all`) |
| 2 | the reader threads not joined at teardown | yes: detached, popping queued jobs after the stop flag, writing into buffers the part frees | `dropping_the_readers_joins_them_and_fails_the_queued`: without the fix the queued job's waiter hangs (run alone) and the whole group aborts with `corrupted size vs. prev_size` (writes into freed memory) | `FileReader` keeps its `JoinHandle`s; drop closes the queue, ends queued jobs failed, joins; `Part::drop` drops the reader first, then drains the GPU before its buffers go |
| 3 | a promotion's host source overwritten by its own copy down (`NS_DS41_HOST_LRU`, full tier, no spare slots) | yes (the cards run HOST_LRU=1; with 8 spare slots only layers with more misses than spares, e.g. verify rows, reach it) | `a_promotion_never_moves_its_victim_into_its_own_source`, `a_later_promotion_s_source_is_protected_too` (swap_in's bookkeeping in order: without the fix the VRAM slot gets the evicted expert's bytes); `places_ok` checks the loc / owner bijection | `protect_sources` marks every demanded host slot used this tick before any victim is chosen (ensure, prefetch); `host_victim` factored out; `NS_DS41_CHECK_PLACES=1` checks the store after each ensure. GPU: exact doc3k 256 and -draft code 128 with `NS_DS41_SPARE=0 NS_DS41_CHECK_PLACES=1` ran clean, text = the exact card's (prefix), drafts 79 of 85 |
| 4 | a failed read leaves staging slots held | yes (decode: `swap_pipelined`'s held slots and the older path's reads ahead stayed held for good) | `a_failed_read_gives_its_slots_back` (CPU, the helper only: no fault injection on the GPU) | `release_held` on every error path, after every read into those slots has ended |
| 5 | `NS_DS41_DRAFTER` naming a missing file ignored | yes: `is_file` filter, so the card loaded without drafts | five cases: unset (search), embedded towers / no drafts (ignored), a valid file, missing + dangling link + a folder (error naming it), unreadable (error; untestable as root - the build container skips it) | `pick_drafter`: set and wanted, it must open and be a file |
| 6 | `ns_ds41_std_gemm` required at bind time | yes: **40224db9's binary with the deployed (8d33ec45) silo fails every 1214 card's load** ("no ns_ds41_std_gemm") though `NS_DS41_STD_GEMM` defaults to 0 | GPU: base binary + production silo: load error; fixed binary + production silo: loads and runs; + `NS_DS41_STD_GEMM=64`: "needs ns_ds41_std_gemm, which the deepseek41 silo library lacks"; `std_gemm_is_needed_only_when_asked_for` | optional symbol (`own_opt!`), `std_gemm_ready` at load; `split > rows` rejected in ops.rs and std.cpp |
| 7 | decode's split attention: partials buffer fixed at 64 heads / 64 splits | yes: 72 heads at 8 rows (or `NS_DS41_ATTN_KB` small enough for past 64 splits) wrote past it | GPU, `llm kernels --gpu 1` with `NS_DS41_ATTN_CHECK=1` (8 rows x 4,096 cells, 64 splits, against a 9-row call): old silo 64 heads ok (2.4e-5), **72 heads `UR_RESULT_ERROR_DEVICE_LOST` and a B65 engine reset**; new silo 64 and 72 heads ok (2.36e-5 / 2.42e-5) | sized from the rows, heads and splits of the largest launch (`split_floats`), grown when needed (queue drained), keyed by GPU and context |
| 8 | prompt sets upload the same token table each wave | redundant, yes (identical bytes each set of a layer) | counters: p8k 1,065 uploads / 40 ring wraps -> 40 / 5, long32k 2,205 / 114 -> 80 / 26 | measured, **dropped**: prompt-only pp, NS_DS41_TOKMAP_ONCE 1 vs 0 over two windows (n = 6 each): p8k median 566 vs 579, long32k 790 vs 783 - noise, no 2% gain; the drains land where the GPU is the limit anyway |

Every exact md5 is the baseline's with the fixes (doc3k 32930ba1, short 7d43a759, code d7c3082b, p8k ad8a2e49, long32k
82d64dcd; -fast doc3k 7b35eb59; -draft code d7c3082b, drafts 158 of 171). Speed, paired against 40224db9 in one window
(n = 3, alternating): exact doc3k steady 49.69 -> 49.74 ms (tg 18.55 -> 18.54), pp 333.3 -> 333.8; p8k steady 55.60 -> 55.80 ms,
pp 552 -> 591 (one cold base run at 422; the pairs 574 / 598, 552 / 574) - within noise (that build also had item 8's single upload, itself measured neutral). Not verified: fault-injected read
failures on the GPU (finding 4 is tested on its helper), cancellation / unload with reads outstanding on the GPU (finding 2
is tested on the reader alone), the process-static partials buffer across a real device teardown (no such path in the
engine today).

### Timing round 5 (reviewer bounds)

Measurement only (nothing in the engine's behaviour changed): the outside reviewer's three bounds asked for before any
optimization is coded - exact single-user tg (A), exact pp (B), two-session sizing (C). Harness: `/var/mnt/4TBSSD/r5-bounds-work`
on hardac1 (round 4's `batch.sh` / `sum.py` and the exact card's env; `replay.py`, `cost.py`, `layers.py`, `bd.py`, `utgap.py`,
`pl2.py` added; tables in `tables/`, raw logs and traces in `out/`), build copy `/var/mnt/4TBSSD/nscopy-r5-bounds` (main ee19ba11 +
the switches below; the deployed silo). Split 24, the installed 1214 profile (a fresh copy a run), replica share 30. Every run's
text is the baseline's: doc3k 512 32930ba1 (n = 5), code 256 d7c3082b, code 512 a8d414ca (n = 5, its first 256 tokens d7c3082b's
text), p8k 128 ad8a2e49, long32k 128 82d64dcd.

Three measurement switches added (default off; docs/environment.md): `NS_DS41_TRACE_EXPERTS=path` (decode's expert placement, a
JSON line an event - each store's state, each layer's demand with the tier each expert was found in and the moves, each prefetch
and read ahead), `NS_DS41_BD_DUMP=path` (the breakdown a token a card), `NS_DS41_WAVE_TRACE=1` (a prompt's blocking waits for
file reads, with the time another read of the layer was done and, with `NS_PROFILE=gpu`, the time the GPU had run dry - a stamp
at each wait's start; the waits for a pinned slot's last copy likewise). The trace runs decode as fast as unstamped ones
(doc3k steady 49.88 / code 50.31 ms against 49.81 / 50.35), and the wave trace's p8k pp is the plain one's (566-574 against 562-573).

**A. Exact tg, 512 tokens.** Wall (unstamped, interleaved, n = 3 each; first = decode steps 0-255, steady = 256-511, ms a token):

| prompt | first 256 ms (tg) | steady 256 ms (tg) | file reads a token first / steady | whole run tg |
|---|---|---|---|---|
| doc3k | 58.20 / 58.21 / 57.91 (17.2) | 49.88 / 49.81 / 49.70 (20.1) | 11.13 / 6.15 | 18.51 / 18.51 / 18.59 |
| code | 59.90 / 59.88 / 59.99 (16.7) | 50.34 / 50.35 / 50.44 (19.9) | 12.50 / 6.36 | 18.14 / 18.14 / 18.11 |

Where the expert demand lands (`NS_DS41_TRACE_EXPERTS` run, a token; ahead = file reads ahead taken, staged = read by the layer
itself; file wait = the host's time waiting on the layer's file reads, ahead and staged - the demand wait, before the copies):

| | demand | VRAM (by a prefetch) | host | file: ahead / staged | MB read | reads ahead started / used | prefetched / used | host slots given back | moves down | file wait ms |
|---|---|---|---|---|---|---|---|---|---|---|
| doc3k first, B70 | 144 | 127.45 (5.71) | 8.78 | 2.98 / 4.80 | 70.2 | 8.49 / 2.98 | 8.53 / 5.71 | 3.36 | 23.18 | 10.94 |
| doc3k first, B65 | 96 | 90.73 (1.33) | 1.87 | 1.70 / 1.70 | 39.8 | 2.89 / 1.70 | 1.68 / 1.33 | 0.30 | 5.54 | 5.15 |
| doc3k steady, B70 | 144 | 129.54 (6.28) | 10.07 | 1.57 / 2.82 | 39.4 | 5.38 / 1.57 | 9.96 / 6.28 | 4.39 | 24.43 | 5.89 |
| doc3k steady, B65 | 96 | 92.21 (1.49) | 2.03 | 0.82 / 0.94 | 20.7 | 1.55 / 0.82 | 2.03 / 1.49 | 1.30 | 5.82 | 2.70 |
| code first, B70 | 144 | 128.16 (3.87) | 7.59 | 3.16 / 5.09 | 75.7 | 8.43 / 3.16 | 6.50 / 3.87 | 4.89 | 21.50 | 11.45 |
| code first, B65 | 96 | 89.65 (1.50) | 2.05 | 2.13 / 2.17 | 50.4 | 3.53 / 2.13 | 1.92 / 1.50 | 1.55 | 7.67 | 6.46 |
| code steady, B70 | 144 | 129.25 (5.79) | 10.11 | 1.73 / 2.91 | 42.7 | 5.42 / 1.73 | 9.66 / 5.79 | 4.64 | 24.41 | 6.25 |
| code steady, B65 | 96 | 91.90 (1.51) | 2.38 | 0.65 / 1.07 | 20.3 | 1.41 / 0.65 | 2.13 / 1.51 | 1.71 | 6.23 | 2.69 |

Per layer, doc3k steady (the other three in `tables/layers-{doc3k,code}.txt`):

| layer | VRAM (pf) | host | file ahead | file staged | MB | ahead started | given back | moves down | file wait ms |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 4.50(0.00) | 1.348 | 0.000 | 0.148 | 1.26 | 0.000 | 0.15 | 1.50 | 0.232 |
| 1 | 5.04(0.27) | 0.715 | 0.039 | 0.203 | 1.94 | 0.305 | 0.24 | 1.46 | 0.315 |
| 2 | 5.23(0.46) | 0.555 | 0.070 | 0.141 | 1.61 | 0.398 | 0.21 | 1.47 | 0.257 |
| 3 | 5.33(0.47) | 0.496 | 0.055 | 0.121 | 1.34 | 0.250 | 0.18 | 1.45 | 0.219 |
| 4 | 5.12(0.36) | 0.594 | 0.109 | 0.172 | 2.15 | 0.258 | 0.28 | 1.46 | 0.325 |
| 5 | 5.33(0.33) | 0.402 | 0.094 | 0.176 | 2.16 | 0.242 | 0.27 | 1.20 | 0.315 |
| 6 | 5.41(0.18) | 0.340 | 0.129 | 0.121 | 2.00 | 0.348 | 0.25 | 1.00 | 0.274 |
| 7 | 5.46(0.32) | 0.316 | 0.094 | 0.125 | 1.75 | 0.277 | 0.22 | 0.95 | 0.278 |
| 8 | 5.43(0.25) | 0.379 | 0.078 | 0.113 | 1.53 | 0.297 | 0.19 | 0.96 | 0.214 |
| 9 | 5.42(0.23) | 0.355 | 0.113 | 0.113 | 1.82 | 0.270 | 0.23 | 0.93 | 0.256 |
| 10 | 5.41(0.24) | 0.316 | 0.105 | 0.164 | 2.66 | 0.242 | 0.27 | 0.98 | 0.382 |
| 11 | 5.54(0.29) | 0.281 | 0.094 | 0.090 | 1.81 | 0.180 | 0.18 | 0.86 | 0.266 |
| 12 | 5.44(0.32) | 0.352 | 0.070 | 0.137 | 2.04 | 0.117 | 0.21 | 0.95 | 0.300 |
| 13 | 5.41(0.42) | 0.426 | 0.039 | 0.121 | 1.58 | 0.160 | 0.16 | 1.14 | 0.243 |
| 14 | 5.61(0.24) | 0.234 | 0.086 | 0.066 | 1.50 | 0.387 | 0.15 | 0.81 | 0.166 |
| 15 | 5.23(0.17) | 0.637 | 0.012 | 0.121 | 1.31 | 0.387 | 0.13 | 1.17 | 0.230 |
| 16 | 5.64(0.16) | 0.227 | 0.031 | 0.102 | 1.31 | 0.309 | 0.13 | 0.74 | 0.211 |
| 17 | 5.54(0.23) | 0.312 | 0.055 | 0.098 | 1.50 | 0.102 | 0.15 | 0.80 | 0.249 |
| 18 | 5.62(0.21) | 0.230 | 0.059 | 0.086 | 1.43 | 0.129 | 0.14 | 0.66 | 0.209 |
| 19 | 5.24(0.26) | 0.598 | 0.031 | 0.129 | 1.58 | 0.121 | 0.16 | 1.22 | 0.259 |
| 20 | 5.75(0.25) | 0.152 | 0.055 | 0.039 | 0.99 | 0.301 | 0.09 | 0.72 | 0.117 |
| 21 | 5.67(0.21) | 0.199 | 0.062 | 0.070 | 1.41 | 0.098 | 0.13 | 0.56 | 0.196 |
| 22 | 5.65(0.15) | 0.238 | 0.043 | 0.070 | 1.20 | 0.086 | 0.11 | 0.61 | 0.166 |
| 23 | 5.49(0.27) | 0.367 | 0.051 | 0.090 | 1.49 | 0.113 | 0.14 | 0.83 | 0.210 |
| 24 | 5.85(0.00) | 0.047 | 0.000 | 0.105 | 1.12 | 0.000 | 0.00 | 0.15 | 0.199 |
| 25 | 5.81(0.05) | 0.094 | 0.059 | 0.039 | 1.18 | 0.281 | 0.10 | 0.31 | 0.148 |
| 26 | 5.82(0.04) | 0.078 | 0.031 | 0.074 | 1.27 | 0.051 | 0.11 | 0.23 | 0.176 |
| 27 | 5.75(0.05) | 0.125 | 0.059 | 0.062 | 1.46 | 0.062 | 0.12 | 0.31 | 0.199 |
| 28 | 5.83(0.07) | 0.066 | 0.051 | 0.055 | 1.27 | 0.172 | 0.11 | 0.30 | 0.157 |
| 29 | 5.83(0.08) | 0.070 | 0.055 | 0.043 | 1.18 | 0.070 | 0.10 | 0.26 | 0.147 |
| 30 | 5.80(0.07) | 0.094 | 0.047 | 0.055 | 1.23 | 0.066 | 0.10 | 0.28 | 0.158 |
| 31 | 5.77(0.07) | 0.109 | 0.094 | 0.031 | 1.51 | 0.102 | 0.12 | 0.35 | 0.153 |
| 32 | 5.74(0.04) | 0.121 | 0.059 | 0.082 | 1.70 | 0.070 | 0.14 | 0.32 | 0.228 |
| 33 | 5.79(0.12) | 0.078 | 0.078 | 0.059 | 1.65 | 0.102 | 0.14 | 0.37 | 0.210 |
| 34 | 5.79(0.05) | 0.102 | 0.062 | 0.051 | 1.37 | 0.105 | 0.11 | 0.30 | 0.167 |
| 35 | 5.73(0.19) | 0.176 | 0.047 | 0.051 | 1.11 | 0.121 | 0.05 | 0.50 | 0.141 |
| 36 | 5.73(0.12) | 0.207 | 0.027 | 0.031 | 0.66 | 0.090 | 0.02 | 0.44 | 0.078 |
| 37 | 5.67(0.14) | 0.219 | 0.051 | 0.062 | 1.28 | 0.078 | 0.04 | 0.52 | 0.158 |
| 38 | 5.70(0.21) | 0.184 | 0.039 | 0.082 | 1.37 | 0.055 | 0.04 | 0.56 | 0.192 |
| 39 | 5.62(0.20) | 0.262 | 0.059 | 0.059 | 1.33 | 0.121 | 0.02 | 0.63 | 0.184 |

A layer call's file wait by its misses (steady, mean over calls): one staged read 1.78 ms (doc3k, n = 800) / 1.78 (code), one
read ahead taken 0.88 / 0.84, two staged 3.02 / 3.05, ahead + staged 2.06 / 2.10; least squares 0.32 + 0.62 x ahead + 1.41 x
staged ms (host misses 0.00: their copies are queued, not waited for). The breakdown's idle host turn (B70 5.06 + B65 2.16 ms
doc3k steady, `NS_DS41_BD_DUMP`) is 84% of the trace's file wait (8.59 ms); code 86%.

The host tier first gives a slot back to the file at decode step 15-395 by store (one B65 store never, doc3k) (VRAM lent slots and free host slots fill
first); before that the admission policy cannot matter.

**Offline replay of the host tier** (`replay.py`: the stores' ensure / swap / keep_spare / prefetch / host_victim re-implemented in
Python on the recorded demands and prefetch lists from each store's recorded state; its current policy reproduces **every one of
the 122,640 recorded tiers, both prompts (100.000%)**). File reads a token, and (`cost.py`) the host file wait saved, from the
measured per-call waits (the avoided reads taken from the staged first / from the reads ahead first):

| host victim policy | doc3k first / steady reads | saved ms, first / steady | code first / steady reads | saved ms, first / steady |
|---|---|---|---|---|
| current (LRU by when moved down) | 11.176 / 6.148 | - | 12.553 / 6.363 | - |
| least recently **demanded** first (an unused guess ranks by its last real demand), sources protected | 11.176 / 6.188 | 0 / -0.10..+0.02 | 12.553 / 6.367 | 0 / -0.05..+0.06 |
| unused guesses first, then LRU | 11.318 / 6.773 | -0.29..-0.08 / -1.17..-0.38 | 12.694 / 6.801 | -0.27..-0.10 / -0.92..-0.11 |
| fewest demands first (LFU) | 11.176 / 6.242 | 0 / -0.24..+0.02 | 12.553 / 6.363 | 0 / -0.05..+0.16 |
| oldest second-last demand first (LRU-2) | 11.176 / 6.234 | 0 / -0.22..+0.02 | 12.553 / 6.367 | 0 / -0.05..+0.15 |
| **oracle**: farthest next demand (Belady, host tier only) | 10.592 / 4.152 | 0.81..0.84 / 2.67..2.76 | 11.612 / 3.422 | 1.30..1.38 / 3.91..4.01 |
| floor: Belady on the whole VRAM + host capacity, demand fetch | 10.592 / 4.152 | | 11.612 / 3.422 | |

(The oracle equals the floor: VRAM keeps the recently used, so the farthest-next-use key is always a host one.) In wall time
(x 0.84-0.86 exposed) the oracle is ~0.7 / 2.3 ms a token (doc3k first / steady) and ~1.1 / 3.4 (code). **No online policy tried
recovers any of it**: the reviewer's (protect recently demanded keys over unused guesses, sources kept protected) moves -0.1 to
+0.06 ms a token; LFU and LRU-2 the same; putting unused guesses first loses 0.4-1.2 ms. The bar (> 1 ms a token recoverable) is
not met by the proposed policy; only a future-knowing order clears it.

So, the next bound asked for: **the experts' products against the cold bench** (unitrace `-d`, doc3k 576 minus 64 tokens over 512,
both cards together - the table does not split devices; `llm kernels --gpu N` with `NS_DS41_MMV_BENCH=1`: 6 experts a launch,
48 different experts cycled, split Q8 + its quantization):

| kernel (type, n_in blocks) | layers (card) | MB a token | decode ms a token (launches) | from the cold bench | decode / bench |
|---|---|---|---|---|---|
| IQ1_S gate+up (5) | 0-9 (B70) | 276.5 | 1.092 (15.6) | 1.039 (266 GB/s) | 1.05 |
| IQ2_XXS gate+up (5) | 10-23 (B70), 24 (B65) | 547.5 | 2.168 (21.4) | 2.153 (265 / 162) | 1.01 |
| IQ2_S gate+up (5) | 25-39 (B65) | 680.1 | 3.069 (18.5) | 3.193 (213) | 0.96 |
| Q2_K down (3) | 0 (B70) | 23.2 | 0.071 (1.8) | 0.061 (382) | 1.16 |
| IQ2_XS down (3) | 1, 5-9 (B70) | 122.8 | 0.526 (9.0) | 0.462 (266) | 1.14 |
| IQ2_XXS down (3) | 2-4 (B70) | 54.7 | 0.263 (4.8) | 0.230 (238) | 1.14 |
| IQ2_S down (3) | 10-19 (B70), 35-39 (B65) | 340.1 | 1.651 (21.3) | 1.449 (287 / 172) | 1.14 |
| IQ3_XXS down (3) | 20-23 (B70), 24-34 (B65) | 406.5 | 1.632 (18.6) | 1.589 (363 / 231) | 1.03 |
| **all routed experts** | | 2,451 | **10.47** | **10.18** | **1.03** |

The decode's expert products run at the cold bench's rates (0.29 ms a token apart in all: the downs 0.35 ms over, the gate+up 0.06 under); the bench
itself is 160-380 GB/s against the cards' ~608 / ~456 GB/s (round 4: the IQ kernels are bound by their arithmetic). No gap of
1 ms a token to target here.

**B. Exact pp, prompt-only runs.** Plain: p8k 573.4 / 562.4 (n = 2), long32k 768.7 / 776.3. `NS_DS41_WAVE_TRACE=1 NS_PROFILE=gpu`
(n = 3 each; the waits are the host blocking in a wave on a file expert's read, engine.rs `stage_up`):

| | pp | blocked on reads, s (waits) | of it another read of the layer done | GPU dry | **both** | pinned-slot copy waits, s (GPU dry) |
|---|---|---|---|---|---|---|
| p8k | 573.8 / 571.7 / 566.3 | 2.106 (434) / 2.031 (444) / 1.958 (434) | 2.045 / 1.973 / 1.900 | 1.023 / 0.987 / 0.954 | **1.010 / 0.968 / 0.936** | 3.95 / 4.02 / 4.11 (0.016) |
| long32k | 776.9 / 778.2 / 793.5 | 6.804 (860) / 6.930 (838) / 7.412 (928) | 6.570 / 6.755 / 7.213 | 4.365 / 4.504 / 4.815 | **4.267 / 4.428 / 4.713** | 8.08 / 7.99 / 7.77 (0.082) |

By card (p8k run 1): B70 blocked 1.20 s, both 0.65; B65 0.91, 0.36. long32k run 1: B70 3.95 / 2.66, B65 2.86 / 1.61. The
pinned-slot copy waits (a slot read into again only after its last copy up) are host waits on a busy GPU (dry 0.4% / 1% of them):
not exposed. Without `NS_PROFILE=gpu` (the GPU's state unknown) p8k blocked 1.66 s, 1.58 with another read done.
`NS_DS41_PIPE_LOG=2` (a GPU sync between a layer's parts; pp 573.0 / 772.5, the same as plain): p8k B70 attention 5.28 s, experts
5.32 (VRAM experts 0.85, 636 waves 3.85), B65 5.03 / 3.94 (0.80, 390 waves 2.54); long32k (two chunks, the cards pipelined: the
second waited 14.6 s for the first's chunk 0, 0 s for chunk 1) B70 attention 12.12 s, experts 14.51 (1,330 waves 10.94), B65
11.84 / 10.53 (797 waves 6.96).

Unitrace on p8k (`--chrome-device-logging`, pp 555 under it; `utgap.py`: the union of kernel intervals in each card's prompt window,
copies apart): B70 9.18 s window, kernels busy 7.33 s (80%), idle 1.85 s - 1.46 s of it in gaps of 1 ms or more (256 gaps);
B65 8.63 s, busy 7.46 (86%), idle 1.18 s, 0.95 s in gaps >= 1 ms (233). The copy engines ran 6.44 / 6.50 s of the windows. The
wave counter's GPU-dry waits (~1.0 s) are about 40% of the long idle gaps (2.41 s); the rest is the routing read back and the
part / layer starts.

So the ready-but-blocked time with an idle GPU is **0.94-1.01 s at p8k (4.6-4.9% of 20.5 s)** and 4.3-4.7 s at long32k (12% of
37 s): above the reviewer's 0.6 s bar **as an upper bound**. What part a ready-first order recovers is not measured: it fills a
dry gap only with the ready experts' products (~0.5 ms an expert on the B70: 636 waves of up to 12 in 3.85 s at p8k), and a layer still ends after its slowest
read, so where the drives set a layer's end the idle only moves.

Attention by shape on long32k: only the aggregate (unitrace `-d`, prompt-only, pp 705 under it): `attend_xmx<8, false, 16>`
8.31 s in 1,160 launches (mean 7.2 ms, shortest 0.17 ms), att_post 1.04 s, the indexer's scores 0.79 + 0.37 s (candidates), permute 0.84;
oneMKL's fp16 GEMMs ~11 s, the experts' expansion (dequant2) ~5.9 s; the copies up 10.3 s (H2D) on the copy engines. Per shape
(chunk 0 against chunk 1, a chunk's rows against its keys) not measured.

**C. Two sessions pipelined across the cards (sizing only).** Stage times from `NS_DS41_BD_DUMP` (doc3k as session A, code as B,
512 tokens each, per token; stamps on: the single session is 51.4 ms steady against 49.8 unstamped). `bd.py` replays A's and B's
tokens alternating, one session per card at a time (a token's B65 stage after its B70 stage, a session's next token after its
last). The stores shared by two sessions: the replay with both demand streams interleaved on one store (`replay.py A B`) reads
8.25 file experts a session-token steady against 6.26 alone (B70 x 1.39, B65 x 1.14) and copies up x 1.30 / 1.34 - applied to the
file and copy-wait parts of each stage. Drive contention: a file part overlapping the other card's stage slowed by the overlap
x (factor - 1); the read bench (`NS_DS41_READ_BENCH`, one drive, no replica): one expert O_DIRECT 1.9 ms (5.16 GB/s), 4 in flight
4.9 ms an expert (6.33 GB/s, buffered) - roughly 1.3-1.6 for two at once (an interpolation, not measured). First 256: the replay's
factors are x 1.12 / 0.94 (reads) and 1.29 / 1.14 (copies).

| steady 256 (first 256) | aggregate tg | x one session | per-user gap mean / p95 ms |
|---|---|---|---|
| ideal (stores not shared, drives not shared) | 33.4 (28.1) | 1.72 (1.69) | 59.8 / 75.9 (69.4 / 106.3) |
| stores shared, drives x 1.0 | 30.2 (26.5) | 1.55 (1.60) | 66.1 / 86.7 (73.5 / 115.9) |
| stores shared, drives x 1.5 | 27.4 (23.5) | 1.41 (1.42) | 72.9 / 98.4 (83.2 / 133.8) |
| stores shared, drives x 2.0 (fully serialized) | 25.0 (21.1) | 1.29 (1.27) | 79.8 / 111.4 (93.1 / 158.4) |

Residency: decode's free VRAM measured from the front door's per-card readings every second, five runs (doc3k, code, p8k, long32k
decode): **B70 3.30-3.31 GiB, B65 2.94 GiB**, the same at every context (the session is allocated for the card's 131,072
tokens). A session costs per card the raw rings (16,520 slots x 1 KiB x the card's layers: B70 0.378 GiB, B65 0.252) plus the
compressed and indexer keys (B70 3.0 MiB, B65 1.2 MiB per 1K tokens): B70 0.39 / 0.41 / 0.46 / 0.77 GiB and B65 0.26 / 0.27 / 0.29 /
0.41 GiB at doc3k (4.4K) / p8k (11.9K) / long32k (28.9K) / 128K. A second session at 128K leaves B70 2.53 GiB and B65 2.53 GiB
free: above the 1.5 GiB rule at every context, with no expert slot given up. Decode needs no second arena (one session per card
at a time); a second session's prompt pass beside the other's decode does - it takes the lent slots back (the big arena, ~1 MiB a
prompt token) and shrinks both sessions' stores while it runs.

**Against the reviewer's thresholds:** A - the proposed admission policy: no (-0.10 to +0.06 ms a token); the oracle bound 2.3-3.4
ms steady is above 1 ms but no online policy tried reaches any of it; the expert products' gap to the cold bench is 0.29 ms a token:
no. B - ready-but-blocked with the GPU dry 0.94-1.01 s at p8k: above 0.6 s as an upper bound (its realizable part not measured).
C - 1.72x ideal, 1.55x with shared stores, 1.41x / 1.29x with the drives 1.5 / 2.0 times slower when overlapped: above 1.3x unless
overlapping reads fully serialize. Not measured: the ready-first share of B's bound, attention by shape at long32k, the drives
under two real concurrent decode streams (the factor is modelled), and C's host side (two host threads' routing, the hand-over).

### Speed round 6: ready-first prompt waves

The reviewer's pick after round 5's bound B (p8k ready-but-blocked with the GPU dry 0.94-1.01 s, long32k 4.3-4.7 s): with
`NS_DS41_PROMPT_REFILL` the host / file waves of a layer (12 experts each) ran in a fixed listed order, so a wave whose next
expert was still being read blocked the pass's thread while other experts of the layer were already read and not copied up.
Pilot (03cb02da, `NS_DS41_PROMPT_READY_FIRST=1`, default 0): each wave picked as it is staged - the experts not staged yet
whose bytes are ready (host memory, or their pinned slot's read done) first, in the listed order; a full wave of them, fewer
only when the listed order's wave would wait on a read; none ready, the listed order's wave as before. Each expert's products
land at its own rows of dn (the same scatter offsets), the combine runs after the layer's last wave in expert order, and the
pinned slots given back to the refill are the waves' actual ones (`claim_slot` / `PStage` untouched, a slot reused only after its
copy up, as before). Unit tests (`ready_first_tests`: the picks, short only when a full wave would wait, every expert in one wave
and the combine's sums bit for bit over 200 random read orders) passed with the workspace's under `nstest.sh` (clippy clean).

Harness `/var/mnt/4TBSSD/r6-ready-work` on hardac1 (round 5's `batch.sh` / `sum.py`; jobs `jobs-1.txt` .. `jobs-3.txt`, logs in
`out/`), build copy `/var/mnt/4TBSSD/nscopy-r6-ready` (main 15942fd2 + the pilot; the deployed silo). Exact card env, one binary,
the switch 0 / 1 alternating in one window (2026-12-16 14:05-14:32), unstamped, p8k / long32k at 128 tokens and code at 256 so
each run's text is checked; pp is the prompt pass's (decode after it).

| exact, unstamped | base pp (switch 0) | ready-first pp | wall s, base / ready-first (medians) | ready-first - base, per pair (s) |
|---|---|---|---|---|
| p8k, 11,756 (n = 5 pairs) | 558.0 / 595.8 / 572.7 / 599.6 / 595.3 | 597.0 / 575.4 / 576.1 / 556.0 / 578.9 | 19.75 / 20.41 | -1.38, +0.70, -0.12, +1.54, +0.56 (median +0.56) |
| long32k, 28,742 (n = 3) | 797.3 / 798.8 / 772.3 | 801.5 / 780.9 / 787.6 | 36.05 / 36.49 | -0.19, +0.82, -0.72 (median -0.19) |
| code, 1,634 (n = 3, control) | 140.0 / 180.4 / 181.8 | 196.8 / 176.2 / 179.5 | 9.06 / 9.10 | -3.37 (a cold base run), +0.22, +0.12 |

Every run's text is the baseline's: p8k ad8a2e49 (10 runs), long32k 82d64dcd (6), code d7c3082b (6), and doc3k 512 with the
switch on 32930ba1 (pp 314.9, steady 49.64 ms). Decode is untouched (steady p8k 55.50 / 55.55 ms, long32k 54.45 / 54.60, code
48.77 / 48.77). No p95: 3-5 runs a side give only the spread above.

Wave occupancy (the report's new prompt-waves line, 12-expert waves): p8k 1,026 waves, mean 11.77, 989 full -> 1,151-1,183 waves,
mean 10.2-10.5, ~920 full, 192-228 short, ~810-850 experts taken ahead of one still being read; long32k 2,127 (11.80) -> 2,423-2,472
(10.2-10.4), 438-493 short; code 726 (11.63) -> 920-943 (9.0-9.2); doc3k 1,028 waves (9.93). The host's waits for the pinned slots'
reads fall (p8k 2.02-2.22 -> 1.35-1.64 s, long32k 6.74-7.23 -> 5.26-5.48, code 5.3-7.2 -> 4.9-5.3) but the wall does not.

**Remaining GPU-dry blocked time** (separate runs, `NS_DS41_WAVE_TRACE=1 NS_PROFILE=gpu`, prompt only, n = 2 each, alternating):

| | pp | blocked on reads, s (waits) | another read done | GPU dry | **both** |
|---|---|---|---|---|---|
| p8k base | 568.6 / 572.9 | 1.948 (396) / 1.945 (424) | 1.885 / 1.854 | 0.972 / 0.892 | **0.955 / 0.857** |
| p8k ready-first | 561.2 / 574.8 | 1.559 (293) / 1.225 (275) | 1.284 / 0.997 | 1.068 / 0.826 | **0.952 / 0.755** |
| long32k base | 769.3 / 757.4 | 6.798 (934) / 7.030 (880) | 6.574 / 6.817 | 4.396 / 4.635 | **4.298 / 4.521** |
| long32k ready-first | 773.6 / 773.6 | 5.089 (638) / 5.112 (629) | 4.206 / 4.390 | 4.161 / 4.153 | **3.605 / 3.784** |

The blocking waits fall by a fifth to a quarter, but the GPU-dry part barely moves (p8k ~0.9 s either way, long32k 4.5 -> 4.2 s
dry): when the queue runs dry the layer's remaining experts are mostly not read yet, so reordering what is ready only moves the
idle to the layer's last read (round 5's caveat: a layer still ends after its slowest read). Meanwhile the shorter waves cost
launches and table uploads on a pass that is mostly GPU-bound, and the "another read done" time left (1.0-1.3 s p8k) is now
mostly reads that ended during a wait for the first of them.

**Dropped** against the reviewer's bar (keep at a p8k saving >= 0.6 s or long32k >= 1.5 s, no material regression): p8k
+0.66 s slower by medians (+0.56 s median pair), long32k +0.44 s by medians (-0.19 s median pair) - no saving on either, within
the noise or worse. The code is removed again (the pilot stays in 03cb02da for a later try, e.g. a minimum wave size or
waiting for the next read only while the GPU still has work queued). Not verified: a ready-first order without short waves (a
full wave of ready experts or the listed order's), and anything on `-fast` / `-draft` (exact card only).

### Timing round 7: two read streams

Measurement only (no engine change): does the drives' contention under two decode sessions' expert reads eat round 5's
section-C gain (which modelled it as x 1.5 / 2.0 from a one-drive bench)? Harness `/var/mnt/4TBSSD/r7-streams-work` on
hardac1: `gguf_experts.py` (each layer's gate / up / down slab offsets), `plan.py` (round 5's `NS_DS41_TRACE_EXPERTS` and
`NS_DS41_BD_DUMP` of doc3k and code, 512 tokens, turned into replay plans), `rreplay.rs` (std-only Rust), `ana.py`,
`cmodel.py` (round 5's `bd.py` pipeline, unchanged, with the measured factor); raw outputs `out/*.ev`, `tables-cmodel.txt`.

The replayer reissues each session's recorded file reads against the real files the way the cards' env reads them
(`NS_DS41_ODIRECT=1`, replica share 30, `NS_DS41_SPLIT_READ` 0.4): every expert = three slabs, each split 60 / 40 at a 4 KiB
boundary between the main file (the SK Hynix root drive) and the replica (the P310), O_DIRECT, 4 KiB-aligned; a layer's
staged reads (tier F) each on a fresh thread, waited for at the layer with its reads ahead taken (tier A); the reads ahead
("A" events, used or not) queued on the card's 32 reader threads; the card's compute between layers slept ((span - the
trace's file waits) / its layers, from the dump). Two sessions run bd.py's schedule for real: one session per card at a time,
strict alternation, B's first B70 stage after A's. "Shared sets": the experts that are file reads taken from round 5's
shared-store replay (`replay.py A B`, policy cur: 8.31 / 8.30 file experts a session-token steady against 6.2 recorded), the
copy-wait part of compute scaled by its x 1.30 / 1.34. Under the cards' lock "0,1" with production idle, n = 4 (solo sets) /
3 (shared sets) per configuration, interleaved. The replay alone reads a little slower than the engine did: file wait a
token steady 9.24 against the trace's 8.59 ms (doc3k), first 256 17.1 against 16.0.

Exposed file wait a session-token (the layers' waits, mean of the sessions; run-to-run spread under 1%) and the factor:

| read sets | half | alone (A, B mean) | two at once | **factor** | B70 / B65 factor |
|---|---|---|---|---|---|
| recorded (stores not shared) | steady 256 | 9.41 ms | 10.06 ms | **1.07** (1.061-1.077) | 1.05 / 1.11 |
| recorded | first 256 | 18.25 | 21.62 | **1.19** (1.178-1.193) | 1.14 / 1.28 |
| shared stores | steady 256 | 13.16 | 14.53 | **1.10** (1.103-1.105) | 1.09 / 1.15 |
| shared stores | first 256 | 19.97 | 23.90 | **1.20** (1.187-1.202) | 1.15 / 1.31 |

Per read part (end - issue, ms, staged / ahead), steady, recorded sets: alone mean 1.29 / 1.42, p50 1.15, p95 2.45, p99 3.2;
two at once 1.37 / 1.53, p50 1.19, p95 2.74, p99 4.1 (main drive p95 1.76 -> 2.16, replica p95 2.78 -> 3.16, p99 3.5 -> 4.8).
First 256: p95 2.9 -> 3.9, p99 4.3 -> 6.3. Exposed stall a token p95: steady 21.6 -> 22.1 ms (shared sets 25 -> 29), first
42-53 -> 64. The drives moved 1.96 GB/s for one session, 3.35 GB/s for two (shared sets 2.30 / 3.74, first 256 4.8): far from
their limits; the cost is the queueing of bursts that land together, not bandwidth.

Round 5's model with the measured factor (`cmodel.py`, the same stage times as section C):

| steady 256 (first 256) | aggregate tg | x one session | per-user gap mean / p95 ms |
|---|---|---|---|
| ideal | 33.4 (28.1) | 1.72 (1.69) | 59.8 / 75.9 (69.4 / 106.3) |
| stores not shared, drives x 1.07 (x 1.19) measured | 33.0 (26.9) | 1.70 (1.62) | 60.5 / 77.1 (72.6 / 114.2) |
| **stores shared, drives x 1.10 (x 1.20) measured** | **29.6 (25.3)** | **1.52 (1.52)** | 67.5 / 89.4 (77.3 / 123.9) |
| stores shared, drives x 1.5 (round 5's guess) | 27.4 (23.5) | 1.41 (1.42) | 72.9 / 98.4 (83.2 / 133.8) |

The replayer's own pipelined run (real reads, slept compute) agrees: steady aggregate tg 32.3 against one session's 19.0
(1.70x; gaps 61.7 / p95 80.0 ms), shared sets 28.0 (1.47x; 71.2 / 96), first 256 26.6 (1.62x) / 24.5 (1.49x).

**Against the reviewer's 1.3x bar: met** - the drives slow overlapped decode reads by ~1.07-1.10 steady and ~1.2 over the
first 256, not 1.5-2.0; projected two-session aggregate 1.52x one session with shared stores (29.6 tg steady). Not measured:
a real second session in the engine (none exists), the copies up on PCIe and the host threads (routing, hand-over) under two
sessions (the copy factor is round 5's replay), reads ahead given up before they start (all are read here: slightly more
traffic than the engine), shared stores' own reads-ahead choices (the solo ones replayed), a prompt pass beside the other
session's decode, other prompt pairs, `-fast` / `-draft`.

### Speed round 8: two sessions pipelined

The pilot round 7 cleared for: two independent greedy conversations decoded together, each token's pass split where
`forward_pass` hands the streams to the second card, so the B70 runs one conversation's layers 0-23 while the B65 finishes the
other's 24-39 and the head. Approved by the user as an opt-in scratch pilot (exact card only, split 24, prompts read one after
the other, no server integration, not `-fast` / `-draft`); the outside reviewer's spec is the design and the keep bar.

**Reached only by its own command** (`nextsycl llm pair-check`, docs/checking.md; no variable, environment.md says so): `generate`,
the server and every solo pass are untouched (`forward_pass` itself is not changed; `load_engine` split into `load_env` + the
kind's load so the command can hold the engine itself, `nextsycl_llm_deepseek41::load_ds41`). Code: `llm/deepseek41/src/engine/pair.rs`
(the pipeline, the engine's two stages, `Ds41::decode_pair`), `cli/nextsycl/src/pair_check.rs` (the command: `--mode pair`, and the
same two jobs serially as `--mode batch` - `forward_batch`, both conversations a decode step at a time - or `--mode seq` - one after
the other through `step`, as `generate`).

- **Stages, one owner per part.** First stage (the calling thread, the B70's only driver): the embedding, the Engram's start, `run_layers`
  on part 0, the streams read back through part 0's pinned ring into host floats. Second stage (one spawned thread, the B65's only
  driver): the floats copied up through part 1's pinned ring, the pass's candidate blocks written into part 1's buffer, `run_layers` on
  part 1, the head (and the towers' push, which the exact card does not load). The same calls in the same order on each card as
  `forward_pass`; each arena made ready once (`arena_for(1)` on both parts) before either thread starts.
- **Private per conversation**: its `Session` (raw rings, compressed and indexer keys, the mirrored source's copy on the B65, the
  history, `gen_from`, the towers' state), its Engram fetches (carried in the hand), its sampler, its decoder state. The session moves
  with its token by `&mut` (first stage -> hand -> second stage -> back): one token in flight per conversation, nothing of it shared.
- **Handoff**: a channel of one hand (bounded), each tagged (conversation, position), the streams owned by the hand until the B65 has
  copied them up; the second stage refuses a hand whose session's position is not the tag, the coordinator a pass it did not send.
- **Shared**: the expert stores, arenas and pinned rings, each per part and driven by its single owner - two conversations' passes
  reach a part one after the other. The one Part-level buffer a pass writes across cards - the candidate blocks the mirrored kv source
  (20) keeps for the B65 - goes through the prompt pipeline's queue (`cand_q`, `pipelining` on) and is carried in the hand: the B65's
  owner writes it just before that conversation's layers (written by the B70's thread directly, it would land while the B65 serves the
  other conversation). The mirror's key uploads from the B70's thread go to the conversation's own buffers on the B65's queue, as the
  prompt pipeline already does. No `unsafe`, no `Sync` impl: `Ds41` was already `Sync` (the prompt pipeline drives both parts from two
  threads).
- **Commit and failure**: the position is committed after the logits (the coordinator, then the token through the conversation's own
  sampler - `step`'s plain path); a stage error or a cancel drains the conversation (its pass in flight waited for, its result
  dropped), its session is discarded and the other finishes; a guard (free VRAM under `--min-free-gib`, 1.5, read every 32 commits)
  aborts the run after draining everything.
- **Unit tests** (`engine::pair::tests`, CPU, fake stages whose sessions hash their own history - a pass that saw another
  conversation's state, a stale or out-of-order one, gives other tokens; latches with deadlines, no sleeps):
  `two_conversations_get_their_serial_tokens_and_each_part_has_one_owner` (serial tokens, one thread per part, the B70 alternating,
  positions in order, never two passes of a conversation at once), `the_first_part_runs_one_conversation_while_the_second_runs_the_other`
  (latches: B's first stage only proceeds while A's second runs), `a_failed_second_stage_discards_that_conversation_and_the_other_finishes`,
  `a_failed_first_stage_never_reaches_the_second_part`, `a_cancel_while_in_flight_drains_the_pass_then_discards_it`,
  `an_early_stop_lets_the_other_run_alone_to_its_end`, `an_abort_drains_every_pass_and_fails_the_run`, `a_hand_whose_session_moved_is_refused`.
  The workspace's clippy (-D warnings) clean and its tests pass under `nstest.sh` (198 groups; deepseek41's 42 with these 8).

Harness `/var/mnt/4TBSSD/r8-pipe-work` on hardac1 (round 5's `batch.sh` with the lock on cards "0,1"; `ana.py` the tables, `check.py`
every conversation's ids against its solo run, `sum.py` the solo runs; jobs `jobs-1.txt` .. `jobs-6.txt`, raw files in `out/`: per run
`LABEL.json`, `LABEL-{a,b}.{txt,ids,ts,xfer}`, `LABEL.ticks`, the log), build copy `/var/mnt/4TBSSD/nscopy-r8-pipe` (`dist-main` = main
e8fc4776, `dist` = the pilot; the deployed silo). Exact card env, `--ctx 131072` for each conversation, the engine loaded for two
sessions (`kv` (131072, 2)), unstamped, the installed profile a fresh copy a run. 2026-12-16 19:19-20:20, six windows under the
cards' lock (jobs-1 .. jobs-6).

**Exactness: every conversation of every run is its solo run's, ids and text** (`check.py`, 24 pair-check runs): doc3k 512
32930ba1 and code 512 a8d414ca in every doc3k + code run - `pair` (3 + 2 reverse), `batch` (3 + 2 reverse), `seq` (3), the early-EOS
run's code, the cancel and failure runs' survivors and restarts; code 256 d7c3082b (round 5's solo text) beside doc3k 512 in `pair`
(`p-pair256-1`); the unseen pair h2-go 512 91bc7c4d and h4-chat 320 fd862c3b (solo runs of this binary, `s-new-go-1`,
`s-new-chat-1`) in `pair` (2), `batch`, `seq`; tiny, stopping at its EOS after 7 tokens, b1f484e8 (solo `s-eos-tiny-1`, no
`--ignore-eos`). The solo runs of both binaries (below) kept 32930ba1 / a8d414ca.

**doc3k (A, 3,924-token prompt) + code (B, 1,634), 512 tokens each, three alternating unstamped pairs** (`pair` / `batch` / `seq`
in turn each window), plus the reverse start order (B's prompt and first pass first). Aggregate tg = tokens committed by both
conversations in the interval, over it: common = while both decode, first 256 = from decode's start to the first conversation's
256th token, steady = from the later conversation's 256th token to the first one's last; `seq` (no common interval) = the same
tokens over the sum of each conversation's own interval. Makespan from the first prompt's start to the last token (the load apart):

| run | steady tg | first 256 tg | common tg | makespan s (decode) |
|---|---|---|---|---|
| pair 1 / 2 / 3 | 26.53 / 26.45 / 26.47 | 22.65 / 22.67 / 22.70 | 24.44 / 24.41 / 24.44 | 62.1 / 62.0 / 63.0 (41.8) |
| batch 1 / 2 / 3 | 17.28 / 17.27 / 17.32 | 14.82 / 15.53 / 15.55 | 15.97 / 16.37 / 16.40 | 84.7 / 82.8 / 84.8 (62.2-63.9) |
| seq 1 / 2 / 3 | 19.81 / 19.77 / 19.79 | 17.31 / 17.32 / 17.33 | 18.47 / 18.46 / 18.48 | 74.2 / 74.3 / 74.8 (62.3, B's prompt inside) |
| reverse: pair 1 / 2 | 26.58 / 26.57 | 22.71 / 22.76 | 24.49 / 24.52 | 61.8 / 62.6 |
| reverse: batch 1 / 2 | 17.29 / 17.29 | 15.57 / 15.56 | 16.40 / 16.40 | 83.2 / 83.4 |
| **pair / batch, per pair (median)** | **1.535 / 1.532 / 1.528 (1.532)** | 1.53 / 1.46 / 1.46 | 1.53 / 1.49 / 1.49 | 0.73 / 0.75 / 0.74 |
| **pair / seq, per pair (median)** | **1.339 / 1.338 / 1.337 (1.338)** | 1.31 / 1.31 / 1.31 | 1.32 / 1.32 / 1.32 | 0.84 / 0.83 / 0.84 |

Per user, the gaps between a conversation's tokens (ms, p50 / p95 / p99, max):

| run | A first 256 | A steady | B first 256 | B steady |
|---|---|---|---|---|
| pair 1 / 2 / 3 | 80-81 / 134-136 / 163-164, 428-437 | 75 / 95-96 / 103-104, 117-121 | 82 / 127-130 / 179-181, 474-483 | 74-75 / 95-96 / 105-106, 115-117 |
| reverse pair 1 / 2 | 83 / 134 / 166-168, 509-519 | 74 / 95 / 105-106, 116-118 | 81-82 / 131-133 / 175-178, 424-432 | 74 / 95-97 / 104, 114-117 |
| batch (5 runs) | 121-122 / 170-178 / 235-388, 503-1,223 | 114-115 / 137-139 / 150-152, 159-161 | (the same: lockstep) | |
| seq (3 runs) | 55 / 85 / 112-113, 470-479 | 49-50 / 65-66 / 74-75, 79-80 | 51 / 87-88 / 121-125, 129-131 | 49 / 63-64 / 74, 76-77 |

No starvation: in the common interval each user gets 12.19-12.27 tg (the two within 0.3% in every run), steady max gap 121 ms.
The first 256's longest gap (424-519 ms) is each conversation's first pass after the prompts (the decode's first pass: the
reserve lent to the stores, cold experts - not split further); `seq`'s first conversation has it too (470-479 ms), batch 503-563
(and in batch 1 two more, 596 and 1,223 ms, at tokens 143 and 145).

Where the time goes (pair, from `LABEL.ticks` / `.xfer`; per pass): the B70's stage 37.7-37.9 ms mean (steady median 35.7-36.1,
p95 53-54), the B65's 22.6-23.0 (steady median 21.6-21.8, p95 35); the B70's owner busy 99% of the decode, the B65's 62%: **the
pipeline runs at the B70's pace** (a cycle of two of its stages, 75.6 ms, is 26.5 tg). Against the same work serially the B70's
stage grew: `batch` takes 57.6 ms a pass for both cards' layers, `pair` 60.6 (37.8 + 22.8). The handoff itself is cheap: the hand
waits 0.01 ms median (p95 0.03-0.41; the uneven pair 2.7-2.9) for the B65's owner; the streams' read back 0.42 ms (it waits for the tail of the B70's queue
too), their copy up 0.03 ms to queue; a pass's logits wait 14.3-14.6 ms median for the coordinator, which is the B70's owner busy
with the other conversation's first stage (it changes no gap: the next pass of that conversation needs the B70 anyway).

Reads and waits, a token of all decode tokens (both cards summed; the engine's counters over decode):

| | file reads | file wait ms | of it reads ahead ms | copies waited ms | least free VRAM GiB (B70 / B65) |
|---|---|---|---|---|---|
| pair (5) | 11.47-11.49 | 19.5-19.8 | 6.15-6.26 | 0.11 | 3.93-3.94 / 3.20 |
| batch (5) | 11.47-11.49 | 15.7-16.0 | 4.58-4.64 | 0.09 | 3.93-3.94 / 3.20 |
| seq (3) | 8.84 | 12.3 (staged; B's prompt reads apart) | 3.47-3.53 | 0.08 | 3.92 / 3.20 |

The shared stores cost 30% more file reads a token than one conversation at a time (11.47 against 8.84: the two conversations'
experts evict each other - batch pays it too, which is why batch is slower than seq), and overlapped on the drives each read waits
longer (19.7 ms against batch's 15.8 for the same reads: x 1.25, round 7's replay measured x 1.10 steady). Free VRAM: the driver's,
every 32 commits; never under 3.2 GiB (the decode lends the cards' reserve to the expert stores leaving the same margin in every
mode).

**The unseen uneven pair** (h2-go, A, 512 tokens, + h4-chat, B, 320; prompts of 43 / 46 tokens; pair n = 2 with both start orders,
batch and seq n = 1): common tg pair 26.20 / 26.16, batch 17.11, seq 18.56 (pair / batch 1.53, pair / seq 1.41); its steady window
(tokens 256-320, while both run) pair 26.60 / 26.76, batch 17.23, seq 20.52; makespan pair 38.6 / 39.7 s, batch 50.5, seq 49.6.
B's steady gaps p95 97 / 93 ms; A, alone after B's end, runs at the solo pace (p50 52 ms).

**Early EOS, cancel, failure** (doc3k + code unless said; every survivor and restart exact as above):

- tiny + code without `--ignore-eos`: tiny ends at its EOS after 7 tokens, code goes on alone to 512 at the solo pace (steady p50 51 ms,
  p95 67), both their solo runs' ids.
- `--cancel-a 100 --restart`: A cancelled after 100 tokens (the solo run's first 100), B unaffected (a8d414ca); A's session dropped
  first, a new one read A's prompt again and decoded it alone: 32930ba1.
- `--fail-a 150 --restart`: an injected error in A's 151st second stage (the B65's): A's 151 committed tokens the solo run's, the session
  discarded, B finished exact, A restarted exact.

**Solo regression** (this binary, `generate`, the pilot unreached, against main e8fc4776's, alternating, unstamped, n = 3 each):

| | main e8fc4776 | the pilot's binary | |
|---|---|---|---|
| doc3k 512, steady ms (tg whole run) | 49.74 / 49.77 / 49.79 (18.55 / 18.54 / 17.36) | 49.75 / 49.75 / 49.73 (18.54 / 18.55 / 18.54) | +0.0% |
| code 512, steady ms (tg) | 50.34 / 50.26 / 50.29 (18.17 / 18.18 / 18.17) | 50.25 / 50.36 / 50.35 (18.19 / 18.13 / 18.14) | +0.1% |
| doc3k pp in those runs | 336.1 / 308.0 / 335.1 | 309.3 / 304.3 / 319.2 | |
| code pp in those runs | 176.7 / 179.0 / 180.8 | 200.7 / 178.7 / 175.6 | |
| doc3k pp, prompt-only (`--max 16`), 10 pairs (5 main first, then 5 the pilot first) | 335.2 311.5 313.1 306.9 334.5 / 334.6 312.0 323.0 317.6 269.9: median 315.4, mean 315.8 | 311.3 270.4 318.3 312.5 312.4 / 309.9 279.6 294.3 313.8 318.7: median 311.9, mean 304.1 | -1.1% medians, -3.7% means |

Decode: no change (every steady window the same to 0.1 ms, the same reads, every md5 the baseline's). pp: not separable from the
noise at this n - main faster in 7 of the 10 prompt-only pairs, the paired differences' mean -11.7 tok/s (t = -1.4), the medians
1.1% apart; window 4's three doc3k pairs all went to main, its code pairs split. The prompt path is the same source (`forward_pass`,
`feed_pipelined` and the prompt waves untouched) and its hot functions compile to the same sizes in both binaries (`nm`: `moe`,
`run_layers`, `forward_pass`, `prompt_set`, `attention`, `select`, `feed_until`; only small `Part` helpers moved by a few bytes - the
crate's code split into codegen units differently); the per-run counters (reads, waits, the host's routing 0.12-0.13 s, the Engram) are
the same. A 2% pp question needs ~40 pairs; not run.

**Against the keep bar:**

| item | bar | measured | |
|---|---|---|---|
| median steady aggregate against the same work serially | >= 1.3x | 1.532x against `forward_batch` (26.47 / 17.28 tg); 1.338x against one after the other (26.47 / 19.79) | met (against seq by 0.04) |
| both users' steady p95 gap | <= 110 ms | 95-97 ms (doc3k + code, five runs, both orders); 93-97 the uneven pair | met |
| no starvation | | each user 12.19-12.27 tg in the common interval, steady max gap 121 ms | met |
| solo regression | <= 2% | decode 0.0% / +0.1% (steady ms, n = 3); pp -1.1% by medians, -3.7% by means of 10 prompt-only pairs, within its noise (t = -1.4) | met for decode; pp not resolved |
| free VRAM a card | >= 1.5 GiB | 3.93 / 3.20 GiB least | met |
| exact outputs | every md5 | every conversation's ids its solo run's (24 runs; doc3k 512 32930ba1, code 256 d7c3082b, code 512 a8d414ca, the unseen pair's) | met |

**Kept** (default off, reachable only by `llm pair-check`): every item of the bar is met on what it measures - 1.53x the same work
through `forward_batch`, 1.34x one conversation after the other, both users' steady p95 95-97 ms, no starvation, 3.2 GiB free at
least, every output exact - with one open question on the solo side: decode is unchanged, but doc3k's pp came out 1.1% (medians) to
3.7% (means) under main's in 10 prompt-only pairs, inside the noise, with no source change on that path. Further steps (the server, a
prompt beside a decode, other splits) are the user's call.

Measured against round 5 / 7's model (29.6 tg steady with shared stores, 1.52x one session): 26.5 (1.34x one conversation at a
time). The model's cycle was 67.6 ms (two B70 stages of ~33.8 ms); the measured B70 stage is 37.8 ms mean, ~4 ms longer: the
shared stores' extra reads (11.47 a token against 8.84) wait longer than the replay's x 1.10 when both cards read (x 1.25 against
batch's same reads), and they land on the stage that sets the pace - the B65 idles 38%. What would move it (not tried here, each its own round): a split nearer the cards' pipelined balance (fewer
layers on the B70 while two conversations run), stores kept per conversation for the hot experts (fewer evictions), the file reads of
one conversation started during the other's stage.

Not verified: a prompt read beside the other conversation's decode (excluded by the spec: prompts are read one after the other here),
the server or any scheduling of real requests, `-fast` / `-draft` / the towers / DRY / the margin gate (the pilot refuses them),
contexts past doc3k's 4.4K (p8k / long32k pairs not run), more than two conversations, a failure in the first (B70) stage on the GPU
(unit-tested only) and a cancel arriving from another thread while a pass is in flight (unit-tested; the GPU runs cancel at a commit),
the drives' p95/p99 per read under the pilot (round 7's replay has them; the engine's counters give means).

### Speed round 9: two users served

Round 8's pilot in the chat server: when two requests decode on the exact card and nothing else waits for the engine, the server
runs them pipelined over the two cards instead of a batch pass of both (`forward_batch`). Opt-in: `NS_DS41_PAIR_SERVE=1`
(environment.md), off by default; with it off (or on another engine) the server is what it was. Approved by the user for building
and testing; not deployed.

**Code.** The contract (`llm/contract`): `Engine::pairs()` (whether the engine pairs now) and `Engine::step_pair(lanes, pause, on)`
- a round of two lanes, each `PairLane { sess, next, tag, cancel }` (its session, its committed token not fed yet, its request's
id, its client's cancel); `on(lane, logits)` returns `PairFlow::Go(token)` or `Stop` (the server samples); each lane ends
`PairEnd::Paused(next) | Done | Cancelled | Failed`. Defaults: no pairs. deepseek41 (`engine/pair.rs`): `run_ctl` is round 8's
pipeline with the server's controls - the hands and their returns tagged (lane, request, position) and a return for another
refused; `pause()` asked before each new pass (true: no new passes, the ones in flight land, the round returns with the lanes still
running `Paused` and their committed token); `stop_on_end` (once a lane ends the other pauses). `Ds41::serve_pair` around it: the
refusals, the free-VRAM guard, each part's arena made ready (`arena_for(1)`), `cand_q` cleared only with nothing in flight
(before the round and after it has drained), `pipelining` / `FUSE_LIVE` set for the round only. `pair-check` keeps `decode_pair`
(`run` = `run_ctl` with no pause and no stop-on-end). The server (`glue/serve/src/serve.rs`, `step_pair`).

**Admission.** The engine thread decides each round, as before: prompts read first (a waiting request takes a free session and
its prompt is read), then the decode step. Two requests decoding, none reading a prompt, no LogProbChain request stepping and the
engine `pairs()` -> a pair round; one decoding -> `step_alone` (the solo path, the GPU argmax, unchanged); anything else ->
`step_together` / `step_chain` as before. A third request waits in the queue as before (`--parallel 2`: both sessions are taken);
with more sessions a waiting request pauses the round (it is then read and the requests step together, not paired).

**A prompt beside a decode: pause and resume.** The round never runs beside a prompt: a request arriving while one decodes has its
prompt read by the existing loop (a prompt of one chunk or less at once, longer ones in three-chunk groups shared by time with the
decode), the decode paused meanwhile; once read, the two pair. So each part keeps one owner (no prompt pass and pipeline pass on a
card at once), the big arena a prompt takes back from the lent slots is given back before the round (`arena_for(1)` at its start,
as decode's first pass after a prompt does), and the prompt's numbers are its solo numbers (its chunks are the same). The cost is
the running user's gap while the other's prompt is read: the whole prompt pass (measured below). Interleaving the prompt in pieces
between the other's tokens was not built: smaller prompt pieces change the prompt's chunks (other numbers than solo) and read each
piece's experts again (pp falls), and the pipelined prompt pass already uses both cards.

**Rounds end** when a lane ends (the other then steps alone on the solo path, so a lone user keeps the solo speed and a waiting
request is admitted), when `pause()` says so, or when the guard trips. Sampling in the round is the server's own (`sample` on the
row: temperature, top-p, logprobs, a forced `</think>` of the think budget), as `step_together` does; a greedy request's token is the
host argmax of its row, the solo path's the GPU argmax: the same tokens in every run below.

**Fallback.** `pairs()` is false (the old paths) unless `NS_DS41_PAIR_SERVE=1`, and also with the margin gate, DRY, the towers (the
-draft card), the Looped adapter, the vision sidecar, `NS_DS41_COLD_SKIP` or `NS_DS41_DENSE_Q4K` (the -fast card), a layout other than
two parts in layer order, or once the guard tripped. Per request: LogProbChain requests step alone (`step_chain`), so a pair forms
only of two others.

**Cancellation and failure.** A client gone (its stream write fails, or its cancel flag) is seen at its next commit (`Stop`, its
session clean) or, with a pass in flight, when that pass lands (`Cancelled`: the pass drained, its result dropped, the session left
dirty: `live` cleared, so the next request in that session mounts a checkpoint or reads from the start). A failed pass (a GPU error)
ends only its lane (`Failed`): its client gets the error - as the stream's last event when streaming (`data: {"error": ...}`, then
`[DONE]`; before, a mid-stream failure wrote an HTTP 500 into the open stream) - its session dirty; the other lane is paused and
goes on. An `Err` of the round itself (the pipeline's own fault) fails both, as a failed batch step did. The free-VRAM guard
(`NS_DS41_FREE_GIB`, at least 1.5 GiB a card, at the round's start and every 32 tokens) pauses the round, and pairs stay off for the
process.

**Prompt caching (directive 1)** is the server's as before: checkpoints at the prompt's stops while it is read, the live prefix kept
per session when a request ends clean (`live` = prompt + the tokens fed), dropped when it ends dirty.

**Unit tests.** `engine::pair::tests` (14: round 8's 8 and `paused_rounds_resume_to_the_serial_tokens`, `a_pause_returns_the_committed_token_unfed`,
`once_one_ends_the_other_pauses_and_resumes_exact`, `a_cancel_in_flight_discards_only_that_one_and_the_other_resumes_exact`,
`a_failed_pass_fails_only_its_lane_in_rounds`, `the_server_pairs_only_the_exact_cards_plain_settings`). `serve::pair_tests` (8, the
server's engine thread on a CPU engine whose tokens hash a session's whole history): `two_requests_decode_as_a_pair_and_each_gets_its_own_tokens`,
`a_request_arriving_mid_generation_joins_and_both_stay_exact`, `a_cancelled_request_leaves_its_session_dirty_and_the_other_finishes_exact`
(and the cancelled conversation's next turn exact), `a_failed_pass_fails_only_its_request`, `a_logprob_chain_request_is_not_paired`,
`with_the_option_off_two_requests_batch_as_before`, `a_third_request_waits_and_each_is_exact`, `a_paired_conversations_next_turn_mounts_its_prefix`.
Workspace clippy (-D warnings) clean, tests pass under `nstest.sh` (198 groups).

**On the GPUs.** Harness `/var/mnt/4TBSSD/r9-serve-work` on hardac1 (`srv.sh`: one window under the cards' lock - the build copy's
binary as a test chat server, container `r9-serve` on 127.0.0.1:8299 (never production's name or port), the exact card's env,
`--gpu all` (production's order: the B65 first with layers 0-13, the B70 with 14-39 and the head), `--parallel 2`, `--ctx 131072`,
the token log on; `cl.py` the streamed clients of a scenario (`scen/*.json`), `ana.py` / `spd.py` / `spd2.py` the tables; raw files
in `out/`: `LABEL.log` the server, `LABEL.tok` its token log, `LABEL-SCENARIO-NAME.json` each client's chunks), build copy
`/var/mnt/4TBSSD/nscopy-r9-serve` (`dist` = this round, `dist-main` = main 8d1825ce's binary, the deployed silo). Greedy
(temperature 0), `reasoning_effort` low, 512 tokens, `--prompt-cache-mib 0` unless said (every prompt read whole, so runs compare);
2026-12-16 21:25-23:11, production idle before each window.

**Exactness: every paired request's ids are its solo request's** (the server's token log against the same window's solo request,
all 512 or every token committed): doc3k + code started together in either order (`pair`, `pairrev`), code arriving at doc3k's
100th token and doc3k arriving at code's (`mid`, `midrev`), the survivors and newcomers of three cancellations, a tool-call request
beside code, code beside a LogProbChain request, the failure run's survivor - 22 conversations in windows c1, c2, f1, and the same
in the B70-first window g1 against its own solo runs. By text (`reasoning|content`, md5 of the client's stream): doc3k e612e41a and
code 24ab0e32 in every run of every window - main's binary solo and two users (its batch path), this build solo and paired.
**The server's solo text is not `generate`'s**: doc3k differs from 32930ba1's ids at token 3, code from a8d414ca's at token 4, in
main's binary the same as in this build (so not this change; the server's read is split at its prompt-cache stops, `generate`'s is
not - the likely cause, not checked). The pair-check md5s therefore cannot be met through the chat API; the check is against the
server's own solo ids. In the B70-first order (g1) the solo ids differ again from production's order from token 3 (another layer
split: other partial sums).

**Two users, production's order (B65 first)**: doc3k + code, 512 each, three windows of this build (p1-p3) against three of main's
binary (m1-m3, its batch path: `forward_batch`), alternating (m1 p1 p2 m2 m3 p3); client-timed (each streamed chunk, ~a token).
Aggregate tg while both decode (common), from the later one's 256th chunk to the first one's last (steady), the makespan from the
first request's send to the last chunk; each user's gaps (ms, p50 / p95 / p99, max):

| | common tg | steady tg | makespan s | A gaps (all) | steady gaps A / B |
|---|---|---|---|---|---|
| main (batch) m1 / m2 / m3 | 15.61 / 15.63 / 15.62 | 15.77 / 15.78 / 15.77 | 83.6 / 83.5 / 83.6 | 125 / 164 / 180, 7,756-7,800 | 124-125 / 162-164 / 172-175 (both) |
| pair p1 / p2 / p3 | 20.50 / 20.46 / 20.47 | 20.68 / 20.66 / 20.66 | 68.1 / 68.2 / 68.2 | 95-96 / 133-135 / 149-150, 7,764-7,783 | 95 / 132-134 / 141-143, 92-93 / 130-131 / 148-149 |
| **pair / batch** | **1.31x** | **1.31x** | 0.82 | | p95 -19% |

One after the other (the solo runs of the same windows): doc3k tg 17.1-17.2, code 17.6-17.9 - the pair is 1.17x that. A's longest gap
(~7.8 s) is code's prompt read after doc3k's first token in both binaries (the requests are sent 0.3 s apart; the second prompt is
read before either decodes on). Each user's share: 10.3 tg steady each (c1), within 0.1%.

**The other user's prompt beside a decode** (`midrev`: code streaming, doc3k sent at code's 100th chunk): the running user's gap
while doc3k's 3,924-token prompt is read is the whole read - **10.77-10.81 s in both binaries** (main m1-m3 10,790-10,806 ms, pair
10,765-10,800 ms; c1 10.80 s from the server's log; doc3k's own time to first token 10.5-10.7 s) - pause and resume as before, the
same in both. After it the two pair: common 20.28-20.32 (main 15.53-15.56).

**Two users, the B70 first** (`--gpu 0,1`, the pilot's order; one window each, g1 / gm / gp): common tg pair 26.04 / 26.09 against main's
batch 17.17 (**1.52x**), steady gaps p95 101-103 ms (batch 143); midrev common 25.4 / 25.5 (batch 16.85). The solo runs of these windows:
doc3k tg 18.3-18.4, code 18.7-18.9 (production's order 17.1-17.2 / 17.6-17.9) - the pair 1.40x one after the other. Production's order
puts 26 layers and the head on the B70 (part 1) and 14 on the B65: the B70's stage (~47 ms) sets the pace and the B65 waits; the
pilot's split (24 on the B70 first, 16 + the head on the B65) is the balanced one. The order changes every exact output (another
split: doc3k / code differ from token 3), so it is the user's call, not this round's (below).

**Cancel, failure, tools, fallback, caching** (production's order; every survivor and newcomer exact as above):

- `cancel`: B (code) streaming beside A (doc3k), its client gone after 120 chunks - B ended at its 121st token (the server's log:
  `Cancelled`, its pass in flight dropped; its 121 tokens the solo run's), A went on alone and finished exact; C (code 256), sent
  at once, took B's session (read from the start: the session was dirty) and paired with A, exact. `cancelrev` the same with A
  (doc3k) gone at 150. `cancelpre`: B's client gone 3 s into its doc3k prompt read: the read finishes, the first token's write fails,
  B ends (one token); A (code, decoding beside it) paused for B's read and finished exact; C (doc3k) after it exact.
- A slow reader (a client sleeping 50 ms a chunk, `tools`' B) holds nothing: the engine hands tokens to the request's thread through
  its channel; B exact.
- **Failure** (`NS_DS41_PAIR_FAIL_AT=300`, f1 / f2): the 301st served second stage, B's 151st token, failed: B's client got the error
  as the stream's last event (`{"error": {"message": "pair: the injected failure of served pass 300 ...", "type": "server_error"}}`,
  then `[DONE]`, f2; f1's build still wrote the old HTTP 500 into the stream), its 151 tokens the solo run's; A paused, then alone,
  512 exact.
- **Tool calls** beside a plain request: the tools request (315 prompt tokens, `get_weather`) paired with code: the same 110 tokens as
  alone and the same two `tool_calls` (Paris, Oslo; `finish_reason` tool_calls); code exact.
- **Fallback**: a LogProbChain request (`logprob_chain: true`) beside code: no pair round in that scenario (the token log), code exact
  through `step_alone`; with `NS_DS41_PAIR_SERVE` unset the build is main (unit test); main's binary in m1-m3 is the old path.
  -fast / -draft refuse by their settings (unit-tested `pair_refusal`; not run on the cards).
- **Prompt caching** (k1, `--prompt-cache-mib 4096`): doc3k and code paired 128 tokens each, then each conversation's next turn
  (its prompt, its answer, a new message) sent at once: both mounted their session's live prefix (doc3k turn 2: 4,051 of 4,072 tokens
  `live`, 1.44 s; code: 1,761 of 1,778, 1.48 s) and the two turns paired.
- **Temperature** (t1): a go prompt at 0.7 and a story at 1.0, 384 tokens each, one pair round of 766 tokens, both coherent (host
  sampling, as the batch path; not reproducible by seed against solo, whose draws are on the GPU).

**Free VRAM** (the token log's per-card reading every 64 tokens of a request, in decode; prompt passes not sampled): least B65 2.92
GiB, B70 3.26 GiB (production's order, p1-p3; c2 / f1 / k1 3.03 / 3.26); B70-first g1 3.56 / 2.95. Above 1.5 everywhere; the guard
never tripped.

**Solo requests, this build against main's binary** (production's order, one request alone, client-timed): doc3k prompt-to-first-chunk
pp over 8 pairs (m4 p4 p5 m5: four requests a window; window k's request i against window k's): main 330.8 368.5 368.9 368.4 / 308.2
369.8 369.6 368.0, pair 309.3 369.1 369.7 368.4 / 335.1 368.1 368.3 367.8 - **ratio 1.0015, 95% CI [0.968, 1.036]**: the first request
after each load scatters +-9% either way (331 -> 309, 308 -> 335); **the six warm pairs: 0.9992, CI [0.9963, 1.0021]**, above 0.98.
doc3k tg 0.9995 [0.9979, 1.0011] (steady 0.9998 [0.9981, 1.0015]), n = 8. From the m1-m3 / p1-p3 windows (the server's log, 0.1 s
resolution, n = 6): code pp 0.9978 [0.9874, 1.0084], code tg 1.0000, doc3k pp 1.011 [0.968, 1.055], doc3k tg 0.990 [0.964, 1.016] (one
16.1 run). The solo path is the same code (`step_alone`; the pair round is reached only with two decoding).

**Against the round's bars:**

| item | measured | |
|---|---|---|
| exact outputs | every paired request = its solo request (22 conversations; g1's and gp's 8 in the B70-first order), texts e612e41a / 24ab0e32 in every run of both binaries | met (against the server's own solo; `generate`'s md5s are not the server's in main either) |
| two users | aggregate 1.31x main's batch (20.47-20.50 against 15.61-15.63 tg), makespan 68 s against 84 | better than today |
| per-user gaps | steady p95 130-134 ms (batch 162-164), p99 141-149 (172-175) | better than today; above round 8's 110 ms bar in this order |
| prompt beside a decode | the running user waits the whole other prompt (doc3k: 10.8 s), as main does | unchanged |
| cancel / failure / tools / fallback / caching | as above | met |
| solo | doc3k pp 0.9992 [0.9963, 1.0021] warm (all 8: [0.968, 1.036]), tg 0.9995; code pp [0.987, 1.008], tg 1.000 | met |
| free VRAM | >= 2.92 GiB a card | met |

**Kept, and on in the repo's exact card** (`model-cards/llm/deepseek-v4.1-flash-1214-iq2xxs.yml`: `NS_DS41_PAIR_SERVE: "1"`; not deployed).
In production's GPU order the pair is 1.31x the batch path for two users (1.17x one after the other), not the pilot's 1.53x: the
order the card loads with (`--gpu all` = the weaker card first) puts 26 layers and the head on the B70 and 14 on the B65, and the B70's
stage sets the pace. The pilot's order (the B70 first, 24 layers) gives 26.1 tg (1.52x batch, gaps p95 102 ms) and, in that one
window, solo tg 18.3-18.9 against 17.1-17.9 - but every exact output changes with it (another split). **For the user**: load the
exact card B70-first (`--gpu 0,1`, or a card `gpus` order) - a new baseline for every exact md5, and its solo pp / tg to measure at
n >= 3 first.

Not verified: more than two concurrent requests with `--parallel` above 2 (the pause for an admission is unit-tested only); a real
GPU error (injected only); the -fast / -draft refusals on the cards; prompts past one chunk (16K) beside a pair (they are read in
groups shared by time with the decode, as before; p8k / long32k not run); temperature > 0 against solo (host vs GPU draws differ);
free VRAM during the prompt passes (sampled in decode only); the B70-first order's solo numbers at n >= 3; production itself
(nothing deployed).

**To deploy** (the user's word first): no silo or kernel change (Rust only: `llm/contract`, `llm/deepseek41`, `glue/serve`, `cli`), so
the usual deploy of the program (`dist/nextsycl`) only; the exact card's registry entry refreshed from the card (its env gains
`NS_DS41_PAIR_SERVE=1`; -fast and -draft untouched), then `dist/nextsycl serve restart-when-idle`. The option is per process: the card's
server must be restarted to take it.

### Speed round 10 (admission)

Round 9 left one freeze: a request arriving while another decodes has its whole prompt read before the running user gets its
next token (doc3k: 10.8 s). This round bounds that wait. Two designs, both behind switches of the chat server, both off by
default; measured on the cards, the second kept.

**1. Pieces (`NS_SERVE_ADMIT_CHUNK=<tokens>`, the reviewer's suggestion; measured, dropped - the switch and its code were removed again before the deploy, 2026-12-17).** Beside a decode the
prompt is read that many tokens at a time and the decoders step `NS_SERVE_ADMIT_STEPS` rounds (default 1) between two pieces
(server only, commit 3911095f). It cannot meet the bound: a prompt pass's time is mostly its experts' reads, which barely
shrink with the rows (a 512-token piece ~4.6 s, 128 tokens ~2.4 s, the whole 3,924 10.6 s), so the running user still waits
seconds a token while the newcomer's time to first token multiplies; and smaller passes change the newcomer's sums - its
output differs from its solo read at every size that splits the prompt (below).

**2. Stops between layers (`NS_SERVE_ADMIT_MS=<ms>`, kept; commit f18c600e).** The newcomer's prompt is read as alone - the same
chunks, the same kernels, the same sums - but its pass stops between two layers once it ran that long since the last stop,
and the running request steps `NS_SERVE_ADMIT_STEPS` rounds there (its solo path: `step_alone`, the GPU argmax). The contract
gains `Engine::yields` / `feed_beside` (default: `feed_until`, no stops). deepseek41 (`engine/admit.rs`): `run_layers` and
`forward_pass_y` take an optional `Yielder` and ask `due()` before every layer after the first and before the second part;
at a stop both cards are drained (no prompt kernel still reads an expert slot decode may swap), every part's index picks
(`sel`) and candidate blocks (`cand`; the second part's were copied over at the mirror layer) are copied aside, the steps run,
and they are copied back. Nothing else of the prompt's pass is shared with a decode step: its streams ring and workspaces are
its own allocations, the arena is reset at each layer, its expert reads ahead (`pre_reads`, `pre2`, the pinned prompt slots)
are prompt-only, decode's swaps are awaited by `locate` before a prompt product reads a slot, and the server holds the big arena
(`hold_arena`) so decode lends nothing back meanwhile. A prompt of more than one chunk runs its chunks one after the other
instead of pipelined over the two parts (the same sums: each part keeps the chunks' order). Refused (the old read) with the
margin gate, DRY, the towers, the Looped adapter, the vision sidecar, cold skip, dense q4_K or another layout
(`admit::yield_refusal`: the -fast and -draft cards read as before). The server (`read_beside`): with the option on, an engine
that yields and someone decoding, a waiting prompt goes whole through `feed_beside`; its session is lent out of the slots
(a placeholder in its place) and at each stop the decoders step (LogProbChain requests alone, the rest alone or together - never
a pair round while a prompt is read); a failed step fails those requests and the read goes on, an ended one ends there (its
`[DONE]` at once), and once nobody decodes the pass runs without stops. The engine loop's decode round, failing and ending
were factored out for it (`decode_round`, `fail_all`, `end_finished`). The token log notes each stop (`stop R ran-seconds
stop-seconds steps`) and piece (`admit R from to seconds`).

**Unit tests.** `serve::pair_tests` +14 on the CPU engine (whose tokens hash a session's whole history; its `feed_beside` is a
pass of 8 layers): stops with 1 and 2 steps (7 stops, the steps at each, both requests exact, the two pair after), a budget
above a pass makes no stop, no stops once the running request ended, a cancel at a stop (its next turn exact), a failed step at
a stop fails only its request, a LogProbChain request stepping at the stops, an engine without stops reads as before, a next
turn after a stopped read mounts its prefix; pieces bounded with 1 and 3 steps, pieces off, a prompt over a chunk in pieces, the
newcomer or the running one cancelled mid-admission, a failed piece. `engine::admit::tests` (the refusals).

**On the GPUs.** Harness `/var/mnt/4TBSSD/r10-admit-work` on hardac1 (round 9's: `srv.sh` one window under the cards' lock
<= 25 min, container `r10-admit` on 127.0.0.1:8297 from the build copy `/var/mnt/4TBSSD/nscopy-r10-admit`, the exact card's env,
`--gpu all` (production's order), `--parallel 2`, `--ctx 131072`, `NS_DS41_PAIR_SERVE=1`, prompt cache 0 unless said, the
production model idle-unloaded meanwhile; `cl.py` the clients, `adm.py` the admission table, `solo.py` the solo pairs; raw
files in `out/`). `dist` = commit 3911095f (pieces), `dist-y` = f18c600e (stops), `dist-main` = the deployed binary
(add85630). Greedy, `reasoning_effort` low, 512 tokens; 2026-12-17 19:15-21:30. Scenario `midrev`: code streaming, doc3k
(3,924 tokens) sent at code's 100th chunk; `mid` the other way (code's 1,634 beside doc3k). The running user's gaps are its
commit gaps that overlap the newcomer's read (server token log); the newcomer's time to first token is client-timed (sent ->
first chunk); common tg = both users' tokens while both decode; exactness = ids against the same window's solo request.

**The curve** (`midrev`, one row a run; off = this build with no admission, the round-9 behaviour):

| admission | running user's worst gap ms | p95 | p50 | its tokens during the read | newcomer TTFT s | passes | common tg | newcomer's ids |
|---|---|---|---|---|---|---|---|---|
| off (n = 2) | 10,828 / 10,840 | = worst | = worst | 0 | 10.63 / 10.63 | 1 | 20.34 / 20.31 | exact |
| pieces 2048 (n = 2) | 8,714 / 8,717 | = worst | 7,925 / 7,878 | 1 | 16.44 / 16.39 | 2 (7.6-8.6 s) | 21.27 / 21.36 | **differ at token 0** |
| pieces 1024 (n = 2) | 6,604 / 6,505 | = worst | 6,016 / 5,903 | 3 | 24.37 / 23.90 | 4 (5.8-6.5 s) | 20.38 / 20.41 | differ at 15 |
| pieces 512 (n = 2) | 5,082 / 4,984 | = worst | 4,635 / 4,539 | 7 | 37.29 / 36.61 | 8 (4.0-5.0 s) | 20.98 / 21.09 | differ at 3 |
| pieces 256 (n = 2) | 3,730 / 3,657 | 3,726 / 3,648 | 3,425 / 3,340 | 15 | 53.98 / 52.54 | 16 (3.3-3.7 s) | 20.45 / 20.51 | differ at 15 |
| pieces 128 (n = 1) | 2,974 | 2,568 | 2,424 | 30 | 75.20 | 31 (2.4-2.9 s) | 20.78 | differ at 15 |
| stops 1000 ms (n = 3) | 1,633 / 1,598 / 1,603 | = worst | 1,316 / 1,306 / 1,304 | 8 | 11.87 / 11.74 / 11.79 | 8 stops | 20.37 / 20.32 / 19.96 | exact |
| **stops 500 ms (n = 4)** | **993 / 1,008 / 1,010 / 1,012** | 983 / 989 / 991 / 1,004 | 838-840 | 14 | **12.25 / 12.11 / 12.16 / 12.28** | 14 stops (0.16-0.19 s) | 20.40-20.46 | exact |
| stops 250 ms (n = 3) | 981 / 672 / 935 | 686 / 653 / 690 | 585-595 | 21-22 | 12.96 / 12.68 / 12.90 | 21-22 stops | 20.45-20.47 | exact |
| stops 500 ms, 2 steps (n = 3) | 912 / 894 / 913 | 883 / 885 / 906 | 490-503 | 28 | 13.11 / 12.88 / 13.08 | 14 stops (0.25-0.27 s) | 20.40-20.46 | exact |

`mid` (the newcomer code, 1,634 tokens, beside doc3k): off 7,512 ms, TTFT 7.44 s; pieces 2048 = one piece (7,607 ms, 7.51 s,
exact); 1024 6,333 / 11.29 s (differs at 19); 512 5,038 / 16.89 s (at 3); 256 3,781 / 24.05 s (at 4); 128 4,166 / 36.94 s (at 17);
stops 1000 1,312 / 1,286 ms, 8.17 / 7.92 s; **stops 500 841 / 796 ms (p95 822 / 796), 8.46 / 8.48 s**; stops 250 573 / 567 ms,
9.02 / 8.98 s; 500 with 2 steps 778 ms (p50 301), 9.35 s - every stops run exact, the running user exact in every run of the
table (pieces too: its own decode is its solo path).

**Chosen: 500 ms, one step.** The running user's worst gap ~1.0 s (from 10.8 s; it gets a token about every 0.84 s while the
other's prompt is read), the newcomer's time to first token +15% (doc3k 12.1-12.3 s against 10.6; code 8.5 against 7.4), both
users' outputs their solo outputs. 250 ms buys p95 0.65-0.69 s for +5% more TTFT (12.7-13.0 s) with the same worst case (a
long layer: ~0.95 s in two of three runs); 1000 ms costs the user 1.6 s for -4% TTFT. Each stop costs 0.07-0.30 s more than a
plain token (the step itself is slower: the prompt holds the big arena, so the lent expert slots are not the running user's,
and the drive serves the prompt's reads ahead) - most of the TTFT cost; the stops' count is what the budget sets. Two steps a
stop halve the typical gap (p50 ~0.5 s) for +7% TTFT; not taken (the worst gap is the layer's, not the step's).

**Long prompts beside a decode** (stops 500 ms; code decoding 1,024 / 1,536 tokens, the newcomer 128):

| newcomer | worst gap ms | p95 | p50 | newcomer TTFT s | alone | ids |
|---|---|---|---|---|---|---|
| p8k (11,756 tokens, one chunk; n = 3) | 1,789 / 1,625 / 2,238 | 1,314 / 1,224 / 1,189 | 979-1,008 | 23.74 / 23.09 / 23.04 | 19.26-19.37 s (+20%) | exact (and = the deployed binary's) |
| long32k (28,742, two chunks; n = 2) | 4,854 / 4,108 | 1,388 / 1,534 | 1,056 / 1,070 | 56.98 / 56.26 | 43.2 s pipelined, 44.6 s one chunk after the other (+27-31%) | exact (= both) |

A p8k layer is longer (~0.2-0.6 s of rows), so its gaps are ~1-1.3 s typical, 1.6-2.2 s worst. long32k's worst gap is the first
step after each 16K chunk began (2.8-3.8 s: that chunk took back ~13 GiB of lent expert slots a card, which the running user then
reads again); p95 1.4-1.5 s. Its read runs the chunks one after the other (no cross-card overlap; 44.6 s alone that way, 43.2 s pipelined). Before this round the running user waited the whole read (p8k ~19 s; long32k: the three-chunk group).

**The deployed binary fails every prompt over one chunk on the exact card in production's order** (found here, not caused by this
round): `feed_pipelined` gave the second part no Engram rows (`let eng = Vec::new()`), and production's `--gpu all` puts an Engram
layer on the second part (the B70), so long32k alone answered `500 {"error": "the Engram's rows were not fetched"}` in the deployed
binary (window m8) and in this round's (L1). Rounds 5-7 measured long32k in the B70-first order, where both Engram layers sit on
the first part. Fixed in commit 283620a1 (the second part starts the Engram's fetch for its own layers; window E1): long32k alone 43.1-43.2 s
(pp 665) through the pipelined read, its ids those of the chunks read one after the other (L2: 63998e58), p8k's unchanged (5aa8ec29
in the deployed binary, L2 and E1). The pipeline over the two parts gains only ~3% here (44.6 s one after the other).

**Robustness** (stops 500 ms; window R1 unless said): a client gone at a stop (`abortdur`: code aborted at chunk 108 during
doc3k's read: `client gone` at the stop, 108 tokens its solo ones; doc3k exact 512; the next code request in that session exact
256); a LogProbChain request stepping at the stops (`chainmid`: 200 tokens, doc3k beside it exact 256, no pair round); a tool call
admitted beside code (`toolsmid`: the same 110 tokens and the same two calls, Paris / Oslo, as alone; code exact); prompt caching
on (window k1, 4096 MiB, `turnsadm`): code admitted with stops beside doc3k saved its 2 checkpoints, then both next turns mounted
their live prefixes (doc3k 4,179 of 4,200, code 1,761 of 1,778) and a later doc3k / code mounted the cache (3,922 / 1,632). A failed
step at a stop is unit-tested only (`NS_DS41_PAIR_FAIL_AT` injects in pair rounds, which do not run during a read).

**Solo requests unchanged** (no one decoding: `feed_until` as before; windows m6 y6 y7 m7 alternating the deployed binary and this
build with `NS_SERVE_ADMIT_MS=500`; four doc3k alone and code alone a window): every request's ids the same in all four windows
(doc3k 471fffd7, code c1d0f680 by md5 of the token log's ids); doc3k pp this build / deployed, paired by place, all 8 0.9808
[0.9475, 1.0140] (the first request after each load scatters: 313 / 286 against 333 / 319), **the six warm 1.0013 [0.9991,
1.0035]**; doc3k tg 0.9994 [0.9987, 1.0001] (n = 8); code pp 1.0010 / 0.9995, tg 0.9997 / 1.0001.

**The open item from round 9** (the chat API's text differs from `llm generate` from token 3-4): consistent with the split read,
not proved - every split of doc3k's prompt changed its ids here (pieces of 512: from token 3, as the server's split at its
prompt-cache stops does; 2048: from token 0), and a prompt read whole with stops (the same passes) is exact. Not chased further.

**Free VRAM** (the token log's reading every 64 committed tokens, stops' tokens included; prompt passes not sampled): least B65 2.88,
B70 3.10 GiB (k1; the other windows 2.92 / 3.26); the stash is two parts' `sel` + `cand` copies a card. Above 1.5 everywhere.

Not verified: a real GPU failure at a stop (unit-tested only); more than two requests with stops (`--parallel` above 2: the
decoders then step together at the stops; unit path only); the -fast / -draft cards (refused by their settings, unit-tested);
temperature > 0 beside stops (host sampling as before); a prompt with images; the B70-first order; production itself.

**To deploy** (the user's word first): Rust only (`llm/contract`, `llm/deepseek41`, `glue/serve`), the usual deploy of
`dist/nextsycl`; add `NS_SERVE_ADMIT_MS: "500"` to the exact card's env (`model-cards/llm/deepseek-v4.1-flash-1214-iq2xxs.yml`;
not done in this round: the card is the user's decision) and refresh its registry entry, then `dist/nextsycl serve
restart-when-idle`. The Engram fix needs no switch.

## The same-weights agreement question (2026-12-16)

The review's "same weights, 97-98% against a record made by another path" (docs/reviews/promethevs.md) re-measured on the 1214 UD-IQ2_XXS files, exact card env, B70 + B65,
`llm generate --score` of 300 tokens after a 16-token prompt, logits dumped and compared (main 40224db9 + the measurement switches `NS_SCORE_TAP_PASS`, `NS_SCORE_PREFILL`,
`NS_SCORE_PREFILL_TAP`, `NS_DS41_PICK_TAP`). n = 1 text, so the percentages are noisy; the bit comparisons are not.

**Bit-identical to the default (all 300 rows, `cmp`):** a repeat; 1, 2 and 8 rows a pass (`NS_DS41_ROW_EXACT` on); `NS_DS41_FILE_AHEAD=0` (the old "no reads ahead 97.7%" is gone);
no replica + `NS_DS41_PIN_GIB=20` + `HOST_LRU=1` + `ODIRECT=0` together; `NS_DS41_FUSE2=1`; `FUSE=0`; `ATT_FUSE=0`; `Q4K=0`. Placement and read order change nothing, so no payload hash was needed.

**Differs from the default:**

| Arm | Result |
|---|---|
| `NS_DS41_GPU_ROUTE=0` (host libm sqrt(softplus)) | 299 of 300 rows differ, from row 1; 18 top-1 changes (94%), KL 1.5e-2 mean / 0.15 max, max logit difference 7.8; every changed row's margin under 0.44 |
| `NS_DS41_ROW_EXACT=0`, 8 rows | 15 top-1 changes, KL 1.7e-2 |
| `NS_DS41_KV_FUSE=0` | differs from row 1 (ULP-level at the start): the fused kv launches are not bit-identical to the separate ones; the "same numbers" claim is wrong for this switch |
| `NS_DS41_STD_Q8=0` | differs (float32 products), as expected |
| prefill against decode (69 prompt-pass rows against the decode rows) | every logit differs, max 1-7; 7 of 69 top-1s flip, all at decode margins <= 0.33; layer 0: `attn_norm-0` bit-identical, then kv and q differ (Q8_1 activations in decode, float GEMM in prefill); expert sets differ in 19 of 40 layers of a 19-token prompt |

**Where it comes from (taps, `NS_SCORE_TAP_PASS`; picks, `NS_DS41_PICK_TAP`).** Host against GPU routing differs by 1 ULP in the router weights. Layers 0-21 stay at about 1e-7 relative.
Layer 22: `ffn_norm`, `ffn_moe_logits` (8e-8), the shared expert, the expert set and the weights (1e-7) all agree, yet `ffn_out-22` is 1.7e-3 off: one Q8_1 activation rounding of the
routed products flipped. From there l_out is 7e-4 -> 5.7e-3 -> 4e-2 by layer 39, attention a hundredfold more, and the top-k sets diverge late (layer 39). With `STD_Q8=0` the same pair
holds 1e-7 to layer 11 and jumps at layer 12 in `kv-12` (8 of 512 elements off: the fp8 key simulation, then `attn_out-12` 1.2e-2). Class: kernel dispatch / arithmetic path. Not the
expert set or order, the combine order, the indexer (not active at these contexts) or payload bytes. The sensitivity is the model's own coarse roundings (Q8_1 activations, fp8 / fp4 simulated keys): any
ULP difference between two paths lands on a rounding boundary every ten or twenty layers, and the 1e-3 step it makes grows from there.

**Fix cost.** (1) Host routing bit-equal to the GPU's expression for prompt rows: small, but it changes every prompt's expert weights by ULPs, so every exact md5 - needs the user's word - and it does not
reconcile prefill with decode. (2) Prefill = decode: Q8_1 activations in the prompt GEMMs (llama.cpp's scheme) or float products in decode: a large kernel change, slower either way, and every md5 moves.
**Recommendation: neither.** The 94-98% between two different arithmetic paths is the expected floor, not a defect; compare quants and routes teacher-forced on the same path. Reproduce: harness in
/var/mnt/4TBSSD/nscopy-r4-agree-work (jobs-a..e.txt, cmp2.py, tapcmp.py, lout.py, picks.py).

## Copy drafts (2026-12-26)

The qwen4 engine's echo (docs/ports/qwen4-35b-a3b.md round 11; after the museglimmer engine's, itself after Sneo's Muse Glimmer
work, MIT) on this engine: when the answer repeats the conversation - an edited file, a quoted passage - the continuation of the
earlier copy is a draft that costs no drafter pass. Build copy `~/src/nextsycl-mgr3` (baseline = main 07f53d5b's
`dist/nextsycl-g4base` + `silo-g4base/`), scripts `~/src/g4-{build,locked,run,memwatch}.sh`, work dir `/var/mnt/4TBSSD/g4-work`
(`ds41/gen.sh` one `llm generate` as production runs it - `--gpu 1,0`, `--ctx 131072`, the card's env, a fresh copy of the card's
expert profile; `ds41/s1.sh`, `w2.sh`, `w3.sh` the windows; `prize.py` the copy analysis and the planner's replay; `bench/` the
server A/B: `srv.sh` a test server of a card's registered env in container `g4-srv` on :18995, `ask2.py`, `ab-ds41.sh`,
`table2.py`; outputs `ds41/out/`, `bench/results.jsonl`, `bench/text-*.txt`). pp = prompt tokens / s, tg = generated tokens / s;
every task greedy at `reasoning_effort` low (no thinking).

### Step 1: the prize

The exact card as it is (07f53d5b, `llm generate`, greedy, effort low), the copy analysis of its texts (`prize.py`: "copy >= K" the
share of generated positions whose next K tokens are somewhere in the context before them, verbatim; "in runs" the tokens inside
maximal verbatim runs of at least 8 / 16 / 32), and the -draft card's (DSpark + MTP towers, 4 drafts, the stop) on the edit:

| task | prompt | generated | copy >= 8 / 16 / 32 | in runs >= 8 / 16 / 32 | exact tg | -draft tg |
|---|---|---|---|---|---|---|
| edit (900; "rename the class, add a method, reply with the whole file") | 876 | 879 | 89.4% / 84.6% / 77.4% | 828 / 804 / 804 | 17.55 | 15.49 (581 / 594 drafts kept) |
| code (Python, 256) | 64 | 256 | 16.0% / 2.3% / 0 | 118 / 21 / 0 | 16.99 | |
| chat (200) | 91 | 200 | 0 / 0 / 0 | 0 | 12.66 | |
| long (a 10K-token document question, 256) | 10,339 | 256 | 17.6% / 2.7% / 0 | 101 / 37 / 0 | 15.64 (pp 599) | |

The echo's next-token guess at every position of these texts with the true prefix, by its match's length: 2 tokens 62 of 101
right, 3 53 of 78, 4-5 67 of 102, 6-11 108 of 133 (81%), 12-23 75 of 82 (91%), 24+ 708 of 712 (99.4%) - below the qwen4
calibration (`echo::chance`: 90% / 98% for 6-11 / 12-23) on the shorter matches, which the planner's record of the echo in the
conversation scales down where it shows; the table is kept.

**What a verify pass costs** (the exact card, B65 + B70, the edit; this build's timing aid `NS_DS41_ECHO_FIX=N` verifies every
copy chain of N - 1+ guesses at N rows; device stamps on (`NS_PROFILE=gpu`); a step's wall time from `NS_DS41_STEPLOG`, medians):

| rows | 1 (plain) | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| ms a step | 60.9-64.0 | 87.1 | 156.4 | 288.4 | not runnable (8 rows is the decode path's widest: MMVQ_COLS, the towers' snapshots) |
| against one row | 1 | 1.38 | 2.55 | 4.75 | ~9.2 by the slope |
| tokens kept a step | 1 | 1.97 | 3.77 | 6.92 | |
| ms a token | | 46.1 | 43.3 | 42.4 | |
| run tg (879 tokens) | 17.55 | 21.16 | 22.49 | 22.92 | |

A row past the first costs ~0.55 of a one-row pass: each row brings its own routed experts (VRAM hits, pinned-memory copies,
drive reads), but the attention half's dense products, the head and the host's turn are the pass's once. Round 2's DSpark
measurement (2 / 3 rows 89.6 / 127.9 ms against 49.1) put a row at ~0.8: there the rows were the drafter's guesses on prose, and
host-routed passes with the towers' 6.7 GB out of the expert stores; here the rows are the copy's own tokens, whose experts the
prompt pass and the earlier copy steps already brought in. The device-stamp breakdown (`NS_DS41_BREAKDOWN`) splits one-row
passes only, so the multi-row costs are wall times with the stamps on (the planner run below, stamps off: one row 54.6 ms, 8
rows 291.1, the same shape). 16 rows would cost ~9.2 one-row passes for up to 16 tokens: against 8 rows' 4.75 for up to 8
the long-copy rate rises ~5% at best (1.44 -> ~1.52 tokens a one-row time), not worth widening the decode path. Built at 8.

The replay (`prize.py`: per step the plain path or the echo's chain cut by the planner, the shape above, the chance table):
edit 1.55x, code 1.10x, long 1.05x, chat 1.00x; an oracle 1.63x / 1.21x / 1.35x / 1.01x.

### What changed

| change | file | switch | numerics |
|---|---|---|---|
| copy drafts: the decoder indexes its conversation (the server's `set_context`: prompt + committed tokens; `generate` the prompt) - `echo.rs`, the qwen4 engine's index and votes (the latest 64 earlier places of the last pair vote for their follower by the square of their match, up to 32 back) | `echo.rs`, engine `Decoder`, lib `set_context` | `NS_DS41_ECHO` (default 1) | none: the verify pass decides every token |
| the planner: per step (planned at the end of the step before, so the -draft card's towers make no drafts for a copy step) the echo's chain cut where its expected tokens a millisecond are most - each guess's chance by its match length and share scaled by the echo's record in the conversation ((right + 3) / (claimed + 3), every step's chain against the tokens it committed), a pass's time the measured shape times the conversation's measured one-row time (its copy steps' own once there is one) - against the conversation's measured rate (plain steps; on the -draft card the towers' steps with their draft pass); a 1.15 margin, a first guess at least 0.8 likely, at most 3 guesses + 2 a right one so far | `engine/copy.rs` (`Plan`, `plan_copy`), engine `step` | `NS_DS41_ECHO_ROWS` (8), `NS_DS41_ECHO_FIX`, `NS_DS41_STEPLOG` | none |
| copy passes are `forward_rows` + `rollback`: the rows' experts one-column entries, the router a row at a time, the host's routing with the GPU's sqrt(softplus) (`NS_DS41_ROW_EXACT`, round 2): each row a one-token pass's | engine `step` | - | bit for bit (spec-check below) |
| where copies do not go: the margin gate, DRY and the Looped adapter (they shape or redo rows), cold experts left out (the -fast card: which experts it leaves out follows the passes' order, so copies would move its text), a prompt read's stops (round 10's admission: a stop runs one-token passes, `in_stop`), pair rounds (round 9: `step_pair` never steps a decoder) and images (a chain stops before an image position) | engine `load`, `plan_copy`, `admit.rs` | - | - |
| `max_verify` is 8 with copy drafts (`nextsycl llm spec-check --rows 2..8` runs on the exact card) | lib | - | - |

### Speed: the baseline against this build (server, interleaved)

`bench/srv.sh`: a test server of the card's registered env (`llm serve ... --gpu all --ctx 131072 --parallel 2 --effort high`, the
card's NS_DS41_PAIR_SERVE and NS_SERVE_ADMIT_MS included; a fresh copy of its expert profile), the tasks at t0 with
`reasoning_effort` low: edit900 (the 900-token edit), edit (its first 256), code (Python), chat, long (the 10K-token document
question), doc8k (a 14K-token summary), rscode (Rust), prose; interleaved: round 1 the baseline first, round 2 this build first
(the build of d0925350 with the 1.15 margin throughout). tg (round 1 / round 2):

| task | baseline | this build | gain (means) | copy drafts kept / made |
|---|---|---|---|---|
| **edit900** | 17.44 / 17.47 | **24.15 / 24.19** | **+38.5%** | 701 / 707 |
| **edit (256)** | 17.64 / 17.66 | **25.57 / 25.61** | **+45.0%** | 213 / 214 |
| **code (Python)** | 17.98 / 17.96 | **19.33 / 19.32** | **+7.5%** | 53 / 57 |
| chat | 16.85 / 16.89 | 16.81 / 16.82 | -0.3% | 0 / 1 |
| long (10K question) | 15.81 / 15.89 | 15.89 / 15.90 | +0.3% | 1 / 1 |
| doc8k (14K summary) | 15.68 / 15.76 | 15.87 / 15.89 | +1.0% | 7 / 7 |
| rscode | 16.35 / 16.41 | 16.28 / 16.29 | -0.6% | 0 / 1 |
| prose | 18.49 / 18.60 | 18.29 / 18.31 | -1.3% | 2 / 3 |

pp unchanged (long 594 / 596 against 596 / 594; doc8k 641 / 642 against 639 / 644). Runs of one build repeat to 0.1-0.5% here.
The small losses on chat, rscode and prose are each one copy step early in the answer (2-4 rows, partly wrong) - early, a pass's
rows bring cold experts from the drive. Hence the planner's last change (50ca182a): a 1.4 margin until the echo has been right
16 times in the conversation (counted on every step, plain or copy) and as often as it claimed, 1.15 after - the replay keeps
edit 1.55x and code 1.10x with it and makes chat's failed step go.

Round 3, the final build (50ca182a), interleaved this build / this build with `NS_DS41_ECHO=0` / the baseline (after a production
restart between the rounds: the box's other load changed, so prose reads 20.7 here against 18.5 before - compare within a round):

| task | baseline | this build, copies off | **this build** | gain over the baseline | copy drafts kept / made |
|---|---|---|---|---|---|
| edit900 | 17.54 | 17.56 | **24.23** | **+38.1%** | 701 / 707 |
| code (Python) | 18.19 | 18.22 | **19.41** | **+6.7%** | 49 / 53 |
| long (10K question) | 15.49 | 15.56 | **16.56** | **+6.9%** | 56 / 58 |
| chat | 16.90 | 16.86 | 16.85 | -0.3% | 0 / 0 |
| rscode | 16.45 | 16.47 | 16.42 | -0.2% | 0 / 0 |
| prose | 20.71 | 20.69 | 20.53 | -0.9% | 2 / 3 |

The build with copies off is the baseline's speed (within 0.4%), so the copies alone move these numbers. Chat and rscode now take no
copy step at all (their 0.2-0.3% is the run-to-run spread); prose keeps one 3-guess step (2 kept) in a stretch where the echo has
already been proven by common phrases, and loses 0.9% on it. The long question gains: the answer quotes the document, and the
planner's measured rates now let those quotes go as copies (56 of 58 kept). The texts: 6 of 6 the baseline's bytes for both
builds.

**The -draft card** (DSpark + MTP towers, 4 drafts with the stop), two interleaved rounds (round 1 the baseline first with the
1.15-margin build, round 2 this build first with the final one), tg:

| task | baseline | this build | gain | drafts kept / made (towers + copies) |
|---|---|---|---|---|
| **edit900** | 15.02 / 15.05 | **17.16 / 17.05** | **+13.8%** | 751 / 759, 747 / 755 |
| **edit (256)** | 15.28 / 15.30 | **16.88 / 17.05** | **+11.0%** | 217 / 218, 218 / 219 |
| code | 17.02 / 17.04 | 16.95 / 17.05 | -0.2% | 164 / 176, 161 / 173 |
| chat | 12.66 / 12.72 | 12.79 / 12.71 | +0.5% | 68 / 141 |
| long | 14.54 / 14.55 | 14.55 / 14.56 | +0.1% | 159 / 170 |

The texts: 5 of 5 the baseline's bytes in both rounds. The copy steps replace
the towers' on the edit (751 of 759 drafts kept), but the card stays slower than the exact card with copies (17.2 against 24.2 on
the edit) and than the exact card without them on code, chat and the long question (17.0 / 12.7 / 14.5 against 18.0 / 16.9 /
15.8): every pass of the -draft card routes on the host (the towers' verify rows need it) and its stores lack the towers' 6.7
GB. Measured here, the -draft card no longer pays on any task this bench has (round 2 of the 1214 speed work found code +8.6%
against the exact card of that day).

### Exactness

- **`nextsycl llm spec-check --rows R`** on the exact card (the edit prompt, 40 greedy tokens one at a time as the reference, then
  every offset's R-row pass rolled back to its first row, every row's logits compared): R = 8, 4, 2 - **0 rows with any
  difference** (worst max|diff| / max|ref| 0.00e0; 264 / 148 / 78 rows).
- **Greedy texts**: `llm generate` of the edit at fixed 2 / 4 / 8-row copy passes and under the planner: the baseline's ids
  (md5 0df145b6) every time, and the -draft card's baseline run the same ids. Every server round: every text the baseline's
  bytes (the exact card 8 of 8 in rounds 1-2, 6 of 6 in round 3 with copies on and off; the -draft card 5 of 5 in both rounds).
- **Temperature 1**: `llm generate --temp 1 --seed 7` on the edit (400 tokens): the same ids as the baseline's (82d5c7ee) - a
  copy guess is kept when the sampler's own draw for its row is the guess, one draw a committed token, as the towers' drafts.
- **The -fast card** takes no copies (cold skip): code 256 tokens the baseline's ids (dd340e1e), tg 27.75 both.

### What is left

- **A row's experts.** A copy row costs ~0.55 of a one-row pass: each row brings its own routed experts in, without the
  one-token path's drive reads further ahead (the far routers, `NS_DS41_FILE_AHEAD`, run for one-token passes only) and with the
  host's routing. Reads ahead for every row of a pass would lower the slope; only then would 16-row passes pay.
- **The -draft card** is slower than the exact card on every task measured here (edit 15.0 / 17.2 with copies against 17.4 /
  24.2; code 17.0 against 18.0; chat 12.7 against 16.9): the towers' 6.7 GB and host routing of every pass cost more than their
  drafts win today. Copy drafts are on in it by default (it enables a drafter: they replace the towers' steps where they win).
- The echo's chance table is qwen4's: on DeepSeek's texts 6-11-token matches are right 81% of the time (90% in the table), held
  in check by the conversation's record; a calibration of its own would let code take a few more copies (the replay's oracle
  gives code 1.21x against the planner's 1.10x).
- At a temperature the server draws every request from one stream; a copy step that overshoots `max_tokens` spent more draws
  than the plain step would (the qwen4 round's note): the next request's text moves, not its distribution.
- Not measured: two users paired with copies (pair rounds take none: a copy step runs only for a lone request), pictures
  (vision cards take copies but never guess an image position), the 1M context.

## Stand-ins (2026-12-27): expert sketches in place of cold skip

**The idea is LocalMaxxer's** (DeepSeek "Turbo", github.com/LocalMaxxer/LocalMaxxer, `engine/src/deepseek/standin.rs` and `live.rs`, MIT;
read, never run): every routed expert gets a small affine sketch, and an expert that is not in memory runs as its sketch
instead of being read. The -fast card already leaves such experts out (cold skip: neither VRAM nor the pinned host tier, under
0.2 of the token's routing weight: the expert's row of the products zero); a stand-in puts the sketch in that row instead,
weighed by the combine like the real row. The file format, the fitter (LocalMaxxer ships prebuilt stand-ins and no fitter) and
the engine's rule are our own code; the decision's parts (the priority w^2 * left, anchor tokens, vital experts, PUFF, background
warm reads) follow LocalMaxxer's `moe()`.

The sketch of expert e for a token's FFN input x (the normed input the router and the experts read):

    s(x) = m + sum_{j < k} v_j (u_j . x + b_j)

m, u_j, v_j int8 vectors of the model's width (5120) with a float scale each, b_j a float; the ranks are nested (the first k of a
rank-R file are its best rank-k sketch). `left` (how much of the expert's output the sketch misses on held-out text, per rank) and
`full` (the RMS of its output) ride in each record's head.

Everything is behind `NS_DS41_STANDIN=FILE`; unset, none of it runs (proof below). Code: `llm/deepseek41/src/standin.rs`
(format, sketch arithmetic on AVX2, the decision rule, the capture's blocks), `standin_fit.rs` (the fitter, `nextsycl llm
standins-fit`), `engine/sti.rs` (the switches and the per-layer choice), and a few lines in `engine.rs`'s `moe` (the decode pass
reads its FFN input back with the routing; the stood-in rows uploaded where cold skip uploads zeros; the combine weighs them;
background reads after the layer's own misses; the capture). No kernel changed: the stand-ins compute on the host (below).

### The fitter (ours)

**Data: the exact card's own expert rows.** `NS_DS41_STI_CAPTURE=DIR` makes every exact layer pass append its FFN inputs (the
rows' normed input, t x 5120), its routing (each expert's rows and weights) and every routed expert's output row (the products'
`dn` rows, unweighted, before the combine) to `DIR/L<nn>.bin` (bf16; `standin::Block`). The y rows are the engine's own
IQ2_XXS products, so nothing is recomputed. Captured with `llm audit` on the exact card's env (`--gpu 1,0`, B65 first as
production; `NS_PREFILL_CHUNK=4096` and `NS_DS41_PIN_GIB=30` to hold the memory: placement only), greedy at effort low, 320
tokens a reply: 38 calibration prompts (prose, code generation in eight languages, explanations and reviews of this repo's
Rust, summaries and questions on its docs of 1-1.6K tokens, chat advice, Chinese / French / Spanish, from
`prompts/calib.jsonl`; 6 more were cut off by the memory watch), so both the prompt reading and the model's own replies
are in it: 29,623 rows a layer, 17,344 of prompt passes and 12,279 of decode passes (one-token steps and copy-draft rows). 80 GB in all (2.8 MB a token: x and six expert rows at every layer).

**The fit, an expert at a time:** a reduced-rank ridge regression of the expert's outputs y on its inputs x, solved in the
samples' dual (an expert has a few hundred samples against a width of 5120):

- Xc, Yc: the samples centered; K = Xc Xc^T, S = K + lambda I with lambda = rho tr(K) / n; the ridge fit's outputs are
  Yhat = F Yc with F = K S^-1 = I - lambda S^-1
- the output directions: the top R eigenvectors p_j of M = Yhat Yhat^T = F (Yc Yc^T) F (n x n; subspace iteration and a
  Rayleigh-Ritz step), v_j = Yc^T F p_j normalized
- the coefficients: u_j = Xc^T S^-1 (Yc v_j) (the ridge regression of y . v_j on x), b_j = -u_j . mean(x); m = mean(y)
- int8 per vector (its largest magnitude to 127), the scales in the head

So the sketch's directions are the best rank-R ones *that x predicts* (not the outputs' own principal directions), and the
ranks are nested. Rare experts: the ridge term carries few samples; under 8 samples the mean alone (shrunk by n / (n + 2));
never routed, a zero record. Samples are capped at 1,024 an expert (spread evenly). Held out: whole texts (seq % 8 == 7, 12% of
the samples); `left` in the record is the expert's held-out error at each rank, its layer's pooled one when it has fewer than 3
held-out samples, 1 under 16 samples; the final fit takes every sample. CPU only (`nextsycl llm standins-fit`, 24 threads,
AVX2 2x4 tiles for the Gram products, float64 Cholesky): the 40 layers in 11-13 min, ~3.6 GB of memory.

### What the sketches explain

Held-out error (`left`: sqrt(sum |y - s(x)|^2 / sum |y|^2) over the held-out texts' samples; 1 is what cold skip's zero row
leaves, under 1 the sketch helps in this measure), rho 0.1 (a sweep of 0.01-1 on layers 0, 13, 26, 39 put rank 2-4 best at
0.1, rank 8 at 0.01-0.03; the differences are in the third digit). Two fits: on every sample (`--max-share` unset) and on the
small-share uses only (`--max-share 0.25`: the routing weight under 0.25 of the token's, the uses a stand-in replaces at the
cards' bar of 0.2). Ranks 1 / 2 / 4 / 8; "mean" is the mean output alone:

| layer | all-share fit, all held out: mean / r4 | all-share fit, shares < 0.2: mean / r4 | small-share fit (< 0.25), shares < 0.2: mean / r1 / r2 / r4 / r8 | median samples (small shares) | vital |
|---|---|---|---|---|---|
| 0 | 0.95 / 0.72 |  | 0.93 / 0.90 / 0.89 / 0.87 / 0.84 | 328 | 0 |
| 1 | 0.98 / 0.51 | 0.97 / 0.92 | 0.96 / 0.94 / 0.93 / 0.92 / 0.90 | 289 | 0 |
| 2 | 0.96 / 0.66 |  | 0.95 / 0.93 / 0.92 / 0.91 / 0.89 | 245 | 0 |
| 3 | 0.98 / 0.83 |  | 0.96 / 0.94 / 0.93 / 0.92 / 0.91 | 209 | 0 |
| 4 | 0.97 / 0.93 |  | 0.97 / 0.96 / 0.95 / 0.94 / 0.93 | 271 | 0 |
| 5 | 0.97 / 0.95 |  | 0.98 / 0.97 / 0.96 / 0.96 / 0.95 | 255 | 0 |
| 6 | 0.98 / 0.96 |  | 0.98 / 0.97 / 0.97 / 0.96 / 0.96 | 214 | 0 |
| 7 | 0.98 / 0.86 |  | 0.98 / 0.97 / 0.96 / 0.95 / 0.95 | 221 | 0 |
| 8 | 0.99 / 0.77 |  | 0.98 / 0.97 / 0.97 / 0.96 / 0.95 | 243 | 0 |
| 9 | 0.99 / 0.96 |  | 0.99 / 0.98 / 0.97 / 0.97 / 0.96 | 227 | 0 |
| 10 | 0.89 / 0.56 | 1.00 / 0.97 | 0.98 / 0.98 / 0.97 / 0.97 / 0.96 | 271 | 0 |
| 11 | 0.98 / 0.97 |  | 0.99 / 0.98 / 0.98 / 0.97 / 0.97 | 295 | 0 |
| 12 | 0.98 / 0.96 |  | 0.98 / 0.98 / 0.97 / 0.97 / 0.96 | 316 | 0 |
| 13 | 0.96 / 0.89 | 0.99 / 0.95 | 0.98 / 0.96 / 0.96 / 0.95 / 0.94 | 316 | 0 |
| 14 | 0.94 / 0.77 |  | 0.98 / 0.97 / 0.96 / 0.95 / 0.95 | 294 | 0 |
| 15 | 0.97 / 0.51 |  | 0.96 / 0.94 / 0.93 / 0.92 / 0.91 | 269 | 0 |
| 16 | 0.98 / 0.81 |  | 0.99 / 0.98 / 0.98 / 0.97 / 0.96 | 268 | 0 |
| 17 | 0.98 / 0.90 |  | 0.98 / 0.98 / 0.97 / 0.97 / 0.96 | 299 | 0 |
| 18 | 0.91 / 0.86 |  | 0.98 / 0.97 / 0.96 / 0.96 / 0.95 | 282 | 0 |
| 19 | 0.93 / 0.77 |  | 0.96 / 0.92 / 0.90 / 0.89 / 0.88 | 308 | 0 |
| 20 | 0.85 / 0.05 |  | 0.99 / 0.97 / 0.96 / 0.96 / 0.95 | 233 | 1 |
| 21 | 0.79 / 0.03 |  | 0.97 / 1.01 / 1.01 / 1.00 / 1.00 | 204 | 1 |
| 22 | 0.99 / 0.13 |  | 1.00 / 1.06 / 1.06 / 1.05 / 1.05 | 216 | 0 |
| 23 | 0.78 / 0.04 |  | 1.04 / 0.92 / 0.91 / 0.91 / 0.90 | 226 | 1 |
| 24 | 0.56 / 0.05 | 8.34 / 1.01 | 0.99 / 0.97 / 0.97 / 0.96 / 0.96 | 226 | 1 |
| 25 | 0.92 / 0.06 |  | 0.98 / 0.24 / 0.24 / 0.24 / 0.23 | 211 | 1 |
| 26 | 0.96 / 0.07 | 11.91 / 1.25 | 0.99 / 1.00 / 1.00 / 0.99 / 0.98 | 214 | 1 |
| 27 | 0.85 / 0.05 |  | 0.81 / 0.06 / 0.06 / 0.06 / 0.06 | 226 | 1 |
| 28 | 0.79 / 0.03 |  | 0.99 / 0.97 / 0.97 / 0.96 / 0.96 | 220 | 0 |
| 29 | 0.93 / 0.04 |  | 1.16 / 0.14 / 0.14 / 0.14 / 0.14 | 210 | 3 |
| 30 | 0.94 / 0.06 | 1.17 / 0.13 | 0.98 / 0.12 / 0.12 / 0.12 / 0.12 | 225 | 3 |
| 31 | 0.80 / 0.05 |  | 0.95 / 0.75 / 0.75 / 0.75 / 0.74 | 214 | 1 |
| 32 | 0.95 / 0.91 |  | 0.95 / 0.93 / 0.92 / 0.92 / 0.91 | 221 | 0 |
| 33 | 0.60 / 0.04 |  | 1.01 / 0.63 / 0.62 / 0.62 / 0.62 | 208 | 3 |
| 34 | 0.62 / 0.09 |  | 0.98 / 0.81 / 0.81 / 0.81 / 0.80 | 188 | 1 |
| 35 | 0.55 / 0.07 |  | 0.54 / 0.07 / 0.07 / 0.07 / 0.07 | 218 | 3 |
| 36 | 0.75 / 0.43 | 0.95 / 0.54 | 0.94 / 0.61 / 0.54 / 0.53 / 0.53 | 214 | 6 |
| 37 | 0.92 / 0.74 |  | 0.68 / 0.53 / 0.51 / 0.50 / 0.50 | 232 | 7 |
| 38 | 0.97 / 0.75 |  | 0.80 / 0.47 / 0.45 / 0.33 / 0.30 | 249 | 8 |
| 39 | 0.99 / 0.83 | 1.08 / 0.59 | 1.01 / 0.66 / 0.48 / 0.43 / 0.42 | 272 | 24 |

(The middle column was measured on 8 layers only; "vital" counts the small-share file's experts whose output is at least
8x their layer's median.)

What this says:

- **On all of an expert's uses the sketch looks good** (pooled over the layers: mean 0.88, rank 1 0.58, rank 4 0.53, rank 8
  0.51), and in layers 20-35 a rank-1 sketch leaves only 3-13%: those layers' experts write a large component along one
  direction whose size is linear in x (outside the 16 largest channels it is the same: 77-99% of those layers' energy, so not
  a few massive channels).
- **On the uses a stand-in replaces it does not**: an expert picked with a small share has a different output - in layers
  20-26 the large component is mostly absent there, and the all-sample fit's sketch is *worse than zero* (layer 24: mean 8.3,
  rank 4 1.01; layer 26: 11.9 / 1.25). Fitted on the small shares only, the sketch leaves 0.85-0.97 in layers 0-19 and most of
  20-34, ~1 (nothing) in 21, 22, 26, and helps only in a few layers: 25, 27, 29, 30, 35 (0.06-0.24), 33 (0.62), 31 / 34
  (0.75-0.81) and 36-39 (0.30-0.53).
- Rank: past 2 the gains are in the second decimal except layers 37-39 (rank 4 0.33 against rank 2 0.45 in layer 38). int8
  per vector costs nothing measurable (0.3453 -> 0.3467 pooled at rank 8). The held-out best scale of a sketch is ~1 on all
  uses (0.84-1.06) and 0.36-0.93 on the small-share fit's weak layers: a sketch that explains little should be shrunk, so a
  PUFF below 1 is the least-squares answer there.

The file: 40 x 384 records at rank 8, 1.34 GB (`st/sti-low-r8.bin` and the all-sample `st/sti-r8.bin` in the work dir); the
engine reads the first k ranks it uses (rank 4: 710 MB in host memory). 50 of the 15,360 experts had no small-share use in the
calibration (45 were never routed at all): zero records, cold skip's zero row.

### Where they compute

On the host: a decode pass reads its FFN input back with the routing it already waits for (20 KB more in the same read), the
sketch is ~9 int8 dot / axpy passes of 5,120 (AVX2) per stood-in row, and the rows go up through the upload ring where cold
skip uploads zeros. Measured host time: 0.34-0.72 s over the audit's 1,280 tokens and 1,411 prompt tokens (0.3-0.6 ms a token;
1.48 s with the anchors' row reads in prompt passes), and the audit's tg is the -fast card's (28.32 against 28.26-28.32).
A GPU copy would need the records in VRAM (rank 4: 710 MB, ~60 of the ~11 MiB expert slots, ~2% of
the ~2,700 a card holds) or read over PCIe
from host-visible memory: nothing to win against 0.3-0.6 ms, so no kernel was written (the silo is unchanged).

### Agreement (llm audit)

The held-out prompts (`prompts/eval.jsonl`: a story, Python intervals, public-key crypto, a dinner menu, a Rust word count,
French, an arithmetic word problem, a summary of docs/environment.md - none in the calibration), 160 tokens each = 1,280
positions, the reference the exact card's greedy run (`--gpu 1,0` as production), every other run teacher-forced on it
(`--follow`: each position given the same history). All runs `--ctx 131072` and `NS_DS41_PIN_GIB=32` (the cards' 34 left the box at
the 10 GiB free-memory floor in the capture runs; placement only); the stand-in runs on the -fast card's env plus the switches named. "near ties": the
reference's word under 0.5 logits ahead of the run's. With ~70 differences in 1,280 positions the binomial spread is about
+-8 positions (+-0.6 points): differences under ~1.2 points are noise.

| setting | agreement | differ (near ties) | at margin >= 0.9 | audit tg |
|---|---|---|---|---|
| **noise floor**: the exact card, `--gpu 0,1` (the other arithmetic order) | **98.05%** | 25 (16) | 99.48% | 17.38 |
| exact + `NS_DS41_DENSE_Q4K` alone | 96.41% | 46 (22) | 99.13% | 18.22 |
| exact + cold skip 0.2 / prompt 0.3, 8 alone | 95.00% | 64 (19) | 98.61% | 24.34 |
| exact + stand-ins at the same bars (small-share fit, rank 4) | 94.53% | 70 (23) | 98.19% | 24.37 |
| **-fast card** (cold skip + q4_K) | **94.45%** | 71 (28) | 98.50% | 28.32 |
| -fast + stand-ins, all-sample fit, rank 4 | 93.28% | 86 (26) | 97.31% | 28.26 |
| ... PUFF 0.4 | 93.44% | 84 (29) | 97.96% | 28.25 |
| ... rank 8 | 93.98% | 77 (21) | 96.89% | 28.29 |
| -fast + stand-ins, small-share fit, rank 4 | 93.98% | 77 (23) | 97.91% | 28.32 |
| ... sketches used only under left 0.9 (`NS_DS41_STANDIN_MAX_LEFT=0.9`) | 94.53% | 70 (22) | 98.15% | 28.32 |
| ... priority w^2 left + anchors and vital experts real | 94.22% | 74 (25) | 97.98% | 27.62 |
| -fast with every file expert left out (cold skip 1.01) | 80.78% | 246 (30) | 88.74% | 33.19 |
| -fast with every file expert stood in (bar 1.01, small-share fit) | 78.67% | 273 (27) | 87.12% | 32.89 |

**No stand-in setting is above the -fast card**: the best (94.53%) is the -fast card's 94.45% within the noise, and so is
the exact env's pair (94.53% against cold skip's 95.00%). The all-sample fit is a point worse (its sketches are wrong on small
shares, above). At the aggressive end, decode with no file reads at all is +17% tg but loses 14 points either way, the
stand-ins 2 more. Of the -fast card's 3.6 points under the floor, q4_K attention takes ~1.6 and cold skip ~3 (they overlap);
a stand-in that leaves 0.85-0.97 of a small-share expert's output in most layers cannot give back a measurable part of the
second.

Position by position (McNemar, found for the GLM round: the positions only one of two runs gets wrong, and the binomial p of
that split): -fast against stand-ins under left 0.9, 17 / 16 (p 1.0); against the small-share fit at rank 4, 18 / 24 (p 0.44);
against the all-share fit, 15 / 30 (p 0.036: worse than the zero row); exact env cold skip against stand-ins, 17 / 23 (p 0.43).
`paired.py` in the work dir.

### Speed: the server A/B

Test servers (`bench/srv.sh`: container `sti-srv` on :18996, each card's registered env read from the registry, `--gpu all
--ctx 131072 --parallel 2`, `NS_DS41_PIN_GIB=32` for every setting, a fresh copy of the card's expert profile), many requests a
process, greedy at effort low: doc5k (a 5,093-token summary of this file's first part), code (Python, 256), chat (200), edit900
(the 876-token edit, ~890 out), long40k (a 39,547-token summary, 128 out). Two interleaved rounds: round 1 exact, -fast, fs,
fm; round 2 fm, fs, -fast, exact. fs = -fast + stand-ins (small-share fit, rank 4); fm = fs with sketches used only under
left 0.9 (the card file below). tg (round 1 / round 2), pp for the long prompts:

| task | exact | -fast | fs | fm |
|---|---|---|---|---|
| doc5k | 15.51 / 16.06, pp 398 / 400 | 26.70 / 26.72, pp 443 / 444 | 27.16 / 27.24, pp 444 / 444 | 26.83 / 26.80, pp 444 / 442 |
| code | 17.38 / 17.96 | 29.59 / 29.64 | 27.57 / 27.62 | 28.36 / 28.33 |
| chat | 16.33 / 16.75 | 28.52 / 28.49 | 28.32 / 28.37 | 28.12 / 28.02 |
| edit900 | 23.65 / 23.62 | 29.25 / 29.25 | 29.30 / 29.31 | 29.18 / 29.12 |
| long40k | 12.62 / 12.68, pp 644 / 644 | 22.78 / 22.83, pp 674 / 680 | 23.10 / 23.06, pp 686 / 670 | 22.68 / 22.65, pp 678 / 677 |

Every setting writes the same bytes in both rounds (placement is deterministic), so the rounds repeat to 0.1-0.4%. The
stand-in settings write other texts than -fast (fs on all five, fm on all but edit900), so their tg is another text's: +1.8% on
doc5k and +1.2% on long40k for fs, -6.9% on code; fm within -4.3% .. +0.4%. pp is the same to 1-2%. Neither is "clearly
above" -fast on any task, and the host's sketch work is not what moves them (0.3-0.6 ms a token, above).

**The long generation** (the repetition check of the VQ round, 2026-10-21: per window of 400 words the unique-word ratio and the
share of 5-grams seen earlier in the text; a story of ~2,500 words about two sisters saving an orchard, max 3,000 tokens, one
server each, round 3):

| setting | tokens | words | unique-word ratio | 5-gram repeats | per 400 words: first / last / worst (unique / repeats) | tg |
|---|---|---|---|---|---|---|
| exact | 2,843 (its own end) | 2,234 | 0.360 | 0.002 | 0.53/0.00, 0.56/0.01, 0.53/0.00 | 19.70 |
| -fast | 2,637 (its own end) | 2,077 | 0.381 | 0.000 | 0.59/0.00, 0.52/0.00, 0.52/0.00 | 30.83 |
| fm | 3,000 (cut at the limit, in its last scene) | 2,325 | 0.383 | 0.002 | 0.57/0.00, 0.58/0.01, 0.55/0.00 | 30.41 |

No collapse with stand-ins: the same plain, varied prose as -fast's (the VQ quant's degraded run went to 0.2 / 0.97); fm's text
is another one and ran longer.

### The card

`model-cards/llm/deepseek-v4.1-flash-1214-iq2xxs-standin.yml`: the -fast card's env plus `NS_DS41_STANDIN=<sti-low-r8.bin in the
work dir>`, `NS_DS41_STANDIN_RANKS=4`, `NS_DS41_STANDIN_MAX_LEFT=0.9` (fm above). Not registered, and no other card changed:
measured as good as -fast, not better.

### Switched off: the cards as they were

`NS_DS41_STANDIN` unset runs none of it: the decode pass reads back what it read before (the FFN input joins the routing's read
only when stand-ins are on in decode), the rule's vectors are all false so `skip` and the combine's weights are cold skip's own,
copy drafts, pair rounds and prompt stops keep their conditions. Checked against the baseline build (main d4ad251b:
`dist/nextsycl-stibase` + `silo-stibase/`; this build's silo is the same, no kernel changed), each card's registered env
(`NS_DS41_PIN_GIB=32` on both sides), test servers, greedy at effort low:

| card | tasks | texts |
|---|---|---|
| deepseek-v4.1-flash-1214-iq2xxs | doc5k, code, chat, edit900, long40k, both rounds (bx1 / nx1, bx2 / nx2) | the baseline's bytes on every one |
| deepseek-v4.1-flash-1214-iq2xxs-fast | doc5k, code, chat, edit900, long40k, both rounds | the baseline's bytes on every one |
| deepseek-v4.1-flash-1214-iq2xxs-draft | doc5k, code, chat, edit900 | the baseline's bytes on every one (drafts 747 / 755 kept on edit900, both) |

`nextsycl llm spec-check` (this build, the edit prompt, 40 tokens): the exact card at 8-row passes 0 of 264 rows differ, at 4-row
passes 0 of 148 (worst max|diff| / max|ref| 0.00e0 both); the -draft card at 5-row passes 0 of 180 (0.00e0).

Speed switched off: round 2 (this build first, then the baseline) gives the same tg on the exact card - doc5k 16.06 / 16.02, code
17.96 / 17.96, chat 16.75 / 16.75, edit900 23.62 / 23.65, long40k 12.68 / 12.69 - and on -fast 26.72 / 26.74, 29.64 / 29.70,
28.49 / 28.40, 29.25 / 29.24, 22.83 / 22.81 (round 1, the baseline first, had this build 1-3% lower on the exact card's three
short tasks: the order, not the build); the -draft card's tg is the same to 0.3% (one round).

### What was dropped

- **The one-layer-late correction for host-tier experts** (LocalMaxxer's LAG: the stand-in now, the real expert on the CPU
  beside, the difference into the residual a layer later). Not built: here a host-tier expert is not computed on the CPU but
  copied up and multiplied on the card, and the -fast card's copy waits are 0.93 + 0.36 ms of its 37.7 ms token (the
  breakdown above, "Where a steady token goes"): hiding them all is under 3.5% of tg, while the correction would have to ride
  DeepSeek's four mHC streams through the next layer's two mixes. With the stand-in itself no better than a zero row, the
  approximation it would buy speed with is not there.
- **The draft card's verify rows** (step 4 of the plan): only if stand-ins beat cold skip - they do not.
- **Pinning the vital experts** in memory: the switch makes them always real (`NS_DS41_STANDIN_ANCHOR`); they are few (0-3
  a layer, 6-24 in layers 36-39 of the small-share file) and the anchors-and-vital setting measured no better (94.22%).
- **A GPU kernel for the sketches**: the host path costs 0.3-0.6 ms a token and no VRAM (above).
- **PUFF**: it shrinks a sketch toward the zero row; 0.4 was 93.44% against 93.28% at 1 on the all-sample fit (noise), and
  the small-share fit's sketches are calibrated already (held-out best scale ~1 where they explain anything).
- **Background warm reads** (`NS_DS41_STANDIN_WARM`): built, not measured - they turn a stood-in expert into the real one
  sooner, which is the exact card's direction at the exact card's cost, not a stand-in gain.

### What is left

- **The rank-k affine sketch is the limit, not its fit**: on the uses a stand-in replaces, a linear map of x leaves 85-100% of a
  small-share expert's output (in norm) in 28 of the 40 layers. A stand-in that could pay would have to be nonlinear and still
  small - e.g. each expert pruned to the few hundred of its 2,304 hidden units that its small-share inputs use (256 units at q4_K:
  ~2.2 MB an expert, ~34 GB for all: more than the box's free host memory), or a shared small "expert of the cold experts" per layer.
- **A share-aware sketch** (a term linear in the routing weight) for the large-share uses: layers 20-35's large component
  grows with the routing weight, which is why the all-sample fit is wrong on small shares; it would matter only for an
  aggressive bar, where zeros and stand-ins lose 14 and 16 points against -fast.
- More calibration text: the experts have a median of ~210-330 small-share samples (the ridge term carries them); the
  capture was cut at 38 of 44 prompts by the memory watch (it writes ~2.8 MB a token; `NS_DS41_PIN_GIB=30` held it to
  MemAvailable ~9-18 GiB).
- Reproduce: the work dir `/var/mnt/4TBSSD/sti-work` on hardac1 (`aud.sh` an audit run, `audtab.sh` the reports, `fit.sh` the
  fitter, `bench/ab-sti.sh` + `bench/abtab.py` the server A/B, `spec.sh`; scripts `~/src/sti-{build,locked,run,tok,memwatch}.sh`;
  build copy `~/src/nextsycl-sti`). The capture (80 GB, `cap/`) can be deleted; the fits' reports are in `fit/`.
