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
