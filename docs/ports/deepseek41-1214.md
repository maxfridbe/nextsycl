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
- No `NS_DS41_REPLICA` (1017's copy of shards 2-5 on the 4 TB drive): the cards leave it out; make one and set it and
  `NS_DS41_REPLICA_SHARE` to bring the 1017 read speed.
- Vision: Unsloth's `mmproj-F16.gguf` (1.0 GB) is llama.cpp's clip form; the engine's `*.vision.gguf` sidecar is its own
  (`deepseek4.sidecar` = `vision`, tensors under `vision.*`; docs/ports/deepseek41.md, Vision), so it does not read it as it is.
  The 1017 sidecar (the VQ repository's `DeepSeek-V4.1-Flash.vision.gguf`) may serve 1214 if the ViT and aligner are unchanged:
  compare tensors with the mmproj's before relying on it.
