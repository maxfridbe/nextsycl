# Dense Gemma 4 31B text inference

The [Rust engine](../../llm/gemma4/src/lib.rs) and [SYCL kernels](../../kernels/llm/gemma4/gemma4.cpp) share one graph across the three Q4_K_M cards. The loader checks dimensions and layer patterns. It uses the embedding as the output matrix when the GGUF omits a separate head. The Novelist quant has a separate head. No projector, draft model, per-layer embeddings or MoE path is supported.

- Five local attention layers alternate with one global layer, repeated ten times. The local window includes the current position and 1,023 previous positions. Global layers use raw K as V before normalization. The query and key norms have learned scales, the value norm does not. The rotary factors apply only to global layers.
- The prompt path processes up to 512 rows and uses the shared half GEMM above eight rows. Short passes use Q8_1 activations against the stored K-quants. Attention accumulates in float. The full FP16 cache uses 901,120 bytes per position, 6.875 GiB for 8,192 tokens. Keeping all positions makes rollback and checkpoints independent of a wrapping window. This is an engine limit, not the training context.
- The [formatter](../../crates/tok/src/gemma4.rs) implements direct text answers, tool declarations, calls and replies. The tokenizer recognizes Gemma turn markers, uses ranked merges over escaped spaces and keeps user content literal. It never evaluates embedded Jinja. There are no architecture-specific environment variables.

## Verification

Use the [llama.cpp dump tool](../llama-dump/ns-dump.cpp) with the same GGUF and a CPU reference. The reference adds BOS. Include it once when tokenizing directly. Run each GPU command with exclusive access to the test device.

```bash
prompt=$'<|turn>user\nReturn the digits 3973 alone.<turn|>\n<|turn>model\n<|channel>thought\n<channel|>'
NS_DUMP_DIR="$dump" NS_DUMP_RE='^(inp_scaled|l_out-[0-9]+|result_norm|result_output)$' \
    llama-ns-dump -m "$model" --device none --no-repack -ngl 0 -c 512 -t 4 -p "$prompt"
nextsycl llm info "$model"
nextsycl llm tokenize "$model" "<bos>$prompt"
nextsycl llm check "$model" "$dump" --gpu 0
nextsycl llm spec-check "$model" --gpu 0 --prompt 'List three fruits.' --n 8 --rows 2
nextsycl llm batch-check "$model" --gpu 0 --prompts 'List three fruits.|Count from one to five.' --n 8
```

Compare token IDs with `tokens.txt`, inspect per-layer and logit cosine similarities and check the greedy token against `next.txt`. The reference uses different quantized products. Exact floating-point equality across engines is not expected. The row and batch checks exercise the engine against itself. The batch path executes independent sessions in sequence.

## Source boundaries

The session, checkpoint and shared-product bindings adapt NextSYCL `llm/llama/src/{lib,ffi}.rs` at `2b55de1a`. The attention reduction follows `kernels/llm/llama/llama.cpp` at the same revision. All three source files are identical at upstream commit `8c75b08b`. Graph reference was llama.cpp `src/models/gemma4.cpp` at `de7fa0a3`. Formatting references were [Google's card](https://huggingface.co/google/gemma-4-31B-it) and the tokenizer metadata in the [Unsloth quant](https://huggingface.co/unsloth/gemma-4-31B-it-GGUF/tree/c1ac76e99d5513b141e8adde7288b85c3f9c32ec). The normal NextSYCL kernel build collects the engine's C++ source. A downstream service can select and supervise these models independently of the portable engine.
