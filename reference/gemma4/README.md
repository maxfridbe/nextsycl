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

### Reference results

The 23 input IDs and first greedy token (`236800`, digit 3) matched llama.cpp `de7fa0a3` on all three GGUFs. The last column compares the engine's one-token decode after the prefix against feeding all 23 tokens at once.

| Card | Lowest layer cosine (60 layers) | Final logits cosine vs CPU | Incremental logits cosine |
|---|---:|---:|---:|
| IT | 0.998337 | 0.999852 | 0.9999770 |
| Novelist Eclipse | 0.998343 | 0.999847 | 0.9999707 |
| ARA Heretic | 0.998203 | 0.999844 | 0.9999781 |

On IT, `spec-check` matched 14/14 rows and `batch-check` matched 16/16 greedy tokens with zero maximum logit difference. To check the [chat example](../../model-cards/guides/gemma4.md) and cache, start an IT worker on a free loopback port.

```bash
nextsycl llm serve "$model" --host 127.0.0.1 --port 8085 --gpu 0 --parallel 1 \
    --ctx 4096 --name gemma-4-31b-it --prompt-cache-mib 512 --keep-requests 0
```

The short example returned `3973` and was below the server's 64-token checkpoint threshold. For a longer turn, supply a function named `lookup_parcel` described as “Look up a parcel by tracking code.” Give it one required string parameter `code` described as “Tracking code”. Ask “Call lookup_parcel for tracking code AB42. Then tell me the locker number.” At temperature zero with 128 output tokens, the assistant passed `{"code":"AB42"}`. Append the assistant call and a tool reply of `{"locker":731}`. Both ordinary and streaming completions reported 731 and reused 81 of 114 prompt tokens on the follow-up.

## B70 measurements

On 2026-12-30 the IT card ran on one Arc Pro B70 at `6e1a11a9`, the first commit with this engine. The [gate run](../../tooling/gate-baselines.json) uses the same hash map prompt as Inkling 2, 4,096 context, temperature zero, 65 prompt tokens and 128 generated tokens. The rates cover prompt processing and generation separately. They exclude model loading. Each process starts fresh, so initialization during the short prefill counts toward its time.

| Pair | Prompt logits and greedy IDs (SHA-256 prefix) | Prompt tokens/s | Generated tokens/s |
|---|---|---:|---:|
| Baseline | `fae0a34a4e23b3fb` | 22.1 | 17.66 |
| Repeat | `fae0a34a4e23b3fb` | 22.0 | 17.65 |

All four pairs of output files matched byte for byte across runs. Each rate is the better of two runs as in [gate.sh](../../tooling/gate.sh). These are host measurements using the release CLI and oneAPI AOT kernels for `bmg-g31` from `ns/ns.cpp`, `llm/glm5next/glm.cpp`, `llm/common/mmvq.cpp` and `llm/gemma4/gemma4.cpp` under `kernels/`. Podman was unavailable, so the full cross-engine gate still needs a run.

To replay the IT comparison with the standard build, set `root` to the parent of the model card's `gemma-4-31b-it` directory. Use a dedicated test GPU.

```bash
NS_GATE_HOST=local NS_GATE_GPUS=0 NS_GATE_PATHS="/var/mnt/4TBSSD/nextsycl-models=$root" \
    tooling/gate.sh HEAD HEAD llm/gemma4
```

## Source boundaries

The session, checkpoint and shared-product bindings adapt NextSYCL `llm/llama/src/{lib,ffi}.rs` at `2b55de1a`. The attention reduction follows `kernels/llm/llama/llama.cpp` at the same revision. All three source files are identical at upstream commit `8c75b08b`. Graph reference was llama.cpp `src/models/gemma4.cpp` at `de7fa0a3`. Formatting references were [Google's card](https://huggingface.co/google/gemma-4-31B-it) and the tokenizer metadata in the [Unsloth quant](https://huggingface.co/unsloth/gemma-4-31B-it-GGUF/tree/c1ac76e99d5513b141e8adde7288b85c3f9c32ec). The normal NextSYCL kernel build collects the engine's C++ source. A downstream service can select and supervise these models independently of the portable engine.
