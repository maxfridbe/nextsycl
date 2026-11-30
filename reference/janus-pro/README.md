# Janus-Pro-7B reference

Two references, one for each part of the pipeline; `nextsycl image check` compares the engine to both
(`docs/ports/janus-pro.md` has the numbers).

## The language model: llama.cpp over the same GGUF (CPU)

`reference/llama-dump/ns-dump.cpp` (see its README for the build): one forward pass over the prompt as the engine
reads it, every layer's output as float32. The prompt is Janus's generation template, special tokens parsed (llama.cpp
adds no second BOS: the template's own is the one):

```sh
P=$(python3 -c 'print("<｜begin▁of▁sentence｜><|User|>: A close-up photo of a red fox sitting in the snow, soft morning light\n\n<|Assistant|>:<begin_of_image>", end="")')
NS_DUMP_DIR=DIR/lm NS_DUMP_RE='^(inp_embd|l_out-[0-9]+|result_norm)$' \
  llama-ns-dump -m Janus-Pro-7B-LM.Q4_K_M.gguf -p "$P" --device none -ngl 0 -t 12
printf 'A close-up photo of a red fox sitting in the snow, soft morning light' > DIR/prompt.txt
```

It writes `lm/tokens.txt` (25 ids), `lm/index.tsv` and the `.f32` files. `nextsycl llm check Janus-Pro-7B-LM.Q4_K_M.gguf DIR/lm`
runs the chat engine (`llm/llama`) against them; `nextsycl image check DIR --model janus-pro-7b-image --stages tokens,lm`
runs the image engine's own language model (`image/janus`, on the diffusion kernels) against the same files and checks
that the engine's token ids equal llama.cpp's.

## The generation head, aligner and VQ-16 decoder: `ref.py` (CPU, float32)

The release's first checkpoint shard read with torch (bfloat16 values in float32), the layers written out as
deepseek-ai/Janus and LlamaGen define them. In a container with 16 GB:

```sh
podman run --rm --memory 16g -v /data:/data python:3.14-slim /data/venv/bin/python -I ref.py \
  --shard /data/pytorch_model-00001-of-00002.bin --out DIR --lm-dir DIR/lm [--codes DIR/ours_codes.txt]
nextsycl image check DIR --model janus-pro-7b-image --stages head,aligner,vq
```

`--codes` feeds the decoder the grid the engine sampled (its `full` stage writes `ours_codes.txt`), so the two pictures
are the same grid through two decoders.
