# Qwen4-35B-A3B in NVFP4 (Basalt's pack): port notes

Basalt's published NVFP4 pack of Qwen4-35B-A3B, read as it is and run by the `llm/qwen4` engine with a silo of its own,
`kernels/llm/qwen4nvfp4/silo/` (`dist/silo/libnextsycl-qwen4nvfp4.so`). The question was whether the technique that makes NVFP4
fast on AMD's cards (basalt-rocm) carries over to Intel's, and what the pack is worth beside the card served today,
`qwen4-35b-a3b-q4kxl` (Unsloth UD-Q4_K_XL). Cards: `qwen4_qwen4nvfp4_35b_nvfp4_qwen4-35b-a3b-b70` and `-b65`,
options beside that card, which stays the default (user, 2026-12-31).

## The short answer

The technique carries over, and the pack is faster than the file served today; it is also measurably further from the original model.

| | B70 | B65 |
|---|---|---|
| pp, 1.8K to 136K tokens, drafts off | +30 to +56% (2,602 -> 4,070 at 1.8K, 2,863 -> 3,857 at 15.8K, 2,478 -> 3,232 at 136K) | +24 to +34% |
| tg without drafts | +10 to +14% (81 -> 92) | +25 to +30% (66 -> 85) |
| tg as production drafts, ordinary text | -1 to +15% | +22 to +44% |
| tg as production drafts, a 900-token edit | +49% (259 -> 387) | +87% (171 -> 320) |
| KLD to the BF16 model, 201,448 rows | 0.0699 against 0.0512 (+0.0187 ± 0.0012) | |
| top-1 agreement | 93.78% against 94.78% (-1.00 ± 0.06 points) | |

So it does not replace `qwen4-35b-a3b-q4kxl`; it is offered beside it: it trades a point of agreement for the speed. And a good part of the speed is not the file's: a
third of the prompt gain and two thirds of the one-token gain come from hyper-connection kernels that have nothing to do with NVFP4, and
the way the experts are multiplied (the scale folded into a half weight, tiles widened in registers, whole rows summed by the matrix
unit) should serve UD's Q4_K and Q5_K experts too (What is left).

## Credit

The method is **Basalt**'s: Jesús Gulfo's Basalt (CUDA) and its ROCm fork, [dardeaw/basalt-rocm](https://github.com/dardeaw/basalt-rocm),
both MIT. Their documents and sources were read to learn it; no code of theirs is in this repository - the kernels here are
written from the method, for another instruction set. The pack is `jesdga/Qwen4-35B-A3B-Basalt` (Apache-2.0), revision `e986e975`,
`Qwen4-35B-A3B-NVFP4.basalt`, 34,384,266,513 bytes, SHA-256 `09bc931b...07c0`, at
`/var/mnt/4TBSSD/nextsycl-models/qwen4-35b-a3b-nvfp4/` on hardac1.

## The method, there and here

An NVFP4 block is 64 values: 4 UE4M3 scale bytes (one for each 16 values) and 32 bytes of E2M1 codes; a matrix (one of an
expert's three) has a float32 scale on top. A matrix unit sums over many inputs before anything can be multiplied in, so a
scale that changes every 16 inputs would end its sum every 16 inputs. What basalt-rocm does on RDNA4: a code times its scale
is a small float itself, so the scale is folded into the weight and the matrix unit (FP8 WMMA) runs across the groups.

Xe2's matrix unit (XMX) has no FP8 type. The nearest one that holds the folded weight is **half**:

- An E2M1 code has 2 significant bits, a UE4M3 scale 4: their product at most 6, in a range half covers. It is exact.
- The activations are half (basalt: FP8 or int8 with a scale), the accumulators float32. The rounding left is the
  activations' to half (rel. 2e-4) and the sums'.
- The pack's other matrices are int8 rows and E4M3 rows (the hyper-connections) with **one** scale a row. Both code types are
  exact in half too, so the unit sums the whole row and the scale multiplies the finished sum once.
- The MTP block's experts are Q2_0, whose block scale folds in the same way.

How a tile is decoded, without tables, gathers or local memory: every matrix is repacked at load, value for value, into tiles
of 16 output rows x 16 inputs in the order the unit's packed B operand wants (pairs of inputs). A thread streams one
contiguous run of bytes and widens it in registers. For NVFP4 a dword of codes gives four operands' worth of magnitudes: the E2M1
magnitude bits land at half's bits 9-11 by a shift and a mask, which reads as the value x 2^-14 (0.5 becomes a subnormal, so
denormals must be on), the scale's 7 low bits at bits 7-13, which reads as the scale x 2^-8; one half multiply folds them
and one power of two goes into the matrix's scale.

A useful property of the unit: each activation row is a row of a DPAS of its own, so its result has the same bits however
many rows share the launch. That is what exact draft verification needs, and it is checked (below).

What stays the `qwen4` silo's, unchanged: attention, the indexer, the router, DeltaNet's scan, norms, graphs, K / V tiers. The pack's
kernels: `mv.cpp` (up to 4 matrices over up to 32 rows in one launch), `moe.cpp` (a few rows' routed experts, each distinct
expert read once for all rows that picked it), `pmoe.cpp` (a prompt's experts, rows grouped by expert, 32 rows a tile), `gemm.cpp`
(a prompt's dense products), `phc.cpp` (a prompt's hyper-connections fused), `pack.cpp` (the repacking).

## Reading the file

`crates/gguf/src/basalt.rs` reads the container and presents it as the GGUF the engine knows (its metadata is a GGUF header kept inside),
tensors at absolute offsets. The file is an untrusted download: every section, offset, size and shape is checked against the file and
the model's geometry before a byte is used, and a crafted file is refused in the tests. `engine_arch` calls it
`qwen4exp.basalt`. Not read: the vision tower, DFlash2 (not in the pack).

A trap: `NS_SILO_NAME` (what a card's `silo: {name}` sets) replaces **every** silo an engine opens by that one library. This file needs two,
so its card must not name one; with `NS_SILO_NAME=qwen4` it would run on the plain path (the load says so).

## Checks

All on hardac1, logs under `/var/mnt/4TBSSD/nvfp4-work/`.

| check | result | log |
|---|---|---|
| the pack's SHA-256 | as published | `sha.txt` |
| our reading and repacking against a decode written apart from it (`reference/qwen4nvfp4/decode.py`, numpy, from the file's bytes) | 43 matrices, the same float32 values bit for bit | `decode-check.txt` |
| repacked matrices, and the products' own register decoders, against the scalar decode | bit for bit, all forms (int8, E4M3, half, NVFP4, Q2_0) | `out/kern-i1.txt` |
| dense products against float32 products of the same half activations | rel. error 3.5e-7 to 9.5e-7 (against float32 activations 2.0e-4 to 3.4e-4: the rounding to half) | same |
| routed experts, a few rows | 1.6e-5 (NVFP4), 9.0e-6 (Q2_0); a prompt's 2.1e-4 (its intermediate is half) | same |
| hyper-connections, a few rows / a prompt's fused form | 3.7e-6 / 7.9e-6 on the mixed row, 2.3e-8 on the updated streams | same |
| a row alone against the same row in passes of 2, 3, 4, 7, 8, 12, 16 and 32 rows | 0 values differ | same |
| verify passes of 4 to 32 rows against one-token decode, whole model | 0 difference in every logit: 4, 8, 16, 32 rows on the edit prompt, 4 and 32 after 15.8K tokens | `out/spec-i2-*.txt` |
| greedy text with production's drafting (3 MTP drafts, copy drafts) against none | the same tokens on both cards: B70 7 texts (chat, code, prose, Chinese, the 900-token edit, after 15.8K and 61.5K tokens), B65 4; again in every bench run (final build) | `out/gen-i1-*`, `out/gen-i1b65-*`, `bench/seq.jsonl` |
| the production card with this build against production's own binary (UD-Q4_K_XL, drafts off and on) | the same tokens: B70 8 of 8 pairs (final build), B65 6 of 6 (the build before the int8 trial) | `out/prodab-p2.txt`, `out/prodab-p1.txt` |

The plain path (`NS_Q4N=0`: every matrix expanded to half, the shared GEMMs) and the silo give the same text for about 55 tokens of the
chat prompt and part at a near tie; the same happens between any two of the engine's numerically different paths. Greedy text is not
a check there, the errors above and the quality below are.

## Quality against the BF16 original

`nextsycl llm quality` (docs/checking.md) on Basalt's own reference, `ref_qwen4_35b_assistant.safetensors` (SHA-256 `6ad492ae...3957`,
from the BF16 model): all 410 conversations of up to 5,120 tokens, 201,448 rows, both files with the same program, B70, K / V in half,
2026-12-31. The rows scored run as 8-row decode passes, everything before them as prompt passes. Error bars resample conversations.

| file | rows | KLD mean | median | p99 | top-1 | PPL ratio |
|---|---:|---:|---:|---:|---:|---:|
| UD-Q4_K_XL (served today) | 201,448 | **0.0512 ± 0.0029** | 0.00026 | 0.855 | **94.78 ± 0.22%** | 1.0233 ± 0.0015 |
| NVFP4 pack, this port | 201,448 | 0.0699 ± 0.0038 | 0.00039 | 1.167 | 93.78 ± 0.26% | 1.0452 ± 0.0027 |
| NVFP4 minus UD-Q4_K_XL, same rows | 201,448 | +0.0187 ± 0.0012 | | | -1.00 ± 0.06 points | |
| *Basalt's published figure for its pack (CUDA, int8 K / V, an earlier file whose MTP block differed)* | 201,448 | *0.0714 ± 0.0038* | *0.00041* | *1.188* | *93.66 ± 0.26%* | *1.0468 ± 0.0027* |

The port reproduces Basalt's figure for the pack (their K / V is int8, ours half; their tool bounds the log-probabilities missing from its
top 256 where ours reads all of them), which says the file is read and computed right. **The pack is measurably further from the original than
the file served today**: 4.5 bits a weight in every expert against UD's Q4_K to Q6_K (the trunk 19.2 GiB on the card against 22.3).

| kind | rows | UD KLD / top-1 | NVFP4 KLD / top-1 |
|---|---:|---:|---:|
| chat | 92,124 | 0.0689 / 92.84% | 0.0940 / 91.56% |
| code | 59,558 | 0.0103 / 98.06% | 0.0139 / 97.72% |
| reasoning | 10,732 | 0.0128 / 98.20% | 0.0177 / 97.83% |
| other languages | 33,823 | 0.0883 / 92.88% | 0.1229 / 91.20% |
| tool calls | 5,211 | 0.0462 / 96.76% | 0.0469 / 96.45% |

Files: `quality/q1-{pack,ud}-{0,1}.{tsv,txt}` (two halves each), `quality/q1-pair.txt`.

## Speed

2026-12-31, hardac1. **Q4_K_XL** is production as it is served: production's own binary (its embedded libraries) with its card's settings;
**NVFP4** is this build on the pack. Both: the chat server with the card's layout (`--ctx 1048576,32768`, two sessions), one request at a time,
greedy, prompt cache off, the same prompts. Every run is shown, in time order; a server start each. B70: two rounds, production, pack, pack, production,
then pack, production, production, pack; B65: one round of the first kind. pp = prompt tokens a second, tg = generated tokens a second.
Raw: `bench/seq.jsonl`, `bench/srv-b1*.log`, `bench/chain-b1*.txt`, texts in `bench/text/` (`bin/srv.sh`, `seq.py`, `tab.py`).

B70, pp (tok/s), drafts off:

| prompt tokens | Q4_K_XL | NVFP4 | NVFP4 against Q4_K_XL |
|---|---:|---:|---:|
| 1,803 | 2,243 / 2,499 / 2,845 / 2,821 | 4,052 / 4,123 / 4,005 / 4,102 | +56% |
| 8,332 | 2,550 / 2,689 / 2,883 / 2,916 | 3,412 / 4,012 / 3,899 / 4,030 | +39% |
| 15,821 | 2,929 / 2,704 / 2,885 / 2,935 | 3,583 / 3,904 / 3,919 / 4,021 | +35% |
| 35,347 | 2,535 / 2,575 / 2,750 / 2,777 | 3,310 / 3,764 / 3,553 / 3,614 | +34% |
| 135,618 | 2,419 / 2,439 / 2,498 / 2,555 | 3,115 / 3,378 / 3,193 / 3,244 | +30% |

B70, pp (tok/s), drafts as production (3 MTP + copy drafts):

| prompt tokens | Q4_K_XL | NVFP4 | NVFP4 against Q4_K_XL |
|---|---:|---:|---:|
| 1,803 | 2,614 / 2,812 / 2,080 / 2,754 | 3,487 / 3,875 / 3,832 / 2,684 | +35% |
| 8,332 | 2,812 / 2,822 / 2,390 / 2,815 | 3,728 / 3,903 / 3,855 / 3,132 | +35% |
| 15,821 | 2,766 / 2,784 / 2,454 / 2,812 | 3,622 / 3,835 / 3,810 / 3,215 | +34% |
| 35,347 | 2,677 / 2,679 / 2,405 / 2,672 | 3,541 / 3,592 / 3,561 / 3,157 | +33% |
| 135,618 | 2,440 / 2,464 / 2,338 / 2,462 | 3,165 / 3,197 / 3,101 / 3,034 | +29% |

B70, tg (tok/s), drafts off:

| text | Q4_K_XL | NVFP4 | NVFP4 against Q4_K_XL |
|---|---:|---:|---:|
| chat | 81.3 / 80.5 / 82.1 / 81.5 | 92.1 / 92.9 / 91.2 / 90.8 | +13% |
| code | 81.7 / 82.3 / 82.7 / 81.0 | 91.4 / 92.0 / 91.0 / 89.7 | +11% |
| prose | 79.8 / 80.0 / 82.7 / 80.6 | 91.2 / 93.2 / 91.3 / 90.7 | +13% |
| Chinese | 80.0 / 80.2 / 82.1 / 80.8 | 91.3 / 92.7 / 91.7 / 91.0 | +14% |
| a 900-token edit | 83.2 / 83.4 / 83.5 / 83.2 | 91.5 / 91.8 / 91.3 / 91.1 | +10% |
| after 15,821 tokens | 80.7 / 79.5 / 81.5 / 79.9 | 88.3 / 91.1 / 89.4 / 87.8 | +11% |
| after 135,618 tokens | 76.9 / 77.3 / 75.5 / 77.1 | 83.5 / 87.7 / 84.4 / 84.1 | +11% |

B70, tg (tok/s), drafts as production (3 MTP + copy drafts):

| text | Q4_K_XL | NVFP4 | NVFP4 against Q4_K_XL |
|---|---:|---:|---:|
| chat (accepted 101/149, 91/159) | 115.1 / 115.1 / 114.7 / 115.5 | 118.8 / 121.8 / 118.6 / 120.4 | +4% |
| code (accepted 168/192, 169/193) | 151.5 / 151.5 / 150.4 / 148.3 | 173.5 / 175.6 / 173.2 / 172.0 | +15% |
| prose (accepted 120/191, 98/201) | 111.7 / 111.6 / 110.7 / 111.3 | 109.9 / 112.2 / 109.5 / 110.4 | -1% |
| Chinese (accepted 106/150, 110/153) | 112.2 / 112.8 / 112.5 / 112.8 | 127.6 / 129.3 / 126.2 / 127.5 | +13% |
| a 900-token edit (accepted 815/873, 803/874) | 258.4 / 259.2 / 258.7 / 258.5 | 388.1 / 389.1 / 384.9 / 384.7 | +49% |
| after 15,821 tokens (accepted 160/194, 157/191) | 135.3 / 134.9 / 134.7 / 132.2 | 150.5 / 152.3 / 150.0 / 149.9 | +12% |
| after 135,618 tokens (accepted 142/183, 149/215) | 118.5 / 120.0 / 118.6 / 118.3 | 133.3 / 134.1 / 130.6 / 130.0 | +11% |

(B70: texts that differ between a build's runs, drafts off and on: none)

B65, pp (tok/s), drafts off:

| prompt tokens | Q4_K_XL | NVFP4 | NVFP4 against Q4_K_XL |
|---|---:|---:|---:|
| 1,803 | 1,654 / 1,836 | 2,128 / 2,538 | +34% |
| 8,332 | 1,654 / 1,699 | 2,077 / 2,350 | +32% |
| 15,821 | 1,758 / 1,742 | 2,226 / 2,287 | +29% |
| 35,347 | 1,579 / 1,604 | 1,949 / 2,088 | +27% |
| 135,618 | 1,481 / 1,483 | 1,794 / 1,873 | +24% |

B65, pp (tok/s), drafts as production (3 MTP + copy drafts):

| prompt tokens | Q4_K_XL | NVFP4 | NVFP4 against Q4_K_XL |
|---|---:|---:|---:|
| 1,803 | 1,793 / 1,766 | 2,462 / 2,452 | +38% |
| 8,332 | 1,692 / 1,676 | 2,246 / 2,234 | +33% |
| 15,821 | 1,672 / 1,667 | 2,183 / 2,163 | +30% |
| 35,347 | 1,581 / 1,566 | 1,941 / 1,957 | +24% |
| 135,618 | 1,442 / 1,411 | 1,750 / 1,765 | +23% |

B65, tg (tok/s), drafts off:

| text | Q4_K_XL | NVFP4 | NVFP4 against Q4_K_XL |
|---|---:|---:|---:|
| chat | 65.8 / 65.6 | 84.0 / 85.7 | +29% |
| code | 66.0 / 65.6 | 85.1 / 85.6 | +30% |
| prose | 65.3 / 66.1 | 84.2 / 85.4 | +29% |
| Chinese | 65.5 / 65.9 | 84.0 / 85.1 | +29% |
| a 900-token edit | 66.3 / 66.2 | 84.7 / 84.7 | +28% |
| after 15,821 tokens | 63.6 / 63.0 | 80.4 / 81.9 | +28% |
| after 135,618 tokens | 62.0 / 61.5 | 77.1 / 77.2 | +25% |

B65, tg (tok/s), drafts as production (3 MTP + copy drafts):

| text | Q4_K_XL | NVFP4 | NVFP4 against Q4_K_XL |
|---|---:|---:|---:|
| chat (accepted 92/162, 85/167) | 80.2 / 80.7 | 104.2 / 104.3 | +30% |
| code (accepted 165/192, 168/205) | 108.5 / 109.8 | 157.8 / 157.6 | +44% |
| prose (accepted 104/185, 108/195) | 79.1 / 79.7 | 106.9 / 106.9 | +35% |
| Chinese (accepted 120/146, 104/149) | 93.2 / 94.4 | 114.8 / 114.8 | +22% |
| a 900-token edit (accepted 815/875, 807/866) | 172.0 / 170.5 | 320.8 / 319.5 | +87% |
| after 15,821 tokens (accepted 156/189, 155/202) | 98.5 / 98.5 | 129.7 / 128.6 | +31% |
| after 135,618 tokens (accepted 149/193, 141/172) | 90.0 / 90.2 | 119.8 / 120.5 | +33% |

(B65: texts that differ between a build's runs, drafts off and on: none)

Reading them:

- pp varies by up to 30% between runs of one build (2,684 to 3,875). The low runs are nearly all a server's first after the other file's, so
  the likely cause is the engram table (11.5 GB a file): its rows come from the SSD again once the other file and 16-20 GiB of pinned K / V have
  pushed them out of the page cache. That was not measured apart. (Another job was also downloading 38 GB to that drive during the B65's first
  production run, drafts off.) Both files have such runs; best against best at 15,821 tokens, B70, drafts
  off: 2,935 and 4,021.
- "accepted a/b, c/d": drafts kept of drafts made, Q4_K_XL then NVFP4. The two write different texts, so a drafted tg depends on the text too: on the B70 the
  pack's chat and prose had fewer drafts kept (57% against 68%, 49% against 63%), which ate the faster passes. Its MTP block has Q2_0 experts
  where UD's are Q5_K; whether that is the reason one text a kind cannot tell.
- Without drafts the pack gains more on the B65 than on the B70: the `qwen4` silo's int8 products lose more on the smaller card than the matrix unit's do.

Memory, both sessions open, during the bench (sampled every second, `bench/mem-*.txt`): VRAM used at most 30.0 GiB of 31.9 for either file (the engine fills
the card with K / V to its spare); of the 1M session the pack keeps 292K cells in VRAM against 146K (drafts on, B70); host MemAvailable fell from 57 to 40.5 GiB
with the pack, to 37.4 with Q4_K_XL. Weights on the card: 19.2 GiB (19.7 with the MTP block) against 22.3.

Other hardware, for context only, from Basalt's documents: basalt-rocm on an RX 9070 (220 W) serves this model at tg 128-131 on prose and 137-139 on code with MTP,
and reads prompts of a fine-tune in the same format at pp 4,760 (2K) to 6,773 (32K); Basalt on an RTX 5090 (400 W) has tg 313 without drafts, 346-529 with MTP, pp
32,715 at 16K. None of it was run here.

## Where the time goes

Device stamps (`NS_Q4_PROFILE=gpu NS_PROFILE=gpu`, eager passes), B70, the 15,821-token prompt and 128 tokens after it, ms a pass
(`out/misc-k1.txt`; both files with this build):

| part | one token: Q4_K_XL | NVFP4 | 2,048 prompt rows: Q4_K_XL | NVFP4 |
|---|---:|---:|---:|---:|
| embedding, engram | 0.15 | 0.14 | 15.9 | 11.0 |
| hyper-connection mixes | 1.82 | **1.27** | 98.4 | **26.0** |
| residual updates | 1.24 | **0.83** | 29.5 | 30.3 |
| DeltaNet | 2.92 | 3.05 | 160.7 | 171.5 |
| - its products | 1.60 | 1.68 | 32.4 | 40.6 |
| - gates, convolution, heads | 0.32 | 0.32 | 48.5 | 47.8 |
| - scan | 0.30 | 0.31 | 60.3 | 58.4 |
| - norm, output product | 0.66 | 0.71 | 19.5 | 24.7 |
| QSA | 1.75 | 1.77 | 136.4 | 137.4 |
| - of it the attention | 0.41 | 0.41 | 105.2 | 102.7 |
| router | 0.60 | 0.60 | 6.1 | 6.8 |
| routed experts | 2.04 | **1.55** | 227.2 | **99.0** |
| shared expert | 0.75 | 0.73 | 20.2 | 22.8 |
| head | 0.74 | 0.96 | - | - |
| **sum** | **12.0** | **10.9** | **694** | **505** |

(The engram's difference is not the kernels': its rows are gathered from the file on the host; on the B65 both files took 15.0.)

What this says about the technique:

- **Prompts: two thirds of the gain is the experts**, 227 to 99 ms: NVFP4 through half DPAS runs at 61 TFLOPS (gate | up) and 36 (down)
  against ~19 for the Q4_K / Q5_K kernels of the `qwen4` silo. Part of that is the format (16 codes to a scale byte, no offsets, 4.5
  bits), part is the way the tiles are streamed and widened in registers, which that silo does not do yet.
- **The other third is the fused hyper-connections**, 98 to 26 ms, which has nothing to do with NVFP4 (a switch: `NS_Q4N_PHC=0` gives
  pp 3,340 instead of 3,901 on this prompt).
- **One token: 1.1 of 12 ms.** A third of what is won comes from the experts (-0.49 ms: fewer bytes), two thirds from the hyper-connections (mixes -0.55,
  updates -0.41: their products in one launch, no int8 blocks of the activations to make first). The head gives 0.2 back: int8 rows are 8 bits
  where UD's Q6_K is 6.6.
- **Edits gain most with drafts** (copy drafts verify up to 32 rows a pass): a copy step took 0.58 of the time UD's table gives it, UD's own 1.02
  (the 900-token edit, B70). A wide pass reads each distinct expert once for all the rows that picked it, and the other products stream
  their matrix once for up to 32 rows.
- The dense products are no faster than before, in prompts slower: int8 rows cost the same bytes as Q8_0, and our GEMM from the stored codes is under
  oneMKL's half GEMM with its expansion (B70 73-77 TFLOPS, B65 40-47).

The B65 (`out/prof-k65.txt`), ms a pass, Q4_K_XL then NVFP4: one token 15.4 / 12.2 (experts 2.90 / 1.62, mixes 2.18 / 1.38, updates 1.44 / 0.94,
DeltaNet 3.71 / 3.35); 2,048 prompt rows 1,150 / 876 (experts 385 / 157, mixes 115 / 42, updates 47 / 30, DeltaNet 315 / 343).

## What did not pay

- **64 rows a thread with 256 registers** for the grouped experts: the register allocator spilled 5 to 8 KB a thread and they fell to 17-25 TFLOPS (32
  rows with 128 registers: 61).
- **A dense GEMM of 48 or 64 outputs a thread**: the rewrite that allowed it hung the B70 in every shape, the 128-register one of today's
  included (four runs; the kernel log of one has a GPU page fault and an engine reset; the driver recovered each time). The fault was not
  found; the rewrite was dropped unmeasured and the GEMM is the one before it.
- **Partial tiles rounded up** to fewer kernel shapes in the grouped experts: a tile's padding rows overwrote the next expert's
  first rows. The row-tile counts are exact now (1 to 4).
- **Fused launches for thin, long products in prompts**: the hyper-connections' 256 x 8192 down product has too few threads to hide
  its load latency; run as an ordinary GEMM it made a pass slower than the GGUF path's (155 ms for all mixes). Splitting the
  inputs over 8 threads and fusing the norm before and the gates after took it to 26 ms (`phc.cpp`).
- **Our own dense GEMM against oneMKL's**: from the stored codes 73-77 TFLOPS on the B70 and 40-47 on the B65, under oneMKL's half GEMM
  with the expansion it needs (Where the time goes).

Compiler traps (oneAPI 2026.1): the `fp_control` kernel property is refused by a static_assert for every ESIMD launch, so denormals are
turned on by writing `cr0` in inline vISA; the NVFP4 decode written on 16-bit lanes was miscompiled (NaNs) and is written on
dwords; `sycl::min` is not callable in ESIMD code.

## Pictures

The pack's own vision tower is not read; the cards give the engine Unsloth's `mmproj-F16.gguf`, production's file (`NS_Q4_VISION`). Checked on the
B65 on 2026-12-31 with the served layout (`nvfp4-work/bin/pic.sh`, one run): three pictures (shapes, a sign's text, a street scene) and two pictures in
one message, each described correctly, as production's card does on the same requests. VRAM used at most 29.94 GiB; with the 1M session the tower stays on
the file and goes through the arena a layer at a time, as on production's card.

## What is left

Estimates, not measurements, but for the last item:

- **The same technique on the card served today.** Nothing in it needs NVFP4. A Q4_K weight is `d x (code x 6-bit scale) - dmin x offset`:
  the product in brackets is an integer of at most 10 bits (Q5_K: 11), exact in half; the offsets multiply the activations' sums over
  32 inputs, a second product 32 times shorter; the two super-block floats multiply partial sums every 256 inputs, as `i8.cpp` does with
  its activation scales. If UD's grouped experts got half the way from ~19 to 61 TFLOPS, a 2,048-row pass would lose ~100 of its 694
  ms, and the fused hyper-connections (Q8_0 there: another decoder) ~70 more: **pp about +30% on `qwen4-35b-a3b-q4kxl`, its
  quality unchanged**. Its Q6_K down matrices do not fit half exactly (12 bits) and would stay as they are or be split in two. This is
  the follow-up worth most.
- The prompt's int8-row products through oneMKL, as the GGUF path does (the tiles expanded to half first): by the part times ~20 of
  505 ms on the B70 and ~40 of 876 on the B65, pp +4 to 5%, the same precision.
- DFlash2 (Basalt's default drafter for this model, 7 drafts) and the pack's own vision tower: not read.
- The copy drafts' planner uses UD's pass times on the B70, scaled by what it measures; the pack's own table would choose slightly longer
  chains (edits only, a few %).
- Int8 activations for the prompt's int8-row products (`NS_Q4N_A8=1`, `i8.cpp`): built, measured, **off**. The products run 1.5 to 1.8
  times faster (129 and 114 TFLOPS), prompts pp +4 to 5% (3,987 -> 4,151 at 15.8K tokens, 3,582 -> 3,763 at 61.5K; means of two), for
  KLD +0.0020 ± 0.0008 and top-1 -0.23 ± 0.09 points on the prompt path (44,413 rows, `quality/a8.txt`). Not worth it on a file that is
  already the coarser one.

## Running it

```sh
P=/var/mnt/4TBSSD/nextsycl-models/qwen4-35b-a3b-nvfp4/Qwen4-35B-A3B-NVFP4.basalt
nextsycl llm generate $P --prompt-file F --ctx 131072              # NS_Q4_MTP=1 NS_Q4_MTP_DRAFTS=3: with drafts
nextsycl llm kernels $P                                            # the silo against plain decodes and float32 products
NS_Q4N_HASH=1 nextsycl llm kernels $P                              # hashes for reference/qwen4nvfp4/decode.py
nextsycl llm quality $P ref_qwen4_35b_assistant.safetensors --out pack.tsv
```
