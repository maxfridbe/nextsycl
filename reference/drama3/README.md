# Fish Audio Drama 3 reference check

Built with Fish Audio. This is an offline numerical test of the native SYCL port. The [model card](https://huggingface.co/fishaudio/drama-3/tree/9718202c34c295af2c12a665b715f2669797a2c3) describes the original checkpoint. The supported [Frosty40 conversion](https://huggingface.co/Frosty40/Drama-3-B70-Turbo-GGUF/tree/b4e70d4bec6b0a44852ea1afa096ac7c132d3f01) uses Q4_K experts and a Q8_0 audio tower. Use the [catalog entry](../../model-cards/audio/drama-3.yml) for the exact filename, byte count and SHA-256. The reader also pins the directory and embedded tokenizer before using fixed tensor dimensions.

[ref.py](ref.py) uses the publisher's [FishOmni implementation](https://github.com/fishaudio/fish-speech/tree/0f8a12e8a651062fdee9c33a894bdccd3a8513f1/fish_speech/models/text2semantic/fish_omni) for prompt construction, the decoder layers, routing and the residual tower. It reads the same quantized tensors with gguf-py, dequantizes on CPU and loads experts on demand. No Python is needed to synthesize speech.

## Reproduce

Start in the repository root with a built CLI on PATH. In a separate CPU reference environment install CPU PyTorch, NumPy, gguf 0.19.0, tokenizers 0.22.2, safetensors, loguru and tqdm. Set `NS_MODELS` to the model root containing the verified `drama-3` directory. Run GPU commands only with the card available exclusively to this process.

```sh
work="$PWD/.local/drama3"
model="$NS_MODELS/drama-3"
mkdir -p "$work"
git clone https://github.com/fishaudio/fish-speech "$work/fish"
git -C "$work/fish" checkout --detach 0f8a12e8a651062fdee9c33a894bdccd3a8513f1
PYTHONPATH="$work/fish" python3 -B reference/drama3/ref.py \
    "$model/drama-3-b70-turbo-q4k-q8tower.gguf" "$work/ref"
nextsycl audio check "$work/ref" --dir "$model" --gpu 0
nextsycl audio gen 'The last lantern is still glowing.' --dir "$model" \
    --gpu 0 --seconds 6 --seed 42 --out "$work/lantern.wav"
```

## B70 results, December 30, 2026

The synthetic text `Hello.` produces 23 prompt tokens. The reference saves 4,097 logits for stop and semantic codes and nine sets of 1,024 residual logits. Each head is conditioned on the reference choices so a difference can be localized. The check requires finite relative L2 errors at most 0.01 and the same greedy choices at every head. The largest observed error was 1.57 × 10⁻⁶. The semantic logit index was 2,049 including stop at index zero. The ten codes were `2048 780 854 1007 529 449 836 798 190 1001`.

The separate sampled sentence produced 55 frames of 2,048 samples each, or 2.55 seconds of mono 44.1 kHz PCM. Whisper large-v3-turbo recovered the sentence exactly. The numerical fixture covers the first frame. It does not establish equivalence to the publisher's unquantized weights or measure voice similarity, sustained throughput or long-form accuracy.

## Loopback speech check

Start `nextsycl audio serve --here --dir "$model" --host 127.0.0.1 --port 18087 --wfe --gpu 0 --out "$work/out"` using the build with both the generic audio page and S2 Pro page. With the worker ready, run the following in a second terminal at the repository root.

```sh
python3 -IB reference/drama3/worker.py .local/drama3/repeat
```

The check downloads a synthetic take through the same file route as the page, verifies the missing-transcript error, generates a reply using that take as a reference and requests two speaker turns. It checks the WAV shape and duration. Review the spoken lines separately. For the multi-speaker prompt the engine follows the publisher's [speaker formatting](https://github.com/fishaudio/fish-speech/blob/0f8a12e8a651062fdee9c33a894bdccd3a8513f1/fish_speech/models/text2semantic/fish_omni/chunking.py) and puts each turn on its own line. The 16 available speaker IDs do not guarantee 16 distinct voices.

On the B70 the speaker formatting mattered. With a space between turns, one take of the two-line example spoke the opening question and then stayed silent until the duration limit. With the canonical newline, CPU Whisper recovered both lines at seeds 42, 7 and 100. The seed 42 clip includes a noticeable pause before the reply. The synthetic reference reply also transcribed correctly. These checks cover the spoken words. Voice identity and the strength of an acting cue remain unmeasured. Across separate processes the seed 42 lantern waveforms differed by at most one PCM16 unit.

## Merge gate

Run the Drama 3 check with a clean release build and a dedicated GPU. Set `NS_MODELS` to the directory containing the downloaded `drama-3` folder. The command below selects only the new engine. Use the actual base and head commits for the full merge gate, which includes other engines because the patch touches shared crates.

```sh
NS_GATE_HOST=local NS_GATE_GPUS=0 NS_GATE_PATHS="/var/mnt/4TBSSD/nextsycl-models=$NS_MODELS" \
    tooling/gate.sh HEAD HEAD audio/drama3
```

The [configured command](../../tooling/gate-baselines.json) runs the text-only fixture in [check.rs](../../audio/drama3/src/check.rs) through the same prompt builder, sampler and code generation loop as speech synthesis. The gate supplies both output paths to the local CLI. The API accepts neither path.

- **Exact** hashes the first 4,097 semantic logits (little-endian FP32) followed by the greedy acoustic codes (ten little-endian int32 values per frame, up to 64 frames or the first stop). This checks the generation path before waveform decoding.
- **pp** counts prompt rows per second from session creation through the first semantic logits. **tg** counts completed acoustic frames per second from those logits through the last frame or stop. Both use the gate parser's `tok/s` label. Model loading, tokenization, WAV synthesis and file writes are excluded.
- For end-to-end speech, run the loopback test above. It includes the shared codec and checks the audio response.

### Arc Pro B70, January 1, 2027

On `2b6c7d6c`, the 34-row prompt generated 64 frames. All four runs had byte-identical output files. The table uses the better rate in each pair of fresh processes. These measurements used the release CLI and the new SYCL object linked against the installed NextSYCL audio library with oneAPI 2026.3. The host ran the gate command and its comparison logic directly. Podman was unavailable for the full cross-engine run.

| Pair | SHA-256 prefix | Prompt rows/s | Acoustic frames/s |
|---|---|---:|---:|
| Baseline | `2713d01ddd788196` | 54.07 | 52.25 |
| Repeat | `2713d01ddd788196` | 54.72 | 52.30 |

The separate CPU reference comparison matched all ten first-frame choices with worst relative L2 error 1.18 × 10⁻⁶.

The rebuilt loopback worker returned 44.1 kHz mono WAVs for the 2.554 s lantern sentence, 2.368 s reference reply and 6.502 s dialogue. Whisper large-v3-turbo recovered the words of all three. The dialogue paused for about three seconds between turns. The worker rejected a recording without a transcript.
