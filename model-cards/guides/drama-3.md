# Fish Audio Drama 3

**Built with Fish Audio.** Use the [official model card](https://huggingface.co/fishaudio/drama-3) and its [inference cookbook](https://sgl-project.github.io/sglang-omni/cookbook/fishaudio_drama3.html) for prompt examples. This engine reads the [Frosty40 GGUF](https://huggingface.co/Frosty40/Drama-3-B70-Turbo-GGUF) with its own tokenizer and codec. It generates one mono 44.1 kHz clip per request.

Write the dialogue as spoken. Put cues such as `[sighs]` or `[laughs]` where they should happen. Start each turn with a tag from `<|speaker:0|>` through `<|speaker:15|>`. Without a tag the first speaker is zero. A seed can help repeat a take. Effects and speaker separation vary.

```sh
nextsycl models pull drama-3
nextsycl audio gen '<|speaker:0|>Is that our train? <|speaker:1|>[laughs] That is a bicycle.' --model drama-3 --seconds 12 --seed 42
```

For a voice you have permission to use, supply a recording and its exact transcript with `--ref-audio` and `--ref-text`. Repeat the pair in speaker order for additional voices. Recordings together can total up to 30 seconds. A short plain `--instructions` cue goes after the first speaker tag. The limit is 2,048 rows including references, text and the requested frame budget, with 30 seconds of output by default and at most 60. Split longer scripts manually. This port does not implement previous takes, live streaming or automatic long-form chunking.

Review the [Fish Audio Community License](https://huggingface.co/fishaudio/drama-3/blob/main/LICENSE) before commercial use, distribution or serving to others.
