# Qwen-Image 2.1 Turbo

[Qwen's model card and editing examples](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo) describe the eight-step checkpoint.
The [saved schedule](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo/blob/fc13ba1986fcb905854dc8de2f52eee395f49b5b/model_index.json)
uses [fixed noise levels](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo/blob/fc13ba1986fcb905854dc8de2f52eee395f49b5b/scheduler/scheduler_config.json).
Keep Euler, eight steps and guidance 1. The local engine reads the BF16 shards directly, runs the denoiser and VAE in half precision and streams the text encoder's language projections as needed. The native noise generator differs from Diffusers, so matching seeds need not produce matching pixels.

Give a concrete description of the intended picture. For edits, specify which features should change and which should stay fixed. Supply a PNG to the native CLI.

```sh
nextsycl image edit "Render the toy sailboat in profile as a white clay model on white. Preserve the camera, framing, hull proportions, sail outline and all gaps in the rigging." --model qwen-image-2.1-turbo --image boat.png --size 1280x1280 --steps 8 --cfg 1 --seed 2026 --out clay.png
```

For [Direct3D-V3](https://github.com/DreamTechAI/Direct3D-V3/tree/9e5dbb7604f8e641735939c6b53a68f8d451c610), use the prepared view only for geometry refinement.
Use the original RGB image for VecShape and albedo. Check that the edit preserves small features and matches the original silhouette before refinement.

The [Qwen Research License](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo/blob/fc13ba1986fcb905854dc8de2f52eee395f49b5b/LICENSE) limits use to research and evaluation unless separately licensed.
