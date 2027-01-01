# Direct3D-V3

Use one centered, uncropped object against a simple background. An RGBA cutout with a clean outline also works. Supply the original color image first. If available, give an aligned surface normal map or white clay render second. Keep the silhouette, camera and proportions identical. A third image overrides the albedo reference. For example, use a matte red toy tugboat with a white cabin in three-quarter view. Show the hull and the complete smokestack.

An existing mesh must face the same way as the picture. Choose an OBJ, GLB or PLY of the same subject. Without a mesh, VecShape makes the coarse shape from the first picture. The coarse grid uses 160 cells per axis by default. Doubling the grid resolution costs roughly eight times as many field evaluations. No text prompt is required. The optional [Qwen-Image-2.1-Turbo](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo) enhancement step is subject to the Qwen Research License. The research variant offers normal or clay generation under Sampling and quality. Leave the editor off when supplying your own guide.

Choose 512 to inspect the shape first. 1024 runs two stages, 1536 runs three. Each uses 15 steps and guidance 4 by default. The single-stage mode skips the lower resolutions. The token limit shrinks the mesh inside the grid, which can cost detail. Keep the default 180000 when memory permits.

Version 1.1 can paint the result or apply albedo to an existing final mesh in texture mode. It uses the 1024 albedo model at 15 steps and guidance 2. Bake to a 2048–4096 pixel GLB. The texture is base color only.

[Direct3D-V3](https://github.com/DreamTechAI/Direct3D-V3) · [1.1 model card](https://huggingface.co/wushuang98/Direct3D-V3-1.1) · [VecShape](https://huggingface.co/wushuang98/VecShape) · [DINOv3 license](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md)
