# CorridorKey 2.0

CorridorKey was designed and trained by Zachary Harris in collaboration with Niko Pueringer
and Corridor Digital. Copyright Corridor Digital LLC. This modified implementation replaces
the publisher's inference runtime with Rust, SYCL and oneMKL and supports automatic SDR keying.
The CorridorKey-specific engine, kernels and reference tools are distributed under the
[Corridor Key Licence 2.0](LICENSE), including its additional terms. Review these terms before use
or redistribution, particularly for commercial integration, inference services and large organizations.

The [license](LICENSE), [third-party notices](THIRD_PARTY_NOTICES.md) and
[MoGe and DINOv2 notices](third_party/MoGe/LICENSE) are preserved from
[CorridorKey 2.0 at 485f5e9a](https://github.com/nikopueringer/CorridorKey2.0/tree/485f5e9ab759ead6138cc990776184b59d6ea971).
The notices describe the original publisher tree. NextSYCL ships no model weights or publisher
Python implementation. See `reference/corridorkey/README.md` in the source tree for local
conversion, the required inputs and checks.
