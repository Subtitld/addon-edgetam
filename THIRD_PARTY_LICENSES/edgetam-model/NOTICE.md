# EdgeTAM model

EdgeTAM ("On-Device Track Anything Model", Chong Zhou and others, Meta,
CVPR 2025): https://github.com/facebookresearch/EdgeTAM, weights
https://huggingface.co/facebook/EdgeTAM. Licensed under the Apache License
2.0, in LICENSE next to this file.

`models/` carries, unchanged:

| File | sha256 |
|---|---|
| `vision_encoder.onnx` | 57fe1a2b3d500813fe4987c4209b856920f187ab0b7723d81586b607ea2cffc1 |
| `mask_decoder.onnx` | ee24ee1cae6ecc71889912c1893e08b09f645bb63875108ccd180f7218a3647d |
| `memory_attention.onnx` | 6477d775639905945949508c08a2c652d01e5933c0eb00a02225ae5f6aa1602c |
| `memory_encoder.onnx` | 035b30f8fb1f7c99211ada6eb9d72f0819de819ef94310b14e8147dc97f120ec |

the ONNX export https://huggingface.co/jax-image-tools/edgetam-video-onnx
(revision 8ca3d3e4169938e65b552cdf14542fde25e8badb, Apache-2.0), made with
The Jackson Laboratory's browser-onnx-tools; and `edgetam_constants.npz`, two
arrays (memory_temporal_positional_encoding, no_memory_embedding) copied from
https://huggingface.co/yonigozlan/EdgeTAM-hf (revision
c266ce53b3fc00f0f495b583f6a116c4e57f53bb, Apache-2.0) by
tools/extract_constants.py.
