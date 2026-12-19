#!/usr/bin/env python3
"""Write models/edgetam_constants.npz: the two arrays of EdgeTAM's checkpoint
that its ONNX graphs leave out.

Copyright (C) 2026 Subtitld contributors
SPDX-License-Identifier: GPL-3.0-or-later

The memory bank lives outside the graphs (edgetam_addon/tracker.py), and two
of its numbers come from the checkpoint itself:

    memory_temporal_positional_encoding  (7, 1, 1, 64)  where in time each remembered frame is
    no_memory_embedding                  (1, 1, 256)    added to the drawn frame's features

    pip install safetensors numpy
    python tools/extract_constants.py

downloads the checkpoint (56 MB, Apache-2.0) at the pinned revision, checks
it and writes the file.
"""

from __future__ import annotations

import hashlib
import tempfile
import urllib.request
from pathlib import Path

import numpy as np

REVISION = 'c266ce53b3fc00f0f495b583f6a116c4e57f53bb'
SHA256 = '8858f8e4757b0b96dab8763f296ecffd845efbbbf698f64163cfa20a63d5fff4'
URL = f'https://huggingface.co/yonigozlan/EdgeTAM-hf/resolve/{REVISION}/model.safetensors'
OUT = Path(__file__).resolve().parents[1] / 'models' / 'edgetam_constants.npz'


def main() -> int:
    from safetensors.numpy import load_file

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / 'model.safetensors'
        with urllib.request.urlopen(URL, timeout=600) as response:
            path.write_bytes(response.read())
        if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256:
            raise SystemExit('FATAL: the checkpoint is not the pinned one')
        tensors = load_file(str(path))
    np.savez(OUT, **{name: tensors[name].astype(np.float32)
                     for name in ('memory_temporal_positional_encoding', 'no_memory_embedding')})
    print('wrote', OUT)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
