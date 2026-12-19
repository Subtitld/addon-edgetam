"""manifest.json, pyproject and the code agree with each other.

Copyright (C) 2026 Subtitld contributors
SPDX-License-Identifier: GPL-3.0-or-later
"""

from __future__ import annotations

import json
import re
import tomllib
from pathlib import Path

from edgetam_addon import ADDON_ID, __version__
from edgetam_addon import __main__ as addon

REPO_ROOT = Path(__file__).resolve().parents[1]
MANIFEST = json.loads((REPO_ROOT / 'manifest.json').read_text(encoding='utf-8'))


def test_versions_agree():
    pyproject = tomllib.loads((REPO_ROOT / 'pyproject.toml').read_text(encoding='utf-8'))
    assert MANIFEST['version'] == __version__ == pyproject['project']['version'] == addon.ADDON_VERSION
    assert re.fullmatch(r'\d\d\.\d\d\.\d+', __version__), 'versions are YY.MM.N'
    assert MANIFEST['id'] == ADDON_ID == 'edgetam'


def test_manifest_lists_what_the_code_offers():
    assert MANIFEST['tasks'] == ['video.track']
    assert MANIFEST['trackers'] == addon.TRACKERS == addon.hello()['capabilities'][0]['trackers']
    assert MANIFEST['compute'] == 'cpu'
    assert MANIFEST['executable'] == 'bin/edgetam-addon'
    assert set(MANIFEST['platforms']) == {'linux', 'macos', 'windows', 'haiku'}
    # Haiku runs from source on HaikuPorts' Python, numpy and ONNX Runtime (tools/build_haiku.py).
    assert MANIFEST['haiku_packages'] == ['python3.14', 'numpy_python3.14', 'onnxruntime_python3.14']
    assert MANIFEST['license'] == 'GPL-3.0-or-later'
    # video.track arrives with 27.01.
    assert MANIFEST['min_subtitld'] == '27.01'


GRAPHS = {
    'vision_encoder.onnx': '57fe1a2b3d500813fe4987c4209b856920f187ab0b7723d81586b607ea2cffc1',
    'mask_decoder.onnx': 'ee24ee1cae6ecc71889912c1893e08b09f645bb63875108ccd180f7218a3647d',
    'memory_attention.onnx': '6477d775639905945949508c08a2c652d01e5933c0eb00a02225ae5f6aa1602c',
    'memory_encoder.onnx': '035b30f8fb1f7c99211ada6eb9d72f0819de819ef94310b14e8147dc97f120ec',
}


def test_the_models_are_bundled():
    import hashlib

    import numpy as np
    for name, digest in GRAPHS.items():
        assert hashlib.sha256((REPO_ROOT / 'models' / name).read_bytes()).hexdigest() == digest, name
    constants = np.load(REPO_ROOT / 'models' / 'edgetam_constants.npz')
    assert constants['memory_temporal_positional_encoding'].shape == (7, 1, 1, 64)
    assert constants['no_memory_embedding'].shape == (1, 1, 256)
    assert "'models'" in (REPO_ROOT / 'pyinstaller.spec').read_text(encoding='utf-8')
