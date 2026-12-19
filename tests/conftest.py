"""Shared fixtures: synthetic colour clips whose answer is known.

Copyright (C) 2026 Subtitld contributors
SPDX-License-Identifier: GPL-3.0-or-later

EdgeTAM takes about a second a frame, so the clips are short.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
WIDTH, HEIGHT = 480, 270
START = (120, 150)          # the figure's centre on frame 0
SIZE = (44, 90)             # its width and height on frame 0
COUNT = 10


def _figure(w, h):
    """A small person: a round head over a body with a scarf, RGB."""
    figure = np.zeros((h, w, 3), np.uint8)
    figure[:] = (80, 70, 60)
    yy, xx = np.mgrid[0:h, 0:w]
    radius = max(4, w // 4)
    figure[(yy - h // 6) ** 2 + (xx - w // 2) ** 2 <= radius ** 2] = (230, 180, 140)
    figure[h // 3:, w // 6:w - w // 6] = (40, 80, 190)
    figure[h // 3:h // 3 + h // 8, w // 6:w - w // 6] = (230, 200, 40)
    return figure


def _blur(image, passes=6):
    out = image.astype(np.float32)
    for _ in range(passes):
        out = (out + np.roll(out, 1, 0) + np.roll(out, -1, 0) + np.roll(out, 1, 1) + np.roll(out, -1, 1)) / 5
    return out.astype(np.uint8)


def make_clip(count=COUNT, pole=None, seed=3):
    """RGB frames of a figure walking right and towards the camera over a
    soft, coloured background, and each frame's true centre. `pole` (first,
    last) hides it behind a dark bar for those frames."""
    rng = np.random.default_rng(seed)
    background = _blur(rng.integers(20, 110, (HEIGHT, WIDTH, 3), dtype=np.uint8))
    frames, centres = [], []
    for n in range(count):
        t = n / max(1, count - 1)
        scale = 1 + 0.3 * t
        w, h = int(round(SIZE[0] * scale)), int(round(SIZE[1] * scale))
        cx, cy = START[0] + 200 * t, START[1] + 10 * np.sin(2 * np.pi * t)
        x, y = int(round(cx - w / 2)), int(round(cy - h / 2))
        frame = background.copy()
        frame[y:y + h, x:x + w] = _figure(w, h)
        if pole and pole[0] <= n <= pole[1]:
            frame[:, max(0, x - 30):x + w + 30] = (25, 25, 25)
        frames.append(frame)
        centres.append((x + w / 2, y + h / 2))
    return frames, np.float32(centres)


def first_box():
    return [START[0] - SIZE[0] / 2, START[1] - SIZE[1] / 2, SIZE[0], SIZE[1]]


def write_rgb(path, frames):
    """RGB frames written as Subtitld writes them: raw, one after another."""
    with open(path, 'wb') as handle:
        for frame in frames:
            handle.write(np.ascontiguousarray(frame).tobytes())
    return str(path)


def addon_command():
    binary = os.environ.get('EDGETAM_TEST_BINARY')
    return [binary] if binary else [sys.executable, '-m', 'edgetam_addon']


@pytest.fixture
def addon():
    process = subprocess.Popen(addon_command(), cwd=REPO_ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE)
    yield process
    try:
        process.stdin.close()
    except OSError:
        pass
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        process.kill()
