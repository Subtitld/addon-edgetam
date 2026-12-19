"""The tracker itself, on synthetic clips whose answer is known.

Copyright (C) 2026 Subtitld contributors
SPDX-License-Identifier: GPL-3.0-or-later
"""

from __future__ import annotations

import numpy as np
import pytest

from conftest import first_box, make_clip
from edgetam_addon import tracker


def test_resize_is_bilinear_with_centred_pixels():
    image = np.array([[[0], [100]], [[100], [200]]], np.uint8)
    out = tracker.resize(image, 4, 4)[:, :, 0]
    assert out.shape == (4, 4)
    assert out[0, 0] == 0 and out[3, 3] == 200
    assert out[0, 1] == 25 and out[1, 1] == 50 and out[2, 2] == 150
    assert tracker.resize(image, 2, 2) is image


def test_outline_box():
    mask = np.full((tracker.SIZE, tracker.SIZE), -5.0, np.float32)
    assert tracker.outline_box(mask, 2048, 512) is None
    mask[100:200, 300:400] = 5.0
    assert tracker.outline_box(mask, 2048, 512) == [600.0, 50.0, 200.0, 50.0]


def test_follows_both_ways_from_the_reference():
    frames, centres = make_clip()
    reports = []
    samples = tracker.track(lambda n: frames[n], 0, len(frames), 4, _box_on(4, centres),
                            report=lambda found, done: reports.append(done))
    assert [s.frame for s in samples] == list(range(len(frames)))
    for sample, centre in zip(samples, centres):
        assert sample.confidence > 0
        assert abs(sample.x - centre[0]) < 6 and abs(sample.y - centre[1]) < 6, (sample, centre)
    assert reports == list(range(1, len(frames) + 1))


def test_lost_behind_a_bar_and_found_again():
    frames, centres = make_clip(count=10, pole=(4, 5))
    samples = tracker.track(lambda n: frames[n], 0, len(frames), 0, first_box())
    lost = [s.frame for s in samples if s.confidence == 0]
    assert set(lost) <= {4, 5, 6} and 4 in lost
    last, centre = samples[-1], centres[-1]
    assert last.confidence > 0 and abs(last.x - centre[0]) < 8, (last, centre)
    hidden = samples[4]
    assert (hidden.x, hidden.y) == (samples[3].x, samples[3].y)


def test_too_small_and_cancel():
    frames, _ = make_clip(count=3)
    with pytest.raises(tracker.TooSmall):
        tracker.track(lambda n: frames[n], 0, 3, 0, [10, 10, 5, 40])
    assert tracker.track(lambda n: frames[n], 0, 3, 0, first_box(), cancelled=lambda: True) is None


def test_threads(monkeypatch):
    monkeypatch.setenv('EDGETAM_THREADS', '2')
    assert tracker.threads() == 2
    monkeypatch.setenv('EDGETAM_THREADS', 'many')
    assert 1 <= tracker.threads() <= 4


def _box_on(n, centres):
    """The figure's box on frame n of make_clip()."""
    t = n / 9
    w, h = round(44 * (1 + 0.3 * t)), round(90 * (1 + 0.3 * t))
    return [centres[n][0] - w / 2, centres[n][1] - h / 2, w, h]
