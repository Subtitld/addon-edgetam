"""The EdgeTAM tracker: what is in a box followed through the frames by its outline.

Copyright (C) 2026 Subtitld contributors
SPDX-License-Identifier: GPL-3.0-or-later

What it does
------------
EdgeTAM (Meta, CVPR 2025; Apache-2.0) is a small Segment Anything 2: shown a
box on one frame, it finds the outline (mask) of what is in it, and then
finds that outline again frame after frame. It remembers the frame it was
shown and the last few frames it found the thing on, so a person who turns
round, bends, is hidden for a moment or comes back after being hidden is
still the same person to it.

It runs as four ONNX graphs on ONNX Runtime (the export
jax-image-tools/edgetam-video-onnx, checked against PyTorch by its author):

    vision_encoder     a frame at 1024 x 1024 -> its features
    mask_decoder       features + the box (or the memory) -> outline, scores,
                       and a pointer: a short summary of the thing
    memory_attention   features + the memory -> features that know the thing
    memory_encoder     features + outline -> what to remember of this frame

The memory itself is plain arrays here, kept as SAM 2 keeps them: the frame
the box was drawn on plus the latest NUM_MASKMEM - 1 frames, each with its
place in time (memory_temporal_positional_encoding), and the pointers of the
drawn frame plus the latest MAX_POINTERS - 1. Two small arrays of the
checkpoint the graphs leave out (that temporal encoding and the
no_memory_embedding added on the drawn frame) are in
models/edgetam_constants.npz.

Each frame gives an outline and an object score: under 0 the thing is not
in the picture (hidden or gone), and the frame is lost; the sample keeps the
last place found, with confidence 0. EdgeTAM keeps looking for it in the
whole picture, so it is found again when it comes back. The box of a frame
is the outline's bounding box.

Speed: about 0.9 s a frame on four threads of a desktop CPU; more threads
made it slower (24 threads ran twice as slow), so THREADS caps them.
Benchmarks: MOTION_TRACKING_PLAN.md in Subtitld.
"""

from __future__ import annotations

import os
import sys
import threading
from typing import Callable, NamedTuple

import numpy as np

GRAPHS = ('vision_encoder', 'mask_decoder', 'memory_attention', 'memory_encoder')
CONSTANTS = 'edgetam_constants.npz'
SIZE = 1024               # EdgeTAM sees every frame at SIZE x SIZE
NUM_MASKMEM = 7           # the drawn frame and the latest 6
MAX_POINTERS = 16         # the drawn frame's pointer and the latest 15
MIN_BOX = 8               # pixels: a box smaller than this cannot be followed
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


class TooSmall(ValueError):
    """The box is too small to follow."""


class NothingThere(ValueError):
    """EdgeTAM found nothing in the box drawn."""


class Sample(NamedTuple):
    frame: int
    x: float            # centre, pixels of the frames read
    y: float
    w: float            # the box's size
    h: float
    confidence: float   # 0 when lost


def models_folder() -> str:
    """The graphs' folder: in the frozen bundle, or the repository's
    models/; EDGETAM_MODELS overrides both."""
    override = os.environ.get('EDGETAM_MODELS')
    if override:
        return override
    here = os.path.dirname(os.path.abspath(__file__))
    for folder in (getattr(sys, '_MEIPASS', ''), os.path.dirname(here), os.path.dirname(os.path.dirname(here))):
        if folder and os.path.isfile(os.path.join(folder, 'models', CONSTANTS)):
            return os.path.join(folder, 'models')
    raise FileNotFoundError('the EdgeTAM models are missing from the add-on')


def threads() -> int:
    """Threads for each graph: EDGETAM_THREADS, or up to 4."""
    try:
        wanted = int(os.environ.get('EDGETAM_THREADS') or 0)
    except ValueError:
        wanted = 0
    return wanted if wanted > 0 else max(1, min(4, os.cpu_count() or 1))


class Engine:
    """The four graphs, loaded once."""

    def __init__(self, folder: str | None = None):
        import onnxruntime as ort

        folder = folder or models_folder()
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads()
        options.inter_op_num_threads = 1
        # Four graphs run one after another: threads left spinning after one
        # would only burn the CPU the next one needs.
        options.add_session_config_entry('session.intra_op.allow_spinning', '0')
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sessions = {name: ort.InferenceSession(os.path.join(folder, name + '.onnx'), options,
                                                    providers=['CPUExecutionProvider'])
                         for name in GRAPHS}
        self.decoder_outputs = [o.name for o in self.sessions['mask_decoder'].get_outputs()]
        constants = np.load(os.path.join(folder, CONSTANTS))
        self.temporal = constants['memory_temporal_positional_encoding'].reshape(NUM_MASKMEM, 64)
        self.no_memory = constants['no_memory_embedding'].reshape(1, 256, 1, 1)
        self.ort_version = ort.__version__

    # -- the graphs ------------------------------------------------------
    def encode(self, frame: np.ndarray) -> dict:
        """A frame (h x w x 3, RGB, uint8) as EdgeTAM's features."""
        pixels = ((resize(frame, SIZE, SIZE).astype(np.float32) / 255.0 - MEAN) / STD)
        pixels = np.ascontiguousarray(pixels.transpose(2, 0, 1)[None])
        out = self.sessions['vision_encoder'].run(None, {'pixel_values': pixels})
        return dict(zip(('feats0', 'feats1', 'feats2', 'pos0', 'pos1', 'pos2'), out))

    def decode(self, features: dict, feats2, points, labels):
        """(outline logits SIZE x SIZE, pointer (256,), object score) for the
        best of the outlines the decoder offers."""
        out = dict(zip(self.decoder_outputs, self.sessions['mask_decoder'].run(None, {
            'feats0': features['feats0'], 'feats1': features['feats1'], 'feats2': feats2,
            'input_points': np.asarray(points, np.float32).reshape(1, 1, -1, 2),
            'input_labels': np.asarray(labels, np.int32).reshape(1, 1, -1)})))
        masks = out['high_res_masks'].reshape(-1, SIZE, SIZE)
        scores = out['iou_scores'].reshape(-1)
        best = int(np.argmax(scores)) if masks.shape[0] > 1 else 0
        pointers = out['object_pointer'].reshape(-1, 256)
        return masks[best], pointers[min(best, len(pointers) - 1)], float(out['object_score_logits'].reshape(-1)[0])

    def remember(self, features: dict, mask, from_box: bool):
        """What to keep of a frame: (tokens (512, 64), their positions)."""
        tokens, positions = self.sessions['memory_encoder'].run(None, {
            'vision_features': features['feats2'],
            'pred_masks_high_res': np.ascontiguousarray(mask[None, None], dtype=np.float32),
            'is_mask_from_pts': np.array([from_box])})
        return tokens[0], positions[0]

    def attend(self, features: dict, drawn, recent):
        """feats2 of this frame, made to know the thing from the memory: the
        drawn frame (memory, pointer) and the recent ones, oldest first."""
        blocks = [(drawn[0], 0)] + [(memory, age + 1) for age, (memory, _) in
                                    enumerate(reversed(recent[-(NUM_MASKMEM - 1):]))]
        spatial = np.concatenate([memory[0] for memory, _ in blocks])[:, None, :]
        spatial_positions = np.concatenate([memory[1] + self.temporal[NUM_MASKMEM - age - 1]
                                            for memory, age in blocks])[:, None, :]
        pointers = [drawn[1]] + [pointer for _, pointer in reversed(recent[-(MAX_POINTERS - 1):])]
        pointers = np.stack(pointers).reshape(-1, 1, 64).astype(np.float32)
        current = features['feats2'].reshape(256, -1).T[:, None, :]
        current_positions = features['pos2'].reshape(256, -1).T[:, None, :]
        conditioned = self.sessions['memory_attention'].run(None, {
            'current_vision_features': np.ascontiguousarray(current),
            'current_vision_position_embeddings': np.ascontiguousarray(current_positions),
            'spatial_memory': np.ascontiguousarray(spatial, dtype=np.float32),
            'spatial_memory_position_embeddings': np.ascontiguousarray(spatial_positions, dtype=np.float32),
            'pointer_memory': pointers,
            'pointer_memory_position_embeddings': np.zeros_like(pointers)})[0]
        return np.ascontiguousarray(conditioned.reshape(-1, 256).T.reshape(1, 256, 64, 64))


_engine: Engine | None = None
_engine_lock = threading.Lock()


def engine() -> Engine:
    """The graphs, loaded on first use and kept for the add-on's lifetime."""
    global _engine
    with _engine_lock:
        if _engine is None:
            _engine = Engine()
        return _engine


def resize(image: np.ndarray, width: int, height: int) -> np.ndarray:
    """Bilinear resize (pixel centres aligned, as OpenCV's INTER_LINEAR) of
    an h x w x c uint8 image, in numpy alone."""
    h, w = image.shape[:2]
    if (w, h) == (width, height):
        return image

    def axis(size, new):
        at = np.clip((np.arange(new, dtype=np.float32) + 0.5) * (size / new) - 0.5, 0, size - 1)
        low = np.floor(at).astype(np.intp)
        return low, np.minimum(low + 1, size - 1), (at - low).astype(np.float32)

    y0, y1, wy = axis(h, height)
    x0, x1, wx = axis(w, width)
    top, bottom = image[y0].astype(np.float32), image[y1].astype(np.float32)
    rows = top + (bottom - top) * wy[:, None, None]
    left, right = rows[:, x0], rows[:, x1]
    return np.clip(left + (right - left) * wx[None, :, None] + 0.5, 0, 255).astype(np.uint8)


def outline_box(mask, width: int, height: int):
    """The bounding box [x, y, w, h] of an outline (logits SIZE x SIZE) in
    pixels of a width x height frame, or None when it is empty."""
    inside = mask > 0
    rows, cols = np.flatnonzero(inside.any(axis=1)), np.flatnonzero(inside.any(axis=0))
    if not len(rows):
        return None
    sx, sy = width / SIZE, height / SIZE
    return [float(cols[0] * sx), float(rows[0] * sy),
            float((cols[-1] + 1 - cols[0]) * sx), float((rows[-1] + 1 - rows[0]) * sy)]


class Follow:
    """Following the thing one direction at a time from the drawn frame."""

    def __init__(self, model: Engine, features: dict, size, box):
        self.model = model
        self.width, self.height = size
        x, y, w, h = box
        sx, sy = SIZE / self.width, SIZE / self.height
        corners = [[x * sx, y * sy], [(x + w) * sx, (y + h) * sy]]
        mask, pointer, score = model.decode(features, features['feats2'] + model.no_memory, corners, [2, 3])
        self.first = outline_box(mask, self.width, self.height) if score > 0 else None
        self.drawn = (model.remember(features, mask, True), pointer)
        self.recent = []          # [(memory, pointer)], newest last
        self.last = (x + w / 2, y + h / 2, w, h)

    def update(self, frame):
        """(centre x, centre y, w, h, confidence) on the next frame."""
        model = self.model
        features = model.encode(frame)
        feats2 = model.attend(features, self.drawn, self.recent)
        mask, pointer, score = model.decode(features, feats2, np.zeros((1, 2)), [-1])
        box = outline_box(mask, self.width, self.height) if score > 0 else None
        if box is None:
            mask = np.full_like(mask, -1024.0)
        self.recent.append((model.remember(features, mask, False), pointer))
        del self.recent[:-MAX_POINTERS]
        if box is None:
            return self.last + (0.0,)
        x, y, w, h = box
        self.last = (x + w / 2, y + h / 2, w, h)
        return self.last + (float(np.clip(1.0 / (1.0 + np.exp(-score)), 0.01, 1.0)),)


def track(frame_at: Callable[[int], np.ndarray], first: int, end: int, reference: int, box,
          report: Callable[[list, int], None] = lambda samples, done: None,
          cancelled: Callable[[], bool] = lambda: False, model: Engine | None = None):
    """Follow `box` ([x, y, w, h], pixels of the frames) drawn on frame
    `reference` forward to `end` (not included) and back to `first`.
    `frame_at(n)` gives frame n as RGB. `report(samples, done)` is told of
    the samples found as they come, and of how many frames are done.
    Returns every frame's Sample, in frame order, or None when cancelled.
    Raises TooSmall, NothingThere."""
    x, y, w, h = box
    if w < MIN_BOX or h < MIN_BOX:
        raise TooSmall(f'the box is {w:.0f} x {h:.0f} pixels')
    model = model or engine()
    start_frame = frame_at(reference)
    size = start_frame.shape[1], start_frame.shape[0]
    features = model.encode(start_frame)
    out = {}
    done = 0
    for frames in (range(reference + 1, end), range(reference - 1, first - 1, -1)):
        follow = Follow(model, features, size, box)
        if follow.first is None:
            raise NothingThere('nothing stands out in the box')
        if reference not in out:
            fx, fy, fw, fh = follow.first
            out[reference] = Sample(reference, fx + fw / 2, fy + fh / 2, fw, fh, 1.0)
            follow.last = (fx + fw / 2, fy + fh / 2, fw, fh)
            done = 1
            report([out[reference]], done)
        else:
            follow.last = out[reference][1:5]
        for frame in frames:
            if cancelled():
                return None
            cx, cy, fw, fh, confidence = follow.update(frame_at(frame))
            out[frame] = Sample(frame, cx, cy, fw, fh, confidence)
            done += 1
            report([out[frame]], done)
    return [out[n] for n in sorted(out)]


def reader(path: str, width: int, height: int, count: int) -> Callable[[int], np.ndarray]:
    """frame_at(i) for the i-th raw RGB frame of `path` (width x height x 3
    bytes each), as an RGB array."""
    frames = np.memmap(path, dtype=np.uint8, mode='r', shape=(count, height, width, 3))

    def frame_at(i):
        return np.asarray(frames[i])

    return frame_at
