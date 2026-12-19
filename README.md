# EdgeTAM for Subtitld

A [Subtitld](https://subtitld.org) add-on that makes a subtitle follow a
person, a face, an animal or a thing in the picture, by its outline. Pick
**Track motion…** on a subtitle, choose **People and things, accurate**, draw
a box around it on the preview, and the tracker follows it through the
subtitle's frames. Subtitld then keys the subtitle's margins so it moves with
it, and lets you choose which way it follows, how smoothly, and how many keys
it makes.

It is the slow, steady one of Subtitld's three trackers:

- the [object tracker](https://github.com/Subtitld/addon-object-tracker)
  (VitTrack) is fast, but can jump to someone who looks alike or lose what
  went behind something;
- the [point tracker](https://github.com/Subtitld/addon-point-tracker) is the
  most precise on flat, rigid things: a sign, a screen, a logo;
- EdgeTAM finds the outline of what you drew on every frame and remembers
  what it looked like, so it stays on it through turns, crowds and things
  passing in front, and finds it again when it comes back.

- Runs on the CPU: about 0.7–1 s a frame on four threads of a desktop
  processor, so a 4-second subtitle takes a minute or two.
- Its four graphs (about 62 MB) come in the archive: nothing is downloaded,
  nothing leaves the computer.
- Linux, macOS, Windows and Haiku. On Haiku it runs on HaikuPorts' Python,
  numpy and ONNX Runtime (`tools/build_haiku.py`).

## How it works

[EdgeTAM](https://github.com/facebookresearch/EdgeTAM) (Meta, CVPR 2025) is
a small Segment Anything 2. Shown the box you drew, it finds the outline of
what is in it; on each following frame it looks at the frame together with
its memory of the drawn frame and the last six, and finds the outline again.
The add-on runs it as four ONNX graphs on ONNX Runtime
([jax-image-tools/edgetam-video-onnx](https://huggingface.co/jax-image-tools/edgetam-video-onnx))
and keeps the memory itself, as SAM 2 does (`edgetam_addon/tracker.py`).

It tracks forwards to the subtitle's end and backwards to its start. Each
frame gives an outline and an object score; when the score says the thing is
not in the picture, the frame counts as lost and the sample holds the last
place found. A frame's box is the outline's bounding box. Tracking stops at
shot changes Subtitld has found.

More threads do not make it faster: on a 24-thread desktop, all of them ran
twice as slow as four. It uses up to four; `EDGETAM_THREADS` sets another
number.

## Protocol

It serves `video.track` with one tracker, `edgetam`, which reads raw RGB
frames (`"frames": "rgb"` in the manifest). Subtitld writes the subtitle's
frames, scaled down to at most 1280 × 1280, and sends:

    {tracker, frames_path, frames_format: "rgb", frames_size: [w, h],
     frames_rect: [x, y, w, h], start_frame, end_frame, reference_frame, fps,
     width, height, box: [x, y, w, h], options}

`box` is the box drawn on `reference_frame`, in fractions of the picture. The
add-on answers with partials and progress after every frame, then a result:
`{samples: [[frame, cx, cy, w, h, confidence], …]}`, the centre and size in
fractions of the picture, the confidence 0 where it was lost. Errors beyond
the protocol's own: `box_too_small`, and `nothing_in_box` when nothing stands
out in the box drawn.

## Building

    pip install -c constraints.txt -e '.[dev]'
    pytest

The release archives are frozen with PyInstaller:

    tools/build_linux.sh   # Linux, in an AlmaLinux 8 container (glibc 2.28)

macOS and Windows build in `.github/workflows/release.yml`, which also packs
the Haiku archive (`tools/build_haiku.py`). `tools/extract_constants.py`
rewrites `models/edgetam_constants.npz` from the checkpoint.

## Licence

GPL-3.0-or-later. Each archive carries `THIRD_PARTY_LICENSES/` with the
licence of everything in it (ONNX Runtime MIT, numpy BSD, the EdgeTAM model
Apache-2.0, CPython PSF). The add-on's complete source is attached to each
release.
