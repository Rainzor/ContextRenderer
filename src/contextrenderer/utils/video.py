"""Decode RGB clips, resize images and write complete MP4 files atomically."""

import os
import tempfile
from pathlib import Path

import av
import numpy as np
from PIL import Image


def resize_input(image, size, method, center_crop):
    if center_crop:
        w, h = image.size
        aspect = size[0] / size[1]
        if w / h > aspect:
            keep = round(h * aspect)
            left = (w - keep) // 2
            image = image.crop((left, 0, left + keep, h))
        else:
            keep = round(w / aspect)
            top = (h - keep) // 2
            image = image.crop((0, top, w, top + keep))
    return image.resize(size, method)


def read_frames(path, *, size, fps, nearest=False, center_crop=False):
    method = Image.Resampling.NEAREST if nearest else Image.Resampling.LANCZOS
    with av.open(str(path)) as stream:
        rate = stream.streams.video[0].average_rate
        if not rate or abs(float(rate) - fps) > 0.001:
            raise ValueError(f"Expected a {fps} fps proxy, got {rate}. Resample the clip explicitly.")
        frames = [
            np.asarray(
                resize_input(
                    Image.fromarray(frame.to_ndarray(format="rgb24")), size, method, center_crop
                )
            )
            for frame in stream.decode(video=0)
        ]
    if not frames:
        raise ValueError("Empty proxy")
    return frames


def write_video(path, frames, *, fps=24, comment="AI-generated video by ContextRenderer"):
    path = Path(path)
    if path.suffix.lower() != ".mp4":
        raise ValueError("Output must end in .mp4")
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        target = Path(tmp) / "video.mp4"
        with av.open(str(target), "w") as output:
            stream = output.add_stream("libx264", rate=fps)
            stream.width, stream.height = frames.shape[2], frames.shape[1]
            stream.pix_fmt = "yuv420p"
            stream.options = {"crf": "17", "preset": "medium"}
            output.metadata["comment"] = comment
            for frame in frames:
                output.mux(stream.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")))
            output.mux(stream.encode())
        # Publish only the finished video. A concurrent writer keeps its file.
        os.link(target, path)
