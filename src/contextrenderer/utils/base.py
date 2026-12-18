"""Verify the official native layout before importing the publisher's local VAE code."""

import json
from pathlib import Path

from ..models.adapter import sha256

PINS = json.loads(Path(__file__).with_name("base.json").read_text())


def verify_base(root, *, require_shards=True):
    for name, digest in PINS["sha256"].items():
        if sha256(root / name) != digest:
            raise ValueError(f"Base file differs from the pinned H3 release: {name}")
    for path in (root / "video_vae").rglob("*.py"):
        if path.relative_to(root).as_posix() not in PINS["sha256"]:
            raise ValueError(f"Unexpected video VAE code: {path.name}")
    if require_shards:
        for name, size in PINS["shard_bytes"].items():
            file = root / name
            if not file.is_file() or file.stat().st_size != size:
                raise ValueError(f"Missing or truncated base weight: {file}")
