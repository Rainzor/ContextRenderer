"""Read text or a timeline and validate references relative to the JSON file."""

import json
from collections.abc import Callable
from pathlib import Path

from PIL import Image

from .inputs import ClipInputs


def read_prompts(
    clip: ClipInputs,
    chunk_count: int,
    *,
    max_subjects: int,
    validate_sheet: Callable[[int, int], None],
) -> dict:
    with Image.open(clip.first) as image:
        image.verify()
    timeline = clip.timeline
    if timeline is None:
        prompt = clip.prompt
        if isinstance(prompt, Path):
            prompt = prompt.read_text(encoding="utf-8")
        if not prompt or not prompt.strip():
            raise ValueError("Empty prompt")
        return {"prompt": prompt.strip()}

    spec = json.loads(timeline.read_text(encoding="utf-8"))
    if not isinstance(spec, dict) or set(spec) - {
        "chunks",
        "subjects",
        "style",
        "environment",
        "lighting",
    }:
        raise ValueError("Unexpected timeline fields")
    chunks = spec.get("chunks")
    if (
        not isinstance(chunks, list)
        or len(chunks) != chunk_count
        or not all(isinstance(x, str) and x.strip() for x in chunks)
    ):
        raise ValueError(f"Expected {chunk_count} non-empty chunk prompts")
    for key in ("style", "environment", "lighting"):
        if key in spec and (not isinstance(spec[key], str) or not spec[key].strip()):
            raise ValueError(f"Expected a non-empty string for {key}")
    refs = spec.get("subjects", [])
    if not isinstance(refs, list) or len(refs) > max_subjects:
        raise ValueError(f"Use up to {max_subjects} subject sheets")
    last = -1
    for ref in refs:
        if (
            not isinstance(ref, dict)
            or set(ref) - {"path", "description", "active_chunks"}
            or not all(isinstance(ref.get(k), str) and ref[k].strip() for k in ("description", "path"))
        ):
            raise ValueError("Each subject needs a path, description and optional active_chunks")
        path = (timeline.parent / ref["path"]).resolve()
        with Image.open(path) as image:
            validate_sheet(*image.size)
            image.verify()
        active = ref.get("active_chunks", list(range(chunk_count)))
        if (
            not isinstance(active, list)
            or not active
            or not all(type(x) is int and 0 <= x < chunk_count for x in active)
        ):
            raise ValueError("Invalid subject chunk index")
        if min(active) < last:
            raise ValueError("List subjects in order of first appearance")
        last = min(active)
        ref["path"] = str(path)
    args = {k: spec[k] for k in ("style", "environment", "lighting") if k in spec}
    args.update(chunk_prompts=chunks, subjects=refs)
    return args
