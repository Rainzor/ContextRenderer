"""Exercise the public pipeline and H3 boundary without weights or CUDA."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import av
import numpy as np

from contextrenderer import ContextRendererPipeline
from contextrenderer.backends.minimax_h3 import adapter, backend, inference
from contextrenderer.backends.registry import get_backend
from contextrenderer.context.inputs import resolve_inputs
from contextrenderer.context.timeline import read_prompts

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


class BackendTests(unittest.TestCase):
    def test_builtin_backend(self):
        self.assertIs(get_backend(), backend)
        with self.assertRaisesRegex(ValueError, "Unsupported backend"):
            get_backend("unknown")

    def test_timed_references_and_render_arguments(self):
        pipe = ContextRendererPipeline(h3="base", weights="weights", device="cuda:1")
        path = Path("adapter.safetensors")
        frames = [np.zeros((2, 2, 3), dtype=np.uint8)] * 226
        output = np.stack(frames)
        with (
            patch.object(adapter, "check_bundle", return_value=(path, adapter.DEFAULT_CONFIG)) as check,
            patch("contextrenderer.utils.video.read_frames", return_value=frames) as read,
            patch.object(inference, "render", return_value=output) as render,
        ):
            result = pipe(example=EXAMPLES / "palm-street", seed=42)
        self.assertIs(result, output)
        check.assert_called_once_with(pipe.weights)
        read.assert_called_once_with(
            EXAMPLES / "palm-street/proxy.mp4", size=(896, 512), fps=24, nearest=True, center_crop=True
        )
        base, bundle, plan, proxy, context, first, seed, device = render.call_args.args
        self.assertEqual((base, bundle, seed, device), (Path("base/Ref2VA").resolve(), path, 42, "cuda:1"))
        self.assertEqual(first, EXAMPLES / "palm-street/first.png")
        self.assertTrue(render.call_args.kwargs["center_crop"])
        self.assertEqual(len(proxy), plan.aligned_frames)
        self.assertEqual(context.active, ((0,),) * 2 + ((0, 1),) * 5)
        self.assertEqual(plan.frame_bounds[2], 68)
        self.assertEqual(Path(context.subject_paths[1]), EXAMPLES / "palm-street/entrant.png")

    def test_rendered_video_label(self):
        frames = np.zeros((3, 64, 112, 3), dtype=np.uint8)
        with tempfile.TemporaryDirectory() as tmp, patch.object(backend, "render", return_value=frames):
            path = Path(tmp) / "clip.mp4"
            self.assertEqual(ContextRendererPipeline()(example=EXAMPLES / "paper-river", out=path), path)
            with av.open(str(path)) as stream:
                self.assertEqual(stream.metadata["comment"], "AI-generated video by ContextRenderer with MiniMax H3")

    def test_invalid_subject_index(self):
        with tempfile.TemporaryDirectory() as tmp:
            timeline = Path(tmp) / "timeline.json"
            sheet = EXAMPLES / "palm-street/hero.png"
            subject = {"description": "Walker", "path": str(sheet), "active_chunks": [1]}
            timeline.write_text(json.dumps({"chunks": ["Walk."], "subjects": [subject]}))
            clip = resolve_inputs(proxy="proxy.mp4", first=sheet, timeline=timeline)
            with self.assertRaisesRegex(ValueError, "Invalid subject chunk index"):
                read_prompts(clip, 1, max_subjects=1, validate_sheet=lambda w, h: None)
