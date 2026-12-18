"""CPU tests for installed entry points, clip validation and video output."""

import io
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import av
import numpy as np

from contextrenderer import ContextRendererPipeline
from contextrenderer.cli import main
from contextrenderer.utils.video import write_video

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


class InferenceTests(unittest.TestCase):
    def test_example_and_timeline(self):
        examples = {
            "paper-river": (124, 4, 0),
            "ink-wall": (124, 4, 0),
            "frontier": (124, 4, 0),
            "flight": (124, 4, 0),
            "wafer-alley": (124, 4, 1),
            "palm-street": (226, 7, 2),
            "ukiyo-e": (124, 4, 2),
        }
        for name, expected in examples.items():
            with self.subTest(name=name):
                info = ContextRendererPipeline.check_inputs(example=EXAMPLES / name)
                self.assertEqual((info.frames, info.chunks, info.subjects), expected)

    def test_renderer_import_and_base_manifest(self):
        from contextrenderer.backends.minimax_h3.transformer import load_renderer
        from contextrenderer.backends.minimax_h3.base import PINS

        self.assertTrue(callable(load_renderer))
        self.assertIn("transformer/config.json", PINS["sha256"])
        self.assertTrue(PINS["shard_bytes"])

    def test_clip_sources_are_exclusive(self):
        with self.assertRaisesRegex(ValueError, "example directory"):
            ContextRendererPipeline.check_inputs(example=EXAMPLES / "paper-river", prompt="rain")
        with self.assertRaisesRegex(ValueError, "one prompt or one timeline"):
            ContextRendererPipeline.check_inputs(
                proxy="clip.mp4", first="first.png", prompt="rain", timeline="timeline.json"
            )

    def test_preset_options_are_boolean(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "prompt.txt").write_text("Follow the walker.")
            (folder / "options.json").write_text('{"semantic": "false"}')
            with self.assertRaisesRegex(ValueError, "boolean"):
                ContextRendererPipeline.check_inputs(example=folder)

    def test_default_adapter_directory(self):
        expected = Path("weights/H3-FAR-4step").resolve()
        self.assertEqual(ContextRendererPipeline().weights, expected)
        with patch("contextrenderer.backends.minimax_h3.base.verify_base"), patch(
            "contextrenderer.backends.minimax_h3.adapter.check_bundle", return_value=(Path("adapter.safetensors"), None)
        ) as adapter, redirect_stdout(io.StringIO()):
            main(["--check-models"])
        adapter.assert_called_once_with(expected)

    def test_model_check_dispatch(self):
        with patch("contextrenderer.backends.minimax_h3.base.verify_base") as base, patch(
            "contextrenderer.backends.minimax_h3.adapter.check_bundle", return_value=(Path("adapter.safetensors"), None)
        ) as adapter, redirect_stdout(io.StringIO()):
            main(["--check-models", "--h3", "base", "--weights", "adapters"])
        base.assert_called_once_with(Path("base/Ref2VA").resolve())
        adapter.assert_called_once_with(Path("adapters").resolve())

    def test_missing_models(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as raised:
                main(["--check-models", "--h3", tmp])
            self.assertEqual(raised.exception.code, 2)

    def test_existing_output_is_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "clip.mp4"
            path.write_bytes(b"existing")
            with self.assertRaises(FileExistsError):
                ContextRendererPipeline()(example=EXAMPLES / "paper-river", out=path)
            self.assertEqual(path.read_bytes(), b"existing")

    def test_fixed_steps_and_first_latent(self):
        import torch
        from contextrenderer.backends.minimax_h3.inference import sample_chunk

        seen = []
        noise = torch.zeros(2, 3)
        anchor = torch.ones(2)

        def velocity(current, time):
            seen.append(time)
            self.assertTrue(torch.equal(current[:, 0], anchor))
            return torch.full_like(current, len(seen))

        result = sample_chunk(velocity, noise, locked=anchor)
        self.assertEqual(len(seen), 4)
        for actual, expected in zip(seen, (0, 1 / 37, 1 / 13, 1 / 5)):
            self.assertAlmostEqual(actual, expected)
        self.assertTrue(torch.equal(result[:, 0], anchor))
        expected = 1 + 36 / 37 + 12 / 13 + 4 / 5
        torch.testing.assert_close(result[:, 1:], torch.full((2, 2), expected))
        self.assertTrue(torch.equal(noise, torch.zeros_like(noise)))

    def test_native_projection_is_preserved(self):
        import torch
        from contextrenderer.backends.minimax_h3.adapter import shapes
        from contextrenderer.backends.minimax_h3.transformer import Renderer

        with torch.device("meta"):
            model = Renderer()
            projection = model.proj_out
            model.configure()
        self.assertIs(model.proj_out, projection)
        self.assertIsInstance(projection, torch.nn.Linear)
        expected = shapes()
        self.assertEqual(expected["proj_out.weight"], tuple(projection.weight.shape))
        self.assertEqual(expected["proj_out.bias"], tuple(projection.bias.shape))

    def test_incompatible_adapter_version(self):
        import json
        from contextrenderer.backends.minimax_h3.adapter import CONFIG, check_bundle

        with tempfile.TemporaryDirectory() as tmp:
            config = dict(CONFIG, format_version=2, dtype="bfloat16", sha256="0" * 64)
            (Path(tmp) / "config.json").write_text(json.dumps(config))
            with self.assertRaisesRegex(ValueError, "Unsupported config"):
                check_bundle(tmp)

    def test_video_writer(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "clip.mp4"
            write_video(path, np.zeros((5, 64, 112, 3), dtype=np.uint8))
            with av.open(str(path)) as container:
                self.assertEqual(container.streams.video[0].average_rate, 24)
                self.assertEqual(len(list(container.decode(video=0))), 5)


if __name__ == "__main__":
    unittest.main()
