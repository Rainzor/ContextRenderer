"""Check the release settings, frame boundaries and history order without weights."""

import json
import tempfile
import unittest
from pathlib import Path

from contextrenderer.backends.minimax_h3.context import plan_frames
from contextrenderer.backends.minimax_h3.layout import history_slots
from contextrenderer.backends.minimax_h3.adapter import CONFIG, DEFAULT_CONFIG, check_bundle, read_config


class ConfigTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.config = dict(CONFIG, dtype="bfloat16", sha256="0" * 64)

    def write_config(self, values):
        (self.folder / "config.json").write_text(json.dumps(values), encoding="utf-8")

    def test_bundle_and_offline_defaults_match(self):
        self.write_config(self.config)
        settings, _, _ = read_config(self.folder)
        self.assertEqual(settings, DEFAULT_CONFIG)
        self.assertEqual(settings.chunk_size, 10)
        self.assertEqual(settings.history_window, (1, 1, 2))
        self.assertEqual(settings.sampling_steps_per_chunk, 4)
        del self.config["chunk_size"], self.config["history_window"]
        self.write_config(self.config)
        self.assertEqual(read_config(self.folder)[0], settings)

    def test_reject_incompatible_settings_before_opening_weights(self):
        for change in (
            {"chunk_size": 0},
            {"history_window": [True, 1, 2]},
            {"history_window": []},
            {"sampling_steps_per_chunk": 0},
            {"sigmas": [1.0, 0.0]},
            {"shift": 0.0},
            {"unknown": 1},
        ):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "Unsupported config"):
                self.write_config({**self.config, **change})
                check_bundle(self.folder)
        for key in ("chunk_size", "history_window"):
            with self.subTest(missing=key), self.assertRaisesRegex(ValueError, "Unsupported config"):
                self.write_config({k: v for k, v in self.config.items() if k != key})
                check_bundle(self.folder)

    def test_frame_boundaries_and_history(self):
        self.write_config(self.config)
        settings, _, _ = read_config(self.folder)
        plan = plan_frames(124, config=settings)
        self.assertIs(plan.config, settings)
        self.assertEqual(plan.chunk_sizes, (10, 10, 10, 7))
        self.assertEqual(plan.frame_bounds, (0, 34, 68, 102, 124))
        self.assertEqual(plan.chunk_sample_frames[-1], (102, 109, 116, 123))
        self.assertEqual(plan_frames(125, config=settings).aligned_frames, 158)
        geo = plan.geometry()
        self.assertEqual(geo.history_window, settings.history_window)
        expected = [
            [],
            [("mid", 0), ("recent", 1)],
            [("long", 0), ("long", 1), ("mid", 2), ("recent", 3)],
            [("long", 2), ("long", 3), ("mid", 4), ("recent", 5)],
        ]
        for (start, _), groups in zip(geo.spans(), expected, strict=True):
            slots = history_slots(start, geo.history_window)
            self.assertEqual([(s.kind, s.group) for s in slots], groups)
            self.assertTrue(all(max(s.latents) < start for s in slots))
