"""Exercise the automatic GPU job contract without a GPU or any robot data."""
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from jaka_robot.mapping.lifemap.common import read, write
# Packaging actual PLY files is exercised separately on the inference host.
with patch.dict(sys.modules, {"plyfile": SimpleNamespace(PlyData=None)}):
    from jaka_robot.mapping.lifemap import walk


class NativeWalk(unittest.TestCase):
    def test_blocks_cover_scan_with_overlap(self):
        with self.assertRaises(ValueError):
            list(walk.blocks(2))
        for count in [3, 10, 12, 13, 76, 289]:
            seen = set()
            for start, ids in walk.blocks(count):
                self.assertEqual(start, ids[0])
                self.assertTrue(3 <= len(ids) <= 12)
                if seen:
                    self.assertGreaterEqual(len(seen.intersection(ids)), 3)
                seen.update(ids)
            self.assertEqual(seen, set(range(count)))

    def test_padding_guard_and_checkpoint_separation(self):
        tmp = tempfile.TemporaryDirectory(dir=Path.cwd())
        self.addCleanup(tmp.cleanup)
        raw = Path(tmp.name) / "batch" / "rgbd"
        raw.mkdir(parents=True)
        dest = raw.parent / "output"
        write(dest / "b00000.json", {"resolution": [560, 350]})
        Image.fromarray(np.full((800, 1280), 1100, np.uint16)).save(raw / "depth.png")
        rows = []
        for i in range(3):
            pose = np.eye(4)
            pose[0, 3] = i * .21
            rows.append(dict(rgb_path=f"{i}.jpg", depth_path="depth.png", pose_4x4=pose.tolist()))
        k = dict(W=1280, H=800, fx=632, fy=634, cx=633, cy=407)
        write(raw.parent / "aligned.json", dict(rows=rows, info=dict(camera=k, coordinate_frame_id="test")))
        aligned = False

        def fake_model(args, **kwargs):
            self.assertEqual(args[-3:], ["--resolution", "1280", "800"])
            self.assertIn("--native-rgbd", args)
            self.assertIn("--no_depth_rgb", args)
            block = Path(args[args.index("--input_path") + 1])
            out = Path(args[args.index("--output_path") + 1]) / block.name
            meta = read(block / "prior_camera.json")
            if aligned:
                for intr in meta["intrinsics"]:
                    intr["matrix"][0][2] += 4
                    intr["matrix"][1][2] += 6
            write(out / "cameras.json", meta)
            write(out / "run.json", {"resolution": [1288, 812]})

        with patch.object(walk.subprocess, "run", side_effect=fake_model) as job, \
             patch.object(walk.os, "link"), \
             patch.object(walk.pack, "select", return_value=(np.zeros((11, 3)), None)), \
             patch.object(walk.pack, "encode", return_value=np.zeros((11, 16), np.uint8)):
            with self.assertRaisesRegex(ValueError, "内参"):
                walk.build(raw, dest)
            self.assertFalse((dest / "native_00000.json").exists())
            aligned = True
            walk.build(raw, dest)
            walk.build(raw, dest)
            self.assertEqual(job.call_count, 2)
        view = read(dest / "walk" / "view.json")
        self.assertEqual(view["resolution"], [1280, 800])
        self.assertEqual(view["calibration"][0][:4], [632, 634, 633, 407])
        self.assertEqual(len(view["cams"]), 3)
