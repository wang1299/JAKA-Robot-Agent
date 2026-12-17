"""Offline workbench behaviour. Never connects to the chassis or a camera."""
import io
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rgbd_collector"))
from mapping_workspace import MappingWorkspace, MappingRun
from map_navigation import MapNavigation


class ConsoleTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.workspace = MappingWorkspace(self.root, "", None, lambda: False)
        self.batch = "20261214-000000-123456"

    def prepare(self):
        import numpy as np
        run = MappingRun(self.root / self.batch, {"precise": True, "loop_radius": 1.8}, False)
        self.workspace.run = run
        run.root.mkdir(exist_ok=True)
        run.status = "recording"
        run.slam.feed(0., np.zeros(3), (0., 0.), [(i*.05, 2.5, True) for i in range(125)])
        self.assertEqual(len(run.slam.keyframes), 1)
        return run

    def test_correction_and_export(self):
        run = self.prepare()
        self.assertEqual(run.slam.loop_radius, 1.8)
        self.assertTrue(run.slam.precise)
        tag = {"batch": self.batch, "closures": 0}
        for n, (kind, subtype, vertices) in enumerate([
                ("point", "normal", [[1, 0]]), ("wall", "wall", [[0, 0], [1, 1]]),
                ("route", "two_way", [[0, 0], [1, 0]]),
                ("zone", "note", [[0, 0], [1, 1], [1, 0]])]):
            result = self.workspace.mark(dict(tag, item=dict(name=kind, kind=kind, subtype=subtype, vertices=vertices)))
            self.assertEqual(result["count"], n+1)
        with self.assertRaises(ValueError):
            self.workspace.mark(dict(tag, undo="wrong"))
        self.workspace.mark(dict(tag, undo=run.live_marks()[-1]["id"]))
        run.slam.keyframes[0].pose[:] = [.1, .2, math.pi/2]
        run.export_marks(run.root)
        marks = json.loads((run.root / "annotations.json").read_bytes())
        self.assertEqual(len(marks), 3)
        self.assertAlmostEqual(marks[0]["vertices"][0][0], .1)
        self.assertAlmostEqual(marks[0]["vertices"][0][1], 1.2)
        self.assertAlmostEqual(marks[0]["yaw"], math.pi/2)
        self.assertAlmostEqual(marks[2]["vertices"][1][1], 1.2)
        run.slam.closures += 1
        with self.assertRaises(ValueError):
            self.workspace.mark(dict(tag, undo=marks[-1]["id"]))

    def test_bad_controls(self):
        for config in ({"loop_radius": 0}, {"loop_radius": float("nan")}, {"precise": "yes"}):
            with self.assertRaises(ValueError):
                self.workspace.start(config)

    def test_map_read_does_not_create_a_batch(self):
        from PIL import Image
        contents = io.BytesIO()
        Image.new("L", (20, 30), 254).save(contents, "PNG")
        meta = {"map_name": "floor1", "floor": 1, "info":
                dict(width=20, height=30, resolution=.05, origin_x=-1, origin_y=-1)}
        driver = SimpleNamespace(base="http://localhost", query=lambda *a, **kw: meta,
                                 opener=SimpleNamespace(open=lambda *a, **kw: io.BytesIO(contents.getvalue())))
        nav = MapNavigation(self.workspace, None, driver)
        pub, grid, image = nav.snapshot()
        self.assertEqual(pub["floor"], 1)
        self.assertEqual(grid["origin"], [-1., -1.])
        self.assertEqual(image, contents.getvalue())
        self.assertEqual(list(self.root.iterdir()), [])
        meta["info"]["width"] = 21
        with self.assertRaises(ValueError):
            nav.snapshot()


if __name__ == "__main__":
    unittest.main()
