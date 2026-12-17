"""The tour can only serve files for its matching atlas, through read-only routes."""
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rgbd_collector"))
from object_scenes import product, tour_resource


class TourTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        home = Path(tmp.name)
        self.mapping = SimpleNamespace(root=home / "batches")
        self.atlas = home / "atlas" / "scene.json"
        self.atlas.parent.mkdir()
        self.atlas.write_bytes(b'{"frames":289}')
        self.package = home / "tour289"
        self.package.mkdir()
        (self.package / "atlas.sha256").write_text(sha256(self.atlas.read_bytes()).hexdigest())
        (self.package / "index.html").write_bytes(b"tour")

    def test_different_atlas_cannot_offer_stale_tour(self):
        self.assertTrue(json.loads(product(self.mapping, "list")[0])[0]["tour"])
        self.assertEqual(tour_resource(self.mapping, "/mapping-tour")[0], b"tour")
        self.atlas.write_bytes(b"{}")
        self.assertNotIn("tour", json.loads(product(self.mapping, "list")[0])[0])
        with self.assertRaises(FileNotFoundError):
            tour_resource(self.mapping, "/mapping-tour")

    def test_tile_allowlist(self):
        for name in ("t0000a.bin", "t0000b.bin", "d0021a.bin"):
            (self.package / name).write_bytes(b"sample")
            self.assertEqual(tour_resource(self.mapping, "/api/mapping/tour/" + name),
                             (b"sample", "application/octet-stream"))
        for bad in ("../atlas/scene.json", "atlas.sha256", "index.html", "t0000a.bin/..",
                    "t0000a.bin\n", "t0000a.bin.bak", "/tmp/t0000a.bin"):
            with self.assertRaises(FileNotFoundError):
                tour_resource(self.mapping, "/api/mapping/tour/" + bad)
