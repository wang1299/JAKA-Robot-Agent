"""SAHI requests must use the exact registered picture set and stay out of navigation."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rgbd_collector"))
from atlas_search import AtlasSearch


class SearchTests(unittest.TestCase):
    def setUp(self):
        self.api = AtlasSearch()
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.mapping = SimpleNamespace(root=root/"batches")
        self.folder = root/"atlas"
        (self.folder/"rgb").mkdir(parents=True)
        (self.folder/"rgb"/"1.2.jpg").write_bytes(b"photo")
        data = dict(source="abc", batch="indoor", coordinate="room",
                    photos=[(0,"1.2.jpg",hashlib.sha256(b"photo").hexdigest())])
        self.scene = dict(pictures=["0.1.jpg","1.2.jpg"], sessions=[dict(frames=1),
            dict(batch_id="indoor", frames=1, sha256="v1", coordinate="room", captures=[dict(frame=1,date="now")])],
            registration=dict(local_to_chassis=[[0,-1,0,5],[1,0,0,9],[0,0,1,0],[0,0,0,1]]))
        self.save()
        self.args = dict(query="绿色纸巾", threshold=.5, revision="v1")
        self.uid = "a"*32
        self.progress = dict(id=self.uid, state="running", total=1, done=0)
        self.box = dict(score=.71, frame=0, box=[10,11,20,22], mode="whole", whole=.71)
        self.strong = dict(self.box, sources=[dict(mode="slice",score=.91,box=[1,2,3,4])], slice=.91)
        self.result = dict(id=self.uid,state="done", total=1, done=1, tiles=6,
            items=[dict(id="Q1",name="纸巾盒",xyz=None,evidence=[self.box]),
                   dict(id="Q2",name="纸巾盒",xyz=[2,1,.8],evidence=[self.box,self.strong])])
        source = patch("atlas_search.viewer.search_source", return_value=data)
        api = patch("atlas_search._call")
        source.start()
        self.calls = api.start()
        self.addCleanup(source.stop)
        self.addCleanup(api.stop)

    def save(self):
        (self.folder/"scene.json").write_text(json.dumps(self.scene))

    def start(self):
        self.calls.side_effect = [{}, self.progress, self.result]
        return {"handle":self.api.request(self.mapping,"start",self.args)["handle"]}

    def test_job_ranks_and_registers_highest_box(self):
        handle = self.start()
        self.calls.assert_called_with("search",dict(query="绿色纸巾", threshold=.5, source="abc"))
        first, second = self.api.request(self.mapping,"status",handle)["items"]
        self.calls.assert_called_with("status/"+self.uid)
        self.assertEqual(first["xyz"],[4,11,.8])
        self.assertIsNone(second["xyz"])
        self.assertEqual((first["score"],first["evidence"][0]["box"]),(.91,[1,2,3,4]))
        self.assertEqual(first["evidence"][0]["frame"],1)
        self.assertEqual(first["evidence"][0]["mode"],"slice")

    def test_bad_frame_or_changed_map(self):
        handle = self.start()
        self.result["items"][0]["evidence"][0]["frame"] = -1
        with self.assertRaises(ValueError):
            self.api.request(self.mapping,"status",handle)
        handle = self.start()
        self.scene["other"]=True
        self.save()
        with self.assertRaisesRegex(ValueError,"地图已更换"):
            self.api.request(self.mapping,"status",handle)

    def test_wrong_source_and_query(self):
        for params in (dict(self.args,threshold=.1),dict(self.args,query=" "),dict(self.args,revision="v2")):
            with self.assertRaises(ValueError):
                self.api.request(self.mapping,"start",params)
        (self.folder/"rgb"/"1.2.jpg").write_bytes(b"changed")
        with self.assertRaises(ValueError):
            self.api.request(self.mapping,"start",self.args)
        self.calls.assert_not_called()

    def test_cancel_is_scoped(self):
        handle = self.start()
        with self.assertRaises(ValueError):
            self.api.request(self.mapping,"stop",dict(handle=self.uid))
        self.api.request(self.mapping,"stop",handle)
        self.calls.assert_called_with("stop/"+self.uid,{})

    def test_busy_does_not_take_over(self):
        self.calls.return_value=self.progress
        with self.assertRaises(ValueError):
            self.api.request(self.mapping,"start",self.args)
        self.calls.assert_called_once_with("current")
        self.assertIsNone(self.api.job)
