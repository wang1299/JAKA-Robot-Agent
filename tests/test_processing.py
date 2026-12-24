"""Offline source-to-stages integration, never uses robot controllers."""
from types import SimpleNamespace
import json
import unittest

import numpy as np

import test_lifemap as fixture
from jaka_robot.mapping.lifemap.common import read, write
from jaka_robot.mapping.lifemap import pipeline, registration, worker, results
from jaka_robot.mapping.lifemap.web import Service

B = fixture.BATCH


class PipelineTest(unittest.TestCase):
    def setUp(self):
        fixture.Versions.setUp(self)
        self.web = Service.__new__(Service)
        self.web.mapping = SimpleNamespace(root=self.raw.parent.parent)
        self.web.store,self.web.sync = self.s,self.sync
        f=self.raw.parent/"manifest.json"
        write(f,dict(read(f),map_saved=True))
        write(self.job/"settings.json",dict(task="manual"))
        self.sync.scan(self.raw.parent,False)
        self.sync.scan(self.raw.parent,False)

    def do(self,task):
        self.web.post("process",dict(batch=B,task=task,revision=read(self.job/"status.json")["revision"]))
        self.sync.scan(self.raw.parent,False)

    def fake(self,root,batch,dest,stage,job,notify):
        notify(2,3)
        if stage=="cloud":
            return worker.execute(root,batch,dest,stage,job,notify)
        if stage=="box":
            write(dest/"objects.json",dict(objects={}))
        if stage=="walk":
            write(dest/"walk/view.json",dict(cams=[{}]*3,tiles=[],grids=[]))
        if stage=="sahi":
            write(dest/"candidates.json",[])
        return dict(objects=0)

    def test_compact_preview(self):
        from jaka_robot.mapping.lifemap.web import compact_cloud
        v=np.array([[-3.6,2.12,1,2,3,4],[7,2.12,-1,255,77,128],[3,2.12,0,0,0,0]],dtype="<f4")
        buf=compact_cloud(v)
        self.assertEqual(len(buf),24+9*len(v))
        low,step=np.frombuffer(buf[:24],'<f4').reshape(2,3)
        rows=np.frombuffer(buf[24:],np.uint8).reshape(-1,9)
        points=rows[:,:6].copy().view('<u2')*step+low
        np.testing.assert_allclose(v[:,:3],points,atol=0.0001)
        np.testing.assert_array_equal(v[:,3:],rows[:,6:])

    def test_manual_then_auto(self):
        self.assertEqual(self.web.status()["scans"][0]["state"],"manual")
        self.do("finish")
        self.assertTrue(self.web.get("batch/"+B+"/finished")[0].startswith(b"\x89PNG"))
        self.do("cloud")
        with self.assertRaises(ValueError):self.do("cloud")
        pipeline.run(self.archive.root,B,self.fake)
        self.sync.scan(self.raw.parent,False)
        self.assertGreater(len(self.web.get("batch/"+B+"/cloud")[0]),0)
        self.assertGreater(len(self.web.get("batch/"+B+"/quick-cloud")[0]),24)
        self.do("auto")
        self.assertEqual(read(self.job/"status.json")["stages"]["cloud"]["state"],"done")
        pipeline.run(self.archive.root,B,self.fake)
        self.sync.scan(self.raw.parent,False)
        item=self.web.status()["scans"][0]
        self.assertEqual(item["state"],"done")
        self.assertTrue(all(e["available"] for e in item["stages"].values()))
        self.assertEqual(self.s.head(),"V1.0")
        self.assertEqual(self.web.get("batch/"+B+"/sahi")[0],b"[]")
        self.assertIn(b"html",self.web.get("batch/"+B+"/walk")[0])
        p=self.s.review(B,dict(base="V1.0"))
        self.do("box")
        pipeline.run(self.archive.root,B,self.fake)
        self.sync.scan(self.raw.parent,False)
        with self.assertRaises(ValueError):
            self.s.publish(dict(base="V1.0",batch=B,key=p["key"],confirmed=True,choices=[]))

    def test_retry_only_failure(self):
        self.do("auto")
        def one_failure(root,batch,dest,stage,job,notify):
            if stage=="walk":raise RuntimeError()
            return self.fake(root,batch,dest,stage,job,notify)
        item=pipeline.run(self.archive.root,B,one_failure)
        self.assertEqual(item["state"],"partial")
        self.sync.scan(self.raw.parent,False)
        self.do("auto")
        self.assertEqual(read(self.archive.root/"jobs"/B/"status.json")["plan"],["walk"])
        pipeline.run(self.archive.root,B,self.fake)
        self.sync.scan(self.raw.parent,False)
        self.assertTrue(self.web.status()["scans"][0]["walk"])
        with self.assertRaises(ValueError):
            self.web.post('process',dict(batch=B,task='box',revision=1))

    def test_guards_and_selection(self):
        for task in ("../bad","custom",""):
            with self.assertRaises(ValueError):self.do(task)
        with self.assertRaises(ValueError):
            pipeline.settings(dict(targets=["../mouse"]))
        g=dict(info={},rows=self.rows*30)
        a,indices=pipeline.select_frames(g,"adaptive")
        self.assertEqual(indices[0],0)
        self.assertEqual(indices[-1],89)
        self.assertLess(len(indices),90)
        self.assertEqual(len(pipeline.select_frames(g,"full")[1]),90)
        self.assertEqual([r["frame_id"] for r in a["rows"]],list(range(len(indices))))
        self.assertEqual(len(results.merge_evidence([], [dict(xyz=[0,0,1],evidence=[{}])])),0)

    def test_registration_with_outliers(self):
        from jaka_robot.mapping.lifemap.matching import matrix
        rng=np.random.default_rng(7)
        xy=rng.uniform(-4,4,size=(1000,2))
        src=np.repeat(np.eye(4)[None],100,axis=0)
        src[:,:2,3]=xy[:100]
        dst=matrix(1,2,.1)@src
        dst[10:35,0,3]+=3
        fit=registration.fit(registration.project(xy,[1,2,.1]),xy,dst,src,matrix(1.2,2.3,.15))
        self.assertLess(fit["stable"],100)
        self.assertGreater(fit["after"],fit["before"])
        self.assertTrue(np.allclose(fit["transform"],matrix(1,2,.1),atol=.02))
