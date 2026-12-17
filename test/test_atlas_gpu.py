from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

BASE=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(BASE/'rgbd_collector'),str(BASE/'tools/atlas_gpu')]
import atlas_search as bridge
import search_server as gpu


class GPUAtlasTests(unittest.TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.model=SimpleNamespace(root=Path(tmp.name)/'batches')
        self.folder=Path(tmp.name)/'atlas'
        (self.folder/'rgb').mkdir(parents=True)
        names=['111.11.jpg','222.22.jpg']
        sessions=[dict(sha256=str(i),frames=1) for i in range(2)]
        raw=json.dumps(dict(pictures=names,sessions=sessions)).encode()
        (self.folder/'scene.json').write_bytes(raw)
        h=sha256(raw)
        for name in names:
            (self.folder/'rgb'/name).write_bytes(name.encode())
            h.update(sha256(name.encode()).digest())
        self.source=h.hexdigest()
        self.api=bridge.AtlasSearch()
        self.params=dict(query='绿色纸巾',revision='0.1',threshold=.5,scope='all')
        self.sample=dict(id='0'*32,source=self.source,state='running',done=0,total=2,engine='gpu')
        self.box=dict(frame=0,score=.7,mode='slice',box=[0,0,10,10])
        self.row=dict(id='Q1',session=0,xyz=[0,1,2],name='纸巾',evidence=[self.box])
        self.result=dict(self.sample,state='done',done=2,tiles=12,items=[self.row])
        mock=patch.object(bridge,'_gpu_call')
        self.call=mock.start()
        self.addCleanup(mock.stop)

    def start(self,scope='all'):
        self.call.return_value=dict(self.sample,total=2 if scope=='all' else 1)
        j=self.api.request(self.model,'start',dict(self.params,scope=scope))
        self.call.assert_called_with('start',dict(scope=scope,query='绿色纸巾',threshold=.5,source=self.source))
        return {'handle':j['handle']}

    def test_global_frame_and_coordinates(self):
        handle=self.start()
        indoor=dict(self.row,id='Q2',session=1,evidence=[dict(self.box,frame=1,score=.88)])
        self.call.return_value=dict(self.result,items=[self.row,indoor])
        rows=self.api.request(self.model,'status',handle)['items']
        self.assertEqual([o['session'] for o in rows],[1,0])
        self.assertEqual([o['evidence'][0]['frame'] for o in rows],[1,0])
        self.assertEqual(rows[0]['xyz'],[0,1,2])

    def test_wrong_frame_rejected(self):
        handle=self.start('inside')
        self.call.return_value=dict(self.result,tiles=6,total=1,done=1)
        with self.assertRaisesRegex(ValueError,'批次'):
            self.api.request(self.model,'status',handle)
        handle=self.start('outside')
        self.call.return_value=dict(self.result,tiles=6,total=1,done=1)
        self.assertEqual(self.api.request(self.model,'status',handle)['items'][0]['session'],0)

    def test_no_silent_cpu_or_stale_results(self):
        handle=self.start()
        for delta in [dict(engine='cpu'),dict(source='oops'),dict(tiles=1),dict(done=1)]:
            self.call.return_value=dict(self.result,**delta)
            with self.assertRaises(ValueError):
                self.api.request(self.model,'status',handle)

    def test_session_calibration_and_missing_depth(self):
        depth=np.full((120,120),1000)
        cam=dict(cx=40,cy=50,fx=100,fy=120,png_depth_scale=1000)
        pose=np.eye(4)
        pose[0,3]=1
        box=[40,40,60,60]
        np.testing.assert_allclose(gpu.locate(box,depth,cam,pose),[1.1,0,1])
        np.testing.assert_allclose(gpu.locate(box,depth,dict(cam,fx=200),pose),[1.05,0,1])
        self.assertIsNone(gpu.locate(box,depth*0,cam,pose))

    def test_keep_distinct_and_rank_boxes(self):
        raw=dict(whole=[dict(box=[1,1,9,9],score=.65)],slice=[dict(box=[2,1,9,9],score=.80)])
        e=gpu.boxes(raw,.50)
        self.assertEqual((len(e),e[0]['score'],e[0]['whole'],e[0]['mode']),(1,.8,.65,'slice'))
        hits=[(np.zeros(3),self.box),(np.zeros(3),self.box),(np.zeros(3),dict(self.box,frame=1))]
        self.assertEqual(len(gpu.cluster(hits,.1)),2)
        self.assertEqual(gpu.translate('绿色纸巾'),'green tissue box')
