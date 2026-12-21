"""Replay-only checks for camera quality. No control, network or sensor dependencies."""
import json
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import cv2
from jaka_robot.mapping.capture_quality import inspect_pair, footprint, Coverage, Monitor
from jaka_robot.mapping.slam.occupancy import OccupancyGrid


class CaptureQualityTests(unittest.TestCase):
    def setUp(self):
        self.gray = np.random.default_rng(7).integers(0,256,(800,1280),dtype=np.uint8)
        self.depth = np.full((800,1280),2000,np.uint16)
        self.k = [[600,0,640],[0,600,400],[0,0,1]]
        self.pose = np.eye(4)

    def pair(self, prev=None):
        return inspect_pair(self.gray,self.depth,self.pose,self.k,prev)

    def test_identical_and_offset(self):
        result,prev = self.pair()
        self.assertIsNone(result['overlap'])
        self.assertEqual(result['focus'],'clear')
        self.assertEqual(self.pair(prev)[0]['overlap'],100)
        self.pose[0,3] = 2.12
        q,_ = self.pair(prev)
        self.assertAlmostEqual(q['overlap'],50,delta=2)
        self.assertIn('overlap',q['flags'])
        self.assertIn('step',q['flags'])

    def test_turn_and_occlusion(self):
        _,prev = self.pair()
        self.depth = np.full_like(self.depth,4000)
        self.assertEqual(self.pair(prev)[0]['overlap'],0)
        self.pose[:3,:3] = np.diag([-1,1,-1])
        result,_ = self.pair(prev)
        self.assertIn('turn',result['flags'])
        self.assertEqual(result['overlap'],0)

    def test_depth_units_and_holes(self):
        _,prev=self.pair()
        self.depth = self.depth.copy()
        self.depth[:400]=0
        self.depth[400:600]=6200
        self.depth[600:700]=299
        q,_=self.pair(prev)
        self.assertEqual(q['valid'],12.5)
        self.assertIn('depth',q['flags'])
        self.assertIsNone(q['overlap'])
        self.depth=self.depth.astype(np.uint8)
        with self.assertRaises(ValueError):self.pair()

    def test_focus_and_blank_wall(self):
        scene=cv2.resize(self.gray[:100,:160],(1280,800),interpolation=cv2.INTER_NEAREST)
        self.gray=cv2.GaussianBlur(scene,(0,0),3)
        self.assertIn('blur',self.pair()[0]['flags'])
        self.gray[:]=124
        self.assertEqual(self.pair()[0]['focus'],'texture')

    def test_visible_cells_and_loop_closure(self):
        grid=OccupancyGrid()
        m=Coverage()
        _,sample=self.pair()
        patch=footprint(sample,[[0,0,1,0],[-1,0,0,0],[0,-1,0,1],[0,0,0,1]])
        for _ in range(3):
            m.extend([[0,0,0]],0,0,[0,0,0],patch)
        self.assertIn((3,0),m.seen)
        self.assertNotIn((-3,0),m.seen)
        self.assertEqual(m.gaps(grid),[])
        for x in [-3,-2]:
            for y in [0,1]:
                grid.cells[grid.cell((x+.5)*.4,(y+.5)*.4)]=-4
        self.assertEqual(len(m.gaps(grid)),1)
        m.extend([[0,0,np.pi]],1,0,[0,0,0],patch)
        self.assertNotIn((3,0),m.seen)
        self.assertIn((-3,0),m.seen)
        self.assertEqual(m.gaps(grid),[])

    def test_bad_frame_does_not_block_or_drop_following_pair(self):
        with tempfile.TemporaryDirectory() as d:
            run=SimpleNamespace(root=Path(d),photos=2)
            m=Monitor(run,threading.RLock())
            with patch.object(m,'check',side_effect=[ValueError('broken'),dict(flags=[])]):
                m.thread.start()
                m.finish()
            self.assertFalse(m.thread.is_alive())
            rows=[json.loads(r) for r in (run.root/'quality.jsonl').read_bytes().splitlines()]
            self.assertEqual([r['frame'] for r in rows],[1,2])
            self.assertEqual(run.quality['totals'],{'error':1})
            self.assertEqual(run.photos,2)


if __name__=='__main__':
    unittest.main()
