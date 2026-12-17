"""Integrity checks for the portable evidence replay. No device or network required."""
import base64
import json
from pathlib import Path
import re
import unittest

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / 'demo'


class ReplayTests(unittest.TestCase):
    def test_observations_and_geometry_agree(self):
        js = (DEMO / 'observations.js').read_text(encoding='utf-8')
        sample = json.loads(js.split(' = ', 1)[1].strip().removesuffix(';'))
        graph = json.loads((DEMO / 'scene.json').read_bytes())
        self.assertEqual(graph['coordinate_frame_id'], 'offline-reception')
        self.assertEqual(set(graph['objects']), set(sample))
        self.assertEqual(len(sample), 6)
        self.assertEqual(sum(len(v['frames']) for v in sample.values()), 12)
        frames = set()
        for key, item in sample.items():
            node = graph['objects'][key]
            self.assertEqual(item['xyz'], node['geometry']['center_world'])
            self.assertEqual(item['name'], node['display_name_zh'])
            for frame, (x0, y0, x1, y1) in item['frames'].items():
                self.assertTrue(0 <= x0 < x1 <= 1280 and 0 <= y0 < y1 <= 800)
                frames.add(frame)
        self.assertEqual(frames, {'7', '8', '14'})
        for frame in frames:
            with Image.open(DEMO / 'frames' / (frame + '.jpg')) as image:
                self.assertEqual(image.size, (1280, 800))
                image.verify()

    def test_local_cloud(self):
        text = (DEMO / 'scan.js').read_text(encoding='utf-8')
        data = base64.b64decode(''.join(re.findall(r'"([A-Za-z0-9+/=]+)"', text)), validate=True)
        self.assertEqual(len(data), 57552 * 3)
        for axis, limit in enumerate((125, 145, 59)):
            self.assertLess(max(data[axis::3]), limit)

    def test_page_assets_are_local(self):
        html = (DEMO / 'index.html').read_text(encoding='utf-8')
        self.assertIn("connect-src 'none'", html)
        for src in re.findall(r'(?:href|src)="([^"]+)"', html):
            path = (DEMO / src).resolve()
            self.assertTrue(path.is_relative_to(DEMO) and path.is_file(), src)


if __name__ == '__main__':
    unittest.main()
