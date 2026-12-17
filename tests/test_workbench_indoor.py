"""Workstation navigation and scene tests with no external services."""
import base64
import io
import json
import unittest
from unittest.mock import Mock, patch
from PIL import Image

from jaka_robot.retrieval.indoor_bridge import IndoorBridge
from jaka_robot.mapping.navigation import MapNavigation
from jaka_robot.mapping.telemetry import laser_sample


class IndoorTests(unittest.TestCase):
    def setUp(self):
        self.viewer = IndoorBridge()
        self.meta = dict(source_sha256="demo", coordinate="batch", vertices=2, origin=[0]*3, axes=[], spacing_m=.015)
        item = dict(id="#0", name="书架", xyz=[1,2,3], evidence=[dict(frame=1, box=[0,0,5,5])])
        self.db = dict(batch="one", model=self.meta, frames=[dict(frame=1, date="today")], objects=[item])
        self.extra = dict(plan=dict(coordinate="batch", top=0, left=0, cell=1, width=1, height=1, cells="AA=="),
                          hall=dict(rev=2, obs={}, obj={}, cal={}, map=base64.b64encode(b"\x89PNG").decode()),
                          examples={"书架":dict(items=[item])})
        self.remote = patch("jaka_robot.retrieval.indoor_bridge._read", side_effect=self.read)
        self.calls = self.remote.start()
        self.addCleanup(self.remote.stop)

    def read(self, path, limit):
        if not path:
            return ("const DB="+json.dumps(self.db)+";\nconst DATA="+json.dumps(self.extra)+";").encode()
        return {"health":b'{"ready":true,"mesh":2,"source":"demo"}',"media/rgb/1.jpg":b"\xff\xd8abc",
                "mesh/pos.bin":bytes(12), "mesh/rgb.bin":bytes(6)}[path]

    def test_closed_routes(self):
        for k in ("../health","1234/rgb/1.jpg","http://other", "index/../api/stop"):
            with self.assertRaises(FileNotFoundError):
                self.viewer.read(k)
        self.calls.assert_not_called()

    def test_provenance_and_frame_whitelist(self):
        raw, _ = self.viewer.read("index")
        scene = json.loads(raw)
        self.assertEqual(scene["recent"]["examples"]["书架"][0]["evidence"][0]["date"], "today")
        prefix = scene["revision"] + "/"
        self.assertEqual(self.viewer.read(prefix+"rgb/1.jpg")[1], "image/jpeg")
        for key in ("hall/1.jpg","rgb/3.jpg","rgb/../../1.jpg"):
            with self.assertRaises(FileNotFoundError):
                self.viewer.read(prefix+key)
        self.assertEqual(self.viewer.read(prefix+"cloud")[0],bytes(18))
        with self.assertRaises(ValueError):
            self.viewer.read("0"*20+"/cloud")

    def test_bad_plan(self):
        self.extra["plan"]["coordinate"] = "another"
        with self.assertRaises(ValueError):
            self.viewer.read("index")
        self.extra["plan"]["coordinate"] = "batch"
        self.extra["plan"]["width"] = 10
        with self.assertRaises(ValueError):
            self.viewer.read("index")


class NavigationTests(unittest.TestCase):
    def setUp(self):
        self.worker, self.controller, self.driver = Mock(), Mock(), Mock()
        self.nav = MapNavigation(self.worker,self.controller,self.driver)
        self.nav.ros_message = Mock()
        self.worker.state.return_value = {"status":"idle"}
        self.controller.status_snapshot.return_value = {"online":True,"active":False}
        self.driver.robot_status.return_value = dict(estop_state=False, charge_state=False, collision_state=False,
             current_floor=3, running_status="idle", move_status="idle", current_pose=dict(x=.5,y=.5,theta=0.))
        self.driver.query.return_value = dict(map_name="demo",floor=3,
            info=dict(width=3,height=3,resolution=1,origin_x=0,origin_y=0))
        self.nav._publication = Mock(return_value=dict(revision=1,map_name="demo",floor=3))
        image = Image.new("L",(3,3),254)
        image.putpixel((1,1),0)
        buf = io.BytesIO()
        image.save(buf,"PNG")
        self.worker.archives.snapshot.return_value = (dict(origin=[0,0],width=3,height=3,resolution=1),1,buf.getvalue())
        self.worker.archives.describe.return_value = dict(revision=1)
        self.request = dict(pose=[.5,.5,0],revision=1)

    @patch("jaka_robot.mapping.navigation.time.sleep")
    def test_workflow(self, _):
        with self.assertRaises(ValueError):
            self.nav.navigate("demo",self.request)
        self.assertTrue(self.nav.localize("demo",self.request)["localized"])
        self.nav.ros_message.assert_called_once()
        self.assertEqual(self.nav.ros_message.call_args.args[0]["topic"],"/initialpose")
        self.assertEqual(self.nav.navigate("demo",self.request)["navigation"]["status"], "issued")
        self.assertTrue(self.driver.query.call_args.args[0].startswith("/api/move?"))
        self.nav.cancel("demo",{})
        self.assertIsNone(self.nav.goal)
        self.assertEqual(self.driver.query.call_args.args[0],"/api/move/cancel")

    @patch("jaka_robot.mapping.navigation.time.sleep")
    def test_bad_pose_or_revision(self, _):
        for settings in [dict(self.request,revision=0),dict(revision=1,pose=[1.5,1.5,0]),
                         dict(revision=1,pose=[4,4,0])]:
            with self.assertRaises(ValueError):
                self.nav.localize("demo",settings)
        self.nav.ros_message.assert_not_called()
        self.driver.robot_status.return_value["current_pose"]["x"] = 5.
        with self.assertRaises(RuntimeError):
            self.nav.localize("demo",self.request)
        self.assertIsNone(self.nav.localized)

    @patch("jaka_robot.mapping.navigation.time.sleep")
    def test_small_correction_needs_actual_change(self, _):
        for pose in ([.60,.5,0], [.5,.5,.09]):
            with self.assertRaises(RuntimeError):
                self.nav.localize("demo", dict(self.request, pose=pose))
            self.assertIsNone(self.nav.localized)

    @patch("jaka_robot.mapping.navigation.time.sleep")
    def test_transient_correction_not_accepted(self, _):
        start = self.driver.robot_status.return_value
        target = dict(start, current_pose=dict(x=.6,y=.5,theta=.09))
        self.driver.robot_status.side_effect = [start,target,target] + [start]*22
        with self.assertRaises(RuntimeError):
            self.nav.localize("demo", dict(self.request, pose=[.60,.5,.09]))
        self.assertFalse(self.nav.details("demo")["localized"])

    @patch("jaka_robot.mapping.navigation.time.sleep")
    def test_confirm_correction_with_wrapped_yaw(self, _):
        start = self.driver.robot_status.return_value
        target = dict(start, current_pose=dict(x=.61,y=.51,theta=-3.14))
        self.driver.robot_status.side_effect = [start,target,target,target]
        result = self.nav.localize("demo", dict(self.request,pose=[.60,.5,3.14]))
        self.assertTrue(result["localized"])
        self.assertLess(result["localization"]["angle_deg"],.2)
        self.assertEqual(result["localization"]["actual"], target["current_pose"])

    @patch("jaka_robot.mapping.navigation.time.sleep")
    def test_calibration_rechecks_floor(self, _):
        start = self.driver.robot_status.return_value
        self.driver.robot_status.side_effect = [start,start,start,dict(start,current_floor=2)]
        with self.assertRaises(RuntimeError):
            self.nav.localize("demo", self.request)
        self.assertFalse(self.nav.details("demo")["localized"])

    def test_laser_extrinsics_and_ranges(self):
        msg = dict(header=dict(frame_id="/front_laser"), angle_min=0.,angle_increment=1.57079633,
                   range_min=.05, range_max=8., ranges=[1.,2.,None,.04,float("nan"),8.,float("inf")])
        self.assertIsNone(laser_sample(msg, {}))
        scan = laser_sample(msg, {"front_laser":(.176,0.,1.57079633)})
        self.assertEqual(scan["origin"], [.176,0.])
        self.assertEqual(scan["points"], [[.176,1.],[-1.824,0.]])

    def test_no_conflict(self):
        self.worker.state.return_value = {"status":"recording"}
        with self.assertRaises(RuntimeError):
            self.nav.localize("demo",self.request)
        self.worker.state.return_value = {"status":"idle"}
        self.controller.status_snapshot.return_value["active"] = True
        with self.assertRaises(RuntimeError):
            self.nav.localize("demo",self.request)
        self.controller.status_snapshot.return_value["active"] = False
        self.driver.query.return_value["floor"] = 2
        with self.assertRaises(RuntimeError):
            self.nav.localize("demo",self.request)
        self.nav.ros_message.assert_not_called()


if __name__ == "__main__":
    unittest.main()
