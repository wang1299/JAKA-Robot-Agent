"""Small offline fixtures. No robot, GPU or network access."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest

import numpy as np
from PIL import Image

from jaka_robot.mapping.lifemap.archive import Archive, CHUNK
from jaka_robot.mapping.lifemap.common import digest, encode, read, sha, write
from jaka_robot.mapping.lifemap.matching import landmarks, propose
from jaka_robot.mapping.lifemap.search import records_for
from jaka_robot.mapping.lifemap.store import Store
from jaka_robot.mapping.lifemap.sync import Sync
from jaka_robot.mapping.lifemap.web import Service


BATCH = "20261001-000001-abcdef"


class Versions(unittest.TestCase):
    def setUp(self):
        # The default Windows sandbox TEMP path can exceed MAX_PATH with SHA filenames.
        tmp = TemporaryDirectory(dir=Path.cwd())
        self.addCleanup(tmp.cleanup)
        home = Path(tmp.name)
        self.archive = Archive(home / "server", reserve=0)
        src = home / "atlas"
        (src / "rgb").mkdir(parents=True)
        Image.new("RGB", (64,64), "white").save(src / "rgb/1.0.jpg")
        for name in ("map.png", "finished.png"):
            Image.new("L", (64,64), 255).save(src / name)
        buf = np.array([[0,0,50]],dtype="<i2").tobytes()+bytes([50,30,20])
        write(src / "cloud.bin",buf)
        write(src / "scene.json",dict(
            frames=1,coordinate="world",sessions=[dict(frames=1)],pictures=["1.0.jpg"],
            plan=dict(origin_x=0,origin_y=0,resolution=.05,revision=digest(src/"map.png")),
            model=dict(vertices=1,coordinate="world",unit_m=.02,origin=[0,0,0],
                       axes=np.eye(3).tolist(),sha256=sha(buf),spacing_m=.05),
            objects=[dict(id="A",session=0,name="杯子",label="cup",xyz=[0,0,1],
                          evidence=[dict(frame=0,box=[20,20,40,40])])]))
        self.s = Store(home)
        self.job = self.s.directory(BATCH)
        self.raw = self.s.batch(BATCH) / "received_frames"
        self.rows = []
        for i in range(3):
            p = np.eye(4)
            p[0,3] = .1*i
            stem = f"{i+2}.0"
            row = dict(rgb_path=f"rgb/{stem}.jpg",depth_path=f"depth/{stem}.png",
                       pose_4x4=p.tolist(),frame_id=i,source_frame_id=i,timestamp=i+2.,
                       chassis_xyz=[0,0,0],coordinate_frame_id="local")
            self.rows.append(row)
            write(self.raw/row["rgb_path"],(src/"rgb/1.0.jpg").read_bytes())
            write(self.raw/f"depth_preview/{stem}.jpg",(src/"rgb/1.0.jpg").read_bytes())
            write(self.raw/f"evidence/{stem}.json",dict(frame_id=i,rgb_timestamp=i+2.,
                  depth_unit="millimeter",alignment="depth_to_color"))
            (self.raw/"depth").mkdir(exist_ok=True)
            Image.fromarray(np.full((64,64),2200,np.uint16)).save(self.raw/row["depth_path"])
        self.aligned = dict(rows=self.rows,registration=dict(verified=True,error=0,yaw_error=0,
                            transform=np.eye(4).tolist()),info=dict(batch_id=BATCH,frame_count=3,
                            coordinate_frame_id="local",camera=dict(W=64,H=64,fx=50,fy=50,cx=32,cy=32)))
        write(self.job/"aligned.json",self.aligned)
        write(self.raw/"metadata.jsonl",b"\n".join(map(encode,self.rows)))
        write(self.raw.parent/"manifest.json",dict(id=BATCH,status="sealed",photos=3,
              occupancy_grid=dict(origin=[0,0],resolution=.05)))
        write(self.raw.parent/"map.png",(src/"map.png").read_bytes())
        for key in ("map.yaml","rosbridge.jsonl","slam_trajectory.jsonl"):
            write(self.raw.parent/key,b"test")
        self.sync = Sync(self.s,rpc=lambda **kw:self.archive.dispatch(kw))

    def test_interrupted_transfer(self):
        data = b"!"*(CHUNK+60)
        file = self.raw.parent/"rosbridge.jsonl"
        write(file,data)
        def interrupt(**kw):
            self.archive.dispatch(kw)
            raise ConnectionResetError
        with self.assertRaises(ConnectionResetError):
            Sync(self.s,rpc=interrupt).upload(file,"datasets",BATCH,file.name)
        self.sync.upload(file,"datasets",BATCH,file.name)
        self.assertEqual((self.archive.root/"datasets"/BATCH/file.name).read_bytes(), data)
        write(file,b"changed")
        with self.assertRaises(ValueError):
            self.sync.upload(file,"datasets",BATCH,file.name)
        with self.assertRaises(ValueError):
            self.sync.upload(file,"datasets",BATCH,"../map.yaml")

    def test_incomplete_or_misaligned_input(self):
        write(self.raw/"evidence/2.0.json",dict(frame_id=0,rgb_timestamp=48))
        with self.assertRaises((KeyError,ValueError)):
            self.sync.scan(self.raw.parent,False)
        self.assertFalse((self.archive.root/"datasets"/BATCH/"ARCHIVED.json").exists())
        self.assertEqual(self.s.head(),"V1.0")

    def test_approval_memory_rollback_and_reindex(self):
        self.sync.versions()
        self.sync.scan(self.raw.parent,False)
        state = read(self.job/"status.json")
        self.assertEqual(state["uploaded"],3)
        write(self.job/"status.json",dict(state,state="done",tiles=[]))
        obj = dict(id="local1",name="杯子",label="cup",xyz=[.3,0,1],
                   evidence=[dict(frame=i,box=[20,20,40,40]) for i in range(3)])
        write(self.job/"observations.json",[obj])
        params = dict(base="V1.0",area=1)
        proposal = self.s.review(BATCH,params)
        self.assertEqual(proposal["options"][0]["kind"],"moved")
        uid = self.s.objects("V1.0")[0]["uid"]
        data = dict(**params,batch=BATCH,key=proposal["key"],choices=[uid],cloud=False)
        with self.assertRaises(ValueError):
            self.s.publish(data)
        data["confirmed"] = True
        result = self.s.publish(data)
        self.assertEqual(result["stats"]["moved"],1)
        with self.assertRaises(ValueError):
            self.s.publish(data)
        self.sync.versions()
        s = Store(self.s.home)
        current = s.release(s.head())
        self.assertEqual(current["layers"]["cloud"],"C1.0")
        self.assertEqual(current["layers"]["objects"],"O1.1")
        self.assertEqual(current["frames"],4)
        comparison = s.scene("V1.1","V1.0")
        self.assertEqual([o["change"] for o in comparison["objects"]],["moved","missing"])
        self.assertEqual(comparison["objects"][0]["observations"],4)
        self.assertEqual(s.picture(current,1),self.raw/"rgb/2.0.jpg")
        records,_ = records_for(self.archive.root,comparison["searchKey"],[{}],"base")
        self.assertEqual(len(records),4)
        self.assertEqual(records[3]["frame_id"],3)
        self.assertTrue(Path(records[3]["depth_path"]).is_file())
        s.publish(dict(base="V1.1",rollback="V1.0",confirmed=True))
        self.sync.versions()
        self.assertEqual(s.head(),"V1.2")
        self.assertEqual(s.objects("V1.2"),s.objects("V1.0"))
        self.assertTrue(s.summary()["versions"][0]["archived"])
        self.assertEqual(s.objects("V1.1")[0]["uid"],uid)
        service = Service.__new__(Service)
        service.store = s
        self.assertEqual(len(json.loads(service.get("memory/"+uid)[0])),3)
        self.assertTrue(self.raw.exists())

    def test_weak_or_unsafe_merge(self):
        write(self.job/"status.json",dict(state="done",sha="a"*64,frames=3,tiles=[]))
        write(self.job/"observations.json",[dict(id="1",name="杯子",label="cup",xyz=[.1,0,1],
                                                 evidence=[dict(frame=0,box=[20,20,40,40])])])
        p = self.s.review(BATCH,dict(base="V1.0"))
        with self.assertRaises(ValueError):
            self.s.publish(dict(base="V1.0",batch=BATCH,key=p["key"],choices=["new"],confirmed=True))
        self.aligned["registration"]["error"] = 1
        write(self.job/"aligned.json",self.aligned)
        with self.assertRaises(ValueError):
            self.s.review(BATCH,dict(base="V1.0"))
        with self.assertRaises(ValueError):
            landmarks([[[0,0],[0,1]],[[1,0],[0,2]]])
        reg = landmarks([[[0,0],[0,1]],[[2,0],[0,3]]])
        self.assertTrue(np.allclose(reg@[2,0,0,1],[0,3,0,1]))

    def test_missing_needs_clear_multiple_viewpoints(self):
        def missing():
            return propose(self.s.objects("V1.0"),[],np.eye(4),self.raw,self.aligned,None)
        self.assertEqual(missing()[0]["kind"],"missing")
        Image.fromarray(np.full((64,64),400,np.uint16)).save(self.raw/"depth/2.0.png")
        self.assertEqual(missing(),[])
        Image.fromarray(np.zeros((64,64),np.uint16)).save(self.raw/"depth/2.0.png")
        self.assertEqual(missing(),[])

    def test_baseline_depth_browser_is_read_only(self):
        folder = self.s.root/"baseline"
        meta = dict(self.rows[0],rgb_path="rgb/1.0.jpg",depth_path="depth/1.0.png",
                    coordinate_frame_id="world")
        write(folder/"metadata.jsonl",encode(meta))
        original = (self.raw/"depth/2.0.png").read_bytes()
        write(folder/"depth/1.0.png",original)
        web = Service.__new__(Service)
        web.store = self.s
        self.assertEqual(web.get("baseline/depth/0"),(original,"image/png"))
        self.assertEqual(web.get("baseline/depth_preview/0")[1],"image/jpeg")
        self.assertEqual(json.loads(web.get("baseline/frame/0")[0])["frame_id"],0)
        self.assertEqual(web.get("batch/"+BATCH+"/depth/0")[0],original)
        with self.assertRaises(FileNotFoundError):
            web.get("baseline/depth/../0")

    def test_new_name_and_hidden_object_history(self):
        write(self.job/"status.json",dict(state="done",sha="a"*64,frames=3,tiles=[]))
        item = dict(id="A",name="箱子",label="box",xyz=[2.,0,1],
                    evidence=[dict(frame=i,box=[20,20,40,40]) for i in range(3)])
        write(self.job/"observations.json",[item])
        p = self.s.review(BATCH,dict(base="V1.0"))
        self.assertEqual([x["kind"] for x in p["options"]],["new","missing"])
        self.s.publish(dict(base="V1.0",batch=BATCH,key=p["key"],choices=["new","retire"],
                            names=["墙面开关",""],confirmed=True,cloud=False))
        self.assertEqual(self.s.objects("V1.1")[0]["name"],"墙面开关")
        web = Service.__new__(Service)
        web.store = self.s
        self.assertEqual(len(json.loads(web.get("objects")[0])),2)
        self.assertEqual(json.loads(web.get("memory/OBJ-00001")[0])[0]["viewVersion"],"V1.0")

    def test_periodic_snapshots_and_independent_layers(self):
        self.sync.versions()
        original = self.s.release("V1.0")
        for i in range(1,12):
            batch = "20261001-%06d-abcd12" % i
            root = self.s.directory(batch)
            write(root/"aligned.json", self.aligned)
            write(root/"status.json",dict(state="done",sha="c"*64,frames=3,tiles=[]))
            write(root/"observations.json",[])
            # Invalid depth is not evidence that the object has disappeared.
            for row in self.rows:
                path = self.s.batch(batch)/"received_frames"/row["depth_path"]
                path.parent.mkdir(parents=True,exist_ok=True)
                Image.fromarray(np.zeros((64,64),np.uint16)).save(path)
            base = self.s.head()
            proposal = self.s.review(batch,dict(base=base))
            self.assertFalse(proposal["options"])
            self.s.publish(dict(base=base,batch=batch,key=proposal["key"],choices=[],
                                confirmed=True,cloud=False))
        reopened = Store(self.s.home)
        self.assertTrue((reopened.maps/"V1.10/snapshot.json").exists())
        self.assertFalse((reopened.maps/"V1.11/snapshot.json").exists())
        self.assertEqual(reopened.objects("V1.11"),reopened.objects("V1.0"))
        self.assertEqual(reopened.release("V1.11")["layers"],dict(original["layers"],search="I1.11"))
        self.assertEqual(reopened.scene("V1.11")["frames"],34)
        self.assertEqual(len(reopened.scene("V1.11")["sessions"]),12)

    def test_raster_major_version_never_changes_original(self):
        before = digest(self.s.base/"map.png")
        write(self.job/"status.json",dict(state="done",sha="b"*64,frames=3,tiles=[]))
        write(self.job/"observations.json",[])
        image = Image.new("L",(64,64),205)
        image.paste(0,(2,10,61,12))
        image.save(self.raw.parent/"map.png")
        p = self.s.review(BATCH,dict(base="V1.0"))
        self.s.publish(dict(base="V1.0",batch=BATCH,key=p["key"],confirmed=True,cloud=False,
                            raster=True,choices=["skip"]*len(p["options"])))
        self.assertEqual(self.s.head(),"V2.0")
        self.assertEqual(self.s.release("V2.0")["layers"]["slam"],"S2.0")
        self.assertEqual(digest(self.s.base/"map.png"),before)
        self.assertNotEqual(digest(self.s.maps/"V2.0/map.png"),before)
        with Image.open(self.s.maps/"V2.0/map.png") as result:
            self.assertEqual(result.getpixel((15,11)),0)
            self.assertEqual(result.getpixel((15,40)),255)
