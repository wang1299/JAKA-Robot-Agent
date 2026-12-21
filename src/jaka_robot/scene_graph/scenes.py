"""Read-only, batch scoped map products and RGB evidence for the workbench."""
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np
from PIL import Image

from jaka_robot.mapping.archive import atomic_write, BATCH_ID
from jaka_robot.mapping.finish import finished
from jaka_robot.scene_graph.names import object_display_name


NAMES = {
    "mouse": "鼠标", "keyboard": "键盘", "remote": "遥控器", "cell phone": "手机",
    "cup": "杯子", "wine glass": "高脚杯", "bottle": "瓶子", "book": "书", "bowl": "碗",
    "scissors": "剪刀", "toothbrush": "牙刷", "fork": "叉子", "knife": "餐刀", "spoon": "勺子",
    "orange": "橙子", "apple": "苹果", "banana": "香蕉", "clock": "时钟", "vase": "花瓶",
    "sports ball": "球", "teddy bear": "玩偶", "handbag": "手提包", "laptop": "笔记本电脑",
    "hair drier": "吹风机",
    "toaster": "烤面包机", "donut": "甜甜圈", "sandwich": "三明治", "cake": "蛋糕",
    "carrot": "胡萝卜", "broccoli": "西兰花", "pizza": "披萨", "hot dog": "热狗",
}
MORE = {"thermos":"保温杯", "white utility table":"白色工作台", "monitor":"显示器",
        "office desk":"办公桌", "mouse pad":"鼠标垫", "white box":"白色盒子",
        "tissue box":"纸巾盒", "office chair":"办公椅", "desk":"书桌", "chair":"椅子",
        "hard case":"硬壳箱", "printer":"打印机", "cardboard box":"纸箱", "box":"箱子",
        "potted plant":"盆栽", "backpack":"背包", "umbrella":"雨伞", "vent":"通风口", "robot":"机器人", "switch":"开关", "ordinary office door":"办公室门",
        "jacket":"外套", "tote bag":"手提袋", "person":"人"}
ZONE = timezone(timedelta(hours=8))


def read(path):
    return json.loads(path.read_bytes())


def save(path, data):
    atomic_write(path, json.dumps(data, ensure_ascii=False, allow_nan=False,
                                 separators=(",", ":")).encode())


def evidence(row, box, score=None):
    stamp = row["timestamp"]
    return dict(frame=row["frame_id"], date=datetime.fromtimestamp(stamp, ZONE).strftime("%Y-%m-%d %H:%M:%S"),
                box=box, score=score)


def project(depth, row, camera, box):
    x0,y0,x1,y1 = box
    x,y = (x0+x1)*.5,(y0+y1)*.5
    a,b = max(2,round((x1-x0)*.18)),max(2,round((y1-y0)*.18))
    crop = depth[max(0,int(y)-b):int(y)+b+1, max(0,int(x)-a):int(x)+a+1]
    values = crop[(crop>200) & (crop<6000)]
    if len(values) < max(6,crop.size*.25):
        return None
    z = np.median(values)
    if np.median(np.abs(values-z)) > max(65, z*.06):
        return None
    z /= camera["png_depth_scale"]
    pos = np.asarray(row["pose_4x4"]) @ [(x-camera["cx"])*z/camera["fx"],
                                       (y-camera["cy"])*z/camera["fy"],z,1]
    return pos[:3].round(4).tolist()


def candidates(results, rows, camera, root):
    if [r["timestamp"] for r in results["images"]] != [r["timestamp"] for r in rows]:
        raise ValueError("SAHI 图片与批次时间不一致")
    groups = []
    for row, image in zip(rows, results["images"]):
        depth = None
        for hit in image["hits"]:
            label = hit["label"]
            x0,y0,x1,y1 = hit["box"]
            if (label not in NAMES or (x1-x0)*(y1-y0) > .18*camera["W"]*camera["H"]):
                continue
            if depth is None:
                with Image.open(root / "depth" / Path(row["depth_path"]).name) as src:
                    depth = np.array(src)
                if depth.shape != (camera["H"],camera["W"]):
                    raise ValueError("深度图尺寸与内参不符")
            point = project(depth, row, camera, hit["box"])
            if point is None and hit["score"] < .45:
                continue
            # Cluster neighbouring views only. Two detections in the same frame remain distinct.
            nearest, best = None, .16
            if point:
                for group in groups:
                    if (group["label"] != label or not group["xyz"] or group["session"] != row.get("session",0)
                            or row["frame_id"] in group["_frames"]):
                        continue
                    distance = sum((a-b)**2 for a,b in zip(point,group["xyz"]))**.5
                    if distance < best:
                        nearest, best = group, distance
            if nearest is None:
                nearest = dict(id=f"S{len(groups)+1}", name=NAMES[label], label=label, xyz=point,
                               session=row.get("session",0), evidence=[], _frames=set(), score=0)
                groups.append(nearest)
            nearest["_frames"].add(row["frame_id"])
            nearest["evidence"].append(evidence(row,hit["box"],hit["score"]))
            if hit["score"] > nearest["score"]:
                nearest.update(score=hit["score"], xyz=point)
    for group in groups:
        group.pop("_frames")
        group["evidence"].sort(key=lambda e:-e["score"])
    return sorted(groups, key=lambda g: (-g["score"],-len(g["evidence"])))


def graph_items(graph, rows, root, prefix=""):
    lookup = {r["timestamp"].hex():r for r in rows}
    checksums = {}
    out = []
    for key, obj in graph["objects"].items():
        geometry = obj.get("geometry",{})
        point = geometry.get("center_world") or obj.get("floor_xy")
        if not point or not np.isfinite(point).all():
            continue
        images = {}
        for obs in geometry.get("sensor_observations",[]):
            row = lookup.get(obs.get("source_id","").removeprefix("source:"))
            box = obs.get("bbox_xyxy")
            if not row or not box or len(box)!=4 or obs.get("provenance")!="detection":
                continue
            frame = row["frame_id"]
            if frame not in checksums:
                with Image.open(root/"rgb"/Path(row["rgb_path"]).name) as im:
                    checksums[frame]=hashlib.sha256(im.convert("RGB").tobytes()).hexdigest()
            if checksums[frame] != obs.get("rgb_sha256"):
                # JPEG decoders may round pixels differently. Keep exact pixel proof.
                if (frame,"cv") not in checksums:
                    checksums[frame,"cv"] = ""
                    try:
                        import cv2
                    except ImportError:
                        pass
                    else:
                        path = root/"rgb"/Path(row["rgb_path"]).name
                        bgr = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
                        if bgr is not None:
                            checksums[frame,"cv"] = hashlib.sha256(bgr[:,:,::-1].tobytes()).hexdigest()
                if not checksums[frame,"cv"] or checksums[frame,"cv"] != obs.get("rgb_sha256"):
                    continue
            images[frame]=evidence(row,box)
        label = obj.get("category","")
        name = object_display_name(obj)
        if not re.search("[一-龥]",name):
            name = MORE.get(label.lower(),NAMES.get(label.lower(),name))
        out.append(dict(id=prefix+str(key),name=name,label=label,xyz=point,session=rows[0].get("session",0),
                        evidence=list(images.values())))
    return out


def build_scene(batch):
    output = batch/"boxfusion"
    graph = read(output/"zmq_scene_graph.json")
    receipt = read(output/"DONE.json")
    with ZipFile(output/"input.zip") as z:
        rows = [json.loads(s) for s in z.read("metadata.jsonl").splitlines()]
        info = json.loads(z.read("workbench_input.json"))
    if (not rows or graph.get("workbench_batch_id") != batch.name or receipt["frame_count"] != len(rows)
            or info["batch_id"] != batch.name or info["coordinate_frame_id"] != graph.get("coordinate_frame_id")
            or any(row["coordinate_frame_id"] != info["coordinate_frame_id"] for row in rows)):
        raise ValueError("地图和位姿来源不一致")
    root = batch/"received_frames"
    grid = read(batch/"manifest.json")["occupancy_grid"]
    hits = read(output/"sahi.json") if (output/"sahi.json").is_file() else None
    data = dict(title=batch.name, plan=dict(origin_x=grid["origin"][0],origin_y=grid["origin"][1],
                resolution=grid["resolution"]), frames=len(rows), coordinate=info["coordinate_frame_id"],
                objects=graph_items(graph,rows,root,"#"),
                candidates=candidates(hits, rows, info["camera"], root) if hits else [],
                rescanned=bool(hits), pictures=[Path(r["rgb_path"]).name for r in rows])
    save(output/"scene.json",data)
    return len(data["candidates"])


def tour_root(mapping):
    """Only offer a packaged tour for the exact atlas it was calibrated against."""
    home = mapping.root.parent
    folder = home / "tour289"
    try:
        if not (folder / "index.html").is_file():
            return None
        expected = (folder / "atlas.sha256").read_text(encoding="ascii").strip()
        if expected == hashlib.sha256((home / "atlas" / "scene.json").read_bytes()).hexdigest():
            return folder
    except (OSError, UnicodeError):
        pass
    return None


def tour_resource(mapping, path):
    folder = tour_root(mapping)
    if folder is None:
        raise FileNotFoundError
    if path == "/mapping-tour":
        name, mime = "index.html", "text/html; charset=utf-8"
    else:
        match = re.fullmatch(r"/api/mapping/tour/([td][0-9]{4}[ab]\.bin)", path)
        if match is None:
            raise FileNotFoundError
        name, mime = match[1], "application/octet-stream"
    file = folder / name
    if file.is_symlink() or not file.is_file():
        raise FileNotFoundError
    return file.read_bytes(), mime


def product(mapping, key):
    atlas = mapping.root.parent/"atlas"
    if key == "list":
        choices = []
        if (atlas/"scene.json").is_file():
            choices.append(dict(id="combined",title="室外 + 室内"))
            if hasattr(mapping, "life"):
                choices[-1]["version"] = mapping.life.store.head()
            if tour_root(mapping) is not None:
                choices[-1]["tour"] = True
        for file in sorted(mapping.root.glob("*/boxfusion/scene.json"),reverse=True):
            name = file.parents[1].name
            if BATCH_ID.fullmatch(name) and file.resolve().is_relative_to(mapping.root.resolve()):
                if read(file.parent/"job.json")["status"] == "completed":
                    choices.append(dict(id=name,title=mapping.archives.title(name) or name))
        return json.dumps(choices,ensure_ascii=False).encode(),"application/json; charset=utf-8"
    name, _, part = key.partition("/")
    combined = name == "combined"
    base = atlas if combined else mapping.archives.folder(name)/"boxfusion"
    if not combined and read(base/"job.json")["status"] != "completed":
        raise FileNotFoundError
    if combined and hasattr(mapping, "life") and part != "cloud":
        store = mapping.life.store
        return mapping.life.get(store.head() + "/" + part)
    if part == "cloud" and combined:
        data = (base/"cloud.bin").read_bytes()
        model = read(base/"scene.json")["model"]
        if len(data)!=model["vertices"]*9 or hashlib.sha256(data).hexdigest()!=model["sha256"]:
            raise ValueError("点云与当前地图版本不符")
        return data, "application/octet-stream"
    if part == "map.png" and combined:
        return (base/"finished.png").read_bytes(), "image/png"
    if part in ("map.png","raw.png"):
        if combined:
            raw = (base/"map.png").read_bytes()
            resolution = read(base/"scene.json")["plan"]["resolution"]
        else:
            grid, _, raw = mapping.archives.snapshot(name)
            resolution = grid["resolution"]
        return (raw if part=="raw.png" else finished(raw,resolution)), "image/png"
    if part=="scene":
        return (base/"scene.json").read_bytes(),"application/json; charset=utf-8"
    m = re.fullmatch(r"(rgb|depth_preview)/(\d{1,7})\.jpg",part)
    if not m or (m[1]=="depth_preview" and not combined):
        raise FileNotFoundError
    filename = read(base/"scene.json")["pictures"][int(m[2])]
    if not re.fullmatch(r"\d+\.\d+\.jpg",filename):
        raise FileNotFoundError
    folder = (atlas if combined else base.parent/"received_frames")/m[1]
    path = (folder/filename).resolve()
    if path.parent != folder.resolve():
        raise FileNotFoundError
    return path.read_bytes(),"image/jpeg"


def archive_display(mapping,batch):
    grid,_,raw=mapping.archives.snapshot(batch)
    atlas=mapping.root.parent/"atlas"
    if (atlas/"finished.png").is_file() and (atlas/"scene.json").is_file():
        plan=read(atlas/"scene.json")["plan"]
        if hashlib.sha256(raw).hexdigest()==plan.get("revision"):
            return (atlas/"finished.png").read_bytes()
    return finished(raw,grid["resolution"])
