"""Bridge the registered atlas to the GPU search worker, with legacy indoor support."""
from datetime import datetime, timedelta, timezone
from pathlib import Path
from http.client import HTTPConnection
from hashlib import sha256
import json
import math
import os
import re
import secrets
import threading
from urllib.error import HTTPError

import numpy as np
from jaka_robot.retrieval.indoor_bridge import _read, viewer


def _call(path, body=None):
    try:
        return json.loads(_read("api/" + path, 12_000_000, body))
    except HTTPError as exc:
        if exc.code == 404:
            raise ValueError("检索任务已过期，请重新搜索") from exc
        if exc.code in (400, 409):
            detail = json.loads(exc.read(4096))
            raise ValueError(str(detail.get("error", "检索请求被拒绝"))[:180]) from exc
        raise


GPU_TOKEN = Path.home()/".config"/"jaka-atlas-gpu.token"


def _gpu_host():
    return os.environ.get("ATLAS_GPU", "").strip()


def _gpu_call(operation, data):
    # Direct tailnet connection only. Do not honour system HTTP proxies or redirects.
    host = _gpu_host()
    if not host:
        raise ValueError("请在树莓派配置 ATLAS_GPU 检索服务器地址")
    client = HTTPConnection(host, 18476, timeout=8)
    try:
        secret = GPU_TOKEN.read_text(encoding="ascii").strip()
        if not re.fullmatch("[0-9a-f]{64}",secret):
            raise ValueError("GPU 检索配置无效")
        client.request("POST", "/"+operation, json.dumps(data,ensure_ascii=False).encode(),
                       {"Content-Type":"application/json","Authorization":"Bearer "+secret})
        response=client.getresponse()
        payload=json.loads(response.read(12_000_000))
        if response.status==409:
            raise ValueError(str(payload.get("error","检索请求被拒绝"))[:160])
        if response.status!=200:
            raise OSError("GPU service unavailable")
        return payload
    finally:
        client.close()


def _gpu_context(folder,revision,scope,store=None):
    raw=(folder/"scene.json").read_bytes()
    scene=json.loads(raw)
    recipe=None
    if store:
        doc=store.release(store.head())
        if doc["index"]:
            from jaka_robot.mapping.lifemap.common import encode,sha as key_hash
            recipe=key_hash(encode(doc["index"]))
            if not (store.root/"synced"/doc["version"]).exists():
                raise ValueError("增量检索索引正在同步，请稍后再试")
    sessions=scene["sessions"]
    allowed={"all":(0,1),"inside":(1,),"outside":(0,)}
    expected=recipe or ".".join(s["sha256"] for s in sessions)
    if scope not in allowed or revision!=expected:
        raise ValueError("检索范围或地图版本已变更，请刷新")
    if len(scene["pictures"])!=sum(s["frames"] for s in sessions):
        raise ValueError("地图照片数量不匹配")
    sha=sha256(raw)
    captures={}
    areas=[s.get("area",i) for i,s in enumerate(sessions) for _ in range(s["frames"])]
    for i,name in enumerate(scene["pictures"]):
        if not re.fullmatch(r"\d+\.\d+\.jpg",name):
            raise ValueError("原图名称无效")
        sha.update(sha256((folder/"rgb"/name).read_bytes()).digest())
        session=areas[i]
        if session in allowed[scope]:
            stamp=datetime.fromtimestamp(float(name[:-4]),timezone(timedelta(hours=8)))
            captures[i]=dict(frame=i,session=session,date=stamp.strftime("%Y-%m-%d %H:%M:%S"))
    source=sha.hexdigest()
    if recipe:
        source=sha256((source+recipe).encode()).hexdigest()
        i=len(areas)
        for entry in doc["index"]:
            for row in json.loads((store.directory(entry["id"])/"aligned.json").read_bytes())["rows"]:
                if entry["area"] in allowed[scope]:
                    stamp=datetime.fromtimestamp(row["timestamp"],timezone(timedelta(hours=8)))
                    captures[i]=dict(frame=i,session=entry["area"],date=stamp.strftime("%Y-%m-%d %H:%M:%S"))
                i+=1
    return source,sha256(raw).digest(),captures


def _context(folder, revision):
    payload = (folder/"scene.json").read_bytes()
    scene = json.loads(payload)
    indoor = scene["sessions"][1]
    data = viewer.search_source()
    captures = indoor["captures"]
    photos = data["photos"]
    if (revision != indoor["sha256"] or data["batch"] != indoor["batch_id"]
            or data["coordinate"] != indoor["coordinate"]
            or not len(photos) == indoor["frames"] == len(captures) or not captures):
        raise ValueError("18147 的室内批次与当前地图不匹配，请刷新地图")
    transform = np.asarray(scene["registration"]["local_to_chassis"], dtype=float)
    if (transform.shape != (4, 4) or not np.isfinite(transform).all()
            or not np.allclose(transform[3], [0, 0, 0, 1])
            or not np.allclose(transform[:3,:3].T @ transform[:3,:3], np.eye(3), atol=.001)
            or np.linalg.det(transform[:3,:3]) < .999):
        raise ValueError("缺少有效的室内到全图坐标变换")
    for i, (local, name, digest) in enumerate(photos):
        frame = captures[i]["frame"]
        if (local != i or frame != scene["sessions"][0]["frames"] + i
                or scene["pictures"][frame] != name or not re.fullmatch(r"\d+\.\d+\.jpg", name)
                or sha256((folder/"rgb"/name).read_bytes()).hexdigest() != digest):
            raise ValueError("室内原图与检索源不一致，已阻止错误关联")
    return data["source"], sha256(payload).digest(), captures, transform


def _ranked(items, captures, transform):
    rows = []
    for item in items:
        point = item.get("xyz")
        if point is not None:
            xyz = np.asarray(point, dtype=float)
            if xyz.shape != (3,) or not np.isfinite(xyz).all():
                raise ValueError("无效的候选坐标")
            point = (transform[:3,:3] @ xyz + transform[:3,3]).tolist()
        evidence = []
        for e in item["evidence"]:
            i = e["frame"]
            if type(i) is not int or (isinstance(captures,dict) and
                    (i not in captures or item.get("session")!=captures[i]["session"])) or (
                    not isinstance(captures,dict) and not 0 <= i < len(captures)):
                raise ValueError("候选来自其他批次")
            # Keep the displayed box and its detection score from the same source.
            best = max(e.get("sources") or [e], key=lambda b: b["score"])
            score, box = best["score"], best["box"]
            if not (0 <= score <= 1 and len(box) == 4 and all(map(math.isfinite, box))
                    and box[0] < box[2] and box[1] < box[3]):
                raise ValueError("无效的检测结果")
            evidence.append(dict(frame=captures[i]["frame"], date=captures[i]["date"], score=score,
                                 mode=best["mode"], box=box, whole=e.get("whole"), slice=e.get("slice")))
        if evidence:
            evidence.sort(key=lambda e: -e["score"])
            rows.append(dict(id=item["id"], name=item["name"], session=item.get("session",1), xyz=point,
                             score=evidence[0]["score"], evidence=evidence))
    return sorted(rows, key=lambda o: -o["score"])


class AtlasSearch:
    """Only the initiating client receives a handle that can cancel a job."""
    def __init__(self):
        self.lock = threading.Lock()
        self.job = None

    def request(self, mapping, operation, params):
        store=getattr(getattr(mapping,"life",None),"store",None)
        folder = store.base if store else mapping.root.parent/"atlas"
        with self.lock:
            if operation == "start":
                query, threshold = params.get("query"), params.get("threshold", .5)
                if not isinstance(query, str) or not 0 < len(query.strip()) <= 56:
                    raise ValueError("请输入 1 至 56 个字符的物品名称")
                if threshold not in (.35, .5, .65, .75):
                    raise ValueError("请选择有效的置信度阈值")
                gpu = "scope" in params or GPU_TOKEN.is_file()
                if gpu:
                    scope=params.get("scope","all")
                    current=store.head() if store else None
                    source,digest,captures=_gpu_context(folder,params.get("revision"),scope,store)
                    transform=np.eye(4)  # Both sessions are already in chassis SLAM coordinates.
                    payload=dict(scope=scope,query=query.strip(),threshold=threshold,source=source)
                    if store and store.release(current)["index"]:
                        payload["index"]=params["revision"]
                    result=_gpu_call("start",payload)
                else:
                    source, digest, captures, transform = _context(folder, params.get("revision"))
                    if _call("current").get("id"):
                        raise ValueError("18147 正在检索，请等待当前任务完成")
                    result = _call("search", dict(query=query.strip(), threshold=threshold, source=source))
                uid = result["id"]
                if not re.fullmatch("[a-f0-9]{32}", uid):
                    raise ValueError("检索服务返回无效任务")
                handle = secrets.token_hex(16)
                self.job = (handle, uid, digest, captures, transform, gpu, source)
                self.version = current if gpu else None
            else:
                if not self.job or self.job[0] != params.get("handle"):
                    raise ValueError("任务已结束或被替换，请重新检索")
                handle, uid, digest, captures, transform, gpu, source = self.job
                if operation == "stop":
                    if gpu:
                        return {"state":_gpu_call("stop",dict(id=uid))["state"]}
                    return _call("stop/" + uid, {})
                if operation != "status":
                    raise ValueError("无效的检索操作")
                if gpu and store and store.head()!=self.version:
                    raise ValueError("地图版本已切换，请重新检索")
                result = _gpu_call("status",dict(id=uid)) if gpu else _call("status/" + uid)
            if gpu and (result.get("source")!=source or result.get("engine")!="gpu"):
                raise ValueError("GPU 检索源不匹配")
            if result["id"] != uid or result["total"] != len(captures):
                raise ValueError("检索任务或照片数量不匹配")
            reply = {k: result[k] for k in ("state", "done", "total", "cached", "engine", "phrase",
                     "tiles", "scope", "seconds", "peakMiB", "hitFrames", "sliceOnly", "threshold", "error") if k in result}
            reply["handle"] = handle
            if result["state"] == "done":
                if (result["done"] != len(captures) or result["tiles"] <= 0
                        or (gpu and result["tiles"]!=6*len(captures))
                        or sha256((folder/"scene.json").read_bytes()).digest() != digest):
                    raise ValueError("重搜不完整或地图已更换，请刷新后再试")
                reply["items"] = _ranked(result["items"], captures, transform)
            return reply


search = AtlasSearch()
