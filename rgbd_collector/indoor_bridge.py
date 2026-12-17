"""Read-only adapter for the co-located indoor viewer. Never use these poses for motion."""
import base64
import hashlib
import json
import math
import re
import threading
import time
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

import numpy as np


class _LocalOnly(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        raise ValueError("禁止重定向")


def _read(path, limit, body=None):
    # Only paths constructed below can reach this origin. No browser headers, proxy or redirects.
    request = Request("http://127.0.0.1:18147/" + path)
    if body is not None:
        request.data = json.dumps(body, allow_nan=False).encode()
        request.add_header("Content-Type", "application/json")
        request.add_header("X-Indoor", "1")
    with build_opener(ProxyHandler({}), _LocalOnly()).open(request, timeout=6) as r:
        data = r.read(limit + 1)
    if not data or len(data) > limit:
        raise ValueError("室内模型数据大小异常")
    return data


def _extract(html, name):
    match = re.search(r"\b" + name + r"\s*=\s*\{", html)
    if not match:
        raise ValueError("无法读取室内模型索引")
    return json.JSONDecoder().raw_decode(html[match.end()-1:])[0]


def _item(o, dates):
    evidence = []
    for e in o["evidence"]:
        frame = e["frame"]
        box = e.get("box")
        if frame in dates and isinstance(box, list) and len(box) == 4:
            evidence.append(dict(frame=frame, date=dates[frame], box=box))
    return dict(id=o["id"], name=o["name"], label=o.get("label"), phrase=o.get("phrase"),
                xyz=o.get("xyz"), span=o.get("span"), evidence=evidence)


def _decode(raw):
    html = raw.decode("utf-8")
    db, data = _extract(html, "DB"), _extract(html, "DATA")
    model, plan = db["model"], data["plan"]
    if model["coordinate"] != plan["coordinate"]:
        raise ValueError("模型坐标系与平面图不一致")
    if not 0 < plan["width"] * plan["height"] <= 4_000_000 or len(
            base64.b64decode(plan["cells"], validate=True)) != plan["width"] * plan["height"]:
        raise ValueError("室内平面图无效")
    dates = {f["frame"]: f["date"] for f in db["frames"]}
    examples = {q: [_item(o, dates) for o in v["items"]] for q, v in data.get("examples", {}).items()}
    recent = dict(title=db["batch"], plan={k: plan[k] for k in ("top","left","cell","width","height","cells")},
                  objects=[_item(o, dates) for o in db["objects"]], frames=len(dates), examples=examples,
                  model={k: model[k] for k in ("vertices","origin","axes","spacing_m","coordinate")})
    h = data["hall"]
    obs = h["obs"]
    hall_dates = {v["f"]: v["date"] for v in obs.values()}
    objects = []
    for o in h["obj"].values():
        key = str(o["i"])
        evidence = [dict(frame=i, box=obs[str(i)]["boxes"][key]) for i in o["fs"]
                    if str(i) in obs and key in obs[str(i)]["boxes"]]
        objects.append(_item(dict(id="#"+key, name=o["n"], label=o["c"], phrase=o["en"],
                                  xyz=o["xy"], span=o["size"], evidence=evidence), hall_dates))
    hall = dict(title="走廊地图 · v" + str(h["rev"]), plan=h["cal"], frames=len(obs), objects=objects)
    image = base64.b64decode(h["map"], validate=True)
    if not image.startswith(b"\x89PNG"):
        raise ValueError("走廊底图无效")
    revision = hashlib.sha256(raw).hexdigest()[:20]
    payload = json.dumps(dict(revision=revision, recent=recent, hall=hall),
                         ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
    return dict(index=payload, revision=revision, hall=image, frames={"rgb":dates, "hall":hall_dates},
                source=model["source_sha256"], count=model["vertices"], batch=db["batch"],
                coordinate=model["coordinate"], photos=[(f["frame"], f.get("rgb"), f.get("hash")) for f in db["frames"]])


class IndoorBridge:
    def __init__(self):
        self.lock = threading.Lock()
        self.cloud_lock = threading.Lock()
        self.since = 0
        self.cache = None
        self.cloud = (None, None)

    def _check(self, data):
        info = json.loads(_read("health", 8192))
        if not info["ready"] or info["source"] != data["source"] or info["mesh"] != data["count"]:
            raise ValueError("模型已更新")

    def _index(self):
        with self.lock:
            if self.cache is None or time.monotonic() - self.since > 30:
                raw = _read("", 16_000_000)
                if self.cache is None or hashlib.sha256(raw).hexdigest()[:20] != self.cache["revision"]:
                    self.cache = _decode(raw)
                self._check(self.cache)
                self.since = time.monotonic()
            return self.cache

    def search_source(self):
        data = self._index()
        self._check(data)
        return data

    def _cloud(self, data):
        with self.cloud_lock:
            if self.cloud[0] != data["revision"]:
                self._check(data)
                n = data["count"]
                if not 0 < n <= 8_000_000:
                    raise ValueError("模型过大")
                step = math.ceil(n / 230000)
                def sample(path, size):
                    raw = _read("mesh/" + path + ".bin", n * size)
                    if len(raw) != n * size:
                        raise ValueError("点云不完整")
                    return np.frombuffer(raw, dtype=np.uint8).reshape(n, size)[::step].tobytes()
                compact = sample("pos", 6) + sample("rgb", 3)
                self._check(data)
                self.cloud = (data["revision"], compact)
            return self.cloud[1]

    def read(self, key):
        if key == "index":
            return self._index()["index"], "application/json; charset=utf-8"
        match = re.fullmatch(r"([a-f0-9]{20})/(hall\.png|cloud|(?:rgb|hall)/[0-9]{1,7}\.jpg)", key)
        if not match:
            raise FileNotFoundError
        data = self._index()
        if match[1] != data["revision"]:
            raise ValueError("请刷新模型")
        if match[2] == "hall.png":
            return data["hall"], "image/png"
        if match[2] == "cloud":
            return self._cloud(data), "application/octet-stream"
        group, filename = match[2].split("/")
        if int(filename[:-4]) not in data["frames"][group]:
            raise FileNotFoundError
        photo = _read("media/" + match[2], 8_000_000)
        if not photo.startswith(b"\xff\xd8"):
            raise ValueError("照片格式错误")
        return photo, "image/jpeg"


viewer = IndoorBridge()
