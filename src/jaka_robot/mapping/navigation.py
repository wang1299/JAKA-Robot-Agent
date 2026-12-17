"""Publish sealed maps and operate the chassis in the published map's coordinates."""

from hashlib import sha256
from io import BytesIO
import json
import math
import os
from pathlib import Path
import re
import secrets
import tarfile
import threading
import tempfile
import time
from urllib.parse import quote, urlencode
from urllib.request import Request

from PIL import Image

from jaka_robot.mapping.archive import atomic_write
from jaka_robot.mapping.rgbd.session import IDLE
from jaka_robot.mapping.chassis import STOPPED_MOVES, WorkspaceControl


def map_package(name, floor, geometry, image):
    x, y = geometry["origin"]
    now = int(time.time())
    yaml = (
        f"create_time: {now}\ncreator: JAKA_Workbench\nfree_thresh: 0.196\nimage: map.png\n"
        f"map_type: v2\nmodify_time: {now}\nnegate: 0\noccupied_thresh: 0.65\n"
        f"origin: [{x}, {y}, 0.0]\nresolution: {geometry['resolution']}\n"
    ).encode("ascii")
    with BytesIO() as output:
        with tarfile.open(mode="w:gz", fileobj=output) as archive:
            for filename, contents in (("map.png", image), ("map.yaml", yaml)):
                entry = tarfile.TarInfo(f"maps/{name}/{floor}/{filename}")
                entry.size, entry.mtime = len(contents), now
                archive.addfile(entry, BytesIO(contents))
        return output.getvalue()


class MapNavigation:
    def __init__(self, workspace, controller, driver):
        self.workspace = workspace
        self.archive = workspace.archives
        self.controller = controller
        self.driver = driver
        self.lock = threading.RLock()
        self.localized = None
        self.localization = None
        self.goal = None
        self._map_status = (0., {})

    def current_summary(self):
        checked, current = self._map_status
        now = time.monotonic()
        if now - checked > 1.5:
            try:
                reply = self.driver.query("/api/map/get_current_map", timeout=.7) or {}
                current = {key: reply.get(key) for key in ("map_name", "floor")}
            except (OSError, ValueError, RuntimeError):
                current = {}
            self._map_status = (now, current)
        return current

    def _unoccupied(self):
        control = self.controller.status_snapshot()
        if not control.get("online") or control.get("active"):
            raise RuntimeError("请结束自由移动并确认底盘在线")
        self.driver.check_exclusive_control()
        status = self.driver.robot_status()
        WorkspaceControl.check_safety(status)
        return status

    def require_idle(self):
        status = self._unoccupied()
        if (status.get("running_status") not in IDLE or status.get("move_status") not in STOPPED_MOVES
                or (self.goal and time.monotonic() - self.goal["sent"] < 3)):
            raise RuntimeError("底盘还有移动任务，请结束后再操作")
        self.goal = None
        return status

    def _sealed_only(self):
        if self.workspace.state()["status"] in ("starting", "recording", "stopping"):
            raise RuntimeError("请先结束并封存建图采集")

    def _publication_path(self, batch):
        return self.archive.folder(batch) / "map_publication.json"

    def _publication(self, batch):
        try:
            return json.loads(self._publication_path(batch).read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None

    def details(self, batch):
        result = self.archive.describe(batch)
        result["publication"] = self._publication(batch)
        result["localized"] = bool(self._localized_for(batch, result["revision"], result["publication"]))
        result["localization"] = self.localization if result["localized"] else None
        goal = self.goal
        result["navigation"] = ({"status": "issued", "target": goal["target"],
                                 "previous_status": goal["previous_status"]}
                                if goal and goal["batch"] == batch else None)
        return result

    def _localized_for(self, batch, revision, published):
        return published and self.localized == (batch, revision, published["map_name"], published["floor"])

    def ros_message(self, message, expected_id=None):
        try:
            from websocket import create_connection, WebSocketException
        except ImportError as exc:
            raise RuntimeError("缺少 ROS Bridge 通信依赖") from exc
        ws = None
        try:
            ws = create_connection(self.workspace.bridge_url, timeout=4)
            if message["op"] == "publish":
                topic = message["topic"]
                kind = {"/initialpose": "geometry_msgs/PoseWithCovarianceStamped", "/soft_stop": "std_msgs/Bool"}[topic]
                ws.send(json.dumps({"op": "advertise", "topic": topic, "type": kind}))
                if topic == "/initialpose":
                    # A connected rosbridge socket alone is not a localization subscriber.
                    ws.send(json.dumps({"op":"call_service","id":"check_initialpose",
                                        "service":"/rosapi/subscribers","args":{"topic":topic}}))
                    answer=json.loads(ws.recv())
                    listeners=(answer.get("values") or {}).get("subscribers") or []
                    if (answer.get("id")!="check_initialpose" or not answer.get("result")
                            or not any("amcl" in name or "localization" in name for name in listeners)):
                        raise RuntimeError("未确认底盘定位节点订阅，未发送校正")
                    time.sleep(.45)
                else:
                    time.sleep(.20)
            ws.send(json.dumps(message))
            if expected_id is None:
                time.sleep(.5 if message.get("topic")=="/initialpose" else .25)
                return
            deadline = time.monotonic() + 8
            while time.monotonic() < deadline:
                ws.settimeout(max(.1, deadline - time.monotonic()))
                packet = json.loads(ws.recv())
                if packet.get("id") == expected_id:
                    result = packet.get("values") or {}
                    if packet.get("result") is not True or result.get("success") is not True:
                        raise RuntimeError("底盘拒绝了该操作")
                    return result
            raise TimeoutError("底盘操作未返回回执")
        except (OSError, ValueError, WebSocketException) as exc:
            raise RuntimeError("无法确认底盘 ROS 操作") from exc
        finally:
            if ws is not None:
                ws.shutdown()

    def _same_map(self, current, publication, geometry):
        info = current.get("info") or {}
        if current.get("map_name") != publication["map_name"] or str(current.get("floor")) != str(publication["floor"]):
            return False
        try:
            return (int(info["width"]) == geometry["width"] and int(info["height"]) == geometry["height"]
                    and math.isclose(float(info["resolution"]), geometry["resolution"], abs_tol=1e-5)
                    and math.isclose(float(info["origin_x"]), geometry["origin"][0], abs_tol=.01)
                    and math.isclose(float(info["origin_y"]), geometry["origin"][1], abs_tol=.01))
        except (KeyError, ValueError, TypeError):
            return False

    def _wait_for_map(self, publication, geometry):
        for _ in range(12):
            try:
                current = self.driver.query("/api/map/get_current_map", timeout=1.2) or {}
                if self._same_map(current, publication, geometry):
                    return
            except (OSError, RuntimeError, ValueError):
                pass
            time.sleep(.25)
        raise RuntimeError("未确认底盘已启用同一地图及坐标参数")

    def _switch_map(self, name, floor):
        self._map_status = (0., {})
        code = secrets.token_hex(8)
        self.ros_message({"op": "call_service", "id": code, "service": "/water_map_manager/map_service",
                          "args": {"cmd": "set_current_map", "message": f"{name},{floor}"}}, code)

    def soft_stop(self, active):
        if type(active) is not bool:
            raise ValueError("软急停状态无效")
        with self.lock:
            status = self.driver.robot_status()
            if type(status.get("soft_estop_state")) is not bool:
                raise RuntimeError("底盘未报告软急停状态")
            if status["soft_estop_state"] is active:
                return {"active": active}
            if not active:
                control = self.controller.status_snapshot()
                self.driver.check_exclusive_control()
                if (not control.get("online") or control.get("active") or status.get("hard_estop_state") is not False
                        or status.get("running_status") not in IDLE or status.get("move_status") not in STOPPED_MOVES):
                    raise RuntimeError("请确认机器已停稳、硬急停已解除且遥控已结束")
            self.ros_message({"op": "publish", "topic": "/soft_stop", "msg": {"data": active}})
            for _ in range(8):
                time.sleep(.22)
                if self.driver.robot_status().get("soft_estop_state") is active:
                    return {"active": active}
            raise RuntimeError("未收到软急停状态回执，请查看底盘状态")

    def switch_existing(self, settings):
        with self.lock:
            self._sealed_only()
            name, floor = settings.get("name"), settings.get("floor")
            maps = self.driver.query("/api/map/list") or {}
            if not isinstance(name, str) or name not in maps or type(floor) is not int or floor not in maps[name] or "," in name:
                raise ValueError("请选择底盘目录中的地图和楼层")
            self.require_idle()
            self.localized = None
            self._switch_map(name, floor)
            for _ in range(12):
                current = self.driver.query("/api/map/get_current_map", timeout=1.2) or {}
                if current.get("map_name") == name and str(current.get("floor")) == str(floor):
                    return {"map_name": name, "floor": floor}
                time.sleep(.3)
            raise RuntimeError("未收到当前地图和楼层的切换确认")

    def snapshot(self):
        """Return a verified read-only map, without creating an archive or changing the controller."""
        with self.lock:
            current = self.driver.query("/api/map/get_current_map", timeout=2) or {}
            name, floor, info = current.get("map_name"), current.get("floor"), current.get("info") or {}
            if (not isinstance(name, str) or name in ("", ".", "..") or any(ch in name for ch in "/\\")
                    or type(floor) is not int):
                raise ValueError("底盘当前地图或楼层无效")
            geometry = {"width": int(info["width"]), "height": int(info["height"]),
                        "resolution": float(info["resolution"]),
                        "origin": [float(info["origin_x"]), float(info["origin_y"])],
                        "frame": "slam_map", "image": "map.png", "metadata": "map.yaml"}
            if not (geometry["width"] > 0 and geometry["height"] > 0
                    and 1 <= geometry["width"] * geometry["height"] <= 40_000_000
                    and 0 < geometry["resolution"] <= 1 and all(map(math.isfinite, geometry["origin"]))):
                raise ValueError("底盘地图的坐标参数无效")
            request = Request(f"{self.driver.base}/maps/{quote(name, safe='')}/{floor}/map.png")
            with self.driver.opener.open(request, timeout=8) as response:
                image = response.read(16 * 1024**2 + 1)
            if len(image) > 16 * 1024**2:
                raise ValueError("底盘地图文件过大")
            with Image.open(BytesIO(image)) as raster:
                if raster.format != "PNG" or raster.size != (geometry["width"], geometry["height"]):
                    raise ValueError("底盘地图图片尺寸与坐标参数不一致")
                raster.load()
            publication = {"map_name": name, "floor": floor}
            if not self._same_map(self.driver.query("/api/map/get_current_map", timeout=2) or {}, publication, geometry):
                raise RuntimeError("读图期间底盘地图已切换，请重试")
            publication["revision"] = sha256(image).hexdigest()
            return publication, geometry, image

    def copy_current(self):
        """Archive the controller's current raster with its verified coordinate frame."""
        with self.lock, self.archive.lock:
            self._sealed_only()
            publication, geometry, image = self.snapshot()
            batch = time.strftime("%Y%m%d-%H%M%S", time.gmtime()) + "-" + secrets.token_hex(3)
            root = self.archive.root
            root.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(prefix=".map-copy-", dir=root) as work:
                staged = Path(work) / batch
                staged.mkdir()
                (staged / "map.png").write_bytes(image)
                x, y = geometry["origin"]
                (staged / "map.yaml").write_text(f"image: map.png\nresolution: {geometry['resolution']}\n"
                    f"origin: [{x}, {y}, 0.0]\nnegate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.196\n", encoding="utf-8")
                (staged / "map_publication.json").write_text(json.dumps(publication), encoding="utf-8")
                (staged / "manifest.json").write_text(json.dumps({"id": batch, "status": "sealed",
                    "finished": time.time(), "imported_from_chassis": True, "occupancy_grid": geometry}), encoding="utf-8")
                os.rename(staged, root / batch)
            return self.details(batch)

    def publish_annotation(self, batch, entry, *, remove):
        with self.lock:
            self._sealed_only()
            geometry, revision, _ = self.archive.snapshot(batch)
            published = self._publication(batch)
            if not published or (not remove and published["revision"] != revision):
                raise ValueError("请先在底盘启用当前地图修订")
            self.require_idle()
            current = self.driver.query("/api/map/get_current_map") or {}
            if not self._same_map(current, published, geometry):
                raise RuntimeError("请切换到该标注对应的底盘地图和楼层")
            target = {"map_name": published["map_name"], "floor": published["floor"]}
            old = entry.get("native")
            if old and any(old.get(key) != value for key, value in target.items()):
                raise ValueError("该标注已发布到另一张地图，请先在原图撤回")
            name = "JAKA_" + entry["id"]
            kind, subtype = entry["kind"], entry["subtype"]
            if kind == "point":
                if subtype != "normal" and not remove:
                    raise ValueError("底盘发布目前支持普通点位，特殊点位可保存在工作台")
                x, y = entry["vertices"][0]
                if not remove:
                    self._map_and_pose(batch, {"revision": revision, "pose": [x, y, entry["yaw"]]})
                angle = entry["yaw"] / 2
                service = "/marker_manager/marker_action_service"
                command = "delete" if remove else "insertmarker"
                message = name if remove else json.dumps({"marker_name": name, "key": 0, "num": 0,
                    "floor": target["floor"], "properties": "", "avatar": "默认",
                    "pose": [x, y, 0., 0., 0., math.sin(angle), math.cos(angle)]}, ensure_ascii=False)
            else:
                if kind == "zone" and subtype != "slow" and not remove:
                    raise ValueError("底盘发布目前支持减速区，其他区域可保存在工作台")
                service = "/forbidden_manager/action_service"
                suffix = {"wall": "lines", "zone": "zones", "route": "routes"}[kind]
                command = ("delete_" if remove else "add_") + suffix
                types = {"wall": "forbidden", "zone": "slowdown_area", "route": subtype}
                properties = json.dumps({"speed_ratio": entry["ratio"]}) if kind == "zone" and not remove else ""
                payload = {"names": [name]} if remove else {"data": [{"name": name, "type": types[kind],
                    "floor": target["floor"], "points": [{"x": x, "y": y} for x, y in entry["vertices"]],
                    "comment": entry["name"] + (" · " + entry["note"] if entry["note"] else ""), "properties": properties}]}
                message = json.dumps(payload, ensure_ascii=False)
            code = secrets.token_hex(8)
            self.ros_message({"op": "call_service", "id": code, "service": service,
                              "args": {"cmd": command, "message": message}}, code)
            return None if remove else {**target, "name": name, "dirty": False}

    def activate(self, batch, settings):
        with self.lock:
            self._sealed_only()
            geometry, revision, image = self.archive.snapshot(batch)
            name, floor = settings.get("name"), settings.get("floor")
            if (not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_]{1,36}", name)
                    or type(floor) is not int or floor == 0 or not -99 <= floor <= 999):
                raise ValueError("请输入有效地图名及非零楼层")
            if settings.get("revision") != revision:
                raise ValueError("地图修订已变化，请重新核对后再启用")
            self.require_idle()
            baseline = self.driver.query("/api/map/get_current_map") or {}
            published = {"map_name": name, "floor": floor, "revision": revision}
            previous = self._publication(batch)
            maps = self.driver.query("/api/map/list") or {}
            if name in maps and previous != published:
                raise ValueError("同名底盘地图已存在，请使用新名称")
            if name not in maps:
                content = map_package(name, floor, geometry, image)
                request = Request(self.driver.base + "/map-build-api/uploadMapFileToRobot", data=content,
                                  headers={"Content-Type": "application/octet-stream",
                                           "Content-Disposition": f'attachment; filename="{name}.tgz"'})
                with self.driver.opener.open(request, timeout=12) as response:
                    reply = json.load(response)
                if reply.get("status") != "OK":
                    raise RuntimeError("底盘未确认导入地图包")
                atomic_write(self._publication_path(batch), json.dumps(published).encode("utf-8"))
            self.require_idle()
            self.localized = None
            try:
                self._switch_map(name, floor)
                self._wait_for_map(published, geometry)
            except RuntimeError:
                old_name, old_floor = baseline.get("map_name"), baseline.get("floor")
                current = self.driver.query("/api/map/get_current_map") or {}
                if old_name and old_floor and old_name != name and current.get("map_name") == name:
                    self.require_idle()
                    self._switch_map(old_name, old_floor)
                raise
            return self.details(batch)

    def _map_and_pose(self, batch, settings):
        geometry, revision, image = self.archive.snapshot(batch)
        published = self._publication(batch)
        if settings.get("revision") != revision or not published or published["revision"] != revision:
            raise ValueError("请先在底盘上启用当前地图修订")
        current = self.driver.query("/api/map/get_current_map") or {}
        if not self._same_map(current, published, geometry):
            raise RuntimeError("底盘正在使用其他地图或楼层")
        pose = settings.get("pose")
        if (not isinstance(pose, list) or len(pose) != 3 or
                any(type(n) not in (float, int) or not math.isfinite(n) for n in pose)):
            raise ValueError("请指定地图坐标和朝向")
        x, y, yaw = pose
        left, bottom = geometry["origin"]
        res = geometry["resolution"]
        if not (left <= x < left + geometry["width"] * res and bottom <= y < bottom + geometry["height"] * res):
            raise ValueError("所选坐标超出地图")
        col, row = math.floor((x-left)/res), geometry["height"] - 1 - math.floor((y-bottom)/res)
        with Image.open(BytesIO(image)) as raster:
            if raster.convert("L").getpixel((col, row)) < 250:
                raise ValueError("请选择地图上的空闲区域")
        return published, (x, y, math.remainder(yaw, math.tau))

    def localize(self, batch, settings):
        with self.lock:
            self._sealed_only()
            status = self.require_idle()
            published, (x, y, yaw) = self._map_and_pose(batch, settings)
            if str(status.get("current_floor")) != str(published["floor"]):
                raise RuntimeError("底盘楼层与地图楼层不一致")
            covariance = [0.] * 36
            covariance[0], covariance[7], covariance[35] = .25, .25, .0685
            message = {"header": {"frame_id": "map", "stamp": {"secs": 0, "nsecs": 0}},
                       "pose": {"pose": {"position": {"x": x, "y": y, "z": 0},
                                         "orientation": {"x": 0, "y": 0, "z": math.sin(yaw/2),
                                                         "w": math.cos(yaw/2)}},
                                "covariance": covariance}}
            def error(reading):
                p = reading.get("current_pose") or {}
                try:
                    values = [float(p[key]) for key in ("x","y","theta")]
                except (KeyError, TypeError, ValueError):
                    return None
                if not all(map(math.isfinite,values)):
                    return None
                return math.hypot(values[0]-x, values[1]-y), abs(math.degrees(math.remainder(values[2]-yaw,math.tau)))

            self.localized = self.localization = None
            before = error(status)
            if before is None:
                raise RuntimeError("无法读取校正前位姿，未发送校正")
            # Require improvement for small corrections too. A single normalized
            # limit permits a few cm of lateral noise when correcting only yaw.
            initial = max(before[0] / .20, before[1] / 10.)
            limit = min(1., max(.10, .60 * initial))
            self.ros_message({"op": "publish", "topic": "/initialpose", "msg": message})
            consecutive, last = 0, None
            for _ in range(24):
                time.sleep(.3)
                try:
                    reading = self.require_idle() if consecutive == 2 else self.driver.robot_status()
                except (RuntimeError,OSError):
                    if consecutive == 2:
                        raise
                    consecutive = 0
                    continue
                if (str(reading.get("current_floor"))!=str(published["floor"])
                        or reading.get("running_status") not in IDLE or reading.get("move_status") not in STOPPED_MOVES):
                    raise RuntimeError("校正期间底盘状态或楼层有变化，无法确认定位")
                last = error(reading)
                if not last:
                    consecutive = 0
                    continue
                distance, angle = last
                # A small requested change must not pass just because the *old* pose
                # was already inside the outer tolerance.
                near = max(distance / .20, angle / 10.) <= limit
                consecutive = consecutive+1 if near else 0
                if consecutive >= 3:
                    self._map_and_pose(batch,settings)
                    self.localized = (batch, published["revision"], published["map_name"], published["floor"])
                    self.localization = {"message": "原位姿已在目标附近，回读一致" if before[0]<=.02 and before[1]<=1 else "底盘连续三次回读一致",
                                         "distance": distance, "angle_deg": angle, "actual": reading["current_pose"]}
                    return self.details(batch)
            if last is None:
                raise RuntimeError("校正已发送，未获得有效位姿回读，请检查底盘定位")
            raise RuntimeError(f"未确认校正生效，底盘位置相差 {last[0]:.2f} m、朝向相差 {last[1]:.1f}°。请核对激光点和墙线")

    def navigate(self, batch, settings):
        with self.lock:
            self._sealed_only()
            status = self.require_idle()
            published, target = self._map_and_pose(batch, settings)
            if not self._localized_for(batch, published["revision"], published):
                raise ValueError("请在当前启用地图上先校正定位")
            if str(status.get("current_floor")) != str(published["floor"]):
                raise RuntimeError("底盘楼层与地图楼层不一致")
            location = ",".join(f"{value:.6f}" for value in target)
            self.goal = {"batch": batch, "target": target, "sent": time.monotonic(), "map": published,
                         "previous_status": status.get("move_status")}
            self.driver.query("/api/move?" + urlencode({"location": location}, safe=","), timeout=3)
            return self.details(batch)

    def cancel(self, batch, _settings):
        with self.lock:
            if not self.goal or self.goal["batch"] != batch:
                raise ValueError("该批次没有工作台发起的导航")
            self.driver.check_exclusive_control()
            current = self.driver.query("/api/map/get_current_map") or {}
            expected = self.goal["map"]
            if current.get("map_name") != expected["map_name"] or str(current.get("floor")) != str(expected["floor"]):
                raise RuntimeError("底盘地图已经切换，请查看当前导航任务")
            self.driver.query("/api/move/cancel", timeout=3)
            self.goal = None
            return self.details(batch)
