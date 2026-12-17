"""Chassis status, catalog and leased driving for the mapping workspace."""

import json
import logging
import math
import secrets
import socket
import threading
import time
from http.client import HTTPConnection, HTTPException, HTTPSConnection
from urllib.parse import urlsplit

from jaka_robot.mapping.agent_interlock import check_remote_agent
from jaka_robot.mapping.rgbd.session import Chassis, IDLE


LOG = logging.getLogger(__name__)
STOPPED_MOVES = (*IDLE, "succeeded", "canceled", "cancelled", "failed")
CLEAR = (False, 0, "false", "0")
DRIVE_SPEEDS = {"fine": (.12, .28), "mapping": (.35, .65), "travel": (.45, .80)}
STATUS_REPLY_TIMEOUT = .30
MOTION_REPLY_TIMEOUT = .28
STOP_REPLY_TIMEOUT = .32
TCP_STATUS_REPLY_TIMEOUT = .32
TCP_MOTION_REPLY_TIMEOUT = .38
TCP_STOP_REPLY_TIMEOUT = .42


class ChassisRejected(RuntimeError):
    """The chassis answered and rejected the request."""


class NativeControlConnection:
    """A single-writer connection to the chassis request/response protocol."""

    def __init__(self, host, port):
        self.address = (host, port)
        self.sock = None
        self.decoder = json.JSONDecoder()
        self.buffer = bytearray()

    def close(self):
        if self.sock is not None:
            self.sock.close()
            self.sock = None
        self.buffer.clear()

    def receive(self, deadline):
        while len(self.buffer) < 16384:
            try:
                text = self.buffer.decode("utf-8").lstrip()
                reply, end = self.decoder.raw_decode(text)
            except (UnicodeError, json.JSONDecodeError):
                pass
            else:
                self.buffer = bytearray(text[end:].encode("utf-8"))
                if not isinstance(reply, dict):
                    raise ValueError("底盘返回了无法解析的 TCP 报文")
                return reply
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("底盘 TCP 回执超时")
            self.sock.settimeout(remaining)
            part = self.sock.recv(4096)
            if not part:
                raise ConnectionError("底盘关闭了 TCP 连接")
            self.buffer.extend(part)
        raise ValueError("底盘 TCP 回执过长")

    def request(self, path, timeout):
        command, separator, _ = path.partition("?")
        request_id = secrets.token_hex(8)
        # This firmware treats a carriage return as part of the final query value.
        request = f"{path}{'&' if separator else '?'}uuid={request_id}\n"
        deadline = time.monotonic() + timeout
        try:
            if self.sock is None:
                self.sock = socket.create_connection(self.address, timeout)
                self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("底盘 TCP 连接超时")
            self.sock.settimeout(remaining)
            self.sock.sendall(request.encode("ascii"))
            reply = self.receive(deadline)
            if reply.get("command") != command or reply.get("uuid") != request_id:
                raise ValueError("底盘 TCP 回执和指令编号不一致")
            if reply.get("status") not in ("OK", "SUCCEEDED"):
                raise ChassisRejected(f"底盘返回状态 {reply.get('status')!r}")
            return reply.get("results")
        except (OSError, ValueError, ChassisRejected):
            self.close()
            raise


class WorkspaceDriver(Chassis):
    """Separate telemetry from velocity commands, with optional native TCP control."""

    def __init__(self, status_url, agent_port=8080, agent_probe_url=None, chassis_tcp_port=None):
        super().__init__(status_url, agent_port)
        self.agent_probe_url = agent_probe_url
        endpoint = urlsplit(status_url)
        connection = HTTPSConnection if endpoint.scheme == "https" else HTTPConnection
        self.use_native = chassis_tcp_port is not None
        if self.use_native:
            self.status_link = NativeControlConnection(endpoint.hostname, chassis_tcp_port)
            self.velocity_link = NativeControlConnection(endpoint.hostname, chassis_tcp_port)
            self.status_stream = NativeControlConnection(endpoint.hostname, chassis_tcp_port)
        else:
            self.status_link = connection(endpoint.hostname, endpoint.port)
            self.velocity_link = connection(endpoint.hostname, endpoint.port)
        self.status_lock = threading.Lock()
        self.last_velocity_at = 0.0

    def check_exclusive_control(self):
        if self.agent_probe_url:
            check_remote_agent(self.opener, self.agent_probe_url)
        else:
            super().check_exclusive_control()

    def prepare_velocity(self):
        if self.use_native:
            self.velocity_link.close()
            try:
                self.velocity_link.request("/api/robot_status", .65)
            except (OSError, ValueError, ChassisRejected) as exc:
                raise RuntimeError("底盘速度指令通道不可用：" + str(exc)) from exc
            self.last_velocity_at = time.monotonic()

    def drive_status(self):
        link = self.status_stream
        try:
            if link.sock is None:
                link.request("/api/request_data?topic=robot_status&frequency=8", .65)
            deadline = time.monotonic() + .45
            while True:
                message = link.receive(deadline)
                result = message.get("results")
                if (message.get("type") == "callback" and message.get("topic") == "robot_status"
                        and isinstance(result, dict)):
                    return result
        except (OSError, ValueError, ChassisRejected):
            link.close()
            raise

    def end_drive(self):
        if self.use_native:
            self.status_stream.close()
            self.velocity_link.close()

    def query(self, path, timeout=1.0):
        with self.opener.open(self.base + path, timeout=timeout) as response:
            data = json.load(response)
        if data.get("status") not in ("OK", "SUCCEEDED"):
            raise RuntimeError("底盘未确认请求成功")
        return data.get("results")

    def robot_status(self):
        with self.status_lock:
            try:
                if self.use_native:
                    status = self.status_link.request("/api/robot_status", TCP_STATUS_REPLY_TIMEOUT)
                else:
                    status = self.control_query(self.status_link, "/api/robot_status", STATUS_REPLY_TIMEOUT)
            except (OSError, HTTPException, ChassisRejected, ValueError) as exc:
                raise RuntimeError("读取底盘状态失败：" + str(exc)) from exc
            if not isinstance(status, dict):
                raise RuntimeError("底盘未返回有效状态")
            return status

    def joy_control(self, linear, angular):
        from jaka_robot.navigation.manual_drive import ManualDriveError

        # The driving worker is the sole writer. Discard long-idle connections before sending.
        now = time.monotonic()
        if now - self.last_velocity_at > 2.0:
            self.velocity_link.close()
        self.last_velocity_at = now
        stopping = linear == 0 and angular == 0
        if self.use_native:
            timeout = TCP_STOP_REPLY_TIMEOUT if stopping else TCP_MOTION_REPLY_TIMEOUT
        else:
            timeout = STOP_REPLY_TIMEOUT if stopping else MOTION_REPLY_TIMEOUT
        path = f"/api/joy_control?angular_velocity={angular:.6f}&linear_velocity={linear:.6f}"
        try:
            if self.use_native:
                self.velocity_link.request(path, timeout)
            else:
                self.control_query(self.velocity_link, path, timeout)
        except ChassisRejected as exc:
            raise ManualDriveError("底盘拒绝了移动指令，已结束控制") from exc
        except TimeoutError as exc:
            raise ManualDriveError(f"移动指令回执超过 {int(1000 * timeout)} 毫秒，已结束控制") from exc
        except (OSError, HTTPException, ValueError) as exc:
            raise ManualDriveError("移动指令的连接中断，已结束控制") from exc

    @staticmethod
    def control_query(link, path, timeout):
        try:
            link.timeout = timeout
            if link.sock is not None:
                link.sock.settimeout(timeout)
            link.request("GET", path)
            with link.getresponse() as response:
                if response.status != 200:
                    raise ChassisRejected(f"底盘返回 HTTP {response.status}")
                data = json.load(response)
            if not isinstance(data, dict):
                raise ValueError("底盘返回了无法解析的回执")
            if data.get("status") not in ("OK", "SUCCEEDED"):
                raise ChassisRejected(f"底盘返回状态 {data.get('status')!r}")
            return data.get("results")
        except (OSError, HTTPException, ChassisRejected, ValueError):
            link.close()
            raise


class WorkspaceControl:
    def __init__(self, driver):
        self.driver = driver
        self.lock = threading.Lock()
        self.drive = self.worker = None
        self.sample = None
        self.sampled_at = 0
        self.message = ""

    @staticmethod
    def check_safety(status):
        from jaka_robot.navigation.manual_drive import ManualDriveError

        if not isinstance(status, dict) or status.get("estop_state") not in CLEAR:
            raise ManualDriveError("底盘急停或急停状态未知，请现场检查")
        if status.get("charge_state") not in CLEAR:
            raise ManualDriveError("底盘正在充电或充电状态未知")
        if status.get("collision_state") not in CLEAR:
            raise ManualDriveError("底盘报告碰撞或碰撞状态未知，请现场检查")

    def active(self):
        return self.worker is not None and self.worker.is_alive()

    def start(self, mode="mapping", limits=None):
        from jaka_robot.navigation.manual_drive import ManualDrive

        if mode == "custom":
            if (not isinstance(limits, list) or len(limits) != 2
                    or not all(type(value) in (int, float) and math.isfinite(value) for value in limits)
                    or not .08 <= limits[0] <= .45 or not .15 <= limits[1] <= .80):
                raise ValueError("自定义速度超出工作台遥控范围")
            forward, turn = limits
        elif isinstance(mode, str) and mode in DRIVE_SPEEDS:
            forward, turn = DRIVE_SPEEDS[mode]
        else:
            raise ValueError("移动速度档位无效")
        velocities = {"": (0, 0), "w": (forward, 0), "s": (-forward, 0),
                      "a": (0, turn), "d": (0, -turn)}
        for movement in ("w", "s"):
            for rotation in ("a", "d"):
                velocities[movement + rotation] = (velocities[movement][0], .7 * velocities[rotation][1])
        with self.lock:
            if self.active():
                raise RuntimeError("已有窗口在控制底盘")
            status_feed = self.driver.drive_status if self.driver.use_native else None
            try:
                self.driver.check_exclusive_control()
                self.driver.prepare_velocity()
                started = time.monotonic()
                status = status_feed() if status_feed is not None else self.driver.robot_status()
                if status_feed is not None:
                    started = time.monotonic()
                self.check_safety(status)
                if status.get("running_status") not in IDLE or status.get("move_status") not in STOPPED_MOVES:
                    raise RuntimeError("底盘尚未停稳")
            except (OSError, RuntimeError, ValueError) as exc:
                self.driver.end_drive()
                raise RuntimeError("无法确认底盘或 Agent 状态：" + str(exc)) from exc
            try:
                drive = ManualDrive(self.driver, self.check_safety, initial_status=status,
                                    sampled_at=started, velocities=velocities, refresh_seconds=.12,
                                    status_interval=.04 if self.driver.use_native else .14,
                                    status_max_age=.45, acceleration=(1.6, 3.5),
                                    parallel_status=True, status_feed=status_feed)
                worker = threading.Thread(target=self.run, args=(drive,), name="WorkspaceDrive")
                worker.start()
            except Exception as exc:
                LOG.exception("Failed to start workbench drive")
                self.driver.end_drive()
                raise RuntimeError("遥控服务初始化失败，请检查树莓派服务日志") from exc
            self.message = ""
            self.drive, self.worker = drive, worker
            return {"control_token": drive.token}

    def run(self, drive):
        try:
            _, message = drive.run()
        except Exception:
            # The shared worker stops before returning or raising.
            LOG.warning("Workspace drive failed", exc_info=True)
            message = (drive.result or (None, None))[1] or "控制连接异常，请现场确认停车"
        finally:
            self.driver.end_drive()
        with self.lock:
            self.message = message or ""
            self.sampled_at = 0

    def command(self, token, settings, *, stop=False):
        with self.lock:
            if (not isinstance(token, str) or self.drive is None or not self.active()
                    or not secrets.compare_digest(token, self.drive.token)):
                return {"active": False, "message": self.message}
            if stop:
                self.drive.finish(True)
                return {"active": False, "message": self.message}
            result = self.drive.update(settings.get("direction"), settings.get("sequence"))
            with self.drive.condition:
                outcome = self.drive.result
                message = (outcome[1] if not result["active"] and outcome else None) or self.message
            return {**result, "message": message}

    def status_snapshot(self):
        with self.lock:
            active = self.active()
            if active:
                status = self.drive.status_snapshot()
            else:
                started = time.monotonic()
                if started - self.sampled_at >= .85:
                    self.sampled_at = started
                    try:
                        self.sample = self.driver.robot_status()
                    except (OSError, ValueError, RuntimeError):
                        self.sample = None
                status = self.sample
            fields = ("power_percent", "running_status", "move_status", "current_floor",
                      "estop_state", "collision_state", "charge_state", "current_pose", "chargepile_id",
                      "soft_estop_state", "hard_estop_state", "move_target", "target_floor", "move_retry_times",
                      "error_code")
            return {
                "online": status is not None,
                "active": active,
                "message": self.message,
                "status": {key: status.get(key) for key in fields} if status else {},
            }

    def capture_status(self):
        with self.lock:
            if self.active():
                return self.drive.pose_status()
        return self.driver.robot_status()

    def catalog(self):
        current = self.driver.query("/api/map/get_current_map") or {}
        maps = self.driver.query("/api/map/list") or {}
        markers = self.driver.query("/api/markers/query_list") or {}
        return {
            "current": {key: current.get(key) for key in ("map_name", "floor")},
            "maps": [{"name": name, "floors": floors} for name, floors in maps.items()],
            "markers": [
                {"name": entry.get("marker_name") or name, "floor": entry.get("floor"),
                 "x": position.get("x"), "y": position.get("y")}
                for name, entry in markers.items()
                if (position := entry.get("pose", {}).get("position", {}))
            ],
        }

    def close(self):
        with self.lock:
            worker = self.worker
            if self.active():
                self.drive.finish(False)
        if worker is not None:
            worker.join()
