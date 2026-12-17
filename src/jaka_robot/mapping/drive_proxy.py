"""Forward local workbench control to the leased controller reached over SSH."""

import json
import threading
import time
from http.client import HTTPConnection, HTTPException


class RelayUnavailable(RuntimeError):
    """The relay did not return a usable response."""


class RelayConnection:
    """Reuse an SSH forwarded HTTP connection for one kind of request."""

    def __init__(self, port):
        self.connection = HTTPConnection("127.0.0.1", port)
        self.lock = threading.Lock()
        self.last_used = 0.0

    def request(self, path, timeout, payload=None, token=""):
        deadline = time.monotonic() + timeout
        if not self.lock.acquire(timeout=timeout):
            raise RelayUnavailable("树莓派遥控通道忙，未转发本条消息")
        try:
            conn = self.connection
            now = time.monotonic()
            if now - self.last_used > 6:
                conn.close()
            conn.timeout = deadline - now
            if conn.timeout <= 0:
                raise TimeoutError()
            if conn.sock is not None:
                conn.sock.settimeout(conn.timeout)
            headers = {}
            body = None
            if payload is not None:
                body = json.dumps(payload).encode("utf-8")
                headers = {"Content-Type": "application/json", "X-Collector-Token": token}
            conn.request("POST" if body is not None else "GET", "/api/mapping/" + path, body, headers)
            with conn.getresponse() as response:
                data = json.load(response)
                if response.status >= 400:
                    error = data.get("error") if isinstance(data, dict) else None
                    raise RuntimeError(error or f"树莓派遥控服务返回 HTTP {response.status}")
            if not isinstance(data, dict):
                raise RuntimeError("树莓派遥控服务返回无效状态")
            self.last_used = time.monotonic()
            return data
        except TimeoutError as exc:
            self.connection.close()
            raise RelayUnavailable("树莓派遥控服务回执超时") from exc
        except (OSError, HTTPException, ValueError) as exc:
            self.connection.close()
            raise RelayUnavailable("与树莓派遥控服务的连接失效") from exc
        except RuntimeError:
            self.connection.close()
            raise
        finally:
            self.lock.release()

    def close(self):
        with self.lock:
            self.connection.close()


class WorkspaceDriveProxy:
    def __init__(self, port, local_control):
        self.local_control = local_control
        self.lock = threading.Lock()
        self.collector_token = ""
        self.control_token = ""
        self.lifecycle = RelayConnection(port)
        self.stop_retry = RelayConnection(port)
        self.neutral = RelayConnection(port)
        self.motion = (RelayConnection(port), RelayConnection(port))
        self.telemetry = RelayConnection(port)
        self.pose = RelayConnection(port)

    def start(self, mode, limits=None):
        with self.lock:
            state = self.lifecycle.request("state", 1.5)
            token = state.get("token")
            if not isinstance(token, str) or not token:
                raise RuntimeError("树莓派遥控服务未返回会话状态")
            self.collector_token = token
            settings = {"mode": mode}
            if mode == "custom":
                settings["limits"] = limits
            data = self.lifecycle.request("drive/start", 3.5, settings, self.collector_token)
            token = data.get("control_token")
            if not isinstance(token, str) or not token:
                raise RuntimeError("树莓派遥控服务未返回控制会话")
            self.control_token = token
            return data

    def command(self, token, settings, *, stop=False):
        if stop:
            try:
                data = self.lifecycle.request("drive/stop", .80, settings, self.collector_token)
            except RelayUnavailable:
                # Ending this same lease is idempotent. A movement request is never replayed.
                data = self.stop_retry.request("drive/stop", 1.1, settings, self.collector_token)
        else:
            sequence = settings.get("sequence")
            direction = settings.get("direction")
            if type(sequence) is not int or not isinstance(direction, str):
                raise ValueError("遥控方向或指令序号无效")
            channel = self.motion[sequence % len(self.motion)] if direction else self.neutral
            data = channel.request("drive/command", .55, settings, self.collector_token)
        if not data.get("active"):
            with self.lock:
                if token == self.control_token:
                    self.control_token = ""
        return data

    def status_snapshot(self):
        try:
            return self.telemetry.request("chassis", 1.0)
        except RuntimeError as exc:
            return {"online": False, "active": False, "link_stale": True, "message": str(exc), "status": {}}

    def capture_status(self):
        pose = self.pose.request("shared-pose", 1.0).get("results")
        if not isinstance(pose, dict):
            raise RuntimeError("树莓派遥控服务未返回有效底盘位姿")
        return pose

    def catalog(self):
        return self.local_control.catalog()

    def close(self):
        if self.control_token:
            try:
                self.command(self.control_token, {"token": self.control_token}, stop=True)
            except RuntimeError:
                # The Pi's control lease expires without further directional updates.
                pass
        for link in (self.lifecycle, self.stop_retry, self.neutral, *self.motion, self.telemetry, self.pose):
            link.close()
