"""Read the Agent occupancy state on its own host, optionally over an SSH forward."""

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from urllib.error import URLError
from urllib.request import ProxyHandler, build_opener


PROBE_PATH = "/api/agent-occupancy"
PROTOCOL = "jaka-agent-occupancy-v1"
BUSY_SESSIONS = {"running", "canceling"}
CLEAR_STATES = {"idle", "not_running"}


def read_json(opener, url, timeout):
    with opener.open(url, timeout=timeout) as response:
        return json.load(response)


def agent_state(port, opener=None):
    opener = opener or build_opener(ProxyHandler({}))
    base = f"http://127.0.0.1:{port}"
    try:
        task = read_json(opener, base + "/api/task/status", 2)
        if not isinstance(task, dict) or type(task.get("busy")) is not bool:
            raise ValueError("Agent 任务状态响应无效")
        if task["busy"]:
            return "busy"
        mapping = read_json(opener, base + "/api/mapping/status", 2)
        if not isinstance(mapping, dict) or "session" not in mapping:
            raise ValueError("Agent 建图状态响应无效")
        session = mapping["session"]
        if session is not None and (not isinstance(session, dict) or not isinstance(session.get("status"), str)):
            raise ValueError("Agent 建图会话状态无效")
        return "busy" if session and session["status"] in BUSY_SESSIONS else "idle"
    except URLError as exc:
        if isinstance(exc.reason, ConnectionRefusedError):
            return "not_running"
        raise RuntimeError("无法读取 Agent 底盘占用状态") from exc
    except (OSError, ValueError) as exc:
        raise RuntimeError("无法确认 Agent 底盘占用状态") from exc


def check_remote_agent(opener, url):
    try:
        result = read_json(opener, url, 5)
    except (OSError, ValueError) as exc:
        raise RuntimeError("无法通过 SSH 转发核对树莓派上的 Agent") from exc
    if not isinstance(result, dict) or result.get("protocol") != PROTOCOL:
        raise RuntimeError("树莓派 Agent 状态接口响应无效")
    state = result.get("state")
    if state == "busy":
        raise RuntimeError("Agent 正在使用底盘，请结束它的任务后再移动")
    if not isinstance(state, str) or state not in CLEAR_STATES:
        raise RuntimeError("树莓派未能确认 Agent 底盘占用状态")


class ProbeHandler(BaseHTTPRequestHandler):
    timeout = 6

    def do_GET(self):
        if self.path != PROBE_PATH:
            self.send_error(404)
            return
        try:
            state = agent_state(self.server.agent_port)
            status = 200
        except RuntimeError:
            state, status = "unknown", 503
        data = json.dumps({"protocol": PROTOCOL, "state": state}).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agent-port", type=int, default=8080)
    parser.add_argument("--port", type=int, default=18181)
    args = parser.parse_args()
    with ThreadingHTTPServer(("127.0.0.1", args.port), ProbeHandler) as server:
        server.agent_port = args.agent_port
        print(f"Agent occupancy probe listening on 127.0.0.1:{args.port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()

