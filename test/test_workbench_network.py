"""Exercise both workbench listeners without opening a camera or a chassis."""
import base64
import http.client
import json
from pathlib import Path
import socket
import sys
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rgbd_collector"))
import jaka_step as app


class NetworkTests(unittest.TestCase):
    def test_device_binding(self):
        with patch.object(app.socket, "if_nametoindex", return_value=5, create=True), \
             patch.object(app.socket, "SO_BINDTODEVICE", 25, create=True), \
             patch.object(app.ThreadingHTTPServer, "server_bind") as parent:
            from unittest.mock import Mock
            fixture = app.TailnetServer.__new__(app.TailnetServer)
            fixture.socket = Mock()
            app.TailnetServer.server_bind(fixture)
            fixture.socket.setsockopt.assert_called_once_with(socket.SOL_SOCKET, 25, b"tailscale0\0")
            parent.assert_called_once()

    def test_two_entries(self):
        self.exercise_listeners(False)

    def test_no_login_both_entries(self):
        self.exercise_listeners(True)

    def test_network_option_is_explicit(self):
        for args in (["--trusted-network"], ["--lan-bind", "192.168.10.42/24"],
                     ["--lan-bind", "192.168.10.42/16", "--trusted-network"],
                     ["--lan-bind", "192.168.10.42/24", "--trusted-network", "--lan-auth-file", "auth"]):
            with patch.object(sys, "argv", ["jaka_step.py", *args]), patch("sys.stderr"), self.assertRaises(SystemExit) as err:
                app.main()
            self.assertEqual(err.exception.code, 2)

    def exercise_listeners(self, trusted):
        shared_state = {"status": "idle"}
        user = base64.b64encode(b"test:mock_password")
        common = dict(mapping=SimpleNamespace(state=lambda: shared_state, checkpoint=lambda: {"saved":True}),
                      collector=SimpleNamespace(dataset=None, token="test-token"),
                      lan_auth=None if trusted else user, trusted_network=trusted, control_only=False)
        addresses = ["127.0.0.1", "127.0.0.2"]
        with socket.socket() as sock:
            sock.bind((addresses[0], 0))
            port = sock.getsockname()[1]
        interfaces = [(app.ThreadingHTTPServer, app.IPv4Interface(host+"/8")) for host in addresses]

        done, started = threading.Event(), threading.Event()
        class Selector(app.selectors.DefaultSelector):
            def select(self, timeout=None):
                started.set()
                if done.is_set():
                    raise KeyboardInterrupt
                return super().select(.05)

        def loop():
            try:
                app.serve_workbench(interfaces, port, common)
            except KeyboardInterrupt:
                pass

        def request(address, path="/api/mapping/state", login=not trusted, method="GET", **extra):
            headers = {"Authorization":"Basic "+user.decode()} if login else {}
            conn = http.client.HTTPConnection(address,port,timeout=2)
            try:
                conn.request(method,path,headers={**headers,**extra})
                response = conn.getresponse()
                if trusted:
                    self.assertIsNone(response.getheader("WWW-Authenticate"))
                    self.assertEqual(response.getheader("X-Frame-Options"),"DENY")
                return response.status, response.read()
            finally:
                conn.close()

        with patch.object(app.selectors, "DefaultSelector", Selector):
            task = threading.Thread(target=loop, daemon=True)
            task.start()
            try:
                self.assertTrue(started.wait(12))
                for host in addresses:
                    for _ in range(40):
                        try:
                            self.assertEqual(request(host,login=False)[0],200 if trusted else 401)
                            break
                        except ConnectionRefusedError:
                            time.sleep(.05)
                    self.assertEqual(request(host,"/")[0],302)
                    self.assertEqual(request(host,"/mapping")[0],200)
                    self.assertEqual(request(host,Host="wrong")[0],403)
                    self.assertEqual(request(host,Origin="http://other",method="POST")[0],403)
                    self.assertEqual(request(host,"/api/photo")[0],404)
                    if trusted:
                        route = "/api/mapping/checkpoint"
                        headers = {"X-Collector-Token":"test-token"}
                        origin = "http://"+host+":"+str(port)
                        self.assertEqual(request(host,route,method="POST",**headers)[0],403)
                        self.assertEqual(request(host,route,method="POST",Origin=origin)[0],403)
                        self.assertEqual(request(host,route,method="POST",Origin="http://other",**headers)[0],403)
                        self.assertEqual(request(host,route,method="POST",Origin=origin,**headers)[0],201)
                    self.assertEqual(json.loads(request(host)[1])["status"],shared_state["status"])
                    shared_state["status"] = "sealed"
                self.assertEqual(request(addresses[0]),request(addresses[1]))
            finally:
                done.set()
                task.join(3)
                self.assertFalse(task.is_alive())


if __name__ == "__main__":
    unittest.main()
