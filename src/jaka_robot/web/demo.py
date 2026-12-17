"""Loopback-only viewer for the bundled offline scene."""

import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

from jaka_robot.paths import PROJECT_ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8090)
    args = parser.parse_args()
    demo = PROJECT_ROOT / "demo"
    if not (demo / "index.html").is_file():
        parser.error("Missing demo/index.html")
    handler = partial(SimpleHTTPRequestHandler, directory=str(demo))
    with ThreadingHTTPServer(("127.0.0.1", args.port), handler) as server:
        print(f"JAKA Scene Replay  http://127.0.0.1:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
