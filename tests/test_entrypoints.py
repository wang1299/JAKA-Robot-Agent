"""Exercise the released launch commands from outside the checkout, on loopback."""

import json
import os
import re
import subprocess
import sys
import time
from contextlib import contextmanager
from urllib.request import ProxyHandler, build_opener

import pytest

from jaka_robot.cli import COMMANDS
from jaka_robot.paths import MAPPING_UI, PROJECT_ROOT

LAUNCH = [sys.executable, "-u", str(PROJECT_ROOT / "main.py")]


def environment(tmp_path):
    # Never inherit a user's robot or model configuration.
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("JAKA_", "ATLAS_", "QWEN_", "DASHSCOPE_", "PYTHONPATH"))
    }
    env.update(
        PYTHONUTF8="1",
        JAKA_CONVERSATION_DB=str(tmp_path / "test.sqlite3"),
        JAKA_MEDIA_ROOT=str(tmp_path / "media"),
        JAKA_WEB_GRAPH="demo/scene.json",
    )
    return env


@pytest.mark.parametrize("name", COMMANDS)
def test_command_help(name, tmp_path):
    result = subprocess.run(
        [*LAUNCH, name, "--help"],
        cwd=tmp_path,
        env=environment(tmp_path),
        capture_output=True,
        encoding="utf8",
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert "main.py " + name in result.stdout
    assert not list(tmp_path.iterdir())


@contextmanager
def serve(tmp_path, *command):
    log = tmp_path / "service.log"
    with log.open("wb") as stream:
        proc = subprocess.Popen(
            [*LAUNCH, *command, "--port", "0"],
            cwd=tmp_path,
            env=environment(tmp_path),
            stdout=stream,
            stderr=subprocess.STDOUT,
        )
        try:
            for _ in range(160):
                text = log.read_text(encoding="utf8", errors="replace")
                match = re.search(r"http://127\.0\.0\.1:([1-9]\d*)", text)
                if proc.poll() is not None:
                    pytest.fail(text)
                if match:
                    break
                time.sleep(0.1)
            else:
                pytest.fail("Startup timeout\n" + text)
            opener = build_opener(ProxyHandler({}))

            def read(path):
                with opener.open(match[0] + path, timeout=5) as response:
                    assert response.status == 200
                    return response.read()

            yield read
        finally:
            proc.terminate()
            proc.wait(timeout=8)


def test_offline_scene(tmp_path):
    with serve(tmp_path, "demo") as read:
        assert read("/") == (PROJECT_ROOT / "demo/index.html").read_bytes()
        assert len(json.loads(read("/scene.json"))["objects"]) == 6


def test_mock_vision_assets(tmp_path):
    with serve(tmp_path, "vision", "--mock") as read:
        assert b"JAKA" in read("/")
        for url in (
            "/viewpoints",
            "/perception",
            "/scene-graph",
            "/object-detail",
            "/acquisition",
            "/map-history",
            "/scene-viewer",
            "/pwa-icon.svg",
            "/manifest.webmanifest",
            "/service-worker.js",
            "/map-icons/chair.svg",
        ):
            assert read(url), url
        for endpoint in (
            "/api/health",
            "/api/task/status",
            "/api/map",
            "/api/map-updates/configuration",
        ):
            assert isinstance(json.loads(read(endpoint)), dict)


def test_workbench_frontend(tmp_path):
    with serve(
        tmp_path,
        "mapping",
        "--data",
        str(tmp_path / "stills"),
        "--mapping-data",
        str(tmp_path / "batches"),
        "--chassis-status-url",
        "http://127.0.0.1:1/api/robot_status",
        "--slam-url",
        "ws://127.0.0.1:1/",
    ) as read:
        for asset in MAPPING_UI.iterdir():
            if asset.suffix not in {".html", ".js", ".css"}:
                continue
            url = {"index.html": "/", "mapping.html": "/mapping"}.get(asset.name, "/" + asset.name)
            assert read(url) == asset.read_bytes()
