"""Integration points between the checkout, Pi and compute-side packages."""

import ast
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from jaka_robot.paths import PACKAGE, PROJECT_ROOT
from jaka_robot.retrieval.sahi import server
from jaka_robot.scene_graph.updates import load_config


def test_local_imports_reference_published_modules():
    for path in PACKAGE.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf8"), filename=str(path))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.ImportFrom)
                and node.module
                and node.module.startswith("jaka_robot.")
            ):
                target = PACKAGE.joinpath(*node.module.split(".")[1:])
                assert target.with_suffix(".py").is_file() or (target / "__init__.py").is_file(), (
                    path,
                    node.module,
                )


def test_project_links():
    docs = (PROJECT_ROOT / "docs").glob("*.md")
    for page in [PROJECT_ROOT / "README.md", PROJECT_ROOT / "tests/README.md", *docs]:
        for link in re.findall(r"\]\(([^)]+)\)", page.read_text(encoding="utf8")):
            if "://" not in link and not link.startswith("#"):
                assert (page.parent / link.split("#")[0]).exists(), (page, link)


def test_queue_uses_same_protocol_for_cli_and_ssh(tmp_path):
    flags = ["status", "--root", str(tmp_path), "--task-id", "test-task-001"]
    entries = [
        [PROJECT_ROOT / "main.py", "map-queue"],
        [PROJECT_ROOT / "deploy/server/map_queue.py"],
    ]
    for entry in entries:
        result = subprocess.check_output([sys.executable, *entry, *flags], cwd=tmp_path, timeout=15)
        assert json.loads(result) == {"status": "missing"}


def test_mapping_contract_is_loaded_outside_working_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("JAKA_HEAD_CAM_SN", raising=False)
    config = load_config(tmp_path / "absent.json")
    contract = json.loads((PROJECT_ROOT / "configs/mapping_data_contract.json").read_bytes())
    assert config["calibration_profile_id"] == contract["calibration"]["profile_id"]
    assert config["effective_intrinsics_k"] == contract["calibration"]["effective_intrinsics_k"]


def test_pointcloud_and_retrieval_accept_same_registered_pair(tmp_path):
    # Two small, synthetic RGB-D frames in a common coordinate system.
    camera = dict(W=64, H=64, cx=32, cy=32, fx=80, fy=80, png_depth_scale=1000)
    scene = dict(
        coordinate="fixture",
        frames=2,
        pictures=["1.0.jpg", "2.0.jpg"],
        sessions=[dict(camera=camera, frames=1), dict(camera=camera, frames=1)],
    )
    (tmp_path / "scene.json").write_text(json.dumps(scene), encoding="utf8")
    (tmp_path / "rgb").mkdir()
    (tmp_path / "depth").mkdir()
    with (tmp_path / "metadata.jsonl").open("w", encoding="utf8") as stream:
        for i, name in enumerate(scene["pictures"]):
            rgb = "rgb/" + name
            depth = "depth/" + Path(name).stem + ".png"
            Image.new("RGB", (64, 64), (120, 165, 240)).save(tmp_path / rgb)
            Image.fromarray(np.full((64, 64), 1000, dtype=np.uint16)).save(tmp_path / depth)
            row = dict(
                frame_id=i,
                coordinate_frame_id=scene["coordinate"],
                pose_4x4=np.eye(4).tolist(),
                session=i,
                rgb_path=rgb,
                depth_path=depth,
            )
            stream.write(json.dumps(row) + "\n")
    subprocess.run(
        [sys.executable, PROJECT_ROOT / "main.py", "pointcloud", tmp_path],
        cwd=tmp_path,
        check=True,
        timeout=30,
    )
    with patch.object(server, "ATLAS", tmp_path):
        registered, records, _, _ = server.load_scene()
    model = registered["model"]
    assert model["frames"] == len(records) == 2 and model["vertices"] > 0
    blob = (tmp_path / "cloud.bin").read_bytes()
    assert len(blob) == 9 * model["vertices"]
    assert hashlib.sha256(blob).hexdigest() == model["sha256"]
