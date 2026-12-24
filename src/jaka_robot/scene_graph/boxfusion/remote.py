"""Run the existing BoxFusion geometry and semantics on an isolated batch."""

import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import time
from zipfile import ZipFile

import yaml


def replay_limits(frames, archive):
    if not archive:
        return 3600, 1800
    # The parent process allows max(7500, 45*N + 2400) seconds.
    # Reserve a third of the per-frame allowance for semantic repair.
    return max(3600, 30 * frames), max(1800, 15 * frames)


def tune_archive(settings):
    settings["detection"]["open_world"]["synchronous_proposal_naming"] = False
    settings["detection"].setdefault("audit", {})["enabled"] = False
    scene = settings.setdefault("scene_graph", {})
    scene["queue_capacity"] = 8
    # Don't repeat the same oversized description prompt. The final repair
    # queue sends one object per prompt, retaining the source evidence.
    if int(scene.get("final_description_retry_rounds", 3)) > 0:
        scene["description_max_attempts"] = 1


def retain_incomplete(job):
    """Preserve diagnostic artifacts without making them eligible for publication."""
    import shutil
    import tempfile
    info = job / "batch" / "workbench_input.json"
    if not info.is_file() or not job.name.startswith(".engine-"):
        return
    batch = json.loads(info.read_bytes()).get("batch_id", "")
    if not re.fullmatch(r"[0-9]{8}-[0-9]{6}-[a-f0-9]{6}", batch):
        return
    root = job.parent / batch
    if not root.is_dir() or root.is_symlink():
        return
    target = Path(tempfile.mkdtemp(prefix="incomplete-", dir=root))
    for name in ("replay_receipt.json", "replay_plan.json", "published/zmq_scene_graph.json",
                 "published/zmq_scene_graph.archive.json", "boxfusion.log"):
        src = job / name
        if src.is_file() and not src.is_symlink() and src.resolve().parent in (job, job / "published"):
            shutil.copyfile(src, target / src.name)


def main():
    import fcntl
    job, repo, config, semantic_model, interval, *device_arg = sys.argv[1:]
    device = device_arg[0] if device_arg else "cuda"
    job, repo = Path(job).resolve(), Path(repo).resolve()
    sys.path.insert(0, str(repo))
    from map_update_protocol import preflight_batch, load_and_validate_scene_graph
    import update_map

    graph = job / "published" / "zmq_scene_graph.json"
    receipt = job / "DONE.json"
    if receipt.is_file():
        load_and_validate_scene_graph(graph)
        return
    with (job.parent / ".boxfusion.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with socket.socket() as probe:
            probe.settimeout(1)
            if probe.connect_ex(("127.0.0.1", 5555)) == 0:
                raise RuntimeError("BoxFusion 5555 is already in use")
        batch = job / "batch"
        batch.mkdir()
        with ZipFile(job / "input.zip") as package:
            filenames = package.namelist()
            if len(filenames) != len(set(filenames)) or not all(
                name in ("metadata.jsonl", "workbench_input.json")
                or re.fullmatch(r"rgb/[0-9.]+\.jpg|depth/[0-9.]+\.png", name)
                for name in filenames
            ):
                raise ValueError("Unexpected BoxFusion input archive contents")
            package.extractall(batch)
        info = json.loads((batch / "workbench_input.json").read_text(encoding="utf-8"))
        verified = preflight_batch(batch, expected_coordinate_frame_id=info["coordinate_frame_id"])
        if verified.frame_count != info["frame_count"]:
            raise ValueError("RGB-D frame count mismatch")
        settings = yaml.safe_load((repo / config).read_text(encoding="utf-8"))
        settings["cam"].update(info["camera"])
        # Workbench only. Keep track-level async naming and scene descriptions.
        # Avoid blocking the detector on a second Qwen call for every proposal.
        if os.environ.get("JAKA_ARCHIVE_REPLAY") == "1" and info.get("strategy") == "adaptive":
            tune_archive(settings)
        settings.setdefault("vis", {})["rerun"] = False
        settings.setdefault("dino_x", {})["shadow_enabled"] = False
        runtime = job / "boxfusion.yaml"
        runtime.write_text(yaml.safe_dump(settings, allow_unicode=True), encoding="utf-8")
        output = job / "published"
        output.mkdir()
        fusion = repo / "BoxFusion"
        engine_work = job / "engine-work"
        engine_work.mkdir()
        env = {**os.environ, "PYTHONPATH": os.pathsep.join(
            (str(fusion), str(repo), os.environ.get("PYTHONPATH", ""))),
            "JAKA_BOXFUSION_BUILD_DIR": str(engine_work),
            "BOXFUSION_ATTENTION_CHECK": str(job / "attention-check.json")}
        if os.environ.get("JAKA_ARCHIVE_REPLAY") == "1":
            from replay_delivery import prepare_plan, validate_receipt
            plan = prepare_plan(verified, job/"replay_plan.json")
            env.update(BOXFUSION_REPLAY_PLAN=str(job/"replay_plan.json"),
                       BOXFUSION_REPLAY_RECEIPT=str(job/"replay_receipt.json"))
        if device == "cpu":
            env.update(OMP_NUM_THREADS="8", MKL_NUM_THREADS="8")
        demo_args = [
            sys.executable, "-B", "-u", str(fusion / "batch_demo.py"),
            "--config", str(runtime),
            "--model-path", str(fusion / "models/cutr_rgbd.pth"),
            "--clip-path", str(fusion / "models/open_clip_pytorch_model.bin"),
            "--output-dir", str(output), "--device", device, "--semantic-mode", "local",
            "--semantic-base-url", "http://127.0.0.1:8001/v1", "--semantic-model", semantic_model,
            "--ready-file", str(output / "DEMO_READY"),
        ]
        print(f"Validated {verified.frame_count} RGB-D groups; starting BoxFusion", flush=True)
        demo = sender = None
        with (job / "boxfusion.log").open("w", encoding="utf-8") as log:
            try:
                demo = subprocess.Popen(demo_args, cwd=fusion, env=env, stdout=log, stderr=subprocess.STDOUT)
                deadline = time.monotonic() + 300
                while not (output / "DEMO_READY").is_file():
                    if demo.poll() is not None:
                        raise RuntimeError(f"BoxFusion failed to initialize (exit {demo.returncode}); see boxfusion.log")
                    if time.monotonic() > deadline:
                        raise TimeoutError("BoxFusion initialization timed out")
                    time.sleep(.2)
                sender = subprocess.Popen(
                    [sys.executable, "-B", "-u", str(repo / "batch_replay.py"), str(batch),
                     "--interval", interval], cwd=repo, env=env, stdout=log, stderr=subprocess.STDOUT,
                )
                print("Replaying the sealed batch", flush=True)
                replay, drain = replay_limits(verified.frame_count, os.environ.get("JAKA_ARCHIVE_REPLAY") == "1")
                sender_code, demo_code = update_map._wait_for_replay(
                    sender, demo, process_timeout=replay, drain_timeout=drain, terminate_timeout=10)
                if sender_code or demo_code:
                    raise RuntimeError(f"BoxFusion exited with sender={sender_code}, receiver={demo_code}")
            finally:
                for process in (sender, demo):
                    update_map._terminate_process(process, 10)
        if os.environ.get("JAKA_ARCHIVE_REPLAY") == "1":
            validate_receipt(plan, json.loads((job/"replay_receipt.json").read_bytes()), complete=True)
        baseline = load_and_validate_scene_graph(graph)
        load_and_validate_scene_graph(output / "zmq_scene_graph.archive.json", allow_dangling_relationships=True)
        if baseline.get("coordinate_frame_id") not in (None, info["coordinate_frame_id"]):
            raise ValueError("Unexpected output coordinate frame")
        baseline.update(coordinate_frame_id=info["coordinate_frame_id"], workbench_batch_id=info["batch_id"])
        graph.write_text(json.dumps(baseline, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        pending = job / "DONE.tmp"
        pending.write_text(json.dumps({**info, "status": "DONE", "device": device, "stats": baseline["stats"]}),
                           encoding="utf-8")
        pending.replace(receipt)
        print(f"Generated baseline with {baseline['stats']['num_objects']} objects", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        if os.environ.get("JAKA_ARCHIVE_REPLAY") == "1" and len(sys.argv) > 1:
            try:
                retain_incomplete(Path(sys.argv[1]).resolve())
            except (OSError, TypeError, ValueError) as exc:
                print("Unable to preserve partial replay:", type(exc).__name__, file=sys.stderr)
        raise
