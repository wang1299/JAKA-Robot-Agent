"""Queue stand-alone BoxFusion runs after the workbench seals a capture."""

from jaka_robot.paths import PACKAGE
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shlex
import subprocess
import threading
import time
from uuid import uuid4

from jaka_robot.scene_graph.boxfusion.batch import prepare_batch
from jaka_robot.scene_graph.scenes import build_scene


class BoxFusionJobs:
    def __init__(self, profile):
        self.profile = json.loads(Path(profile).read_text(encoding="utf-8"))
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="boxfusion")
        self.lock = threading.Lock()
        self.active = set()

    @staticmethod
    def result_dir(batch):
        return Path(batch) / "boxfusion"

    def state(self, batch):
        marker = self.result_dir(batch) / "job.json"
        if marker.is_file():
            job = json.loads(marker.read_text(encoding="utf-8"))
            if job["status"] in ("queued", "running") and Path(batch).resolve() not in self.active:
                return {**job, "status": "interrupted", "message": "工作台重启，可重新提交这一批"}
            return job
        return {"status": "idle"}

    @staticmethod
    def write(path, value):
        pending = path.with_suffix(".tmp")
        pending.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
        pending.replace(path)

    def submit(self, batch):
        batch = Path(batch).resolve()
        after_capture = json.loads((batch / "manifest.json").read_text(encoding="utf-8"))
        if after_capture.get("status") != "sealed" or not after_capture.get("trajectory_saved"):
            raise ValueError("请先封存包含 SLAM 轨迹的采集批次")
        if not after_capture.get("photos"):
            raise ValueError("这个批次没有 RGB-D 抓拍")
        with self.lock:
            previous = self.state(batch)
            if batch in self.active or (previous["status"] == "completed" and not previous.get("sahi_error") and (self.result_dir(batch)/"scene.json").exists()):
                return previous
            output = self.result_dir(batch)
            output.mkdir(exist_ok=True)
            job = {"status": "queued", "batch_id": batch.name,
                   "run_id": f"{batch.name}-{uuid4().hex[:10]}", "created_at": time.time()}
            if previous["status"] == "completed":
                job["rescan_only"] = True
            self.write(output / "job.json", job)
            self.active.add(batch)
            self.pool.submit(self.run, batch, output, job)
            return job

    def run(self, batch, output, job):
        marker = output/"job.json"
        try:
            job={**job, "status":"running"}
            def stage(text):
                self.write(marker,{**job,"stage":text})
            if not job.get("rescan_only"):
                stage("核对 RGB-D 与 SLAM 位姿")
                prepared = prepare_batch(batch, output/"input.zip")
                stage("BoxFusion · 生成拟物体地图")
                self.remote(batch,output,job,prepared)
            receipt = json.loads((output/"DONE.json").read_bytes())
            job.update(frame_count=receipt["frame_count"],device=receipt.get("device"),stats=receipt["stats"])
            scanner=self.profile.get("sahi")
            if scanner:
                stage("SAHI · 原图切片重搜")
                try:
                    with (output/"sahi.log").open("wb") as log:
                        subprocess.run([scanner["python"],str(PACKAGE / "retrieval" / "sahi" / "rescan.py"),
                                        str(batch/"received_frames"),scanner["weights"],str(output/"sahi.json")],
                                       stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,
                                       check=True,timeout=7200)
                except (OSError,subprocess.SubprocessError,KeyError):
                    job["sahi_error"]="切片重搜失败，可单独重试"
            stage("核对观测照片与地图位置")
            count=build_scene(batch)
            self.write(marker,{**job,"status":"completed","finished_at":time.time(),
                               "candidates":count if (output/"sahi.json").is_file() else None})
        except Exception as exc:
            message=str(exc) if isinstance(exc, ValueError) else "建图中断，请检查传输和模型服务后重试"
            with (output/"runner.log").open("a",encoding="utf-8") as log:
                print(type(exc).__name__,exc,file=log)
            self.write(marker,{**job,"status":"failed","message":message,"finished_at":time.time()})
        finally:
            with self.lock:
                self.active.discard(batch)

    def remote(self, batch, output, job, prepared):
        profile = self.profile
        options = ["-i", profile["identity"], "-o", "BatchMode=yes", "-o", "IdentitiesOnly=yes",
                   "-o", "StrictHostKeyChecking=yes", "-o", "ConnectTimeout=8",
                   "-o", "ServerAliveInterval=30", "-o", "ServerAliveCountMax=3"]
        ssh = ["ssh", "-T", *options, "-p", str(profile.get("port", 22)), profile["host"]]
        scp = ["scp", *options, "-P", str(profile.get("port", 22))]
        child = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}
        remote = profile["remote_directory"].rstrip("/") + "/" + job["run_id"]
        package = output / "input.zip"
        with (output / "runner.log").open("wb") as log:
            subprocess.run(ssh + [shlex.join(["mkdir", "-p", remote])], check=True, timeout=45,
                           stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, **child)
            subprocess.run(scp + [str(package), f"{profile['host']}:{remote}/input.zip"],
                           check=True, timeout=600, stdin=subprocess.DEVNULL,
                           stdout=log, stderr=subprocess.STDOUT, **child)
            code = Path(__file__).with_name("remote.py").read_bytes()
            args = [profile["python"], "-", remote, profile["repo"], profile["config"],
                    profile["semantic_model"], str(profile.get("interval", 1)), profile.get("device", "cuda")]
            remote_run = subprocess.run(ssh + [shlex.join(args)], input=code,
                                        timeout=5500, stdout=log, stderr=subprocess.STDOUT, **child)
            if remote_run.returncode:
                subprocess.run(scp + [f"{profile['host']}:{remote}/boxfusion.log", str(output / "boxfusion.log")],
                               timeout=45, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, **child)
                raise RuntimeError(f"BoxFusion 服务器运行失败（退出码 {remote_run.returncode}）")
            for name, relative in (
                ("DONE.json", "DONE.json"), ("zmq_scene_graph.json", "published/zmq_scene_graph.json"),
                ("zmq_scene_graph.archive.json", "published/zmq_scene_graph.archive.json"),
            ):
                pending = output / (name + ".download")
                subprocess.run(scp + [f"{profile['host']}:{remote}/{relative}", str(pending)],
                               check=True, timeout=180, stdin=subprocess.DEVNULL,
                               stdout=log, stderr=subprocess.STDOUT, **child)
                pending.replace(output / name)
        receipt = json.loads((output / "DONE.json").read_text(encoding="utf-8"))
        graph = json.loads((output / "zmq_scene_graph.json").read_text(encoding="utf-8"))
        if (receipt.get("status") != "DONE" or receipt["frame_count"] != prepared["frame_count"]
                or graph.get("coordinate_frame_id") != prepared["coordinate_frame_id"]):
            raise ValueError("场景图回执与封存批次不一致")
