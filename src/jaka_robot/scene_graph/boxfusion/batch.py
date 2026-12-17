"""Prepare a sealed workbench batch in its optimized SLAM map frame."""

from bisect import bisect_right
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

from jaka_robot.mapping.slam.laser import compose, relative
from jaka_robot.scene_graph.protocol import camera_pose


def interpolate(times, poses, timestamp, *, hold=False):
    index = bisect_right(times, timestamp)
    if index and times[index - 1] == timestamp:
        return poses[index - 1]
    if not 0 < index < len(times):
        if hold and index:
            return poses[-1]
        raise ValueError("曝光时间超出位姿记录范围")
    before, after = times[index - 1:index + 1]
    if not hold and after - before > .5:
        raise ValueError("曝光附近缺少连续的里程计记录")
    a, b = poses[index - 1:index + 1]
    ratio = (timestamp - before) / (after - before)
    return (
        a[0] + ratio * (b[0] - a[0]),
        a[1] + ratio * (b[1] - a[1]),
        a[2] + ratio * math.remainder(b[2] - a[2], math.tau),
    )


def read_rows(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def odometry(path):
    # Same topic, header timestamp and pose convention as the live workbench.
    from jaka_robot.mapping.workspace import pose, stamp

    result = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            entry = json.loads(line)["rosbridge"]
            if entry["topic"] == "/sensors_fusion/odom":
                msg = entry["msg"]
                body = msg["pose"]["pose"]
                result[stamp(msg)] = pose(body["position"], body["orientation"])
    return zip(*sorted(result.items()), strict=True)


def prepare_batch(batch, archive):
    batch = Path(batch)
    manifest = json.loads((batch / "manifest.json").read_text(encoding="utf-8"))
    if manifest["status"] != "sealed" or not manifest.get("trajectory_saved"):
        raise ValueError("请先封存包含 SLAM 轨迹的采集批次")
    trajectory_file = batch / "slam_trajectory.jsonl"
    trajectory = read_rows(trajectory_file)
    keys = {row["timestamp"]: compose(row["slam_pose"], relative(row["odom_pose"], (0, 0, 0)))
            for row in trajectory}
    if not keys:
        raise ValueError("SLAM 轨迹没有关键帧")
    key_times, corrections = zip(*sorted(keys.items()), strict=True)
    try:
        odom_times, odom_poses = odometry(batch / "rosbridge.jsonl")
    except ValueError as exc:
        raise ValueError("缺少已记录的 ROS 里程计") from exc
    data = batch / "received_frames"
    frames = read_rows(data / "metadata.jsonl")
    if not frames or len(frames) != manifest.get("photos"):
        raise ValueError("封存的 RGB-D 数量与采集索引不一致")
    frame_id = f"workbench-slam:{batch.name}:{hashlib.sha256(trajectory_file.read_bytes()).hexdigest()[:12]}"

    frames.sort(key=lambda row: row["timestamp"])
    converted, files = [], []
    camera = None
    for index, row in enumerate(frames):
        stamp = row["timestamp"]
        if not math.isfinite(stamp) or (converted and stamp <= converted[-1]["timestamp"]):
            raise ValueError("RGB-D 曝光时间存在重复或无效值")
        paths = {key: PurePosixPath(row[key]).name for key in ("rgb_path", "depth_path")}
        evidence = json.loads((data / "evidence" / (Path(paths["rgb_path"]).stem + ".json"))
                              .read_text(encoding="utf-8"))
        if (evidence["frame_id"] != row["frame_id"] or evidence["rgb_timestamp"] != stamp
                or evidence["alignment"] != "depth_to_color" or evidence["depth_unit"] != "millimeter"):
            raise ValueError(f"第 {row['frame_id']} 帧的配对或深度计量证据不一致")
        matrix = evidence["effective_intrinsics_k"]
        profile = evidence["actual_stream_profiles"]["color"]
        candidate_camera = dict(W=profile["width"], H=profile["height"], fx=matrix[0][0], fy=matrix[1][1],
                                cx=matrix[0][2], cy=matrix[1][2], png_depth_scale=1000.0)
        if matrix != evidence["aligned_depth_intrinsics_k"] or (
                camera is not None and candidate_camera != camera):
            raise ValueError("同一个 BoxFusion 批次必须使用同一套已对齐的相机内参")
        camera = candidate_camera
        corrected = compose(interpolate(key_times, corrections, stamp, hold=True),
                            interpolate(odom_times, odom_poses, stamp))
        pose = camera_pose(list(map(float, corrected)), evidence["t_camera_to_body"])
        converted.append(dict(frame_id=index, source_frame_id=row["frame_id"], timestamp=stamp,
                              rgb_path="rgb/" + paths["rgb_path"], depth_path="depth/" + paths["depth_path"],
                              pose_4x4=pose, coordinate_frame_id=frame_id))
        for folder, name in (("rgb", paths["rgb_path"]), ("depth", paths["depth_path"])):
            path = data / folder / name
            if not path.is_file() or not path.stat().st_size:
                raise ValueError(f"第 {row['frame_id']} 帧缺少 {folder} 文件")
            files.append((path, f"{folder}/{name}"))

    summary = {"batch_id": batch.name, "frame_count": len(converted),
               "coordinate_frame_id": frame_id, "camera": camera}
    pending = archive.with_suffix(".pending")
    try:
        with ZipFile(pending, "w") as package:
            for path, name in files:
                package.write(path, name)
            package.writestr("metadata.jsonl", "".join(json.dumps(row, allow_nan=False) + "\n" for row in converted))
            package.writestr("workbench_input.json", json.dumps(summary, allow_nan=False))
        pending.replace(archive)
    finally:
        pending.unlink(missing_ok=True)
    return summary
