"""Import pre-workbench RGB-D archives with chassis-map poses. No synthetic laser tracks."""
from pathlib import Path
from zipfile import ZipFile, ZIP_STORED
import argparse
import json
import hashlib
import io
import math

import numpy as np
from PIL import Image


def unpack(paths, dest, camera):
    dest.mkdir(parents=True, exist_ok=False)
    for kind in ("rgb", "depth"):
        (dest/kind).mkdir()
    rows, groups = [], []
    for index, path in enumerate(paths):
        with ZipFile(path) as z:
            files = set(z.namelist())
            lines = z.read("received_frames/metadata.jsonl").splitlines()
            count = 0
            for line in lines:
                if not line.strip():
                    continue
                row = json.loads(line)
                stamp = row["timestamp"]
                pose = np.asarray(row["pose_4x4"])
                if (pose.shape != (4, 4) or not np.isfinite(pose).all() or not math.isfinite(stamp)
                        or not np.allclose(pose[3], [0, 0, 0, 1]) or not np.allclose(
                            pose[:3,:3].T @ pose[:3,:3], np.eye(3), atol=.002)
                        or not np.allclose(pose[:2,3], row["chassis_xyz"][:2], atol=.02)):
                    raise ValueError("Invalid pose")
                entry = dict(timestamp=stamp, pose_4x4=pose.tolist(), frame_id=len(rows),
                             source_frame_id=row["frame_id"], session=index)
                for kind, ext in (("rgb","jpg"), ("depth","png")):
                    src = row[kind+"_path"]
                    key = f"{kind}/{stamp:.6f}.{ext}"
                    if src != "received_frames/" + key or src not in files or z.getinfo(src).file_size > 16000000:
                        raise ValueError("Image timestamp or path mismatch")
                    data = z.read(src)
                    with Image.open(io.BytesIO(data)) as img:
                        if img.size != (camera["W"], camera["H"]) or (kind=="depth" and data[24:26]!=b"\x10\x00"):
                            raise ValueError("Image format mismatch")
                        img.load()
                    with (dest/key).open("xb") as f:
                        f.write(data)
                    entry[kind+"_path"] = key
                rows.append(entry)
                count += 1
            groups.append({"session":index, "frames":count, "sha256":hashlib.sha256(path.read_bytes()).hexdigest()})
    write_rows(dest, rows)
    (dest/"sessions.json").write_text(json.dumps(dict(camera=camera, groups=groups), indent=2))
    return rows


def write_rows(dest, rows):
    (dest/"metadata.jsonl").write_text("".join(json.dumps(r, allow_nan=False)+"\n" for r in rows),
                                      encoding="utf-8")


def package(dest, frame_id, batch_id, group):
    info = json.loads((dest/"sessions.json").read_text())
    selected = [json.loads(line) for line in (dest/"metadata.jsonl").read_text().splitlines()]
    rows = [r for r in selected if r["session"] == group]
    if not rows:
        raise ValueError("Empty session")
    with ZipFile(dest/f"session-{group}.zip","w",compression=ZIP_STORED) as z:
        for i,row in enumerate(rows):
            row.update(frame_id=i, coordinate_frame_id=frame_id)
            for k in ("rgb_path","depth_path"):
                z.write(dest/row[k], row[k])
        z.writestr("metadata.jsonl","".join(json.dumps(r)+"\n" for r in rows))
        z.writestr("workbench_input.json",json.dumps(dict(batch_id=batch_id, frame_count=len(rows),
                    coordinate_frame_id=frame_id, camera=info["camera"])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("inputs", nargs="+", type=Path)
    args=parser.parse_args()
    # Intrinsics in the original Nov 30 graph and Dec 3 replay configuration.
    K=dict(W=1280, H=800, fx=629.62, fy=631.46, cx=629.54, cy=413.26, png_depth_scale=1000.)
    rows=unpack(args.inputs, args.output, K)
    print(len(rows), "validated RGB-D pairs")
