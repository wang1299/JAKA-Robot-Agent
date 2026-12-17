"""Export an existing registered atlas for InfiniSplat_v3 pose inference, without uploading media."""
import argparse
import json
from pathlib import Path
import shutil

import numpy as np
from PIL import Image


def export(atlas, output, session=None, frames=None):
    scene = json.loads((atlas / "scene.json").read_bytes())
    records = [json.loads(line) for line in (atlas / "metadata.jsonl").read_bytes().splitlines()]
    if len(records) != scene["frames"] or len(records) != len(scene["pictures"]):
        raise ValueError("Atlas frame count mismatch")
    if session is not None:
        records = [rec for rec in records if rec["session"] == session]
    if frames is not None:
        if len(set(frames)) != len(frames) or any(i < 0 or i >= len(records) for i in frames):
            raise ValueError("Select unique, zero-based frame indices inside the chosen session")
        records = [records[i] for i in frames]
    if len(records) < 2:
        raise ValueError("At least two overlapping views are needed")
    labels = []
    cameras = {"num_cameras":len(records), "extrinsics":[], "intrinsics":[]}
    files = []
    for index, row in enumerate(records):
        frame, name = row["frame_id"], Path(row["rgb_path"]).name
        if (row["coordinate_frame_id"] != scene["coordinate"] or name != scene["pictures"][frame]
                or Path(name).suffix.lower() not in (".jpg",".jpeg",".png")):
            raise ValueError(f"Invalid image or coordinate frame at {frame}")
        path = atlas / "rgb" / name
        k = scene["sessions"][row["session"]]["camera"]
        with Image.open(path) as image:
            if image.size != (k["W"],k["H"]):
                raise ValueError(f"Calibration size mismatch at {frame}")
            image.verify()
        T = np.asarray(row["pose_4x4"], dtype=float)
        K = np.array([[k["fx"],0,k["cx"]],[0,k["fy"],k["cy"]],[0,0,1]], dtype=float)
        if not (T.shape == (4,4) and np.isfinite(T).all() and np.allclose(T[3],[0,0,0,1])
                and np.allclose(T[:3,:3].T @ T[:3,:3], np.eye(3), atol=.001)
                and abs(np.linalg.det(T[:3,:3])-1)<.001 and np.isfinite(K).all()
                and k["fx"]>0 and k["fy"]>0 and 0<k["cx"]<k["W"] and 0<k["cy"]<k["H"]):
            raise ValueError(f"Invalid camera at {frame}")
        # These are the same OpenCV camera-to-world matrices used to unproject the RGB-D atlas.
        key = f"{index:06d}"
        for group, mat in (("extrinsics", T), ("intrinsics", K)):
            cameras[group].append(dict(camera_id=key, matrix=mat.tolist()))
        labels.append(dict(camera_id=key,frame=frame,session=row["session"],photo=name))
        files.append((path, key + path.suffix.lower()))
    output.mkdir(parents=True, exist_ok=False)
    images = output / "images"
    images.mkdir()
    for path, filename in files:
        shutil.copyfile(path, images / filename)
    for key, obj in (("prior_camera", cameras), ("source_frames", dict(coordinate=scene["coordinate"],frames=labels))):
        (output / (key+".json")).write_text(json.dumps(obj, allow_nan=False, indent=2), encoding="utf-8")
    print(output, len(records), "views")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("atlas", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--session", type=int, choices=[0,1])
    parser.add_argument("--frames", nargs="+", type=int, help="zero-based indices after selecting the session")
    export(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
