"""Offline full-frame and overlapping-tile detection. Results are hypotheses, never map edits."""
from pathlib import Path
import json
import os
import sys
import time


def run(folder, weights, out):
    folder, weights, out = map(Path, (folder, weights, out))
    if not weights.is_file():
        raise FileNotFoundError("缺少本地检测权重")
    os.environ.update(YOLO_CONFIG_DIR=str(out.parent / "yolo-config"), YOLO_AUTOINSTALL="false",
                      YOLO_OFFLINE="true", OMP_NUM_THREADS="3", MKL_NUM_THREADS="3")
    from ultralytics import settings
    import torch
    from sahi import AutoDetectionModel
    from sahi.predict import get_sliced_prediction
    settings.update({"sync": False})
    torch.set_num_threads(min(os.cpu_count() or 1, 4))
    model = AutoDetectionModel.from_pretrained(model_type="ultralytics",
        model_path=str(weights), confidence_threshold=.23, device="cpu")
    rows = [json.loads(line) for line in (folder / "metadata.jsonl").read_bytes().splitlines() if line.strip()]
    result = {"detector": weights.name, "slice": 512, "overlap": .2, "images": []}
    start = time.monotonic()
    for i, row in enumerate(rows):
        file = folder / "rgb" / Path(row["rgb_path"]).name
        if not file.is_file():
            raise ValueError("缺少待检索的彩色图")
        pred = get_sliced_prediction(str(file), model, slice_height=512, slice_width=512,
            overlap_height_ratio=.2, overlap_width_ratio=.2, perform_standard_pred=True,
            postprocess_type="NMS", postprocess_match_metric="IOS", postprocess_match_threshold=.55,
            verbose=0)
        hits = [{"label": box.category.name, "score": round(float(box.score.value), 4),
                 "box": [round(float(v), 1) for v in box.bbox.to_xyxy()]}
                for box in pred.object_prediction_list]
        result["images"].append({"timestamp": row["timestamp"], "hits": hits})
        if i % 10 == 0:
            print(f"SAHI {i+1}/{len(rows)}", flush=True)
    result["seconds"] = round(time.monotonic()-start, 2)
    pending = out.with_suffix(".pending")
    pending.write_text(json.dumps(result, allow_nan=False), encoding="utf-8")
    pending.replace(out)
    print("SAHI complete", len(rows), result["seconds"], flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
