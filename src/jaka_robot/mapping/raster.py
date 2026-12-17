"""Import raster maps and merge them in an explicitly specified shared frame."""

from base64 import b64decode
from io import BytesIO
import json
import math
import os
from pathlib import Path
import secrets
import tempfile
import time

from PIL import Image, UnidentifiedImageError

from jaka_robot.mapping.archive import png


MAX_PIXELS = 40_000_000
MAX_UPLOAD_BYTES = 9 * 1024**2


def measures(values):
    if (not all(type(value) in (int, float) and math.isfinite(value) for value in values)
            or any(abs(value) > 10_000 for value in values)):
        raise ValueError("坐标和角度须为有限数值")
    return values


def save_raster(archive, image, geometry, *, source):
    batch = time.strftime("%Y%m%d-%H%M%S", time.gmtime()) + "-" + secrets.token_hex(3)
    archive.root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".raster-", dir=archive.root) as directory:
        target = Path(directory) / batch
        target.mkdir()
        (target / "map.png").write_bytes(png(image))
        x, y = geometry["origin"]
        (target / "map.yaml").write_text(f"image: map.png\nresolution: {geometry['resolution']}\n"
            f"origin: [{x}, {y}, 0.0]\nnegate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.196\n", encoding="utf-8")
        manifest = {"id": batch, "status": "sealed", "finished": time.time(), "raster_source": source,
                    "occupancy_grid": {**geometry, "frame": "slam_map", "image": "map.png", "metadata": "map.yaml"}}
        (target / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
        os.rename(target, archive.root / batch)
    return archive.describe(batch)


def occupancy(image):
    palette = [0 if value < 51 else 254 if value >= 250 else 205 for value in range(256)]
    return image.convert("L").point(palette)


def import_png(archive, settings):
    x, y, resolution = measures((settings.get("x"), settings.get("y"), settings.get("resolution")))
    payload = settings.get("png")
    if not .01 <= resolution <= 1 or not isinstance(payload, str):
        raise ValueError("请输入 0.01–1 m/像素的分辨率并选择 PNG")
    if len(payload) > ((MAX_UPLOAD_BYTES + 2) // 3) * 4:
        raise ValueError("地图 PNG 不得大于 9 MiB")
    try:
        with Image.open(BytesIO(b64decode(payload, validate=True))) as source:
            width, height = source.size
            if source.format != "PNG" or width * height > MAX_PIXELS:
                raise ValueError("请选择尺寸合适的 PNG 占据地图")
            image = occupancy(source)
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError) as exc:
        raise ValueError("无法读取 PNG 占据地图") from exc
    return save_raster(archive, image, {"width": width, "height": height, "origin": [x, y],
                                       "resolution": resolution}, source="png")


def merge_maps(archive, reference, settings):
    from PIL import ImageChops

    other = settings.get("other")
    if reference == other:
        raise ValueError("请选择另一张地图")
    dx, dy, degrees = measures((settings.get("x"), settings.get("y"), settings.get("angle")))
    with archive.lock:
        first, rev1, raw1 = archive.snapshot(reference)
        second, rev2, raw2 = archive.snapshot(other)
        if settings.get("revision") != rev1:
            raise ValueError("主地图已修改，请重新读取后合并")
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    ax, ay = first["origin"]
    bx, by = second["origin"]
    res, res2 = first["resolution"], second["resolution"]
    ar, at = ax + first["width"] * res, ay + first["height"] * res
    br, bt = bx + second["width"] * res2, by + second["height"] * res2
    corners = [(c*x - s*y + dx, s*x + c*y + dy) for x in (bx, br) for y in (by, bt)]
    xs, ys = zip(*corners)
    left = ax + math.floor((min(ax, *xs) - ax) / res + 1e-9) * res
    bottom = ay + math.floor((min(ay, *ys) - ay) / res + 1e-9) * res
    width = math.ceil((max(ar, *xs) - left) / res - 1e-9)
    height = math.ceil((max(at, *ys) - bottom) / res - 1e-9)
    if not (1 <= width * height <= MAX_PIXELS):
        raise ValueError("合并后的地图面积过大，请核对偏移和角度")
    top = bottom + height * res
    with Image.open(BytesIO(raw1)) as source1, Image.open(BytesIO(raw2)) as source2:
        a = Image.new("L", (width, height), 205)
        a.paste(occupancy(source1), (round((ax-left)/res), round((top-at)/res)))
        b = occupancy(source2).transform((width, height), Image.Transform.AFFINE,
            (c*res/res2, -s*res/res2, (c*(left-dx)+s*(top-dy)-bx)/res2,
             s*res/res2, c*res/res2, (bt+s*(left-dx)-c*(top-dy))/res2),
            resample=Image.Resampling.NEAREST, fillcolor=205)
        combined = ImageChops.lighter(a, b)
        obstacles = ImageChops.darker(a, b).point([255] + [0]*255)
        combined.paste(0, (0, 0, width, height), obstacles)
    return save_raster(archive, combined, {"width": width, "height": height, "origin": [left, bottom],
                         "resolution": res}, source={"reference": reference, "reference_revision": rev1,
                         "other": other, "other_revision": rev2, "transform": [dx, dy, degrees]})
