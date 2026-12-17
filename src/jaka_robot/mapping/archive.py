"""Inspect and repair sealed occupancy maps without overwriting the scan evidence."""

from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
import re
import os
import secrets
import time
import tempfile
import threading
from zipfile import ZIP_STORED, ZipFile

BATCH_ID = re.compile(r"[0-9]{8}-[0-9]{6}-[0-9a-f]{6}")
PAINT_VALUES = {"occupied": 0, "free": 254, "unknown": 205}
HISTORY_LIMIT = 12


def atomic_write(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as output:
        pending = Path(output.name)
        try:
            output.write(data)
            output.close()
            pending.replace(path)
        finally:
            pending.unlink(missing_ok=True)


def png(image):
    with BytesIO() as output:
        image.save(output, format="PNG")
        return output.getvalue()


class MapArchive:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.lock = threading.RLock()

    def folder(self, name):
        if not isinstance(name, str) or not BATCH_ID.fullmatch(name):
            raise ValueError("建图批次编号无效")
        path = (self.root / name).resolve()
        if path.parent != self.root:
            raise ValueError("建图批次路径无效")
        return path

    def manifest(self, name):
        folder = self.folder(name)
        try:
            data = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        except FileNotFoundError as exc:
            raise ValueError("没有此封存批次") from exc
        if (not isinstance(data, dict) or data.get("id") != name or
                data.get("status") != "sealed" or not isinstance(data.get("occupancy_grid"), dict)):
            raise ValueError("该批次没有可用的封存地图")
        return data

    def title(self, name):
        source = self.folder(name) / "display_name.txt"
        return source.read_text(encoding="utf-8") if source.is_file() else ""

    def library(self, name, operation, settings):
        """Local working copies never inherit hardware bindings or controller state."""
        with self.lock:
            grid, revision, image = self.snapshot(name)
            if settings.get("revision") != revision:
                raise ValueError("此地图已修改，请重新读取")
            if operation == "rename":
                title = settings.get("title")
                if not isinstance(title, str) or not title.isprintable() or len(title.strip()) > 32:
                    raise ValueError("请使用不超过 32 个字符的名称")
                atomic_write(self.folder(name) / "display_name.txt", title.strip().encode("utf-8"))
                return name
            if operation != "duplicate":
                raise ValueError("未知地图操作")
            new = time.strftime("%Y%m%d-%H%M%S", time.gmtime()) + "-" + secrets.token_hex(3)
            with tempfile.TemporaryDirectory(dir=self.root) as staging:
                folder = Path(staging) / new
                folder.mkdir()
                for path, data in self.package_files(name, grid, image).items():
                    (folder / path).write_bytes(data)
                (folder / "display_name.txt").write_text((self.title(name) or name)[:28] + " 副本", encoding="utf-8")
                info = {"id": new, "status": "sealed", "finished": time.time(), "occupancy_grid": grid,
                        "raster_source": "duplicate", "source_batch": name, "source_revision": revision}
                (folder / "manifest.json").write_text(json.dumps(info), encoding="utf-8")
                os.rename(folder, self.folder(new))
            return new

    def package_files(self, name, grid, image):
        path = self.folder(name) / "annotations.json"
        rows = json.loads(path.read_bytes()) if path.exists() else []
        for row in rows:
            row.pop("native", None)
        x, y = grid["origin"]
        metadata = (f"image: map.png\nresolution: {grid['resolution']}\norigin: [{x}, {y}, 0.0]\n"
                    "negate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.196\n")
        return {"map.png": image, "map.yaml": metadata.encode(),
                "annotations.json": json.dumps(rows, ensure_ascii=False).encode()}

    def package(self, name):
        with self.lock, BytesIO() as stream:
            grid, revision, image = self.snapshot(name)
            with ZipFile(stream, "w", ZIP_STORED) as archive:
                for path, data in self.package_files(name, grid, image).items():
                    archive.writestr(path, data)
                archive.writestr("map_info.json", json.dumps(dict(batch=name, title=self.title(name),
                                                                   revision=revision, grid=grid), ensure_ascii=False))
            return stream.getvalue()

    def list(self):
        rows = []
        if self.root.is_dir():
            for path in sorted(self.root.iterdir(), reverse=True):
                if not BATCH_ID.fullmatch(path.name):
                    continue
                try:
                    info = self.manifest(path.name)
                except (ValueError, OSError):
                    continue
                rows.append({"id": path.name, "title": self.title(path.name), "continued_from": info.get("continued_from"),
                             "checkpoint_from": info.get("checkpoint_from"),
                             "imported_from_chassis": info.get("imported_from_chassis", False),
                             "raster_source": info.get("raster_source"),
                             "finished": info.get("finished")})
        return rows

    def history(self, name):
        seen, history = set(), []
        while name is not None:
            if name in seen:
                raise ValueError("批次续扫记录存在循环引用")
            seen.add(name)
            info = self.manifest(name)
            log = self.folder(name) / "rosbridge.jsonl"
            if not log.is_file():
                raise ValueError("批次缺少原始激光记录")
            history.append((log, info.get("resume_pose")))
            name = info.get("continued_from")
        return list(reversed(history))

    def image_bytes(self, name, *, original=False):
        with self.lock:
            folder = self.folder(name)
            self.manifest(name)
            if original:
                return (folder / "map.png").read_bytes()
            history = folder / "map_edits.zip"
            if history.is_file():
                with ZipFile(history) as stored:
                    return stored.read("current.png")
            edited = folder / "map_edited.png"
            return (edited if edited.is_file() else folder / "map.png").read_bytes()

    def stacks(self, directory, *, contents=True):
        history = directory / "map_edits.zip"
        if history.is_file():
            with ZipFile(history) as stored:
                groups = ([key for key in stored.namelist() if key.startswith(prefix)] for prefix in ("undo/", "redo/"))
                return tuple([stored.read(key) if contents else key for key in group] for group in groups)
        previous = directory / "map_previous.png"
        return ([previous.read_bytes() if contents else previous] if previous.is_file() else []), []

    def save_edit(self, directory, image, undo, redo):
        with BytesIO() as output:
            with ZipFile(output, "w", compression=ZIP_STORED) as stored:
                stored.writestr("current.png", image)
                for prefix, stack in (("undo", undo), ("redo", redo)):
                    for index, entry in enumerate(stack[-HISTORY_LIMIT:]):
                        stored.writestr(f"{prefix}/{index:02}.png", entry)
            atomic_write(directory / "map_edits.zip", output.getvalue())

    def snapshot(self, name):
        with self.lock:
            geometry = self.manifest(name)["occupancy_grid"]
            raw = self.image_bytes(name)
            return geometry, sha256(raw).hexdigest(), raw

    def describe(self, name):
        with self.lock:
            geometry, revision, raw = self.snapshot(name)
            directory = self.folder(name)
            last_pose = None
            trajectory = directory / "slam_trajectory.jsonl"
            if trajectory.is_file():
                with trajectory.open(encoding="utf-8") as source:
                    for line in source:
                        if line.strip():
                            last_pose = json.loads(line)["slam_pose"]
            undo, redo = self.stacks(directory, contents=False)
            manifest = self.manifest(name)
            return {"id": name, "title": self.title(name), "grid": geometry, "revision": revision,
                    "edited": raw != (directory / "map.png").read_bytes(),
                    "undo": bool(undo), "redo": bool(redo),
                    "can_resume": not (manifest.get("imported_from_chassis") or manifest.get("raster_source")),
                    "last_pose": last_pose, "continued_from": manifest.get("continued_from"),
                    "recordings": manifest.get("recordings", [])}

    def edit(self, name, settings):
        from PIL import Image, ImageDraw

        with self.lock:
            grid, revision, raw = self.snapshot(name)
            if settings.get("revision") != revision:
                raise ValueError("地图版本已变化，请重新载入")
            folder = self.folder(name)
            undo, redo = self.stacks(folder)
            mode = settings.get("mode")
            if mode == "undo":
                if not undo:
                    raise ValueError("没有可撤销的编辑")
                target = undo.pop()
                redo.append(raw)
            elif mode == "redo":
                if not redo:
                    raise ValueError("没有可重做的编辑")
                target = redo.pop()
                undo.append(raw)
            elif mode == "clean":
                from jaka_robot.mapping.finish import repair
                target = repair(raw, grid["resolution"])
                undo.append(raw)
                redo.clear()
            elif mode == "original":
                target = (folder / "map.png").read_bytes()
                undo.append(raw)
                redo.clear()
            else:
                points, radius = settings.get("points"), settings.get("radius")
                if (not isinstance(mode, str) or mode not in PAINT_VALUES or
                        type(radius) is not int or not 1 <= radius <= 30 or
                        not isinstance(points, list) or not 1 <= len(points) <= 128):
                    raise ValueError("修图笔刷参数无效")
                width, height = grid["width"], grid["height"]
                if any(not isinstance(point, list) or len(point) != 2 or
                       type(point[0]) is not int or type(point[1]) is not int or
                       not (0 <= point[0] < width and 0 <= point[1] < height) for point in points):
                    raise ValueError("修图笔刷超出地图")
                with Image.open(BytesIO(raw)) as source:
                    image = source.convert("L")
                drawer = ImageDraw.Draw(image)
                fill = PAINT_VALUES[mode]
                drawer.line([tuple(point) for point in points], fill=fill, width=radius * 2 + 1)
                for x, y in points:
                    drawer.ellipse((x-radius, y-radius, x+radius, y+radius), fill=fill)
                target = png(image)
                undo.append(raw)
                redo.clear()
            if target != raw:
                self.save_edit(folder, target, undo, redo)
            return self.describe(name)

    def check(self, name):
        from PIL import Image

        geometry, revision, raw = self.snapshot(name)
        with Image.open(BytesIO(raw)) as image:
            matches = image.size == (geometry["width"], geometry["height"])
            counts = image.convert("L").histogram()
        return {"revision": revision, "dimensions_match": matches, "free": sum(counts[250:]),
                "occupied": sum(counts[:51]), "unknown": sum(counts[51:250])}

    def inherit_edits(self, parent, child, geometry):
        from PIL import Image, ImageChops

        with self.lock:
            layers = self.folder(parent) / "annotations.json"
            if layers.is_file():
                items = json.loads(layers.read_text(encoding="utf-8"))
                for item in items:
                    item.pop("native", None)
                atomic_write(child / "annotations.json", json.dumps(items, ensure_ascii=False).encode())
            original, modified = self.image_bytes(parent, original=True), self.image_bytes(parent)
            if original == modified:
                return
            parent_grid = self.manifest(parent)["occupancy_grid"]
            resolution = geometry["resolution"]
            if not math.isclose(parent_grid["resolution"], resolution):
                raise ValueError("续扫前后地图分辨率不一致")
            dx, dy = (round((a-b) / resolution) for a, b in zip(parent_grid["origin"], geometry["origin"]))
            with (Image.open(BytesIO(original)) as source,
                  Image.open(BytesIO(modified)) as altered,
                  Image.open(child / "map.png") as current):
                previous = altered.convert("L")
                mask = ImageChops.difference(source.convert("L"), previous).point(lambda value: 255 if value else 0)
                result = current.convert("L")
                result.paste(previous, (dx, result.height - dy - previous.height), mask)
                atomic_write(child / "map_edited.png", png(result))
