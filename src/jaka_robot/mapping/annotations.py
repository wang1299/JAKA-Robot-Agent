"""Named points and vector layers for a sealed map."""

from hashlib import sha256
import json
import math
import re
import secrets

from jaka_robot.mapping.archive import atomic_write


KINDS = {"point": (1, 1), "wall": (2, 96), "zone": (3, 96), "route": (2, 96)}
POINT_TYPES = {"normal", "charge", "lift_out", "lift_in", "lift_wait", "door", "slow"}
ZONE_TYPES = {"keepout", "slow", "slope", "drop", "lift", "note"}
ROUTE_TYPES = {"one_way", "two_way"}
TAG_ID = re.compile(r"[a-f0-9]{16}")


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def normalized_annotation(raw, geometry):
    if not isinstance(raw, dict):
        raise ValueError("标注格式无效")
    name, kind, vertices = raw.get("name"), raw.get("kind"), raw.get("vertices")
    if not isinstance(name, str) or not name.strip() or len(name.strip()) > 40 or not name.isprintable():
        raise ValueError("请填写 1–40 个字符的标注名称")
    if not isinstance(kind, str) or kind not in KINDS:
        raise ValueError("标注类型无效")
    low, high = KINDS[kind]
    if not isinstance(vertices, list) or not low <= len(vertices) <= high:
        raise ValueError(f"此标注需要 {low}–{high} 个点")
    left, bottom = geometry["origin"]
    right = left + geometry["width"] * geometry["resolution"]
    top = bottom + geometry["height"] * geometry["resolution"]
    positions = []
    for pair in vertices:
        if not isinstance(pair, list) or len(pair) != 2 or not all(number(n) for n in pair):
            raise ValueError("标注坐标无效")
        x, y = pair
        if not (left <= x < right and bottom <= y < top):
            raise ValueError("标注坐标超出地图")
        positions.append([x, y])
    if kind != "point" and len({tuple(pair) for pair in positions}) != len(positions):
        raise ValueError("请移除重复的顶点")
    if kind == "zone":
        area = sum(a[0] * b[1] - a[1] * b[0] for a, b in zip(positions, positions[1:] + positions[:1]))
        if abs(area) < geometry["resolution"] ** 2:
            raise ValueError("区域面积太小，请选择不在同一直线上的顶点")
    subtype = raw.get("subtype")
    allowed = {"point": POINT_TYPES, "zone": ZONE_TYPES, "route": ROUTE_TYPES, "wall": {"wall"}}[kind]
    if not isinstance(subtype, str) or subtype not in allowed:
        raise ValueError("标注属性无效")
    note = raw.get("note", "")
    if not isinstance(note, str) or len(note) > 180:
        raise ValueError("备注最多 180 个字符")
    result = {"name": name.strip(), "kind": kind, "subtype": subtype, "vertices": positions, "note": note.strip()}
    if kind == "point":
        yaw = raw.get("yaw", 0)
        if not number(yaw):
            raise ValueError("点位朝向无效")
        result["yaw"] = math.remainder(yaw, math.tau)
    if kind == "zone" and subtype == "slow":
        ratio = raw.get("ratio")
        if not number(ratio) or not .1 <= ratio <= 1:
            raise ValueError("限速比例应为 10%–100%")
        result["ratio"] = ratio
    return result


class MapAnnotations:
    def __init__(self, archive):
        self.archive = archive

    def _file(self, batch):
        return self.archive.folder(batch) / "annotations.json"

    def state(self, batch):
        with self.archive.lock:
            self.archive.manifest(batch)
            path = self._file(batch)
            raw = path.read_bytes() if path.is_file() else b"[]"
            return {"revision": sha256(raw).hexdigest(), "items": json.loads(raw)}

    def change(self, batch, settings):
        with self.archive.lock:
            geometry = self.archive.manifest(batch)["occupancy_grid"]
            current = self.state(batch)
            if settings.get("revision") != current["revision"]:
                raise ValueError("此批次的标注已变化，请重新读取")
            items = current["items"]
            operation, key = settings.get("operation"), settings.get("id")
            if key is not None and (not isinstance(key, str) or not TAG_ID.fullmatch(key)):
                raise ValueError("标注编号无效")
            index = next((i for i, item in enumerate(items) if item["id"] == key), None)
            if key is not None and index is None:
                raise ValueError("找不到该标注")
            if operation == "delete" and index is not None:
                if items[index].get("native"):
                    raise ValueError("请先从底盘撤回该标注")
                del items[index]
            elif operation == "save":
                entry = normalized_annotation(settings.get("item"), geometry)
                if any(row["kind"] == entry["kind"] and row["name"] == entry["name"] and row["id"] != key
                       for row in items):
                    raise ValueError("同类型已有这个名称")
                entry["id"] = key or secrets.token_hex(8)
                if index is None:
                    if len(items) >= 500:
                        raise ValueError("此地图的标注数量达到上限")
                    items.append(entry)
                else:
                    if items[index].get("native"):
                        if items[index]["kind"] != entry["kind"]:
                            raise ValueError("更换类型前请先从底盘撤回")
                        entry["native"] = items[index]["native"]
                        entry["native"]["dirty"] = True
                    items[index] = entry
            else:
                raise ValueError("标注操作无效")
            self._save(batch, items)
            return self.state(batch)

    def sync(self, batch, settings, write_native):
        with self.archive.lock:
            current = self.state(batch)
            if settings.get("revision") != current["revision"]:
                raise ValueError("此批次的标注已变化，请重新读取")
            entry = next((row for row in current["items"] if row["id"] == settings.get("id")), None)
            if entry is None:
                raise ValueError("请选择要操作的标注")
            operation = settings.get("operation")
            if operation == "unpublish" and not entry.get("native"):
                raise ValueError("该标注还未发布")
            if operation not in ("publish", "unpublish"):
                raise ValueError("发布操作无效")
            target = write_native(entry, remove=operation == "unpublish")
            if target:
                entry["native"] = target
            else:
                entry.pop("native", None)
            self._save(batch, current["items"])
            return self.state(batch)

    def _save(self, batch, items):
        atomic_write(self._file(batch), json.dumps(items, ensure_ascii=False, indent=2).encode())
