"""Small immutable records, shared by the robot and the archive worker."""
from pathlib import Path
import hashlib
import json
import os
import re
import tempfile

BATCH = r'[0-9]{8}-[0-9]{6}-[a-f0-9]{6}'
VERSION = r'V[1-9]\d{0,6}\.\d{1,8}'
HEX = r'[0-9a-f]{64}'


def require(value, message):
    if not value:
        raise ValueError(message)


def checked(value, pattern):
    require(isinstance(value, str) and re.fullmatch(pattern, value), "无效的数据编号")
    return value


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    with path.open(encoding="utf8") as src:
        return [json.loads(line) for line in src if line.strip()]


def encode(data):
    return json.dumps(data, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(',', ':')).encode()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(file):
    h = hashlib.sha256()
    with Path(file).open('rb') as f:
        for part in iter(lambda: f.read(1024*1024), b''):
            h.update(part)
    return h.hexdigest()


def write(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".pending-", delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(data if isinstance(data, bytes) else encode(data))
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            f.close()
            tmp.unlink(missing_ok=True)
            raise
    try:
        os.replace(tmp, path)
        if os.name == 'posix':
            fd = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
    finally:
        tmp.unlink(missing_ok=True)


def pair_files(row):
    stem = checked(Path(row["rgb_path"]).stem, r'\d{1,14}\.\d{1,10}')
    require(Path(row["depth_path"]).name == stem + ".png", "彩色与深度帧名不对应")
    return ["rgb/"+stem+".jpg", "depth/"+stem+".png", "depth_preview/"+stem+".jpg", "evidence/"+stem+".json"]
