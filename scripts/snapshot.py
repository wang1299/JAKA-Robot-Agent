"""Generate the source inventory from Git's index without including local runtime files."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
INVENTORY = Path("docs/SOURCE-SNAPSHOT.json")


def git(*args, data=None):
    return subprocess.check_output(["git", *args], cwd=ROOT, input=data)


def render():
    paths = [item.decode() for item in git("ls-files", "-z").split(b"\0") if item]
    paths = [name for name in paths if name != INVENTORY.as_posix()]
    revisions = "".join(f":{name}\n" for name in paths).encode()
    blobs = io.BytesIO(git("cat-file", "--batch", data=revisions))
    hashes = {}
    for path in paths:
        header = blobs.readline().split()
        if len(header) != 3 or header[1] != b"blob":
            raise ValueError(f"Missing index entry for {path}")
        content = blobs.read(int(header[2]))
        if blobs.read(1) != b"\n":
            raise ValueError(f"Incomplete Git output for {path}")
        hashes[path] = hashlib.sha256(content).hexdigest()
    entries = {
        "cli": "main.py",
        "commands": "src/jaka_robot/cli.py",
        "agent": "src/jaka_robot/web/server.py",
        "mapping": "src/jaka_robot/mapping/workbench.py",
        "replay": "demo/index.html",
        "search": "src/jaka_robot/retrieval/sahi/server.py",
        "map_queue": "deploy/server/map_queue.py",
    }
    if not set(entries.values()).issubset(hashes):
        raise ValueError("An entry point is missing from the index")
    inventory = {
        "scope": "Git blob contents except this manifest",
        "entrypoints": entries,
        "sha256": hashes,
    }
    return (json.dumps(inventory, ensure_ascii=False, indent=2) + "\n").encode()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true", help="Verify the inventory against the index"
    )
    args = parser.parse_args()
    contents = render()
    if args.check:
        if git("show", ":" + INVENTORY.as_posix()) != contents:
            raise SystemExit(
                "Inventory out of date. Regenerate and stage docs/SOURCE-SNAPSHOT.json."
            )
    else:
        (ROOT / INVENTORY).write_bytes(contents)
    print("Verified" if args.check else "Generated", INVENTORY)
