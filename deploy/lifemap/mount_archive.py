#!/usr/bin/env python3
"""Expose one pre-provisioned data directory on a persistent Linux volume.

Run from the administrator's trusted startup script before starting the worker.
Never create or populate the archive here. A missing volume is a hard failure.
"""
import argparse
import os
from pathlib import Path
import pwd
import stat
import subprocess


def check(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def mount(volume, source, target, user):
    check(os.geteuid() == 0, "Only the system administrator can bind the volume")
    uid = pwd.getpwnam(user).pw_uid
    check(uid != 0, "Use a non-root worker")
    for path in (volume, source, target):
        check(path.is_absolute() and path.resolve(strict=True) == path and path.is_dir(),
              "A real, absolute directory is required")
    check(volume.is_mount() and volume != Path("/") and source.parent == volume,
          "Persistent volume is unavailable")
    check(volume.stat().st_uid == 0 and not volume.stat().st_mode & 0o022,
          "Volume must be managed by root")
    check(source.stat().st_dev == volume.stat().st_dev and source.stat().st_uid == uid
          and stat.S_IMODE(source.stat().st_mode) == 0o700, "Unexpected source permissions")
    check(volume not in target.parents and target not in volume.parents, "Nested target")
    for parent in target.parents:
        check(parent.stat().st_uid == 0 and not parent.stat().st_mode & 0o022,
              "Untrusted destination ancestor")
    if not os.path.samefile(source, target):
        check(not target.is_mount() and target.stat().st_uid == 0 and not any(target.iterdir()),
              "Refusing to cover an existing directory")
        subprocess.run(["mount", "--bind", str(source), str(target)], check=True)
        try:
            subprocess.run(["mount", "-o", "remount,bind,nosuid,nodev,noexec", str(target)], check=True)
        except Exception:
            subprocess.run(["umount", str(target)], check=True)
            raise
    check(os.path.samefile(source, target), "Wrong backing directory")
    flags = os.statvfs(target).f_flag
    for bit in (os.ST_NOSUID, os.ST_NODEV, os.ST_NOEXEC):
        check(flags & bit, "Missing mount restriction")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for arg in ("volume", "source", "target"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("user")
    mount(**vars(parser.parse_args()))
