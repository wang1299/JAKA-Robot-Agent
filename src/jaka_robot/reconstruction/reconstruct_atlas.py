"""Fuse registered RGB-D frames into a compact, coloured metric point cloud."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import maximum_filter, minimum_filter
from scipy.spatial import cKDTree


def fuse(folder, step=4, voxel=.045):
    scene = json.loads((folder/"scene.json").read_bytes())
    rows = [json.loads(line) for line in (folder/"metadata.jsonl").read_bytes().splitlines()]
    if len(rows)!=scene["frames"] or [Path(r["rgb_path"]).name for r in rows]!=scene["pictures"]:
        raise ValueError("Scene frame order mismatch")
    inputs=hashlib.sha256((folder/"metadata.jsonl").read_bytes())
    coords, colors, totals = [], [], []
    for i,r in enumerate(rows):
        if r["coordinate_frame_id"]!=scene["coordinate"] or r["frame_id"]!=i:
            raise ValueError("Unregistered camera")
        k=scene["sessions"][r["session"]]["camera"]
        T=np.asarray(r["pose_4x4"])
        if T.shape!=(4,4) or not np.isfinite(T).all() or not np.allclose(T[:3,:3].T@T[:3,:3],np.eye(3),atol=.003):
            raise ValueError("Invalid camera extrinsics")
        with Image.open(folder/r["depth_path"]) as src:
            depth=np.asarray(src)
            if depth.shape!=(k["H"],k["W"]) or src.mode not in ("I","I;16"):
                raise ValueError("Depth must be a calibrated 16-bit PNG")
        v,u=np.mgrid[step//2:k["H"]:step,step//2:k["W"]:step]
        z=depth[v,u].astype(np.float32)/k["png_depth_scale"]
        # Reject mixed surfaces along occlusion edges before reprojection.
        span=maximum_filter(z,3)-minimum_filter(z,3)
        good=(z>.28)&(z<5.5)&(span<.08+.045*z)
        z,u,v=z[good],u[good],v[good]
        xyz=np.column_stack(((u-k["cx"])*z/k["fx"], (v-k["cy"])*z/k["fy"],z))@T[:3,:3].T+T[:3,3]
        keep=(xyz[:,2]>-.15)&(xyz[:,2]<3.7)
        with Image.open(folder/r["rgb_path"]) as src:
            if src.size!=(k["W"],k["H"]): raise ValueError("Unaligned RGB")
            rgb=np.asarray(src.convert("RGB"))[v[keep],u[keep]]
        if not len(rgb): raise ValueError(f"No depth for frame {i}")
        inputs.update(rgb.tobytes())
        inputs.update(depth.tobytes())
        totals.append(len(rgb))
        coords.append(xyz[keep].astype(np.float32))
        colors.append(rgb)
    points=np.concatenate(coords)
    rgb=np.concatenate(colors)
    del coords,colors
    # One point per observed voxel. Never extrapolate points to fill gaps.
    cell=np.floor(points/voxel).astype(np.int32)
    key=np.ravel_multi_index((cell-cell.min(0)).T,np.ptp(cell,axis=0)+1)
    _,inv,count=np.unique(key,return_inverse=True,return_counts=True)
    inv=inv.ravel()
    def average(array, indices):
        return np.column_stack([np.bincount(indices,weights=a)/count for a in array.T])
    xyz=average(points, inv)
    color=average(rgb, inv).round().astype(np.uint8)
    del points,rgb,inv,cell,key
    nearby=cKDTree(xyz).query_ball_point(xyz,voxel*1.85,return_length=True,workers=2)
    keep=(nearby>=5)|((count>=5)&(nearby>=3))
    xyz,color=xyz[keep],color[keep]
    lo,hi=xyz.min(0),xyz.max(0)
    center=(lo+hi)/2
    center[2]=0.
    unit=.002
    q=np.rint((xyz-center)/unit)
    if np.abs(q).max()>32767: raise ValueError("Scene outside quantized range")
    # Deterministic sample order for lower-detail interaction while dragging.
    order=np.random.default_rng(76).permutation(len(q))
    blob=q[order].astype("<i2").tobytes()+color[order].tobytes()
    model=dict(vertices=len(xyz),coordinate=scene["coordinate"],origin=center.tolist(),
               axes=np.eye(3).tolist(),spacing_m=voxel,unit_m=unit,bounds=[lo.tolist(),hi.tolist()],
               frames=len(rows),source_sha256=inputs.hexdigest(),sha256=hashlib.sha256(blob).hexdigest())
    (folder/"cloud.bin.tmp").write_bytes(blob)
    (folder/"cloud.bin.tmp").replace(folder/"cloud.bin")
    scene["model"]=model
    (folder/"scene.tmp").write_text(json.dumps(scene,ensure_ascii=False,separators=(",",":"),allow_nan=False),encoding="utf-8")
    (folder/"scene.tmp").replace(folder/"scene.json")
    print("Fused",len(rows),"frames,",sum(totals),"valid samples,",len(xyz),"voxels,",len(blob),"bytes",lo,hi)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    fuse(parser.parse_args().folder)


if __name__ == "__main__":
    main()
