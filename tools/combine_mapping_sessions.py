"""Build an offline display atlas. RGB-D coverage never becomes traversable SLAM cells."""
import argparse
from pathlib import Path
import json
import sys
import hashlib
import shutil

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rgbd_collector"))
from object_scenes import graph_items, candidates, read, save
from map_finish import survey_display


def coverage(rows, root, camera, grid, slam):
    # Work within a small local window. Rasterize horizontal lines of sight and
    # depth endpoints in the original chassis frame. No convex hull / room guess.
    m = grid["resolution"]
    def pixel(x, y):
        return np.stack([(x-grid["origin_x"])/m, slam.height-(y-grid["origin_y"])/m], axis=-1)
    centres = np.array([r["pose_4x4"] for r in rows])[:,:2,3]
    q = pixel(*centres.T).astype(int)
    if (q.min()<0 or q[:,0].max()>=slam.width or q[:,1].max()>=slam.height):
        raise ValueError("Indoor poses are outside the chosen chassis map")
    left,top = np.maximum(0,q.min(axis=0)-int(6/m))
    right,bottom = np.minimum([slam.width,slam.height],q.max(axis=0)+int(6/m))
    counts = np.zeros((bottom-top,right-left),dtype=np.uint16)
    ends = np.zeros_like(counts)
    for row,centre in zip(rows,q):
        with Image.open(root/row["depth_path"]) as img:
            depth = np.asarray(img)
        v,u=np.mgrid[0:depth.shape[0]:5,0:depth.shape[1]:4]
        z=depth[v,u]/camera["png_depth_scale"]
        xyz = np.stack([(u-camera["cx"])*z/camera["fx"], (v-camera["cy"])*z/camera["fy"], z],axis=-1)
        matrix=np.asarray(row["pose_4x4"])
        world=xyz @ matrix[:3,:3].T + matrix[:3,3]
        use=(z>.25)&(z<4.0)&(world[:,:,2]>.18)&(world[:,:,2]<2.10)
        xy=pixel(*world[use,:2].T).astype(int)-[left,top]
        xy=xy[(xy.min(1)>=0)&(xy[:,0]<counts.shape[1])&(xy[:,1]<counts.shape[0])]
        if not len(xy):
            continue
        n=np.zeros_like(counts)
        np.add.at(n, (xy[:,1],xy[:,0]),1)
        ends += (n>=4)
        local=centre-[left,top]
        xy=np.unique(xy,axis=0)
        hits=np.zeros_like(counts,dtype=bool)
        for frac in np.linspace(0,1,int(5.8/m)):
            x,y=np.rint(local+(xy-local)*frac).astype(int).T
            hits[y,x]=True
        counts+=hits
    seen=ndi.binary_closing(counts>0,iterations=2) | (ends>0)
    flat=ndi.binary_opening(seen,iterations=2)
    border=flat & ~ndi.binary_erosion(flat)
    layer=np.zeros((*counts.shape,4),dtype=np.uint8)
    layer[flat]=[251,255,253,255]
    layer[border]=[101,146,144,255]
    layer[(ends>0)&flat]=[134,157,161,255]
    layer[(ends>=2)&flat]=[65,85,92,255]
    # Preserve every wall cell in the original map.
    layer[np.asarray(slam.crop((left,top,right,bottom)))<81]=0
    img=Image.new("RGBA",slam.size)
    img.paste(Image.fromarray(layer),(int(left),int(top)))
    img.save(root/"coverage.png")
    return round(float(flat.sum())*m*m,2)


def build(root, corridor, inside, calibration, filename, reference):
    info=read(root/"sessions.json")
    rows=[json.loads(l) for l in (root/"metadata.jsonl").read_text().splitlines()]
    outdoor=[r for r in rows if r["session"]==0]
    indoor=[r for r in rows if r["session"]==1]
    if len(outdoor)+len(indoor)!=len(rows) or not indoor or not outdoor:
        raise ValueError("Two RGB-D sessions required")
    grid = read(calibration)
    slam=Image.open(filename).convert("L")
    digest=hashlib.sha256(filename.read_bytes()).hexdigest()
    if grid.get("rotation") or grid["image"]!=filename.name:
        raise ValueError("Unsupported SLAM frame")
    if digest!=grid.get("revision") or not np.allclose([grid["origin_x"],grid["origin_y"],grid["resolution"]],[-31.062,-39.2577,.03]):
        raise ValueError("Recheck coordinate registration before using a different SLAM source")
    frame="chassis-slam:"+digest[:20]
    if reference and hashlib.sha256(reference.read_bytes()).hexdigest()!="eac2f781c98e3ce39772b2c213c6f74002bc30df5d6a56d5e9e5e37920b93772":
        raise ValueError("Unvalidated reference")
    xy = np.array([r["pose_4x4"] for r in rows])[:,:2,3]
    pixels = (xy-[grid["origin_x"],grid["origin_y"]])/grid["resolution"]
    pixels[:,1]=slam.height-1-pixels[:,1]
    # The hallway graph contains named doors and waypoints. Preserve their IDs.
    hall=graph_items(read(corridor), outdoor,root,"#")
    if len({e["frame"] for obj in hall for e in obj["evidence"]}) < len(outdoor)*.5:
        raise ValueError("Too few original hallway graph observations match the data")
    rooms=[]
    if inside:
        g=read(inside)
        if g.get("coordinate_frame_id") not in {frame, "chassis-slam:eac2f781c98e3ce39772"}:
            raise ValueError("Room graph not in source map frame")
        rooms=graph_items(g,indoor,root,"I-")
        if rooms and not any(o["evidence"] for o in rooms):
            raise ValueError("No verified indoor graph observations")
    anchors=np.array([obj["xyz"][:2] for obj in rooms]).reshape(-1,2)
    anchors=(anchors-[grid["origin_x"],grid["origin_y"]])/grid["resolution"]
    anchors[:,1]=slam.height-1-anchors[:,1]
    clean,report=survey_display(filename.read_bytes(),grid["resolution"],pixels,
                                reference=reference.read_bytes() if reference else None,object_pixels=anchors)
    save(root/"survey-report.json",report)
    print("survey",report)
    area=coverage(indoor,root,info["camera"],grid,slam)
    hits=candidates(read(root/"sahi.json"),rows,info["camera"],root)
    shutil.copyfile(filename,root/"map.png")
    (root/"finished.png").write_bytes(clean)
    scene=dict(title="室外 + 室内",frames=len(rows),pictures=[Path(r["rgb_path"]).name for r in rows],
               objects=hall+rooms,candidates=hits,coverage=False,plan=grid,coordinate=frame,
               sessions=info["groups"],rescanned=True,coverage_m2=area,
               source="底盘原图 · 室外与室内实测点位",indoor_graph=bool(inside))
    save(root/"scene.json",scene)
    print("objects",len(hall),len(rooms),"evidence",*[sum(len(o["evidence"]) for o in oo) for oo in (hall,rooms)],
          "candidates",len(hits),"coverage",area)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    parser.add_argument("--outdoor-graph",type=Path,default=Path("zmq_scene_graph.json"))
    parser.add_argument("--indoor-graph",type=Path)
    parser.add_argument("--calibration",type=Path)
    parser.add_argument("--reference",type=Path,default=Path("slam.png"))
    parser.add_argument("--map",type=Path)
    args=parser.parse_args()
    build(args.directory,args.outdoor_graph,args.indoor_graph,args.calibration or args.directory/"calibration.json",args.map or args.directory/"current.png",args.reference)
