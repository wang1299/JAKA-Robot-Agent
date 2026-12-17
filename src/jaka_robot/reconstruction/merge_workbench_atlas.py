"""Merge a hallway archive and one sealed workbench batch for display only.

The selected batch supplies the room's grid, RGB-D pairs, calibrated poses,
objects and SAHI results. No entries from an earlier room import are used.
"""
import argparse
from io import BytesIO
import hashlib
import json
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from jaka_robot.paths import PROJECT_ROOT as ROOT
from jaka_robot.mapping.archive import atomic_write
from jaka_robot.mapping.finish import survey_display
from jaka_robot.scene_graph.scenes import candidates, evidence, graph_items, read, save


def records(path):
    return [json.loads(line) for line in path.read_bytes().splitlines() if line.strip()]


def align(local, origin, cell, chassis, centre, resolution):
    """SE(2) alignment of two metric occupancy grids, independent of camera extrinsics.
    Work in metres, x right / y up. The chassis pose is only a search-area hint.
    """
    from scipy.optimize import least_squares
    from scipy.ndimage import map_coordinates
    y,x=np.nonzero(local<=80)
    walls=np.column_stack((x+.5,len(local)-y-.5))*cell+origin
    fy,fx=np.nonzero(local>=235)
    free=np.column_stack((fx+.5,len(local)-fy-.5))*cell+origin
    if len(walls)<100 or len(free)<100 or resolution<.01 or cell<.01:
        raise ValueError("Too few measured features or unsupported map resolution")
    radius=5.
    pad=int(np.ceil((np.linalg.norm(walls,axis=1).max()+radius+.6)/resolution))
    x0,y0=np.rint(centre).astype(int)
    l,t=max(0,x0-pad),max(0,y0-pad)
    region=chassis[t:y0+pad+1,l:x0+pad+1]
    if not region.size or not np.any(region<=80):
        raise ValueError("No chassis walls near reported room")
    field=ndi.distance_transform_edt(region>80)*resolution
    origin_px=centre-[l,t]
    def warp(theta):
        c,s=np.cos(theta),np.sin(theta)
        return np.array([[c,s],[s,-c]])/resolution
    def distances(q, sample=walls):
        xy=sample@warp(q[0])+q[1:]+origin_px
        return map_coordinates(field,xy.T[::-1],order=1,cval=1.0)
    def quality(q):
        d=distances(q)
        xy=free@warp(q[0])+q[1:]+origin_px
        hits=map_coordinates(region,xy.T[::-1],order=0,cval=0)>234
        return float(np.mean(np.exp(-(d/.10)**2))+.4*np.mean(hits))
    grid=np.arange(-radius,radius+.001,.2)/resolution
    offsets=np.stack(np.meshgrid(grid,grid),axis=-1).reshape(-1,2)
    offsets=offsets[np.linalg.norm(offsets,axis=1)<radius/resolution]
    score=np.exp(-(field/.17)**2)
    coarse=[]
    for angle in np.deg2rad(np.arange(-180,180,3)):
        xy=walls[::max(1,len(walls)//140)]@warp(angle)+origin_px
        a,b=np.rint(xy.T[:,:,None]+offsets.T[:,None,:]).astype(int)
        samples=score[b.clip(0,len(field)-1),a.clip(0,field.shape[1]-1)]
        samples[(a<0)|(a>=field.shape[1])|(b<0)|(b>=len(field))]=0
        values=samples.mean(0)
        for i in np.argpartition(values,-3)[-3:]:
            coarse.append((values[i],np.r_[angle,offsets[i]]))
    trials=[]
    for _,start in sorted(coarse, key=lambda r:-r[0])[:24]:
        q=least_squares(distances,start,loss='cauchy',f_scale=.13,max_nfev=40).x
        trials.append((quality(q),q))
    best_score,best=max(trials,key=lambda r:r[0])
    for score,q in trials:
        if best_score-score<.025 and (np.linalg.norm(q[1:]-best[1:])*resolution>.4 or
                                      np.cos(q[0]-best[0])<np.cos(np.deg2rad(8))):
            raise ValueError("Ambiguous wall alignment, verify the room manually")
    d=distances(best)
    xy=free@warp(best[0])+best[1:]+origin_px
    hits=map_coordinates(region,xy.T[::-1],order=0,cval=0)>234
    return best[0],best[1:]+centre, np.mean(hits),np.mean(d<=.12),np.median(d)


def register(batch, raw, grid, original):
    meta = read(batch/"manifest.json")
    local = meta["occupancy_grid"]
    if meta["id"] != batch.name or local["frame"]!="slam_map":
        raise ValueError("Map does not belong to selected batch")
    with Image.open(batch/"map.png") as img:
        if img.size != (local["width"],local["height"]):
            raise ValueError("Room grid dimensions changed")
        room = np.asarray(img.convert("L"))
    m = grid["resolution"]
    origin = np.array([grid["origin_x"],grid["origin_y"]])
    # Reported poses may have a different heading after chassis relocalisation.
    # Use their centroid only to limit the search, not as the alignment itself.
    hint = (np.array([r["pose_4x4"] for r in original])[:,:2,3].mean(0)-origin)/m-.5
    hint[1] = len(raw)-1-hint[1]
    if not (0<=hint[0]<raw.shape[1] and 0<=hint[1]<len(raw)):
        raise ValueError("Room reported outside chassis map")
    angle,px,overlap,support,median = align(room,local["origin"],local["resolution"],raw,hint,m)
    if overlap<.88 or support<.7 or median>.08:
        raise ValueError("Room registration failed, refusing to overlay objects")
    c,s = np.cos(angle), np.sin(angle)
    transform = np.eye(4)
    transform[:2,:2] = [[c,s],[-s,c]]
    transform[:2,3] = origin + m*np.array([px[0]+.5,len(raw)-px[1]-.5])
    return transform, dict(method="rigid_wall_match", display_only=True,
        local_to_chassis=transform.tolist(), yaw_degrees=round(float(-np.rad2deg(angle)),4),
        free_overlap=round(float(overlap),5), wall_fraction_within_12cm=round(float(support),5),
        wall_distance_median_m=round(float(median),5))


def verify_room(batch, rows, graph):
    receipt = read(batch/"boxfusion/DONE.json")
    source = graph["coordinate_frame_id"]
    with ZipFile(batch/"boxfusion/input.zip") as z:
        room = [json.loads(line) for line in z.read("metadata.jsonl").splitlines()]
        info = json.loads(z.read("workbench_input.json"))
        if (not room or len(room)!=len(rows) or graph["workbench_batch_id"]!=batch.name
                or not source.startswith("workbench-slam:"+batch.name+":")
                or receipt["status"]!="DONE" or receipt["camera"]!=info["camera"]
                or any(i["batch_id"]!=batch.name or i["frame_count"]!=len(room)
                       or i["coordinate_frame_id"]!=source for i in (receipt,info))):
            raise ValueError("Inconsistent indoor batch identity or camera calibration")
        for i,(a,b) in enumerate(zip(rows,room)):
            if (b["frame_id"]!=i or a["frame_id"]!=b["source_frame_id"]
                    or a["timestamp"]!=b["timestamp"] or b["coordinate_frame_id"]!=source):
                raise ValueError("Incorrect indoor RGB-D and pose pairing")
            for kind,ext in (("rgb","jpg"), ("depth","png")):
                key=kind+"_path"
                rel=f"{kind}/{b['timestamp']:.6f}.{ext}"
                if (b[key]!=rel or a[key]!="received_frames/"+rel
                        or z.read(rel)!=(batch/a[key]).read_bytes()):
                    raise ValueError("BoxFusion input does not match the archived image")
    return room, info["camera"]


def copy_pairs(rows, source, dest, camera, names):
    for row in rows:
        pose = np.asarray(row["pose_4x4"])
        if pose.shape!=(4,4) or not np.isfinite(pose).all():
            raise ValueError("Invalid pose")
        for kind,ext in (("rgb","jpg"), ("depth","png")):
            rel = row[kind+"_path"]
            if not re.fullmatch(kind+r"/\d+\.\d+\."+ext,rel) or rel in names:
                raise ValueError("Invalid or repeated image path")
            names.add(rel)
            data = (source/rel).read_bytes()
            with Image.open(BytesIO(data)) as img:
                if img.size!=(camera["W"],camera["H"]) or (kind=="depth" and data[24:26]!=b"\x10\x00"):
                    raise ValueError("Unexpected RGB-D format")
                img.load()
            atomic_write(dest/rel,data)


def build(outdoor, batch, dest, corridor=ROOT/"zmq_scene_graph.json", reference=ROOT/"slam.png"):
    if dest.resolve() in (batch.resolve(), outdoor.resolve()):
        raise ValueError("Use a separate output directory")
    grid = read(outdoor/"calibration.json")
    raw = (outdoor/"current.png").read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if (grid["revision"]!=digest or grid.get("rotation") or
            not np.allclose([grid["origin_x"],grid["origin_y"],grid["resolution"]],[-31.062,-39.2577,.03])):
        raise ValueError("Chassis map calibration mismatch")
    prior = reference.read_bytes()
    if hashlib.sha256(prior).hexdigest()!="eac2f781c98e3ce39772b2c213c6f74002bc30df5d6a56d5e9e5e37920b93772":
        raise ValueError("Unvalidated corridor reference")
    with Image.open(BytesIO(raw)) as img:
        slam = np.asarray(img.convert("L"))
    info = read(outdoor/"sessions.json")
    hallway = [r for r in records(outdoor/"metadata.jsonl") if r["session"]==0]
    group = next(g for g in info["groups"] if g["session"]==0)
    if (not hallway or len(hallway)!=group["frames"] or
            any(r["frame_id"]!=i for i,r in enumerate(hallway))):
        raise ValueError("Unexpected hallway session order")
    box = batch/"boxfusion"
    graph = read(box/"zmq_scene_graph.json")
    original = records(batch/"received_frames/metadata.jsonl")
    room, camera = verify_room(batch,original,graph)
    transform, report = register(batch,slam,grid,original)
    frame = "chassis-slam:"+digest[:20]
    for i,r in enumerate(room,len(hallway)):
        r.update(session=1, frame_id=i, pose_4x4=(transform@np.asarray(r["pose_4x4"])).tolist())
    rows = hallway+room
    for r in rows:
        r["coordinate_frame_id"]=frame
    def pixels(points):
        xy=(points-[grid["origin_x"],grid["origin_y"]])/grid["resolution"]
        xy[:,1]=len(slam)-1-xy[:,1]
        return xy
    poses=pixels(np.array([r["pose_4x4"] for r in rows])[:,:2,3])
    inside=graph_items(graph,room,batch/"received_frames","I-")
    hall=graph_items(read(corridor),hallway,outdoor,"#")
    for obj in inside:
        xyz=obj["xyz"]
        xyz[:2]=(transform[:2,:2]@xyz[:2]+transform[:2,3]).tolist()
    if (not inside or not any(o["evidence"] for o in inside)
            or len({e["frame"] for o in hall for e in o["evidence"]})<len(hallway)*.5):
        raise ValueError("Insufficient verified object evidence")
    anchors=pixels(np.array([o["xyz"][:2] for o in inside]))
    clean, survey=survey_display(raw,grid["resolution"],poses,reference=prior,object_pixels=anchors)
    survey["registration"]=report
    outdoor_hits=read(outdoor/"sahi.json")
    outdoor_hits["images"]=outdoor_hits["images"][:len(hallway)]
    hits=candidates(outdoor_hits,hallway,info["camera"],outdoor)
    hits+=candidates(read(box/"sahi.json"),room,camera,batch/"received_frames")
    hits.sort(key=lambda h:-h["score"])
    for i,h in enumerate(hits,1):
        h["id"]=f"S{i}"
    sessions=[dict(group,camera=info["camera"]),dict(session=1,batch_id=batch.name,
              frames=len(room),coordinate=graph["coordinate_frame_id"],camera=camera,
              sha256=hashlib.sha256((box/"input.zip").read_bytes()).hexdigest())]
    names=set()
    for folder in ("rgb","depth"):
        (dest/folder).mkdir(parents=True, exist_ok=True)
    copy_pairs(hallway,outdoor,dest,info["camera"],names)
    copy_pairs(room,batch/"received_frames",dest,camera,names)
    previews = batch/"received_frames"/"depth_preview"
    if all((previews/Path(r["rgb_path"]).name).is_file() for r in room):
        (dest/"depth_preview").mkdir(exist_ok=True)
        sessions[1]["captures"]=[]
        for r in room:
            name=Path(r["rgb_path"]).name
            data=(previews/name).read_bytes()
            with Image.open(BytesIO(data)) as img:
                if img.format!="JPEG":
                    raise ValueError("Invalid depth preview")
                img.verify()
            atomic_write(dest/"depth_preview"/name,data)
            sessions[1]["captures"].append(dict(frame=r["frame_id"],date=evidence(r,None)["date"],
                xy=np.asarray(r["pose_4x4"])[:2,3].round(2).tolist()))
    with Image.open(BytesIO(clean)) as display:
        ys,xs=np.nonzero(np.asarray(display.convert("L"))!=220)
        grid["extent_px"]=list(map(int,(xs.min(),ys.min(),xs.max()+1,ys.max()+1)))
    grid["image"]="map.png"
    scene=dict(title="室外 + 室内",frames=len(rows),pictures=[Path(r["rgb_path"]).name for r in rows],
               objects=hall+inside,candidates=hits,plan=grid,coordinate=frame,
               sessions=sessions,rescanned=True,registration=report,indoor_graph=True)
    atomic_write(dest/"map.png",raw)
    atomic_write(dest/"finished.png",clean)
    atomic_write(dest/"metadata.jsonl",b"".join((json.dumps(r,allow_nan=False)+"\n").encode() for r in rows))
    save(dest/"survey-report.json",survey)
    save(dest/"scene.json",scene)
    print(survey)
    for data,objects in zip(sessions,(hall,inside)):
        print(data["session"],data["frames"],"frames,",len(objects),"entries,",
              sum(len(o["evidence"]) for o in objects),"observations,",
              sum(h["session"]==data["session"] for h in hits),"candidates")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("outdoor","batch","dest"):
        parser.add_argument(name,type=Path)
    build(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
