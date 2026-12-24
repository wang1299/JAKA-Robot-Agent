"""Fetch each complete artifact independently. Active work never hides older versions."""
import math
import os
from pathlib import Path
from .common import read, write, digest, checked, require
from .pipeline import ORDER


def merge_evidence(objects, candidates):
    from .matching import category
    merged=list(objects)
    for hit in candidates:
        if not hit.get("xyz") or len(hit["evidence"])<2:
            continue
        if any(o.get("xyz") and len(o["xyz"])==3 and category(o)==category(hit)
               and math.dist(o["xyz"],hit["xyz"])<.20 for o in merged):
            continue
        merged.append(hit)
    return merged


def receive(sync,batch,job,status,reply):
    from jaka_robot.scene_graph.scenes import graph_items
    aligned=read(job/'aligned.json')
    status.update(state="downloading",stages={},revision=reply["revision"],
                  registration=aligned["registration"],strategy=reply["strategy"],
                  targets=reply["targets"],error=reply.get("error",""),active=reply.get("active"))
    for key,entry in reply['stages'].items():
        status["stages"][key]={k:v for k,v in entry.items() if k!='tiles'}
    marker=job/'status.json'
    def commit():
        write(marker,status)
    for key in ORDER:
        entry=status["stages"].get(key)
        if not entry or entry["state"]!="done":
            continue
        prefix="runs/"+checked(str(entry["run"]),r"[0-9]{1,10}")+"/"+key+"/"
        folder=job/prefix
        ready=folder/"verified.json"
        if not ready.is_file():
            commit()
            def fetch(path):
                return sync.download(batch.name,prefix+path)
            if key=="box":
                objects=read(fetch("objects.json"))
                incoming=graph_items(objects,aligned['rows'],batch/'received_frames')
                expected=any(o.get("geometry",{}).get("sensor_observations") for o in objects["objects"].values())
                require(not expected or any(o["evidence"] for o in incoming),"物体原图证据校验失败")
                write(folder/"observations.json",incoming)
            if key=="cloud":
                for tile in reply["stages"][key]["tiles"]:
                    require(digest(fetch(checked(tile["key"],r"cloud/[0-9]+\.bin")))==tile["sha"],"点云分块校验失败")
            if key=="sahi":
                require(isinstance(read(fetch("candidates.json")),list),"补检证据异常")
            if key=="walk":
                view=read(fetch("walk/view.json"))
                require(len(view['cams'])==len(aligned['rows']),"漫游相机数与批次不一致")
                files=view["tiles"]+view["grids"]
                for i,item in enumerate(files):
                    name=checked(item["id"],r"[dt][0-9]+[ab]")
                    require(digest(fetch("walk/"+name+".bin"))==item["sha"],"漫游分块校验失败")
                    if i%8==0:
                        entry.update(fetched=i+1,files=len(files))
                        commit()
            write(ready,dict(run=entry['run']))
        entry["available"]=True
        if key=="cloud":
            status["tiles"]=[dict(t,key=prefix+t["key"]) for t in reply["stages"][key]["tiles"]]
        if key=="walk":
            status["walk_dir"]=prefix+"walk"
        if key=="box":
            status["objects"]=entry["objects"]
    status["walk"]=bool(status["stages"].get("walk",{}).get("available"))
    if status["stages"].get("box",{}).get("available"):
        objects=read(artifact(job,status,"box","observations.json"))
        if status["stages"].get("sahi",{}).get("available"):
            objects=merge_evidence(objects,read(artifact(job,status,"sahi","candidates.json")))
        target=job/"observations.json"
        if not target.exists() or read(target)!=objects:
            write(target,objects)
    status["state"]=reply["state"]
    commit()


def artifact(job,status,stage,name):
    entry=status["stages"].get(stage,{})
    require(entry.get("available"),"结果尚未取回")
    return job/"runs"/str(entry["run"])/stage/name


def tour_folder(job):
    status=read(job/"status.json")
    if "stages" in status:
        return artifact(job,status,"walk","walk")
    return job/"walk"
