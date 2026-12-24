"""Sealed batch scheduler. Only a finite set of workbench stages is accepted."""
import time
import math
import numpy as np
from .common import BATCH, checked, read, write, require

ORDER = ("cloud","box","sahi","walk")
TARGETS = {"mouse":("computer mouse","鼠标"),"cup":("cup","杯子"),"phone":("cell phone","手机"),
           "bottle":("water bottle","水瓶"),"paper":("tissue box","纸巾盒"),"keys":("keys","钥匙")}
ACTIVE = ("queued","building","reconstructing")


def settings(data):
    strategy=data.get("strategy","adaptive")
    targets=data.get("targets",["mouse","cup"])
    require(strategy in ("adaptive","full"),"未知推理方式")
    require(isinstance(targets,list) and 1<=len(targets)<=len(TARGETS) and
            all(isinstance(t,str) and t in TARGETS for t in targets) and
            len(set(targets))==len(targets),"请选择补检目标")
    return dict(strategy=strategy,targets=targets)


def enqueue(root,batch,data,initial=False):
    checked(batch,BATCH)
    folder=root/"datasets"/batch
    receipt=read(folder/"ARCHIVED.json")
    task=data.get("task","auto")
    require(task in (*ORDER,"auto","manual"),"未知处理阶段")
    path=root/"jobs"/batch/"status.json"
    item=read(path) if path.exists() else {}
    if initial and item:
        return item
    require(item.get("state") not in ACTIVE,"本批任务已在运行")
    require(initial or task!="manual","请选择要运行的阶段")
    if not initial:
        require(data.get("revision")==item.get("revision",0),"任务状态已更新，请刷新")
    if task=="walk":
        require(receipt["frames"]>=3,"漫游至少需要三组 RGB-D")
    stages=item.get("stages",{})
    if task=="auto":
        plan=[k for k in ORDER if stages.get(k,{}).get("state")!="done"
              and (k!="walk" or receipt["frames"]>=3)]
        require(plan,"所有阶段已有结果，请单独选择重建阶段")
    else:
        plan=[] if task=="manual" else [task]
    item.update(state="queued" if plan else "manual",task=task,plan=plan,stages=stages,
                frames=receipt["frames"],revision=item.get("revision",0)+1,
                error="",**settings(data))
    for stage in plan:
        stages[stage]=dict(state="queued",run=item["revision"],n=0,total=0)
    write(path,item)
    return item


def select_frames(group, strategy):
    # Selection is confined to the BoxFusion job. Evidence IDs resolve by
    # original timestamp and all other stages always receive the full index.
    rows=group["rows"]
    keep=[]
    if strategy=="full" or len(rows)<=24:
        keep=list(range(len(rows)))
    else:
        for i,r in enumerate(rows):
            p=np.asarray(r["pose_4x4"])
            if keep and i!=len(rows)-1:
                last=np.asarray(rows[keep[-1]]["pose_4x4"])
                if (np.linalg.norm(p[:3,3]-last[:3,3])<.38
                        and p[:3,2]@last[:3,2]>math.cos(math.radians(20)) and i-keep[-1]<5):
                    continue
            keep.append(i)
    return dict(info=dict(group["info"],strategy=strategy,frame_count=len(keep)),
                rows=[dict(rows[i],frame_id=n) for n,i in enumerate(keep)]),keep


def run(root,batch,execute):
    path=root/"jobs"/batch/"status.json"
    job=read(path)
    dest=root/"reconstruction"/batch
    dest.mkdir(parents=True,exist_ok=True)
    for stage in job["plan"]:
        entry=job["stages"][stage]
        if entry["state"] in ("done","failed"):
            continue
        job.update(state="building" if stage=="box" else "reconstructing",active=stage)
        entry.update(state="running",started=time.time())
        write(path,job)
        def notify(n,total,**fields):
            entry.update(n=int(n),total=int(total),updated=time.time(),**fields)
            write(path,job)
        try:
            target=dest/"runs"/str(entry["run"])/stage
            target.mkdir(parents=True,exist_ok=True)
            result=execute(root,batch,target,stage,job,notify)
            entry.update(state="done",finished=time.time(),**result)
            entry["n"]=entry["total"]
        except Exception as exc:
            import traceback
            with (root/"logs"/(batch+".log")).open("a") as log:
                traceback.print_exc(file=log)
            entry.update(state="failed",error=type(exc).__name__+" · 请检查推理日志后重试")
        write(path,job)
    job.pop("active",None)
    bad=[k for k,e in job["stages"].items() if e["state"]=="failed"]
    ready=all(job["stages"].get(k,{}).get("state")=="done" for k in ("box","cloud"))
    job["state"]=("partial" if ready else "failed") if bad else ("done" if ready else "manual")
    job["error"]="、".join(bad)+" 处理失败" if bad else ""
    write(path,job)
    return job
