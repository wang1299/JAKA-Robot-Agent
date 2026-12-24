"""Process one immutable dataset on GPU 1, separate from the Agent update queue."""
from pathlib import Path
import os
import subprocess
import tempfile
import time
from zipfile import ZipFile

import numpy as np
from PIL import Image

from .common import read, write, encode, digest, require

HOME = Path.home()
GPU = Path(os.environ.get('JAKA_ATLAS_ROOT') or HOME/'jaka-atlas-gpu')
ENGINE = HOME/'jaka-map-982'
HERE = Path(__file__).resolve().parent


def preview_data(raw,batch,ids):
    items=[]
    for i,key in enumerate(ids):
        e=read(raw/'evidence'/(key+'.json'))
        k=e['effective_intrinsics_k']
        p=e['actual_stream_profiles']['color']
        info=dict(W=p['width'],H=p['height'],fx=k[0][0],fy=k[1][1],cx=k[0][2],cy=k[1][2],png_depth_scale=1000.)
        items.append(dict(frame_id=i,source_frame_id=e['frame_id'],timestamp=e['rgb_timestamp'],
                          pose_4x4=e['pose_4x4'],coordinate_frame_id='preview:'+batch,
                          rgb_path='rgb/'+key+'.jpg',depth_path='depth/'+key+'.png'))
    return dict(rows=items,info=dict(camera=info,batch_id=batch,coordinate_frame_id='preview:'+batch,frame_count=len(ids)))


def box(raw,aligned,work,log):
    with ZipFile(work/'input.zip','w') as z:
        for row in aligned['rows']:
            for key in ('rgb_path','depth_path'):
                name=row[key]
                z.write(raw/name,name)
        z.writestr('metadata.jsonl',b''.join(encode(r)+b'\n' for r in aligned['rows']))
        z.writestr('workbench_input.json',encode(aligned['info']))
    profile=read(ENGINE/'profile.json')
    cmd=['flock','-F',str(HOME/'.cache/gpu1.lock'),str(ENGINE/'server-run'),str(HERE.parents[1]/'scene_graph/boxfusion/remote.py'),
         str(work),profile['repo_root'],profile['config'],profile['semantic_model'],'0.32','cuda']
    with log.open('ab') as f:
        subprocess.run(cmd,env={**os.environ,'JAKA_ARCHIVE_REPLAY':'1'},stdout=f,stderr=subprocess.STDOUT,
                       cwd=work,check=True,timeout=max(7500,len(aligned["rows"])*45+2400))
    require(read(work/'DONE.json')['frame_count']==len(aligned['rows']),'BoxFusion 回放不完整')
    return read(work/'published/zmq_scene_graph.json')


def cloud(raw,aligned,dest,notify=None):
    # Keep one sample per 4.5 cm voxel, indexed by 3 m tiles in local SLAM metres.
    k=aligned['info']['camera']
    v,u=np.mgrid[4:k['H']:8,4:k['W']:8]
    tiles={}
    for ix,row in enumerate(aligned['rows']):
        if notify and ix%10==0:
            notify(ix,len(aligned['rows']))
        t=np.array(row['pose_4x4'])
        with Image.open(raw/row['depth_path']) as im, Image.open(raw/row['rgb_path']) as rgb:
            require(im.size==rgb.size==(k['W'],k['H']) and im.mode in ('I','I;16'),'深度图未对齐')
            d=np.array(im,dtype=float)/1000
            z=d[v,u]
            keep=(z>.3)&(z<5.5)&(abs(z-d[v-2,u])<.12)&(abs(z-d[v,u-2])<.12)
            p=np.stack(((u-k['cx'])*z/k['fx'],(v-k['cy'])*z/k['fy'],z),axis=-1)[keep]
            p=p@t[:3,:3].T+t[:3,3]
            q=np.asarray(rgb.convert('RGB'))[v[keep],u[keep]]
        for point,color in zip(p,q):
            if -.15<point[2]<3.7:
                key=tuple(int(n//3) for n in point[:2])
                voxel=tuple(np.floor(point/.045).astype(int))
                tiles.setdefault(key,{})[voxel]=(*point,*color)
    report=[]
    for i,(xy,p) in enumerate(sorted(tiles.items())):
        buf=np.array(list(p.values()),dtype='<f4').tobytes()
        key=f'cloud/{i}.bin'
        write(dest/key,buf)
        report.append(dict(xy=xy,key=key,sha=digest(dest/key),points=len(p)))
    require(report,'没有有效深度点')
    return report


def process(root,batch,ids):
    raw=root/'datasets'/batch/'received_frames'
    log=root/'logs'/(batch+'.log')
    if ids:
        queue=root/'jobs'/batch/'preview.queue'
        target=queue.with_suffix('.result')
        with log.open('ab') as f:
            subprocess.run(['flock','-w','15',str(HOME/'.cache/gpu1.lock'),str(GPU/'atlas-env/bin/python'),
                            '-Bu','-m','jaka_robot.mapping.lifemap.preview',str(raw),str(queue),str(target)],
                           cwd=GPU,stdout=f,stderr=subprocess.STDOUT,timeout=150,check=True)
        return read(target)
    aligned=read(raw.parent/'aligned.json')
    dest=root/'reconstruction'/batch
    dest.mkdir(exist_ok=True)
    graph=dest/'graph.json'
    if not graph.exists():
        with tempfile.TemporaryDirectory(dir=root/'jobs',prefix='.engine-') as tmp:
            work=Path(tmp)
            try:
                result=box(raw,aligned,work,log)
            finally:
                if (work/'boxfusion.log').exists():
                    with log.open('ab') as f:
                        f.write((work/'boxfusion.log').read_bytes()[-16000:])
            write(graph,result)
            write(dest/'replay.json',read(work/'replay_receipt.json'))
    graph_data=read(graph)
    # Send only the geometry and original evidence required for verified review.
    objects=compact(graph_data)
    write(dest/'objects.json',dict(objects=objects))
    tiles=cloud(raw,aligned,dest)
    return legacy_walk(root,batch,raw,aligned,dest,log,objects,tiles)


def compact(graph_data):
    objects={}
    for key,o in graph_data['objects'].items():
        g=o.get('geometry',{})
        obs=[{k:r.get(k) for k in ('bbox_xyxy','source_id','provenance','rgb_sha256')}
             for r in g.get('sensor_observations',[]) if r.get('provenance')=='detection']
        objects[key]=dict(category=o.get('category',''),floor_xy=o.get('floor_xy'),
                          geometry=dict(center_world=g.get('center_world'),sensor_observations=obs))
    return objects


def legacy_walk(root,batch,raw,aligned,dest,log,objects,tiles):
    status=dict(state='reconstructing',tiles=tiles,objects=len(objects),frames=len(aligned['rows']))
    write(root/'jobs'/batch/'status.json',status)
    try:
        if len(aligned['rows'])<3:
            return dict(status,state='done',walk=False,note='漫游至少需要三帧')
        with log.open('ab') as f:
            subprocess.run([str(GPU/'v3-env/bin/python'),'-Bu','-m','jaka_robot.mapping.lifemap.walk',str(raw),str(dest)],
                           cwd=GPU,stdout=f,stderr=subprocess.STDOUT,timeout=14400,check=True)
        return dict(status,state='done',walk=True)
    except (OSError,subprocess.SubprocessError):
        return dict(status,state='partial',walk=False,error='漫游重建失败，可单独重试。物体与点云仍可审核。')


def execute(root,batch,dest,stage,job,notify):
    from .pipeline import select_frames
    import threading
    raw=root/'datasets'/batch/'received_frames'
    aligned=read(raw.parent/'aligned.json')
    n=len(aligned['rows'])
    log=root/'logs'/(batch+'.log')
    if stage=='cloud':
        tiles=cloud(raw,aligned,dest,notify)
        return dict(tiles=tiles,points=sum(t['points'] for t in tiles))

    def report():
        if stage=='box':
            p=work/'replay_receipt.json' if work else None
            if p and p.exists():
                receipt=read(p)
                notify(receipt['frames_received'],receipt['expected_frames'],draining=receipt['eos_received'])
        elif stage=='sahi':
            p=dest/'progress.json'
            if p.exists():
                q=read(p)
                notify(q['n'],q['total'],hits=q['hits'])
        else:
            notify(len(list(dest.glob('native_*.json'))),blocks)
    done=threading.Event()
    def watch():
        while not done.wait(3):
            try:
                report()
            except (OSError,ValueError,KeyError):
                continue

    work=None
    blocks=1+max(0,(n-12+8)//9)
    if stage=='box':
        group,indices=select_frames(aligned,job['strategy'])
        write(dest/'keyframes.json',indices)
        notify(0,len(indices),strategy=job['strategy'],source=n)
    elif stage=='walk':
        require(n>=3,'漫游至少需要三帧')
        notify(0,blocks)
    else:
        write(dest/'targets.json',job['targets'])
        notify(0,n*len(job['targets']),targets=job['targets'])
    thread=threading.Thread(target=watch,daemon=True)
    thread.start()
    try:
        if stage=='box':
            with tempfile.TemporaryDirectory(dir=root/'jobs',prefix='.engine-') as tmp:
                work=Path(tmp)
                # Receipt files are replaced atomically by the replay receiver.
                receipt=work/'replay_receipt.json'
                try:
                    graph=box(raw,group,work,log)
                finally:
                    done.set()
                    thread.join()
                    if receipt.is_file():
                        write(dest/receipt.name,read(receipt))
                    if (work/'boxfusion.log').exists():
                        with log.open('ab') as f:
                            f.write((work/'boxfusion.log').read_bytes()[-16000:])
                write(dest/'graph.json',graph)
                objects=compact(graph)
                write(dest/'objects.json',dict(objects=objects))
                return dict(objects=len(objects),draining=False)
        with log.open('ab') as f:
            if stage=='walk':
                subprocess.run([str(GPU/'v3-env/bin/python'),'-Bu','-m','jaka_robot.mapping.lifemap.walk',str(raw),str(dest)],
                               cwd=GPU,stdout=f,stderr=subprocess.STDOUT,timeout=max(14400,blocks*1500),check=True)
                require(len(read(dest/'walk/view.json')['cams'])==n,'漫游帧数不完整')
                return dict(cameras=n)
            subprocess.run(['flock','-F',str(HOME/'.cache/gpu1.lock'),str(GPU/'atlas-env/bin/python'),
                            '-Bu','-m','jaka_robot.mapping.lifemap.supplement',str(raw),str(dest)],
                           cwd=GPU,stdout=f,stderr=subprocess.STDOUT,timeout=max(3600,n*len(job['targets'])*10),check=True)
            return dict(hits=len(read(dest/'candidates.json')))
    finally:
        done.set()
        thread.join()
