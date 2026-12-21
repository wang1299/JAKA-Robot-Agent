"""GPU-only SAHI for one registered RGB-D atlas. Never writes into the map."""
import hmac
import json
import os
import re
import secrets
import subprocess
import sys
import threading
import time
import traceback
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
from PIL import Image

from jaka_robot.paths import ATLAS_ROOT, PROJECT_ROOT
from jaka_robot.retrieval.sahi.aliases import translate

ROOT = ATLAS_ROOT
ATLAS = ROOT / 'atlas'
WEIGHTS = ROOT / 'inference/dino-tiny/model.safetensors'
SCOPES = {'all': (0,1), 'inside': (1,), 'outside': (0,)}
ACTIVE = ('loading','running','locating','checking','stopping')
LOCK = threading.Lock()
JOB = {}
ARCHIVE = None
INDEX = ""
BASE = None


def select_version(key):
    global RECORDS, SOURCE, INDEX
    if key == INDEX:
        return
    from jaka_robot.mapping.lifemap.search import records_for
    if not ARCHIVE and key:
        raise ValueError('未开启增量归档')
    RECORDS, SOURCE = records_for(ARCHIVE.root if ARCHIVE else None,key,*BASE)
    INDEX = key

CANCEL = threading.Event()


def load_scene():
    raw = (ATLAS/'scene.json').read_bytes()
    scene = json.loads(raw)
    meta = (ATLAS/'metadata.jsonl').read_bytes()
    records = [json.loads(line) for line in meta.splitlines()]
    if len(records) != len(scene['pictures']) or len(records)!=sum(s['frames'] for s in scene['sessions']):
        raise ValueError('Frame count mismatch')
    digest = sha256(raw)
    for i, row in enumerate(records):
        name = scene['pictures'][i]
        if (not re.fullmatch(r'\d+\.\d+\.jpg', name) or row['frame_id'] != i
                or row['coordinate_frame_id']!=scene['coordinate']
                or row['session']!=int(i>=scene['sessions'][0]['frames'])
                or row['rgb_path']!='rgb/'+name or row['depth_path']!='depth/'+name[:-4]+'.png'):
            raise ValueError('Unregistered RGB-D pair')
        digest.update(sha256((ATLAS/row['rgb_path']).read_bytes()).digest())
        if not (ATLAS/row['depth_path']).is_file():
            raise ValueError('Missing depth')
    return scene, records, digest.hexdigest(), sha256(meta).hexdigest()


def overlap(a,b):
    x,y,X,Y=a
    l,t,r,s=b
    return max(0,min(X,r)-max(x,l))*max(0,min(Y,s)-max(y,t))/min((X-x)*(Y-y),(r-l)*(s-t))


def boxes(raw,threshold):
    # Preserve both scores and the actual highest scoring box across the original and tiles.
    merged=[]
    for b in sorted((dict(b,mode=m) for m in ('whole','slice') for b in raw[m] if b['score']>=threshold),
                    key=lambda b:-b['score']):
        other=next((e for e in merged if overlap(e['box'],b['box'])>=.58),None)
        if other is None:
            other=dict(b,whole=None,slice=None)
            merged.append(other)
        if other[b['mode']] is None:
            other[b['mode']]=b['score']
    return merged


def locate(box,depth,camera,pose):
    x,y,r,s=box
    u,v=(x+r)/2,(y+s)/2
    w,h=(r-x)/2,(s-y)/2
    for ratio in (.31,.58):
        roi=depth[max(0,int(v-h*ratio)):int(v+h*ratio+1),max(0,int(u-w*ratio)):int(u+w*ratio+1)]
        z=roi.astype(float)/camera['png_depth_scale']
        good=z[(z>.34)&(z<4.5)]
        if len(good)>=max(8,.22*z.size):
            break
    else:
        return None
    d=np.median(good)
    if np.median(abs(good-d))>max(.055,.065*d):
        return None
    p=[(u-camera['cx'])*d/camera['fx'],(v-camera['cy'])*d/camera['fy'],d,1.]
    return (np.asarray(pose)@p)[:3]


def cluster(hits,radius):
    groups=[]
    # Start with high-confidence observations. Bound track diameter, prohibit same-frame merges.
    for p,b in sorted(hits,key=lambda h:-h[1]['score']):
        match=None
        best=radius
        if p is not None:
            for track in groups:
                if track['xyz'] is None or b['frame'] in track['frames']:
                    continue
                dist=np.linalg.norm(p-track['xyz'])
                if dist<best and np.linalg.norm(np.asarray(track['points'])-p,axis=1).max()<1.65*radius:
                    best=dist
                    match=track
        if match is None:
            match={'xyz':p,'points':[],'frames':set(),'evidence':[]}
            groups.append(match)
        match['frames'].add(b['frame'])
        match['evidence'].append(b)
        if p is not None:
            match['points'].append(p)
            match['xyz']=np.median(match['points'],axis=0)
    return groups


def results(pred,query,threshold,phrase):
    hits=[[],[]]
    seen=set()
    only=0
    for i,raw in pred.items():
        if CANCEL.is_set():
            raise InterruptedError
        items=boxes(raw,threshold)
        if not items:
            continue
        row=RECORDS[i]
        session=row['session']
        k=row.get('camera') or SCENE['sessions'][session]['camera']
        with Image.open(ATLAS/row['depth_path']) as img:
            if img.size!=(k['W'],k['H']) or img.mode not in ('I','I;16'):
                raise ValueError('Uncalibrated depth')
            d=np.asarray(img)
        for b in items:
            seen.add(i)
            only+=int(b['whole'] is None)
            point=locate(b['box'],d,k,row['pose_4x4'])
            hits[session].append((point,dict(b,frame=i)))
    out=[]
    radius={'laptop':.155,'monitor':.183,'headphones':.145,'cardboard box':.15,
            'power strip':.105,'green tissue box':.105,'tissue box':.105,'keyboard':.127}.get(phrase,.1)
    for session,group in enumerate(hits):
        for item in cluster(group,radius):
            xyz=item['xyz']
            out.append(dict(session=session,name=query,xyz=None if xyz is None else xyz.round(5).tolist(),
                            evidence=item['evidence']))
    out.sort(key=lambda o:-o['evidence'][0]['score'])
    for i,o in enumerate(out):
        o['id']=f'Q{i+1:02d}'
    return dict(items=out,hitFrames=len(seen),sliceOnly=only,tiles=sum(b['tiles'] for b in pred.values()))


def update(**attrs):
    with LOCK:
        JOB.update(attrs)


def infer(indices,phrase,folder):
    import torch

    from jaka_robot.retrieval.sahi import detector
    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0]<3200*1024**2:
        raise RuntimeError('insufficient GPU memory')
    torch.cuda.set_per_process_memory_fraction(min(.16,(torch.cuda.mem_get_info()[0]-900*1024**2)/torch.cuda.mem_get_info()[1]))
    model=detector.init()
    for i in indices:
        data=detector.detect(model,ATLAS/RECORDS[i]['rgb_path'],phrase)
        if data['tiles']!=6:
            raise ValueError('Incorrect tiling')
        path=(folder/f'{i}.json' if i<len(BASE[0]) else
              folder/(sha256(Path(RECORDS[i]['rgb_path']).read_bytes()).hexdigest()+'.json'))
        tmp=path.with_suffix('.partial')
        tmp.write_text(json.dumps(data,allow_nan=False))
        tmp.replace(path)
        print(json.dumps({'frame':i,'peak':torch.cuda.max_memory_allocated()//1048576}),flush=True)


def process(query,phrase,threshold,ids):
    start=time.monotonic()
    try:
        folder=ROOT/'cache'/sha256((BASE[1]+VERSION+phrase).encode()).hexdigest()
        def location(i):
            if i<len(BASE[0]):
                return folder/f'{i}.json'
            # Reuse results for unchanged frames even after a rollback or different review.
            return folder/(sha256(Path(RECORDS[i]['rgb_path']).read_bytes()).hexdigest()+'.json')
        folder.mkdir(parents=True,exist_ok=True)
        pred={}
        for i in ids:
            path=location(i)
            if path.exists():
                pred[i]=json.loads(path.read_bytes())
        missing=[i for i in ids if i not in pred]
        update(cached=len(pred),done=len(pred),state='loading' if missing else 'locating')
        if missing:
            if CANCEL.is_set():
                raise InterruptedError
            with subprocess.Popen([sys.executable, '-u', str(PROJECT_ROOT / 'main.py'), 'retrieval', '--worker'],
                                  stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True) as proc:
                try:
                    proc.stdin.write(json.dumps([missing,phrase,folder.name,INDEX])+'\n')
                    proc.stdin.close()
                    for line in proc.stdout:
                        if CANCEL.is_set():
                            raise InterruptedError
                        if not line.startswith('{"frame":'):
                            continue
                        info=json.loads(line)
                        i=info['frame']
                        if i not in missing or i in pred:
                            raise ValueError('unexpected frame')
                        pred[i]=json.loads(location(i).read_bytes())
                        update(done=len(pred),state='running',peakMiB=info['peak'])
                    if proc.wait() or len(pred)!=len(ids):
                        raise RuntimeError('GPU worker failed')
                finally:
                    if proc.poll() is None:
                        proc.terminate()
        update(state='locating')
        data=results(pred,query,threshold,phrase)
        if CANCEL.is_set():
            raise InterruptedError
        update(**data,state='done',seconds=round(time.monotonic()-start,2))
    except InterruptedError:
        update(state='error',error='已停止重搜，已完成的帧已缓存。')
    except Exception:
        traceback.print_exc()
        update(state='error',error='单卡机重搜失败，请检查显存和服务日志。')


def request(path,data):
    with LOCK:
        if path=='/start':
            if JOB.get('state') in ACTIVE:
                raise ValueError('单卡机正在检索，请等当前任务完成')
            select_version(data.get('index',''))
            if data.get('source')!=SOURCE:
                raise ValueError('单卡机与工作台地图或原图不一致，请重新同步')
            scope=data.get('scope')
            threshold=data.get('threshold')
            query=data.get('query')
            if (scope not in SCOPES or threshold not in (.35,.5,.65,.75)
                    or not isinstance(query,str) or not 0<len(query.strip())<=56):
                raise ValueError('无效的重搜条件')
            phrase=translate(query)
            ids=[i for i,r in enumerate(RECORDS) if r['session'] in SCOPES[scope]]
            JOB.clear()
            CANCEL.clear()
            JOB.update(id=secrets.token_hex(16),scope=scope,source=SOURCE,engine='gpu',state='checking',
                       done=0,total=len(ids),threshold=threshold,phrase=phrase,cached=0)
            threading.Thread(target=process,args=(query,phrase,threshold,ids),daemon=True).start()
        elif path in ('/status','/stop') and JOB and JOB['id']==data.get('id'):
            if path=='/stop' and JOB['state'] in ACTIVE:
                CANCEL.set()
                JOB['state']='stopping'
        else:
            raise ValueError('检索任务已过期')
        return JOB.copy()


class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args):
        pass

    def do_POST(self):
        self.connection.settimeout(5)
        if self.client_address[0]!=PI or not hmac.compare_digest(
                self.headers.get('Authorization','').encode(),AUTH):
            self.send_error(403)
            return
        try:
            n=int(self.headers.get('Content-Length','0'))
            if not 0<n<=(3*1024*1024 if self.path=='/archive' else 4096):
                raise ValueError('请求过长')
            data=json.loads(self.rfile.read(n))
            if not isinstance(data,dict):
                raise ValueError('请求格式错误')
            if self.path=='/archive' and ARCHIVE:
                result=ARCHIVE.dispatch(data)
            else:
                result=request(self.path,data)
            code=200
        except (KeyError,IndexError,OSError):
            traceback.print_exc()
            result={'error':'归档数据尚未就绪或存储异常'}
            code=409
        except (ValueError,TypeError) as exc:
            result=dict(error=str(exc)[:140])
            code=409
        body=json.dumps(result,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode()
        self.send_response(code)
        self.send_header('Content-Type','application/json; charset=utf-8')
        self.send_header('Content-Length',str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def main():
    import argparse
    global SCENE, RECORDS, SOURCE, META, VERSION, AUTH, PI, ARCHIVE, BASE
    parser = argparse.ArgumentParser(description="SAHI GPU search for a registered atlas")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()

    SCENE,RECORDS,SOURCE,META=load_scene()
    BASE=(RECORDS,SOURCE)
    if os.getenv('JAKA_ARCHIVE'):
        from jaka_robot.mapping.lifemap.archive import Archive
        ARCHIVE=Archive(os.environ['JAKA_ARCHIVE'])
    if args.worker:
        import fcntl
        gpu_lock=open(Path.home()/'.cache/gpu1.lock','a')
        fcntl.flock(gpu_lock,fcntl.LOCK_EX)
        ids,phrase,key,recipe=json.loads(sys.stdin.readline())
        select_version(recipe)
        infer(ids,phrase,ROOT/'cache'/key)
    else:
        VERSION=sha256(Path(__file__).with_name('detector.py').read_bytes()+WEIGHTS.read_bytes()).hexdigest()
        AUTH=b'Bearer '+(ROOT/'workbench.token').read_bytes().strip()
        if len(AUTH)!=71:
            raise ValueError('Invalid token')
        PI=os.environ['ATLAS_PI']
        if ARCHIVE:
            from jaka_robot.mapping.lifemap.worker import process as reconstruct
            ARCHIVE.start(reconstruct)
        print('Ready',len(RECORDS),SOURCE,META,flush=True)
        ThreadingHTTPServer((os.environ['ATLAS_GPU'],18476),Handler).serve_forever()


if __name__ == "__main__":
    main()
