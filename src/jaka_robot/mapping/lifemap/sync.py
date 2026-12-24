"""Durable, non-destructive Pi spool. Work resumes from verified file boundaries."""
import base64
from http.client import HTTPConnection
import json
from pathlib import Path
import re
import threading
import time
import traceback
from zipfile import ZipFile

from .archive import CHUNK
from .common import BATCH, checked, digest, encode, read, pair_files, rows, sha, write, require
from .matching import registration


def remote(**data):
    from jaka_robot.retrieval.client import _gpu_host, GPU_TOKEN
    require(_gpu_host()=='127.0.0.1','备用模式，原件保留，等待八卡机恢复')
    secret=checked(GPU_TOKEN.read_text().strip(),r'[0-9a-f]{64}')
    conn=HTTPConnection('127.0.0.1',18476,timeout=50)
    try:
        conn.request('POST','/archive',encode(data),{'Authorization':'Bearer '+secret,'Content-Type':'application/json'})
        r=conn.getresponse()
        obj=json.loads(r.read(8*1024**2))
        require(r.status==200,obj.get('error','远端归档暂不可用'))
        return obj
    finally:
        conn.close()


class Sync:
    def __init__(self,store,mapping=None,navigation=None,rpc=remote):
        self.store,self.mapping,self.navigation,self.rpc=store,mapping,navigation,rpc
        self.state={'online':False,'message':'等待归档连接'}
        self.stop=threading.Event()
        self.wake=threading.Event()
        self.memos={}
        self.cycle=0

    def upload(self,file,kind,name,key):
        attr=file.stat()
        mark=(attr.st_size,attr.st_mtime_ns)
        identity=(kind,name,key)
        if self.memos.get(identity,(None,))[0]==mark:
            return self.memos[identity][1]
        checksum=digest(file)
        headers=dict(kind=kind,id=name,key=key,sha=checksum,size=attr.st_size)
        require(attr.st_size>0,'空文件不能归档')
        offset=0
        with file.open('rb') as f:
            while offset<attr.st_size:
                if self.stop.is_set():
                    raise InterruptedError
                f.seek(offset)
                reply=self.rpc(op='put',**headers,offset=offset,body=base64.b64encode(f.read(CHUNK)).decode())
                require(offset<reply['offset']<=attr.st_size,'归档断点不正确')
                offset=reply['offset']
        require(reply.get('sha')==checksum and mark==(file.stat().st_size,file.stat().st_mtime_ns),'传输后文件校验失败')
        self.memos[identity]=(mark,checksum)
        return checksum

    def download(self,batch,key):
        target=self.store.directory(batch)/key
        tmp=target.with_suffix('.partial')
        note=target.with_suffix('.transfer')
        if note.exists():
            info=read(note)
            if target.is_file() and digest(target)==info['sha']:
                return target
            if tmp.exists() and tmp.stat().st_size>=info['size']:
                if digest(tmp)==info['sha']:
                    tmp.replace(target)
                    return target
                tmp.unlink()
        target.parent.mkdir(parents=True,exist_ok=True)
        offset=tmp.stat().st_size if tmp.exists() and note.exists() else 0
        with tmp.open('ab' if offset else 'wb') as f:
            while True:
                reply=self.rpc(op='result',id=batch,key=key,offset=offset)
                if offset==0:
                    info=dict(size=reply['size'],sha=reply['sha'])
                    write(note,info)
                buf=base64.b64decode(reply['body'],validate=True)
                require(buf and len(buf)+offset<=info['size'],'下载长度异常')
                f.write(buf)
                offset+=len(buf)
                if offset==info['size']:
                    break
        require(digest(tmp)==info['sha'],'推理结果校验失败')
        tmp.replace(target)
        return target

    def versions(self):
        for doc in reversed(list(self.store.history())):
            v=doc['version']
            done=self.store.root/'synced'/v
            if done.exists() and read(done).get('tiles'):
                continue
            root=self.store.maps/v
            previous=self.store.release(doc['parent'])['tiles'] if doc.get('parent') else {}
            for cell,tile in doc['tiles'].items():
                if tile==previous.get(cell):
                    continue
                key=checked(tile['sha256'],r'[0-9a-f]{64}')
                self.upload(self.store.tile_dir/key,'tiles',v,key)
            files={p.name:self.upload(p,'maps',v,p.name) for p in root.iterdir() if p.is_file()}
            resp=self.rpc(op='publish',id=v,files=files)
            require(resp['search']==sha(encode(doc['index'])),'检索索引不一致')
            require(resp['tiles']==sha(encode(doc['tiles'])),'点云归档不一致')
            write(done,resp)

    def detect_frame(self,job,key):
        if self.navigation is not None and not (job/key).exists():
            try:
                identity,grid,_=self.navigation.snapshot()
                write(job/key,dict(identity=identity,grid=grid))
            except Exception:
                write(job/key,{})

    def prepare(self,batch,job,raw):
        path=job/'aligned.json'
        if not path.exists():
            from jaka_robot.scene_graph.boxfusion.batch import prepare_batch
            package=job/'aligned.zip'
            try:
                prepare_batch(batch,package)
                with ZipFile(package) as z:
                    aligned=dict(info=json.loads(z.read('workbench_input.json')),
                                 rows=[json.loads(s) for s in z.read('metadata.jsonl').splitlines()])
            finally:
                package.unlink(missing_ok=True)
            geo=registration(raw,aligned)
            start=read(job/'start.json') if (job/'start.json').is_file() else {}
            self.detect_frame(job,'end.json')
            end=read(job/'end.json') if (job/'end.json').is_file() else {}
            plan=self.store.original['plan']
            grid=start.get('grid',{})
            geo['verified']=bool(start and start==end and start.get('identity',{}).get('revision')==plan['revision']
                                 and grid.get('resolution')==plan['resolution']
                                 and grid.get('origin')==[plan['origin_x'],plan['origin_y']])
            aligned['registration']=geo
            write(path,aligned)
        return read(path)

    def poll(self,batch,job,status):
        reply=self.rpc(op='status',id=batch.name)
        if 'stages' in reply:
            from .results import receive
            receive(self,batch,job,status,reply)
            return
        if 'preview' in reply:
            status['preview']=reply.pop('preview')
        status.update(state=reply['state'],error=reply.get('error',''))
        if reply['state'] in ('done','partial'):
            from jaka_robot.scene_graph.scenes import graph_items
            status.update(state='downloading')
            write(job/'status.json',status)
            aligned=read(job/'aligned.json')
            objects=read(self.download(batch.name,'objects.json'))
            observations=graph_items(objects,aligned['rows'],batch/'received_frames')
            expected=any(o.get('geometry',{}).get('sensor_observations') for o in objects['objects'].values())
            require(not expected or any(o['evidence'] for o in observations),
                    '原图像素与检测证据不匹配，请核对 JPEG 解码环境')
            write(job/'observations.json',observations)
            for tile in reply['tiles']:
                checked(tile['key'],r'cloud/\d+\.bin')
                require(digest(self.download(batch.name,tile['key']))==tile['sha'],'分块校验失败')
            if reply.get('walk'):
                view=read(self.download(batch.name,'walk/view.json'))
                require(len(view['cams'])==len(aligned['rows']),'漫游相机数与批次不一致')
                for item in view['tiles']+view['grids']:
                    key=checked(item['id'],r'[dt]\d+[ab]')
                    require(digest(self.download(batch.name,'walk/'+key+'.bin'))==item['sha'],'漫游校验失败')
            status.update(objects=len(observations),tiles=reply['tiles'],state=reply['state'],walk=reply.get('walk',False),
                          note=reply.get('note',''),registration=aligned['registration'])
        write(job/'status.json',status)

    def scan(self,batch,live):
        name=checked(batch.name,BATCH)
        job=self.store.directory(name)
        marker=job/'status.json'
        status=read(marker) if marker.exists() else {'state':'receiving','uploaded':0}
        pending=job/'process-request.json'
        if status.get('sha') and pending.is_file():
            request=read(pending)
            reply=self.rpc(op='status',id=name)
            if reply.get('revision',0)==request['revision']:
                self.rpc(op='process',id=name,**request)
            status.update(state='queued',error='')
            write(marker,status)
            pending.unlink(missing_ok=True)
        if status['state'] in ('done','partial','failed','manual'):
            if (job/'retry').is_file():
                self.rpc(op='retry',id=name)
                (job/'retry').unlink()
                status['state']='queued'
            else:
                return
        if status.get('sha'):
            self.poll(batch,job,status)
            return
        raw=batch/'received_frames'
        if live:
            self.detect_frame(job,'start.json')
        if not (raw/'metadata.jsonl').is_file():
            return
        items=rows(raw/'metadata.jsonl')
        if not items:
            return
        inventory={}
        last=status['uploaded']
        for i,row in enumerate(items):
            for key in pair_files(row):
                inventory['received_frames/'+key]=self.upload(raw/key,'datasets',name,'received_frames/'+key)
            if i>=last:
                status.update(uploaded=i+1,state='receiving',frames=len(items))
                write(marker,status)
        if live:
            if len(items)>=4 and len(items)-status.get('last_preview',-8)>=10:
                self.rpc(op='preview',id=name,frames=[Path(r['rgb_path']).stem for r in items[-4:]])
                status['last_preview']=len(items)
            if 'last_preview' in status:
                self.poll(batch,job,status)
            return
        self.prepare(batch,job,raw)
        for key in ('manifest.json','received_frames/metadata.jsonl','map.png','map.yaml',
                    'rosbridge.jsonl','slam_trajectory.jsonl','aligned.json'):
            inventory[key]=self.upload((job if key=='aligned.json' else batch)/key,'datasets',name,key)
        video=[]
        for p in sorted((self.store.home.parent/'jaka-workbench-rgbd'/name).glob('*/*')):
            if re.fullmatch(r'[0-9a-f]{12}',p.parent.name) and p.name in ('frames.jsonl','depth.zip','rgb.mp4','manifest.json') and p.stat().st_size:
                key='video/'+p.parent.name+'/'+p.name
                inventory[key]=self.upload(p,'datasets',name,key)
                video.append(key)
        key=sha(encode(inventory))
        options=job/'settings.json'
        prefs=read(options) if options.exists() else dict(task='auto')
        sealed=self.rpc(op='seal',id=name,manifest=inventory['manifest.json'],inventory=key,video=video,**prefs)
        require(sealed['sha']==key and sealed['frames']==len(items),'远端归档确认不完整')
        status.update(sha=key,state='queued',frames=len(items),uploaded=len(items),archived=time.time())
        write(marker,status)

    def run(self):
        while not self.stop.is_set():
            try:
                if self.cycle%15==0 or not self.state.get('online'):
                    r=self.rpc(op='ping')
                    require(r['archive']=='JAKA-Data-v1','未连接归档服务')
                    self.state=dict(online=True,free=r['free'],message='八卡归档在线')
                self.versions()
                run=self.mapping.run
                active=run.root.name if run and run.active else None
                for folder in sorted(self.mapping.root.glob('2*'),reverse=True):
                    if not re.fullmatch(BATCH,folder.name) or folder.is_symlink():
                        continue
                    try:
                        if folder.name!=active:
                            if not (folder/'manifest.json').is_file():
                                continue
                            manifest=read(folder/'manifest.json')
                            if manifest.get('status')!='sealed' or not manifest.get('photos'):
                                continue
                        job=self.store.directory(folder.name)
                        config=job/'settings.json'
                        if not config.exists():
                            default=self.store.root/'processing.json'
                            write(config,read(default) if default.exists() else dict(task='auto'))
                        if folder.name!=active and read(config)['task']=='auto' and not (job/'finished.png').exists():
                            try:
                                from jaka_robot.mapping.finish import finished
                                write(job/'finished.png',finished((folder/'map.png').read_bytes(),manifest['occupancy_grid']['resolution']))
                            except Exception:
                                traceback.print_exc()
                        self.scan(folder,folder.name==active)
                        (self.store.directory(folder.name)/'last_error').unlink(missing_ok=True)
                    except (ValueError,KeyError,IndexError,FileNotFoundError) as exc:
                        write(self.store.directory(folder.name)/'last_error',dict(error=str(exc)[:140]))
                self.cycle+=1
            except Exception as exc:
                self.state=dict(online=False,message='本地保留，将自动重试 · '+str(exc)[:120])
                traceback.print_exc()
            self.wake.wait(3 if self.state['online'] else 15)
            self.wake.clear()
