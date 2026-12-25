"""HTTP integration. No operation invokes navigation or deletes a recording."""
import base64
from io import BytesIO
from pathlib import Path
import re
import threading
import time

from PIL import Image
import numpy as np

from .common import BATCH, VERSION, HEX, checked, digest, encode, read, rows, require, write
from .store import Store
from .sync import Sync
from . import draft, pipeline, results


def compact_cloud(points):
    """Preview only, 24 byte bounds + little-endian XYZ16 and RGB8 per point."""
    xyz=points[:,:3]
    origin=xyz.min(axis=0)
    step=np.maximum(np.ptp(xyz,axis=0),1e-4)/65535.
    data=np.empty((len(points),9),np.uint8)
    data[:,:6]=np.rint((xyz-origin)/step).clip(0,65535).astype('<u2').view(np.uint8)
    data[:,6:]=np.clip(points[:,3:],0,255)
    return np.array([origin,step],dtype='<f4').tobytes()+data.tobytes()


class Service:
    def __init__(self,mapping,navigation):
        self.mapping=mapping
        self.store=Store(mapping.root.parent)
        self.sync=Sync(self.store,mapping,navigation)
        self.worker=threading.Thread(target=self.sync.run,name='workbench-archive',daemon=True)
        self.worker.start()

    def status(self):
        s=self.store
        result=s.summary()
        published={i['id'] for i in s.release(result['current'])['index']}
        scans=[]
        for batch in sorted(self.mapping.root.glob("2*"),reverse=True):
            if not re.fullmatch(BATCH,batch.name) or batch.is_symlink():
                continue
            job=s.directory(batch.name)
            status=read(job/'status.json') if (job/'status.json').exists() else {}
            item={k:v for k,v in status.items() if k!='tiles'}
            item['batch']=batch.name
            item['included']=batch.name in published
            item['can_preview']=draft.available(status)
            item['pending']=(job/'process-request.json').exists()
            item['finished']=(job/'finished.png').is_file()
            if (job/'settings.json').exists():
                item['mode']=read(job/'settings.json')['task']
            if not item.get('registration') and (job/'aligned.json').exists():
                item['registration']=read(job/'aligned.json').get('registration')
            item['manifest']=(batch/'manifest.json').exists()
            meta=batch/'received_frames/metadata.jsonl'
            if item['manifest']:
                manifest=read(batch/'manifest.json')
                item['frames']=manifest.get('photos',0)
                item['sealed']=manifest.get('status')=='sealed' and bool(manifest.get('map_saved'))
                item['quality']=(manifest.get('quality') or {}).get('totals',{})
                item['closures']=(manifest.get('slam') or {}).get('loop_closures',0)
            elif meta.exists():
                item['frames']=len(rows(meta))
            if (job/'last_error').exists():
                item.update(read(job/'last_error'))
            scans.append(item)
        baseline=s.root/'baseline'
        mode=s.root/'processing.json'
        return dict(result,connection=self.sync.state,scans=scans,mode=read(mode)['task'] if mode.exists() else 'auto',
                    baseline=s.original['frames'] if (baseline/'metadata.jsonl').exists() else 0)

    def get(self,key):
        s=self.store
        def json_result(d):
            return encode(d),'application/json; charset=utf-8'
        if key=='status':
            return json_result(self.status())
        m=re.fullmatch(r'draft/('+BATCH+r')/(scene|raw\.png|map\.png|(rgb|depth_preview)/(\d+)\.jpg|tile/('+HEX+r')/(\d+))',key)
        if m:
            name,part,kind,index,version,tile=m.groups()
            if part=='scene':
                return json_result(draft.scene(s,name))
            if version:
                return draft.chunk(s,name,version,int(tile)),'application/octet-stream'
            if kind:
                return draft.picture(s,name,kind,int(index)),'image/jpeg'
            file=s.batch(name)/'map.png' if part=='raw.png' else s.directory(name)/'finished.png'
            return file.read_bytes(),'image/png'
        m=re.fullmatch(r'baseline/(frame|rgb|depth|depth_preview)/(\d+)',key)
        if m:
            kind,num=m[1],int(m[2])
            folder=s.root/'baseline'
            row=rows(folder/'metadata.jsonl')[num]
            name=s.original['pictures'][num]
            require(row['frame_id']==num and row['rgb_path']=='rgb/'+name and
                    row['coordinate_frame_id']==s.original['coordinate'],'基线索引不匹配')
            if kind=='frame':
                return json_result(row)
            if kind=='rgb':
                return (s.base/'rgb'/name).read_bytes(),'image/jpeg'
            file=folder/'depth'/Path(name).with_suffix('.png').name
            if kind=='depth':
                return file.read_bytes(),'image/png'
            with Image.open(file) as im:
                depth=np.asarray(im,dtype=float)
            gray=np.where(depth>0,np.clip(255-depth/24,10,255),0).astype('uint8')
            out=BytesIO()
            Image.fromarray(gray).save(out,'JPEG',quality=88)
            return out.getvalue(),'image/jpeg'
        if key=='objects':
            pool={o['uid']:o for o in s.objects(s.head())}
            for release in s.history():
                for change in read(s.maps/release['version']/'changes.json'):
                    pool.setdefault(change['uid'],change['after'] or change['before'])
            return json_result([{k:o[k] for k in ('uid','id','name')} for o in pool.values()])
        m=re.fullmatch('memory/(OBJ-[a-z0-9]+)',key)
        if m:
            out=[]
            uid=m[1]
            for release in s.history():
                v=release['version']
                for change in read(s.maps/v/'changes.json'):
                    if change['uid']==uid:
                        out.append(dict(version=v,viewVersion=v if change['after'] else release['parent'],
                                        at=release['at'],**change))
            first=next((o for o in s.objects('V1.0') if o['uid']==uid),None)
            if first:
                out.append(dict(version='V1.0',at=s.release('V1.0')['at'],kind='base',after=first))
            return json_result(out)
        m=re.fullmatch(r'tile/('+HEX+')',key)
        if m:
            path=s.tile_dir/m[1]
            require(digest(path)==m[1],'点云分块损坏')
            return path.read_bytes(),'application/octet-stream'
        m=re.fullmatch(r'('+VERSION+r')/(?:compare/('+VERSION+r')/)?(scene|raw\.png|map\.png|(?:rgb|depth_preview)/\d+\.jpg)',key)
        if m:
            v,other,part=m.groups()
            if part=='scene':
                return json_result(s.scene(v,other))
            if part.endswith('.png'):
                name='map.png' if part=='raw.png' else 'finished.png'
                return (s.maps/s.release(v)['raster']/name).read_bytes(),'image/png'
            return s.picture(s.release(v),int(Path(part).stem),part.split('/')[0]).read_bytes(),'image/jpeg'
        m=re.fullmatch(r'batch/('+BATCH+r')/(plan|raw|finished|alignment|objects|sahi|cloud|quick-cloud|frame/\d+|rgb/\d+|depth/\d+|depth_preview/\d+|walk|walk/[td]\d+[ab]\.bin)',key)
        if m:
            name,part=m.groups()
            folder=s.batch(name)
            job=s.directory(name)
            if part=='finished':
                return (job/'finished.png').read_bytes(),'image/png'
            if part=='alignment':
                from .registration import suggestion
                geo=read(job/'aligned.json')['registration']
                base=s.head()
                try:
                    fit=suggestion(s,name,base)
                except (ImportError,ValueError,OSError,KeyError) as exc:
                    fit=dict(error=str(exc)[:96])
                return json_result(dict(raw=geo,fit=fit,base=base))
            if part in ('cloud','quick-cloud','objects','sahi'):
                status=read(job/'status.json')
                if part=='objects':
                    return json_result(read(results.artifact(job,status,'box','observations.json')))
                if part=='sahi':
                    return json_result(read(results.artifact(job,status,'sahi','candidates.json')))
                require(status['stages']['cloud'].get('available'),'点云尚未取回')
                parts=[]
                total=sum(t['points'] for t in status['tiles'])
                limit=10000 if part=='quick-cloud' else 65000
                step=max(1,(total+limit-1)//limit)
                for tile in status['tiles']:
                    points=np.fromfile(job/tile['key'],dtype='<f4').reshape(-1,6)
                    parts.append(points[::step])
                points=np.concatenate(parts).astype('<f4')
                data=compact_cloud(points) if part=='quick-cloud' else points.tobytes()
                return data,'application/octet-stream'
            if part=='plan':
                return json_result(dict(geometry=read(folder/'manifest.json')['occupancy_grid'],
                                        base=s.release(s.head())['plan']))
            if part=='raw':
                return (folder/'map.png').read_bytes(),'image/png'
            if part=='walk':
                return self.tour(name),'text/html; charset=utf-8'
            if part.startswith('walk/'):
                return (results.tour_folder(job)/part.split('/')[1]).read_bytes(),'application/octet-stream'
            raw=folder/'received_frames'
            kind,index=part.split('/')
            row=rows(raw/'metadata.jsonl')[int(index)]
            if kind=='frame':
                return json_result(row)
            if kind=='depth':
                file=checked(Path(row['depth_path']).name,r'\d+\.\d+\.png')
                return (raw/kind/file).read_bytes(),'image/png'
            file=checked(Path(row['rgb_path']).name,r'\d+\.\d+\.jpg')
            return (raw/kind/file).read_bytes(),'image/jpeg'
        raise FileNotFoundError()

    def tour(self,name):
        s=self.store
        d=read(results.tour_folder(s.directory(name))/'view.json')
        batch=s.batch(name)
        g=read(batch/'manifest.json')['occupancy_grid']
        with Image.open(batch/'map.png') as im:
            d['plan']=[g['resolution'],*g['origin'],im.height]
        d['floor']='data:image/png;base64,'+base64.b64encode((batch/'map.png').read_bytes()).decode()
        # The template is deployed with code, never supplied by a GPU task.
        html=(Path(__file__).parent/'walk.html').read_text(encoding='utf8')
        return html.replace('/*TOUR_META*/',encode(d).decode().replace('<',r'\u003c')).replace('__BATCH__',name).encode()

    def post(self,op,data):
        if op=='mode':
            mode=data['mode']
            require(mode in ('manual','auto'),'请选择自动或手动')
            write(self.store.root/'processing.json',dict(task=mode))
            return dict(mode=mode)
        if op=='process':
            s=self.store
            batch=checked(data['batch'],BATCH)
            folder=s.batch(batch)
            manifest=read(folder/'manifest.json')
            require(manifest.get('status')=='sealed' and manifest.get('map_saved'),'请先保存并封存 SLAM 地图')
            job=s.directory(batch)
            task=data['task']
            if task=='finish':
                from jaka_robot.mapping.finish import finished
                write(job/'finished.png',finished((folder/'map.png').read_bytes(),manifest['occupancy_grid']['resolution']))
                return dict(ok=True)
            require(task in ('auto',*pipeline.ORDER),'未知处理动作')
            with s.lock:
                require(batch not in {i['id'] for i in s.release(s.head())['index']},'当前地图已收录该批次')
                require(not any(batch in v.get('walks',[]) for v in s.history()),'历史版本正在引用该批漫游')
                status=read(job/'status.json')
                require(status.get('sha') and not (job/'process-request.json').exists() and
                        status.get('state') in ('manual','done','partial','failed'),'请等待归档或当前任务完成')
                require(status.get('revision',0)==data.get('revision'),'批次已有更新，请刷新')
                require(task!='walk' or status['frames']>=3,'漫游至少需要三组 RGB-D')
                if task=='auto':
                    require(any(status.get('stages',{}).get(k,{}).get('state')!='done'
                                for k in pipeline.ORDER if k!='walk' or status['frames']>=3),'已有全部结果')
                    if not (job/'finished.png').exists():
                        self.post('process',dict(task='finish',batch=batch))
                write(job/'process-request.json',dict(task=task,revision=status.get('revision',0),**pipeline.settings(data)))
                self.sync.wake.set()
            return dict(ok=True)
        if op=='review':
            return self.store.review(data['batch'],data)
        if op=='retry':
            job=self.store.directory(data['batch'])
            require(read(job/'status.json')['state'] in ('failed','partial'),'任务未失败')
            write(job/'retry',dict(at=time.time()))
            self.sync.wake.set()
            return dict(ok=True)
        if op=='publish':
            require(data.get('confirmed') is True,'请确认发布或回退')
            response=self.store.publish(data)
            self.sync.wake.set()
            return response
        raise ValueError('未知操作')


def handle(handler,key,post=False):
    service=getattr(handler.server.mapping,'life',None)
    if not service:
        handler.send_json({'error':'尚未启用地图版本管理'},status=503)
        return
    if post and not handler.authorized():
        return
    try:
        if post:
            result=service.post(key,handler.read_settings(256*1024))
        else:
            data,mime=service.get(key)
    except (ValueError,TypeError,IndexError,KeyError,OverflowError,OSError) as e:
        handler.send_json({'error':str(e)[:150] if isinstance(e,ValueError) else '记录不存在或尚未就绪'},status=409)
        return
    if post:
        handler.send_json(result)
    elif key.endswith('/walk') and mime.startswith('text/html'):
        handler.send_data(data,mime,embed_tour=True)
    elif key.startswith('tile/') or '/tile/' in key or key.endswith('/cloud'):
        handler.send_cloud(data,mime)
    else:
        handler.send_data(data,mime)
