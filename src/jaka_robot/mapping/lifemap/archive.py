"""Authenticated workbench extension for the existing loopback-only GPU service.

Only typed content is accepted. Never extract an uploaded archive, load pickles,
execute a supplied command or accept destination paths from the caller.
"""
import base64
import os
from pathlib import Path
import re
import shutil
import threading
import time
import traceback

from .common import BATCH, VERSION, HEX, checked, digest, encode, pair_files, read, require, rows, sha, write

RAW = (r'(?:received_frames/(?:rgb/\d+\.\d+\.jpg|depth/\d+\.\d+\.png|depth_preview/\d+\.\d+\.jpg'
       r'|evidence/\d+\.\d+\.json|metadata\.jsonl)|manifest\.json|rosbridge\.jsonl|slam_trajectory\.jsonl'
       r'|map\.png|map\.yaml|aligned\.json|video/[0-9a-f]{12}/(?:frames\.jsonl|depth\.zip|rgb\.mp4|manifest\.json))')
RELEASE = r'(?:release\.json|snapshot\.json|changes\.json|review\.json|scene\.json|map\.png|finished\.png|cloud\.bin|tour/(?:index\.html|[dt]\d{4}[ab]\.bin))'
CHUNK = 1024*1024


class Archive:
    def __init__(self, root, reserve=8*1024**3):
        self.root = Path(root)
        self.reserve = reserve
        self.lock = threading.RLock()
        for folder in ('datasets','maps','reconstruction','logs','sahi','object_memory','jobs','tiles'):
            (self.root/folder).mkdir(parents=True,exist_ok=True)

    def dispatch(self, data):
        with self.lock:
            op = data['op']
            if op == 'ping':
                return dict(archive='JAKA-Data-v1', free=shutil.disk_usage(self.root).free)
            if op in ('put','offset'):
                kind = data['kind']
                require(kind in ('datasets','maps','tiles'), '未知归档类型')
                name = checked(data['id'], BATCH if kind=='datasets' else VERSION)
                key = checked(data['key'], {'datasets':RAW,'maps':RELEASE,'tiles':HEX}[kind])
                require('..' not in key and '\\' not in key, '路径异常')
                folder = self.root/kind if kind=='tiles' else self.root/kind/name
                if kind=='tiles':
                    require(key==data['sha'],'点云地址与内容不一致')
                dest = folder/key
                require(dest.resolve().is_relative_to((self.root/kind).resolve()), '路径无效')
                size = data['size']
                expected = checked(data['sha'], HEX)
                require(type(size) is int and 0<size<=128*1024**3, '归档文件长度无效')
                if dest.exists():
                    require(dest.stat().st_size==size and digest(dest)==expected, '已封存的同名文件校验冲突')
                    return dict(offset=size, sha=expected)
                require(not (folder/'ARCHIVED.json').exists(), '已封存，不允许追加')
                tmp = dest.with_name('.'+dest.name+'.'+expected+'.part')
                pos = tmp.stat().st_size if tmp.exists() else 0
                if op=='put' and data['offset']!=pos and pos<size:
                    return dict(offset=pos)
                if op=='offset' and pos<size:
                    return dict(offset=pos)
                if pos<size:
                    require(data['offset']==pos, '上传中断，请从断点重试')
                    buf = base64.b64decode(data['body'],validate=True)
                    require(0<len(buf)<=CHUNK and pos+len(buf)<=size, '数据块无效')
                    require(shutil.disk_usage(self.root).free>self.reserve+len(buf),'归档磁盘空间不足')
                    dest.parent.mkdir(parents=True,exist_ok=True)
                    with tmp.open('ab') as f:
                        f.write(buf)
                        f.flush()
                        os.fsync(f.fileno())
                    pos += len(buf)
                if pos==size:
                    if digest(tmp)!=expected:
                        tmp.unlink()
                        raise ValueError('完整性检查失败，将重新传输')
                    tmp.replace(dest)
                    return dict(offset=pos,sha=expected)
                return dict(offset=pos)
            if op=='seal':
                return self.seal(data)
            if op=='publish':
                return self.publish(data)
            batch = checked(data['id'], BATCH)
            path = self.root/'jobs'/batch
            if op=='process':
                from .pipeline import enqueue
                return enqueue(self.root,batch,data)
            if op=='preview':
                ids = data['frames']
                require(isinstance(ids,list) and 4<=len(ids)<=12 and len(set(ids))==len(ids), '预览帧无效')
                for item in ids:
                    checked(item,r'\d+\.\d+')
                    for key in ('rgb/'+item+'.jpg','depth/'+item+'.png','evidence/'+item+'.json'):
                        require((self.root/'datasets'/batch/'received_frames'/key).is_file(),'预览帧未就绪')
                if not (path/'status.json').exists() and not (path/'preview.queue').exists():
                    write(path/'preview.queue',ids)
                return {'ok':True}
            if op=='status':
                out=read(path/'status.json') if (path/'status.json').exists() else {'state':'receiving'}
                if (path/'preview.json').exists():
                    out['preview']=read(path/'preview.json')
                return out
            if op=='retry':
                job=read(path/'status.json')
                require(job['state'] in ('failed','partial'), '当前任务无需重试')
                if 'stages' in job:
                    from .pipeline import enqueue
                    return enqueue(self.root,batch,dict(task='auto',revision=job['revision'],
                        targets=job['targets'],strategy=job['strategy']))
                write(path/'status.json',{'state':'queued'})
                return {'ok':True}
            if op=='result':
                key=checked(data['key'],r'(?:runs/[0-9]{1,10}/(?:box|cloud|walk|sahi)/)?(?:objects\.json|candidates\.json|(?:cloud|walk)/[a-z0-9_-]+\.(?:bin|json))')
                file = self.root/'reconstruction'/batch/key
                offset = data['offset']
                require(type(offset) is int and 0<=offset<file.stat().st_size,'无效下载位置')
                with file.open('rb') as f:
                    f.seek(offset)
                    buf = f.read(CHUNK)
                return dict(body=base64.b64encode(buf).decode(),size=file.stat().st_size,
                            sha=digest(file) if not offset else None)
            raise ValueError('归档操作无效')

    def seal(self, data):
        batch = checked(data['id'],BATCH)
        base = self.root/'datasets'/batch
        receipt = base/'ARCHIVED.json'
        require(digest(base/'manifest.json')==data['manifest'], '封存清单不完整')
        if not receipt.exists():
            manifest = read(base/'manifest.json')
            raw = base/'received_frames'
            items = rows(raw/'metadata.jsonl')
            aligned = read(base/'aligned.json')
            require(manifest['status']=='sealed' and manifest['id']==batch and items and
                    len(items)==manifest['photos']==len(aligned['rows'])==aligned['info']['frame_count']
                    and aligned['info']['batch_id']==batch,'封存状态与帧数不一致')
            names = ['manifest.json','received_frames/metadata.jsonl','aligned.json','map.png','map.yaml',
                     'rosbridge.jsonl','slam_trajectory.jsonl']
            lookup={it['frame_id']:it for it in items}
            require(len(lookup)==len(items),'重复帧')
            for i,r in enumerate(aligned['rows']):
                rawrow=lookup[r['source_frame_id']]
                keys=pair_files(rawrow)
                ev=read(raw/keys[-1])
                require(r['frame_id']==i and r['rgb_path']==keys[0] and r['depth_path']==keys[1] and
                        ev['frame_id']==rawrow['frame_id'] and ev['rgb_timestamp']==r['timestamp']==rawrow['timestamp']
                        and ev['alignment']=='depth_to_color' and ev['depth_unit']=='millimeter'
                        and r['coordinate_frame_id']==aligned['info']['coordinate_frame_id'], '帧位姿或时间戳不匹配')
                names.extend('received_frames/'+k for k in keys)
            for key in data.get('video',[]):
                require(checked(key,RAW).startswith('video/'),'视频索引无效')
                names.append(key)
            hashes={key:digest(base/key) for key in names}
            require(sha(encode(hashes))==data['inventory'], '服务器归档与树莓派校验值不一致')
            write(receipt,dict(frames=len(items),sha=data['inventory'],files=hashes,at=time.time()))
        saved=read(receipt)
        require(saved['sha']==data['inventory'],'归档版本冲突')
        status=self.root/'jobs'/batch/'status.json'
        if not status.exists():
            if 'task' in data:
                from .pipeline import enqueue
                enqueue(self.root,batch,data,initial=True)
            else:
                write(status,{'state':'queued'})
        return dict(sha=saved['sha'],frames=saved['frames'])

    def publish(self,data):
        v=checked(data['id'],VERSION)
        base=self.root/'maps'/v
        files=data['files']
        require('release.json' in files and all(digest(base/checked(k,RELEASE))==h for k,h in files.items()),
                '地图版本校验失败')
        doc=read(base/'release.json')
        require(doc['version']==v, '版本不一致')
        for tile in doc['tiles'].values():
            key=checked(tile['sha256'],HEX)
            file=self.root/'tiles'/key
            require(file.stat().st_size==tile['vertices']*9 and digest(file)==key,'点云分块不完整')
        index=doc['index']
        for batch in index:
            b=self.root/'datasets'/checked(batch['id'],BATCH)
            require(read(b/'ARCHIVED.json')['sha']==batch['sha'],'原始数据尚未封存')
        # The search index only references immutable, locally verified datasets.
        key=sha(encode(index))
        write(self.root/'sahi'/(key+'.json'),index)
        if (base/'changes.json').is_file():
            write(self.root/'object_memory'/(v+'.json'),read(base/'changes.json'))
        tiles=sha(encode(doc['tiles']))
        write(base/'ARCHIVED.json',dict(files=files,search=key,tiles=tiles))
        return dict(search=key,tiles=tiles)

    def start(self, handler):
        def loop():
            # A single daemon services previews and sealed work, including interrupted jobs.
            while True:
                try:
                    dirs=sorted((self.root/'jobs').iterdir(),key=lambda p:p.stat().st_mtime)
                    for path in dirs:
                        if not re.fullmatch(BATCH,path.name):
                            continue
                        job=path/'status.json'
                        if job.exists():
                            if read(job)['state'] not in ('queued','building','reconstructing'):
                                continue
                            try:
                                if 'stages' in read(job):
                                    from .pipeline import run
                                    from .worker import execute
                                    run(self.root,path.name,execute)
                                    continue
                                write(job,{'state':'building'})
                                result=handler(self.root,path.name,None)
                                write(job,result)
                            except Exception as e:
                                traceback.print_exc()
                                write(job,dict(read(job),state='failed',error=str(e)[:160]))
                        elif (path/'preview.queue').exists():
                            try:
                                result=handler(self.root,path.name,read(path/'preview.queue'))
                                write(path/'preview.json',result)
                            except Exception:
                                traceback.print_exc()
                            finally:
                                (path/'preview.queue').unlink(missing_ok=True)
                except Exception:
                    traceback.print_exc()
                time.sleep(2)
        threading.Thread(target=loop,name="mapping-archive",daemon=True).start()
