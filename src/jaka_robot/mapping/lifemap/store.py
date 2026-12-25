"""One atomic head per site. Immutable deltas, content-addressed clouds and audit events."""
import copy
import os
import shutil
import threading
import time
from pathlib import Path

import numpy as np
from PIL import Image

from . import matching, tiles
from .common import BATCH, VERSION, checked, digest, encode, read, require, sha, write


def difference(before,after):
    result=[]
    left={x['uid']:x for x in before}
    right={x['uid']:x for x in after}
    for uid in sorted(set(left)|set(right)):
        a,b=left.get(uid),right.get(uid)
        if a==b:
            continue
        kind='new' if not a else 'missing' if not b else 'moved' if a['xyz']!=b['xyz'] else 'seen'
        result.append(dict(uid=uid,kind=kind,before=a,after=b))
    return result


def layer(prefix,v):
    return prefix+v[1:]


class Store:
    def __init__(self,home):
        self.home=Path(home)
        self.root=self.home/'versions'
        self.maps=self.root/'maps'
        self.tile_dir=self.root/'tiles'
        self.jobs=self.root/'jobs'
        self.pointer=self.root/'HEAD.json'
        self.lock=threading.RLock()
        self.base=self.maps/'V1.0'
        self.maps.mkdir(exist_ok=True,parents=True)
        self.jobs.mkdir(exist_ok=True)
        if not self.pointer.exists():
            self.bootstrap()
        self.original=read(self.base/'scene.json')
        require(digest(self.base/'scene.json')==self.release('V1.0')['source'],'基线已被改动')

    def bootstrap(self):
        source=(self.home/'atlas').resolve(strict=True)
        scene=read(source/'scene.json')
        require(scene['frames']==len(scene['pictures'])==sum(x['frames'] for x in scene['sessions'])
                and scene['coordinate']==scene['model']['coordinate']
                and digest(source/'map.png')==scene['plan']['revision'],'基线图像、坐标或帧数不一致')
        snapshot=[]
        counts=set()
        for n,o in enumerate(scene['objects'],1):
            require(o['id'] not in counts,'基线编号重复')
            counts.add(o['id'])
            snapshot.append(dict(o,uid=f'OBJ-{n:05}',observations=len(o.get('evidence',[]))))
        if not self.base.exists():
            stage=self.maps/('.baseline-'+os.urandom(5).hex())
            stage.mkdir()
            for filename in ('scene.json','cloud.bin','map.png','finished.png'):
                shutil.copyfile(source/filename,stage/filename)
            for key in ('rgb','depth_preview'):
                (stage/key).mkdir()
                for name in scene['pictures']:
                    checked(name,r'\d+\.\d+\.jpg')
                    path=source/key/name
                    if key=='depth_preview' and not path.exists():
                        continue
                    shutil.copyfile(path,stage/key/name)
            grid=tiles.initial(stage,self.tile_dir,scene['model'])
            release=dict(version='V1.0',parent=None,at=time.time(),reason='初始联合地图',
                         source=digest(stage/'scene.json'),coordinate=scene['coordinate'],index=[],
                         raster='V1.0',plan=scene['plan'],tiles=grid,walks=[],
                         layers=dict(slam='S1.0',objects='O1.0',cloud='C1.0',tour='G1.0',search='I1.0'),
                         frames=scene['frames'],objects=len(snapshot),points=scene['model']['vertices'],stats={})
            write(stage/'snapshot.json',snapshot)
            write(stage/'changes.json',[])
            self.commit(stage,release)
        else:
            write(self.pointer,dict(version='V1.0'))

    def head(self):
        return read(self.pointer)['version']

    def release(self,v):
        return read(self.maps/checked(v,VERSION)/'release.json')

    def history(self):
        v=self.head()
        while v:
            row=self.release(v)
            yield row
            v=row['parent']

    def commit(self,stage,doc):
        v=doc['version']
        write(stage/'release.json',doc)
        # A Windows indexer may briefly hold the freshly written manifest.
        # Keep the rename atomic and never replace a directory that already exists.
        for attempt in range(5):
            try:
                os.rename(stage,self.maps/v)
                break
            except PermissionError:
                if os.name!='nt' or attempt==4 or (self.maps/v).exists():
                    raise
                time.sleep(.04 * 2**attempt)
        write(self.pointer,dict(version=v))

    def objects(self,v):
        stack=[]
        while not (self.maps/checked(v,VERSION)/'snapshot.json').exists():
            stack.append(read(self.maps/v/'changes.json'))
            v=self.release(v)['parent']
        objects={o['uid']:o for o in read(self.maps/v/'snapshot.json')}
        for changes in reversed(stack):
            for c in changes:
                if c['after']:
                    objects[c['uid']]=c['after']
                else:
                    objects.pop(c['uid'],None)
        return list(objects.values())

    def batch(self,name):
        return self.home/'batches'/checked(name,BATCH)

    def directory(self,name):
        return self.jobs/checked(name,BATCH)

    def picture(self,doc,i,kind='rgb'):
        if 0<=i<self.original['frames']:
            return self.base/kind/self.original['pictures'][i]
        i-=self.original['frames']
        for entry in doc['index']:
            if 0<=i<entry['frames']:
                row=read(self.directory(entry['id'])/'aligned.json')['rows'][i]
                return self.batch(entry['id'])/'received_frames'/kind/Path(row['rgb_path']).name
            i-=entry['frames']
        raise ValueError('无效帧号')

    def scene(self,v,compare=None):
        doc=self.release(v)
        d=copy.deepcopy(self.original)
        d.update(objects=self.objects(v),version=v,plan=doc['plan'],frames=doc['frames'])
        for i,s in enumerate(d['sessions']):
            s['area']=s.get('area',min(i,1))
        for item in doc['index']:
            d['sessions'].append(dict(session=len(d['sessions']),area=item['area'],batch_id=item['id'],
                                      frames=item['frames'],sha256=item['sha']))
            d['pictures'].extend(Path(r['rgb_path']).name for r in read(self.directory(item['id'])/'aligned.json')['rows'])
        d['model']['tiles']=doc['tiles']
        d['model']['tileVersion']=sha(encode(doc['tiles']))
        d['model']['vertices']=doc['points']
        if doc['index']:
            d['searchKey']=sha(encode(doc['index']))
        if compare:
            changes=difference(self.objects(compare),d['objects'])
            by={o['uid']:o for o in d['objects']}
            for c in changes:
                if c['after']:
                    by[c['uid']]['change']=c['kind']
                if c['kind'] in ('missing','moved'):
                    old=dict(c['before'],change='missing',id=c['before']['id']+'-old',
                             name=c['before']['name']+'（原位置）',evidence=[],previous=True)
                    d['objects'].append(old)
            d['compare']=compare
        return d

    def summary(self):
        fields='version parent at reason stats layers frames objects points walks batch rollback'.split()
        versions=[{k:d[k] for k in fields if k in d} for d in self.history()]
        for v in versions:
            saved=self.root/'synced'/v['version']
            v['archived']=saved.exists() and bool(read(saved).get('tiles'))
        return dict(current=versions[0]['version'],versions=versions,free=shutil.disk_usage(self.home).free)

    def review(self,batch,params):
        job=self.directory(batch)
        doc=self.release(checked(params['base'],VERSION))
        require(doc['version']==self.head(),'当前版本已变化，请重新审核')
        require(not any(i['id']==batch for i in doc['index']),'当前版本已收录此批次')
        status=read(job/'status.json')
        require(status['state'] in ('done','partial'),'批次尚未完成')
        aligned=read(job/'aligned.json')
        geo=aligned['registration']
        if params.get('confirm_overlay') is True:
            from .registration import suggestion
            require(not params.get('pairs'),"请选择一种配准方式")
            estimate=suggestion(self,batch,doc['version'])
            require(estimate['qualified'] and estimate['after']>=50 and estimate['stable']>=.6*estimate['total']
                    and np.allclose(estimate['transform'],params.get('overlay',[]),atol=1e-5),
                    '墙线或轨迹支持不足，请改用地标')
            t=np.array(estimate['transform'])
        elif params.get('pairs'):
            t=matching.landmarks(params['pairs'])
        else:
            require(geo.get('verified') and geo['error']<=.18 and geo['yaw_error']<=5,
                    '底盘图或轨迹未通过验证，请在两张地图上选择同名地标')
            t=np.array(geo['transform'])
        raw=self.batch(batch)/'received_frames'
        old=self.objects(doc['version'])
        options=matching.propose(old,read(job/'observations.json'),t,raw,aligned,
                                 lambda i:self.picture(doc,i))
        data=dict(base=doc['version'],batch=batch,options=options,transform=t.tolist(),pairs=params.get('pairs',[]),
                  revision=status.get('revision',0),source=status['sha'],area=int(checked(str(params.get('area',1)),r'[01]')),walk=status.get('walk',False))
        key=sha(encode(data))
        write(job/('proposal-'+key+'.json'),data)
        return dict(data,key=key,prior=[{k:o.get(k) for k in ('uid','name','id','xyz','evidence')} for o in old])

    def publish(self,params):
        with self.lock:
            base=self.head()
            require(params.get('base')==base,'版本已变化，请刷新后重新审核')
            previous=self.release(base)
            before=self.objects(base)
            objects={o['uid']:copy.deepcopy(o) for o in before}
            rollback=params.get('rollback')
            raster=params.get('raster') is True and not rollback
            major,minor=map(int,base[1:].split('.'))
            if raster:
                major,minor=major+1,-1
            while True:
                minor+=1
                v=f'V{major}.{minor}'
                if not (self.maps/v).exists():
                    break
            stage=self.maps/('.stage-'+os.urandom(6).hex())
            if rollback:
                require(rollback!=base and any(d['version']==rollback for d in self.history()),'请选择历史版本')
                doc=self.release(rollback)
                after=self.objects(rollback)
                doc.update(reason='恢复到 '+rollback,rollback=rollback,batch=None)
            else:
                batch=checked(params['batch'],BATCH)
                job=self.directory(batch)
                doc=copy.deepcopy(previous)
                key=checked(params['key'],r'[a-f0-9]{64}')
                review=read(job/('proposal-'+key+'.json'))
                status=read(job/'status.json')
                require(sha(encode(review))==key and review['base']==base and status['sha']==review['source']
                        and status.get('revision',0)==review.get('revision',0)
                        and not (job/'process-request.json').exists()
                        and status['state'] in ('done','partial'),'审核内容已变化')
                require(params.get('confirmed') is True,'请确认配准与更新范围')
                choices=params['choices']
                require(isinstance(choices,list) and len(choices)==len(review['options']),'审核条目不完整')
                names=params.get('names',['']*len(choices))
                require(isinstance(names,list) and len(names)==len(choices),'名称与审核条目不一致')
                assigned=set()
                for n,(change,decision) in enumerate(zip(review['options'],choices)):
                    if decision=='skip':
                        continue
                    candidate=change['item']
                    evidence=[dict(e,frame=e['frame']+doc['frames']) for e in candidate['evidence']]
                    if change['kind']=='missing':
                        require(decision=='retire' and len(evidence)>=3,'缺少多帧缺失证据')
                        uid=change['target']
                        require(uid not in assigned and uid in objects,'编号冲突')
                        del objects[uid]
                    else:
                        require(not change['weak'],'单帧证据不能发布，请补扫')
                        if decision=='new':
                            uid='OBJ-'+sha((batch+':'+candidate['id']).encode())[:16]
                            require(uid not in objects,'重复物体')
                            require(isinstance(names[n],str) and len(names[n])<=64,'请使用 64 个字符以内的名称')
                            name=names[n].strip() or candidate['name']
                            old=dict(id=uid,uid=uid,name=name,label=candidate['label'],observations=0,evidence=[])
                        else:
                            uid=decision
                            require(uid in objects and uid not in assigned,'同一物体不能重复更新')
                            old=objects[uid]
                        position=old['xyz'] if change['kind']=='seen' and decision==change['target'] else candidate['xyz']
                        objects[uid]=dict(old,xyz=position,session=review['area'],last_batch=batch,
                                          evidence=(evidence+old['evidence'])[:16],observations=old['observations']+len(evidence))
                    assigned.add(uid)
                after=list(objects.values())
                t=np.array(review['transform'])
                item=dict(id=batch,sha=status['sha'],area=review['area'],transform=t.tolist(),frames=status['frames'])
                doc['index'].append(item)
                doc.update(frames=doc['frames']+item['frames'],batch=batch,rollback=None,reason='审核增量扫描')
                doc['layers']['search']=layer('I',v)
                if params.get('cloud',True):
                    doc['tiles']=tiles.update(doc['tiles'],self.tile_dir,self.original['model'],
                                              self.batch(batch)/'received_frames',job/'aligned.json',status['tiles'],t)
                    doc['points']=sum(x['vertices'] for x in doc['tiles'].values())
                    doc['layers']['cloud']=layer('C',v)
                if review['walk']:
                    doc['walks'].append(batch)
                    doc['layers']['tour']=layer('G',v)
                if raster:
                    self.raster(batch,t,stage,doc,v)
                write(stage/'review.json',dict(proposal=review,choices=choices,names=names,registration=item))
            changes=difference(before,after)
            if changes and not rollback:
                doc['layers']['objects']=layer('O',v)
            stats={k:sum(c['kind']==k for c in changes) for k in ('new','moved','missing','seen')}
            doc.update(version=v,parent=base,objects=len(after),at=time.time(),stats=stats)
            write(stage/'changes.json',changes)
            if rollback or minor%10==0:
                write(stage/'snapshot.json',after)
            self.commit(stage,doc)
            return dict(current=v,stats=stats)

    def raster(self,batch,t,stage,doc,v):
        # Reproject the new survey into the *same* metric frame. No navigation upload.
        folder=self.batch(batch)
        grid=read(folder/'manifest.json')['occupancy_grid']
        plan=doc['plan']
        with Image.open(self.maps/doc['raster']/'map.png') as original, Image.open(folder/'map.png') as new:
            def basis(x,y,res,h):
                return np.array([[res,0,x],[0,-res,y+h*res],[0,0,1.]])
            old=basis(plan['origin_x'],plan['origin_y'],plan['resolution'],original.height)
            ref=basis(*grid['origin'],grid['resolution'],new.height)
            rel=t[np.ix_([0,1,3],[0,1,3])]@ref
            transform=np.linalg.inv(rel)@old
            buf=new.convert('L').transform(original.size,Image.AFFINE,tuple(transform[:2].ravel()),fillcolor=205)
            a=np.asarray(buf)
            active=(a<75)|(a>=245)
            require(active.sum()>32,'扫描区域未与底图相交')
            stage.mkdir(exist_ok=True)
            out=Image.fromarray(np.where(active,a,np.asarray(original.convert('L'))).astype('u1'))
            out.save(stage/'map.png')
            from jaka_robot.mapping.finish import finished
            write(stage/'finished.png',finished((stage/'map.png').read_bytes(),plan['resolution']))
            doc.update(raster=v,plan=dict(plan,revision=digest(stage/'map.png')))
            doc['layers']['slam']=layer('S',v)
