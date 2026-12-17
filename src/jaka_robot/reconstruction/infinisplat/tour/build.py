"""Build overlapping InfiniSplat v3 pose blocks. Run from ~/jaka-atlas-gpu."""
import hashlib, json, sys, time, os, subprocess
from pathlib import Path
import numpy as np

def read(p):
    return json.loads(p.read_bytes())

def windows(n, length=16, overlap=4):
    if n <= length:
        return [list(range(n))]
    count = 1 + int(np.ceil((n-length)/(length-overlap)))
    return [list(range(start,start+length)) for start in np.linspace(0,n-length,count).round().astype(int).tolist()]

def prepare(folder, atlas, calibration):
    scene=read(atlas/'scene.json')
    meta=(atlas/'metadata.jsonl').read_bytes()
    rows=[json.loads(s) for s in meta.splitlines()]
    assert len(rows)==scene['frames']==289
    assert hashlib.sha256(meta).hexdigest()=='4078a6acdbf08696b0ff2e159865bf8ce76a16a053176b79fc2eff037498ecc2'
    indoor=read(calibration)
    cams=[]
    for i,r in enumerate(rows):
        assert r['coordinate_frame_id']==scene['coordinate'] and r['frame_id']==i
        assert Path(r['rgb_path']).name==scene['pictures'][i]
        k=scene['sessions'][r['session']]['camera']
        pose = np.array(r['pose_4x4'],dtype=float)
        if r['session']:
            adjusted=np.array(indoor['extrinsics'][i-213]['matrix'])
            assert np.linalg.norm(adjusted[:3,3]-pose[:3,3])<.25
            pose=adjusted
        assert np.allclose(pose[:3,:3].T@pose[:3,:3],np.eye(3),atol=.001)
        cams.append(dict(id=i,s=r['session'],xyz=pose[:3,3].tolist(),pose=pose.tolist(),image=r['rgb_path'],
                        K=[[k['fx'],0,k['cx']],[0,k['fy'],k['cy']],[0,0,1]]))
    blocks=[]
    for start,n in [(213,76),(0,213)]:
        for idx in windows(n):
            ids=[start+j for j in idx]
            title=f'b{ids[0]:03d}'
            base=folder/'inputs'/title
            (base/'images').mkdir(parents=True,exist_ok=True)
            ctr=np.mean([cams[j]['xyz'] for j in ids],axis=0)
            doc=dict(num_cameras=len(ids),extrinsics=[],intrinsics=[])
            for j in ids:
                c=cams[j]
                cam=np.array(c['pose'])
                cam[:3,3]-=ctr
                image=atlas/c['image']
                cid=f'{j:06d}'
                file=base/'images'/(cid+image.suffix)
                if not file.exists(): file.symlink_to(image.resolve(strict=True))
                doc['extrinsics'].append(dict(camera_id=cid,matrix=cam.tolist()))
                doc['intrinsics'].append(dict(camera_id=cid,matrix=c['K']))
            (base/'prior_camera.json').write_text(json.dumps(doc))
            blocks.append(dict(name=title,ids=ids,origin=ctr.tolist()))
    assert set(range(len(cams)))==set(j for b in blocks for j in b['ids'])
    (folder/'poses.json').write_text(json.dumps(dict(coordinate=scene['coordinate'],cameras=cams,blocks=blocks)))
    return blocks

def verify(folder,b,root):
    inp=read(folder/'inputs'/b['name']/'prior_camera.json')
    out=read(root/'cameras.json')
    a,p=(np.array([v['matrix'] for v in data['extrinsics']]) for data in [out,inp])
    assert a.shape==p.shape and np.max(abs(a[:,:3,:3]-p[:,:3,:3]))<.001
    x,y=a[:,:3,3],p[:,:3,3]
    f=float((x*y).sum()/(y*y).sum())
    err=float(np.linalg.norm(x/f-y,axis=1).max())
    assert f>0 and err<.001 and (root/'gaussians.ply').stat().st_size>10000
    return dict(path=str(root.relative_to(folder)),scale=f,error=err,resolution=read(root/'run.json')['resolution'])

def main():
    os.umask(0o077)
    folder=Path(sys.argv[1])
    blocks=prepare(folder,Path('atlas'),Path(sys.argv[2]))
    print('Prepared',len(blocks),'blocks',flush=True)
    for i,b in enumerate(blocks):
        name=b['name']
        ok=folder/(name+'.json')
        if ok.exists():continue
        for width in [896,784,672]:
            target=folder/f'gs-{width}'
            log=folder/f'{name}-{width}.log'
            for retry in range(20):
                if subprocess.run(['pgrep','-fu',os.environ['USER'],'(search_server[.]py|main[.]py retrieval) --worker'],stdout=subprocess.DEVNULL).returncode==0:
                    time.sleep(8)
                    continue
                print(time.strftime('%H:%M:%S'),i+1,name,width,'starting',flush=True)
                with log.open('w') as stream:
                    rc=subprocess.run([sys.executable,'-u',str(Path(__file__).with_name('infer_lowmem.py')),
                        '--mode','pose','--input_path',str(folder/'inputs'/name),'--output_path',str(target),
                        '--no_cam_align','--resolution',str(width),str(width*5//8)],stdout=stream,stderr=subprocess.STDOUT,timeout=240).returncode
                info=log.read_text()
                if 'GPU busy, retry later' in info:
                    time.sleep(8)
                    continue
                break
            else: raise RuntimeError('GPU occupied')
            if not rc:
                result=verify(folder,b,target/name)
                ok.write_text(json.dumps(result))
                print('Done',name,result,flush=True)
                break
            print(info[-700:],flush=True)
            if 'out of memory' not in info.lower() and 'alloc_failed' not in info.lower(): raise RuntimeError(log)
        else: raise RuntimeError('Insufficient memory')
    print('Completed',len(blocks),'blocks',flush=True)

if __name__=='__main__':
    main()
