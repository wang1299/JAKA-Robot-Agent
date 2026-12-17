"""Produce a local, file-protocol viewer and the same tour for the 9002 workbench."""
import argparse
import base64
import hashlib
import json
import math
from pathlib import Path

from PIL import Image
import numpy as np


def build(folder, atlas, partial=False):
    meta=json.loads((folder/'poses.json').read_bytes())
    scene=json.loads((atlas/'scene.json').read_bytes())
    assert meta['coordinate']==scene['coordinate']
    src=folder/'web'
    app=folder/'site'
    files=folder/'resources'
    app.mkdir(exist_ok=True)
    files.mkdir(exist_ok=True)
    if partial:
        tiles=[]
        for f in sorted(src.glob('t*.bin'))[:17]:
            a=np.fromfile(f,dtype='<u2').reshape(-1,8)[:,:2].astype(float)
            bounds=(np.stack([a.min(0),a.max(0)])-32768)/500
            tiles.append(dict(name=f.name,s=1,n=len(a),box=bounds.tolist(),sha=hashlib.sha256(f.read_bytes()).hexdigest()))
    else:
        extra=folder/'extra'
        audit=json.loads(((extra if (extra/'audit.json').exists() else src)/'audit.json').read_bytes())
        assert audit['coordinate']==meta['coordinate']
        assert set(range(289))==set(i for b in audit['blocks'] for i in b['ids'])
        tiles=audit['tiles']
    assets=[]
    for tile in tiles:
        path=src/tile['name']
        if not path.exists() and not partial:
            path=extra/tile['name']
        data=path.read_bytes()
        assert len(data)==tile['n']*16 and hashlib.sha256(data).hexdigest()==tile['sha']
        split=((len(data)//16+7)//8)*16 if len(data)>180000 else len(data)
        for level,buf in enumerate((data[:split],data[split:])):
            if not buf: continue
            name=tile['name'][:-4]+'ab'[level]
            digest=hashlib.sha256(buf).hexdigest()
            assets.append(dict(id=name,n=len(buf)//16,b=tile['box'],s=tile['s'],lod=level,sha=digest))
            target=app/(name+'.bin')
            if not target.exists() or hashlib.sha256(target.read_bytes()).hexdigest()!=digest:
                target.write_bytes(buf)
            js=files/(name+'.js')
            if not js.exists() or js.stat().st_mtime<target.stat().st_mtime:
                js.write_bytes(b'window.tourBytes("'+name.encode()+b'","'+base64.b64encode(buf)+b'");')
    # Stream metric depth grids separately from the Gaussian tiles. Each vertex is
    # sampled at pixel (4 + 8i, 4 + 8j) and uses the original optical intrinsics.
    grids=[]
    calibration=[]
    base=[]
    for c in meta['cameras']:
        p=c['pose']
        assert Path(c['image']).name==scene['pictures'][c['id']]
        # file:// images may be displayed but cannot be uploaded to WebGL as textures.
        key=f"r{c['id']}"
        (files/(key+'.js')).write_bytes(b'window.tourBytes("'+key.encode()+b'","'+base64.b64encode((atlas/c['image']).read_bytes())+b'");')
        base.append([*[round(n,4) for n in c['xyz']],round(math.atan2(p[1][2],p[0][2]),5),round(math.asin(p[2][2]),5),c['s'],Path(c['image']).name])
        k=c['K']
        calibration.append([k[0][0],k[1][1],k[0][2],k[1][2],*[round(p[j][i],7) for i in range(3) for j in range(3)]])
    predicted=folder/'predicted.bin'
    fallback=np.fromfile(predicted,dtype='<u2').reshape(len(base),100,160) if predicted.exists() else None
    for i in range(0,len(base),8):
        block=bytearray()
        for j,entry in enumerate(base[i:i+8],i):
            with Image.open(atlas/'depth'/(Path(entry[6]).stem+'.png')) as image:
                assert image.size==(1280,800)
                sensor=np.asarray(image)[4::8,4::8].astype('<u2')
                valid=(sensor>=300)&(sensor<=6200)
                # High bit marks model-only estimates. Never write into source images.
                fill=(fallback[j]|0x8000) if fallback is not None else 0
                block.extend(np.where(valid,sensor,fill).astype('<u2').tobytes())
        name=f'd{i//8:04d}a'
        digest=hashlib.sha256(block).hexdigest()
        grids.append(dict(id=name,sha=digest))
        (app/(name+'.bin')).write_bytes(block)
        (files/(name+'.js')).write_bytes(b'window.tourBytes("'+name.encode()+b'","'+base64.b64encode(block)+b'");')
    plan=scene['plan']
    with Image.open(atlas/'finished.png') as image:
        h=image.height
    info=dict(tiles=assets,cams=base,grids=grids,calibration=calibration,coordinate=scene['coordinate'],plan=[plan['resolution'],plan['origin_x'],plan['origin_y'],h],
              floor='data:image/png;base64,'+base64.b64encode((atlas/'finished.png').read_bytes()).decode())
    here=Path(__file__).resolve().parent
    html=(here/'tour.html').read_text(encoding='utf8').replace('/*TOUR_SOURCE*/',(here/'tour.js').read_text(encoding='utf8'))
    html=html.replace('/*TOUR_META*/',json.dumps(info,allow_nan=False,separators=(',',':')).replace('<',r'\u003c'))
    assert '/*TOUR_' not in html
    for path in (app/'index.html',folder/'JAKA-289.html'):
        path.write_text(html,encoding='utf8')
    stamp=app/'atlas.sha256'
    if not partial:
        stamp.write_text(hashlib.sha256((atlas/'scene.json').read_bytes()).hexdigest(),encoding='ascii')
    elif stamp.exists():
        stamp.unlink()
    print(len(assets),'assets',sum(t['n'] for t in assets),'Gaussians',len(base),'views')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    p.add_argument('--atlas',type=Path,default=Path('outputs/workbench-integration/atlas'))
    p.add_argument('--partial',action='store_true',help='Indoor-only development preview')
    build(**vars(p.parse_args()))
