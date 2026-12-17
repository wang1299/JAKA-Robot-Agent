"""Resample predicted metric depths onto the original sensor grid for missing returns."""
import sys
from pathlib import Path
import json
import numpy as np
from PIL import Image


def main(folder, atlas):
    meta=json.loads((folder/'poses.json').read_bytes())
    audit=folder/'extra'/'audit.json'
    if not audit.exists():
        audit=folder/'web'/'audit.json'
    grids=np.zeros((289,100,160),dtype='<u2')
    scores=np.full(289,np.inf)
    rows,cols=np.mgrid[4:800:8,4:1280:8]
    for b in json.loads(audit.read_bytes())['blocks']:
        root=folder/b['path']
        intrinsics=json.loads((root/'cameras.json').read_bytes())['intrinsics']
        for idx,j in enumerate(b['ids']):
            c=meta['cameras'][j]
            intr=intrinsics[idx]
            assert int(intr['camera_id'])==j
            a=np.array(c['K'])
            k=np.array(intr['matrix'])
            z=np.load(root/'depth'/f'{j:06d}.npy').squeeze()*1000/b['scale']
            u=np.rint((cols-a[0,2])*k[0,0]/a[0,0]+k[0,2]).astype('i')
            v=np.rint((rows-a[1,2])*k[1,1]/a[1,1]+k[1,2]).astype('i')
            est=z[v.clip(0,z.shape[0]-1),u.clip(0,z.shape[1]-1)]
            with Image.open(atlas/'depth'/(Path(c['image']).stem+'.png')) as im:
                ref=np.asarray(im)[rows,cols]
            ok=(ref>300)&(ref<5000)&np.isfinite(est)&(est>100)
            if ok.sum()<50:continue
            ratio=ref[ok]/est[ok]
            med=np.median(ratio)
            # Choose one prediction per view, using relative residual at valid pixels.
            error=np.median(np.abs(np.log(ratio/med)))+.04*abs(np.log(med))
            if error<scores[j]:
                scores[j]=error
                grid=np.where(np.isfinite(est)&(est>100),np.clip(est*med,300,13000),0)
                grids[j]=np.rint(grid).astype('<u2')
    print('Grids',np.isfinite(scores).sum(),'zero samples',(grids==0).sum())
    grids.tofile(folder/'predicted.bin')


if __name__=='__main__':
    main(Path(sys.argv[1]),Path('atlas'))
