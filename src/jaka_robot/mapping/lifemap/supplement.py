"""Batch-only SAHI. Store original frame numbers, never auto-publish hits."""
from pathlib import Path
import sys
import numpy as np
from PIL import Image
from .common import read,write,require
from .pipeline import TARGETS


def process(raw,dest):
    from jaka_robot.retrieval.sahi import detector
    from jaka_robot.retrieval.sahi.server import boxes,locate,cluster
    group=read(raw.parent/'aligned.json')
    targets=read(dest/'targets.json')
    model=detector.init()
    rows=group['rows']
    output=[]
    for j,key in enumerate(targets):
        phrase,label=TARGETS[key]
        hits=[]
        for i,row in enumerate(rows):
            pred=detector.detect(model,raw/row['rgb_path'],phrase)
            require(pred['tiles']>0,'未执行切片')
            found=boxes(pred,.38)
            if found:
                with Image.open(raw/row['depth_path']) as im:
                    depth=np.asarray(im)
                for b in found[:6]:
                    point=locate(b['box'],depth,group['info']['camera'],row['pose_4x4'])
                    hits.append((point,dict(frame=row['frame_id'],box=b['box'],score=b['score'],
                                            mode=b['mode'],slice=b['slice'])))
            if i%5==0:
                write(dest/'progress.json',dict(n=j*len(rows)+i+1,total=len(targets)*len(rows),hits=len(hits)))
        for track in cluster(hits,.1):
            e=track['evidence']
            output.append(dict(label=phrase,name=label,id='sahi-'+str(len(output)),evidence=e,
                               xyz=None if track['xyz'] is None else track['xyz'].round(4).tolist(),
                               score=e[0]['score']))
    write(dest/'candidates.json',sorted(output,key=lambda o:-o['score']))


if __name__=='__main__':
    process(*map(Path,sys.argv[1:]))
