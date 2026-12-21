"""Provisional sliced-search observations only. Never write them into a release."""
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

from .common import read, write
from .worker import GPU, preview_data


def main(raw, queue, out):
    from jaka_robot.retrieval.sahi import detector
    from jaka_robot.retrieval.sahi.server import boxes,locate
    data=preview_data(raw,'preview',read(queue))
    model=detector.init()
    items=[]
    for row in data['rows'][-2:]:
        with Image.open(raw/row['depth_path']) as im:
            depth=np.asarray(im)
        for phrase,name in [('cup','杯子'),('computer mouse','鼠标'),('chair','椅子')]:
            rawpred=detector.detect(model,raw/row['rgb_path'],phrase)
            for b in boxes(rawpred,.42)[:4]:
                xyz=locate(b['box'],depth,data['info']['camera'],row['pose_4x4'])
                if xyz is not None:
                    items.append(dict(label=name,xyz=xyz.round(3).tolist(),box=b['box'],score=b['score'],
                                      frame=row['source_frame_id']))
    write(out,dict(at=time.time(),frames=read(queue),items=items))


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
