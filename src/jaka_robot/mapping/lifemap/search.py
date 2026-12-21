"""Construct GPU inference records from a frozen baseline and arbitrary approved scans."""
import numpy as np

from .common import BATCH, HEX, checked, encode, read, require, sha


def records_for(root, key, baseline, source):
    if not key:
        return baseline,source
    checked(key, HEX)
    index=read(root/'sahi'/(key+'.json'))
    require(sha(encode(index))==key,'检索版本已变化')
    result=list(baseline)
    for item in index:
        path=root/'datasets'/checked(item['id'],BATCH)
        require(read(path/'ARCHIVED.json')['sha']==item['sha'],'归档校验不匹配')
        group=read(path/'aligned.json')
        t=np.asarray(item['transform'],float)
        for r in group['rows']:
            entry=dict(r,session=item['area'],frame_id=len(result),camera=group['info']['camera'],
                       pose_4x4=(t@np.asarray(r['pose_4x4'])).tolist())
            for field in ('rgb_path','depth_path'):
                entry[field]=str(path/'received_frames'/r[field])
            result.append(entry)
    return result,sha((source+key).encode())
