"""Read-only local SLAM scenes. Never register, publish or merge a scan on GET."""
from datetime import datetime, timezone, timedelta
from pathlib import Path

import numpy as np

from .common import checked, encode, pair_files, read, require, sha
from .results import artifact


def available(status):
    box = status.get('stages', {}).get('box', {})
    return bool(box.get('available') and box.get('state') == 'done')


def _cloud(grid, status, coordinate):
    stage = status['stages'].get('cloud', {})
    if not stage.get('available') or not status.get('tiles'):
        return None
    tiles = status['tiles']
    total = sum(int(t['points']) for t in tiles)
    require(total == stage['points'] and total > 0, '点云分块数量与批次不符')
    center = np.array(grid['origin'][:2]) + .5 * grid['resolution'] * np.array([grid['width'], grid['height']])
    # One grid for all chunks. Never confuse a raw XYZRGB digest with the wire ETag.
    extent = max(grid['width'], grid['height']) * grid['resolution'] * .5
    unit = max(.002, (extent + 12.) / 32760.)
    origin = [*center.tolist(), 0.]
    version = sha(encode([coordinate, origin, unit, tiles]))
    return dict(vertices=total, origin=origin, unit_m=unit, axes=np.eye(3).tolist(),
                spacing_m=stage.get('spacing_m', .045), coordinate=coordinate, tileVersion=version,
                tiles=[dict(vertices=t['points'], index=i) for i,t in enumerate(tiles)])


def chunk(store, batch, version, index):
    job = store.directory(batch)
    status = read(job/'status.json')
    grid = read(store.batch(batch)/'manifest.json')['occupancy_grid']
    model = _cloud(grid, status, 'scan:'+batch)
    require(model and version == model['tileVersion'], '点云已更新，请刷新预览')
    item = status['tiles'][index]
    key = checked(item['key'], r'runs/\d+/cloud/cloud/\d+\.bin')
    data = (job/key).read_bytes()
    require(sha(data) == item['sha'] and len(data) == item['points']*24, '预览分块校验失败')
    values = np.frombuffer(data, '<f4').reshape(-1,6)
    xyz = np.rint((values[:,:3] - model['origin']) / model['unit_m'])
    require(np.isfinite(values).all() and np.max(abs(xyz)) <= 32767, '点云坐标超出范围')
    return xyz.astype('<i2').tobytes()+values[:,3:].clip(0,255).astype('u1').tobytes()


def scene(store, batch):
    folder, job = store.batch(batch), store.directory(batch)
    status = read(job/'status.json')
    manifest = read(folder/'manifest.json')
    require(manifest['status']=='sealed' and manifest['map_saved'] and available(status),
            '批次未封存或拟物体结果尚未取回')
    grid = manifest['occupancy_grid']
    aligned = read(job/'aligned.json')
    frames = aligned['rows']
    require(len(frames)==manifest['photos'] and frames and aligned['info']['batch_id']==batch,
            '批次与配准帧不匹配')
    objects = read(artifact(job,status,'box','observations.json'))
    captures, pictures = [], []
    tz = timezone(timedelta(hours=8))
    for i, row in enumerate(frames):
        require(i==row['frame_id'], '配准帧号不连续')
        pictures.append(Path(pair_files(row)[0]).name)
        dt = datetime.fromtimestamp(row['timestamp'],tz)
        captures.append(dict(frame=i, date=dt.strftime('%Y-%m-%d %H:%M:%S'),
                             xy=[r[3] for r in row['pose_4x4'][:2]]))
    for obj in objects:
        obj['id'] = '#'+str(obj['id']).lstrip('#')
        require(all(0<=e['frame']<len(frames) for e in obj['evidence']), '物体证据帧越界')
    coordinate = 'scan:'+batch
    # Observations and tile vertices already use the scan frame. Applying the
    # chassis transform here would move them off this scan's own occupancy grid.
    return dict(draft=batch, title=batch, coordinate=coordinate, frames=len(frames),
                run=status['stages']['box']['run'], objects=objects, pictures=pictures,
                sessions=[dict(batch_id=batch, frames=len(frames), captures=captures)],
                plan=dict(origin_x=grid['origin'][0],origin_y=grid['origin'][1],
                          resolution=grid['resolution'],width=grid['width'],height=grid['height']),
                finished=(job/'finished.png').is_file(), walk=bool(status.get('walk')),
                model=_cloud(grid,status,coordinate))


def picture(store, batch, kind, index):
    row = read(store.directory(batch)/'aligned.json')['rows'][index]
    require(row['frame_id']==index, '图像索引与批次不匹配')
    name = pair_files(row)[{'rgb':0,'depth_preview':2}[kind]]
    return (store.batch(batch)/'received_frames'/name).read_bytes()
