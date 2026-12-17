"""Persistent conversation-scoped photo comparison; no inference or motion.

The first image is captured only by an explicit POST. Third-person photos are
separate uploads, never silently used as a reference/goal for a robot task.
"""
from contextlib import contextmanager
import copy
import hashlib
import io
import json
import logging
import re
import threading
import time
import uuid
import warnings
from urllib.parse import urlencode

from jaka_robot.agent.memory import valid_id
from jaka_robot.agent.media import URL_RE

MAX_IMAGE_BYTES=6*1024*1024
EVENT_KIND='viewpoint_comparison'
_init_lock=threading.Lock()


class ViewpointBusy(RuntimeError): pass
class ViewpointChanged(ValueError): pass
class ViewpointUnavailable(RuntimeError): pass


def _image_info(payload):
    if not payload or len(payload)>MAX_IMAGE_BYTES:
        raise ValueError('图片为空或超过 6 MB')
    try:
        from PIL import Image
        with warnings.catch_warnings():
            warnings.simplefilter('error',Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(payload)) as image:
                fmt=image.format;wh=list(image.size)
                if fmt not in ('JPEG','PNG','WEBP') or max(wh)>8192 or min(wh)<1 or wh[0]*wh[1]>32_000_000:
                    raise ValueError('图片格式或尺寸不支持')
                image.verify()
            with Image.open(io.BytesIO(payload)) as image:image.load()
    except ImportError as exc:
        raise ViewpointUnavailable('图片校验依赖不可用') from exc
    except Exception as exc:
        raise ValueError('图片无法解码，支持不超过 6 MB 的 JPEG、PNG、WebP') from exc
    return {'dimensions_wh':wh,'content_type':{'JPEG':'image/jpeg','PNG':'image/png','WEBP':'image/webp'}[fmt],
            'sha256':hashlib.sha256(payload).hexdigest()}


class ViewpointComparisons:
    def __init__(self,web):
        self.web=web
        self.lock=threading.RLock()

    def _latest(self,cid):
        valid_id(cid)
        with self.web.conversation_store.db() as db:
            self.web.conversation_store._exists(db,cid)
            row=db.execute('SELECT body FROM events WHERE conversation_id=? AND kind=? ORDER BY seq DESC LIMIT 1',
                           (cid,EVENT_KIND)).fetchone()
        if not row:return None
        record=json.loads(row['body'])
        if record.get('conversation_id')!=cid or not re.fullmatch('[0-9a-f]{32}',str(record.get('id',''))):
            raise ValueError('双视角记录身份校验失败')
        return record

    def _expect(self,record,comparison_id,revision):
        if record is None:
            if comparison_id not in (None,'') or revision not in (None,0,'0'):
                raise ViewpointChanged('对照记录已变化，请重新读取')
        elif comparison_id!=record['id'] or str(revision)!=str(record['revision']):
            raise ViewpointChanged('另一页面已更新照片，请重新读取后再操作')

    def _path(self,cid,record,side):
        source=record.get(side)
        if not source:return None
        url=source.get('asset_url');match=URL_RE.fullmatch(str(url or ''))
        if not match or match[1]!=('captures' if side=='first' else 'references'):
            raise ValueError('照片资源类型不匹配')
        archive=self.web.media_archive
        with self.web.conversation_store.db() as db:
            self.web.conversation_store._exists(db,cid)
            row=db.execute('SELECT relative_path FROM media_assets WHERE conversation_id=? AND turn_id=? AND url=?',
                           (cid,record['id'],url)).fetchone()
        if not row:raise FileNotFoundError('照片未绑定当前会话的对照记录')
        # Do not serve a symlink or fall back to a historical global capture.
        candidate=archive.root/row['relative_path']
        if any(part.is_symlink() for part in (candidate,*candidate.parents)):
            raise ValueError('照片路径不能包含符号链接')
        path=archive._path(row['relative_path'])
        if not path.is_file():raise FileNotFoundError('照片文件已不存在')
        return path

    def _public(self,cid,record):
        if record is None:return None
        result={key:record.get(key) for key in ('id','conversation_id','revision','instruction','created_at','updated_at')}
        for side in ('first','third'):
            source=record.get(side)
            if not source:
                result[side]=None
                continue
            item={key:source.get(key) for key in ('dimensions_wh','sha256','source','recorded_at','original_name',
                  'mock','capture_started_at','time_source')}
            try:
                path=self._path(cid,record,side)
                if hashlib.sha256(path.read_bytes()).hexdigest()!=source['sha256']:
                    raise ValueError('照片校验值不匹配')
                item.update(status='available',image_url='/api/viewpoints/image?'+urlencode({
                    'conversation_id':cid,'comparison_id':record['id'],'side':side,'sha256':source['sha256'],
                    'asset_id':URL_RE.fullmatch(source['asset_url'])[2]}))
            except (ValueError,OSError,KeyError):
                item.update(status='unavailable',reason='原始照片缺失或校验未通过')
            result[side]=item
        return result

    def snapshot(self,cid):
        with self.lock:
            record=self._latest(cid)
            return {'conversation_id':cid,'comparison':self._public(cid,record),
                    'mock':self.web.mock,'synchronized_views':False,'automatic_match_verified':False,
                    'capture_on_page_open':False}

    @contextmanager
    def _guard(self,capture=False):
        acquired=[]
        try:
            locks=([self.web.map_transition_lock] if capture else [])+[self.web.agent_lock]
            for lock in locks:
                if not lock.acquire(blocking=False):
                    raise ViewpointBusy('网页正在处理其他操作，请稍后重试')
                acquired.append(lock)
            if capture and (self.web.tasks.is_busy() or self.web.mapping.is_busy()):
                raise ViewpointBusy('机器人任务或建图仍在执行，请结束后再抓拍对照照片')
            yield
        finally:
            for lock in reversed(acquired):lock.release()

    def update(self,cid,side,instruction,comparison_id=None,revision=0,payload=None,name=None):
        if side not in ('first','third'):raise ValueError('视角类型无效')
        if not isinstance(instruction,str) or len(instruction)>2000:
            raise ValueError('任务说明须为不超过 2000 字的文字')
        if side=='third':
            info=_image_info(payload)
            suffix=str(name or '').rsplit('.',1)[-1].lower()
            if info['content_type']!={'jpg':'image/jpeg','jpeg':'image/jpeg','png':'image/png','webp':'image/webp'}.get(suffix):
                raise ValueError('照片文件名与内容格式不一致')
        with self.lock,self._guard(capture=side=='first'):
            previous=self._latest(cid)
            self._expect(previous,comparison_id,revision)
            now=time.time()
            record=copy.deepcopy(previous) if previous else {
                'id':uuid.uuid4().hex,'conversation_id':cid,'revision':0,'created_at':now,'first':None,'third':None}
            scope={'conversation_id':cid,'turn_id':record['id']}
            if side=='third':
                saved=self.web.save_reference_upload(name,payload,media_scope=scope)
                source={**info,'asset_url':saved['image_url'],'source':'user_uploaded_third_person',
                        'recorded_at':time.time(),'original_name':re.split(r'[/\\]',name)[-1][:240],
                        'time_source':'server_upload_time_not_photo_exposure','mock':False}
            else:
                try:
                    started=time.time()
                    capture_id,path=self.web.capture(media_scope=scope,kind='observations',
                        metadata={'source':'viewpoint_first_person','comparison_id':record['id']})
                    finished=time.time();info=_image_info(path.read_bytes())
                    source={**info,'asset_url':f'/captures/{capture_id}.jpg',
                        'source':'mock_camera' if self.web.mock else 'head_camera_snapshot',
                        'capture_started_at':started,'recorded_at':finished,
                        'time_source':'host_capture_completion_not_verified_exposure','mock':self.web.mock}
                except Exception as exc:
                    logging.getLogger(__name__).exception('Viewpoint capture failed; prior comparison unchanged')
                    raise ViewpointUnavailable('本次第一视角抓拍失败，请检查相机连接或占用后重试') from exc
            record.update(instruction=instruction.strip(),revision=record['revision']+1,updated_at=time.time())
            record[side]=source
            self.web.conversation_store.event(cid,EVENT_KIND,record)
            return self.snapshot(cid)

    def image(self,cid,comparison_id,side,sha256,asset_id):
        if side not in ('first','third'):raise ValueError('视角类型无效')
        with self.lock:
            record=self._latest(cid)
            if not record or record['id']!=comparison_id:
                raise ViewpointChanged('对照记录已变化，请重新读取')
            source=record.get(side)
            if (not source or source.get('sha256')!=sha256
                    or not re.fullmatch('[0-9a-f]{32}',str(asset_id))
                    or not URL_RE.fullmatch(str(source.get('asset_url','')))
                    or URL_RE.fullmatch(source['asset_url'])[2]!=asset_id):
                raise ViewpointChanged('该视角照片已更新，请重新读取')
            payload=self._path(cid,record,side).read_bytes()
            if hashlib.sha256(payload).hexdigest()!=sha256:raise ViewpointChanged('照片文件已变化')
            return payload,source['content_type']


def comparisons(web):
    with _init_lock:
        if not hasattr(web,'viewpoint_comparisons'):
            web.viewpoint_comparisons=ViewpointComparisons(web)
        return web.viewpoint_comparisons
