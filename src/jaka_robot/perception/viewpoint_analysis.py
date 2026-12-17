"""Compare two explicit views in one visual request from a chat turn."""

import json
from io import BytesIO
import logging
import re

from jaka_robot.agent.runner import ToolInputError
from jaka_robot.agent.memory import valid_id


_LOG = logging.getLogger(__name__)
_CAPTURE = re.compile(r'/captures/([0-9a-f]{32})\.jpg')


def _saved_first_view(web, cid, message_id):
    valid_id(message_id)
    with web.conversation_store.db() as db:
        row = db.execute('SELECT body FROM messages WHERE conversation_id=? AND id=?',
                         (cid, message_id)).fetchone()
    message = json.loads(row['body']) if row else {}
    match = _CAPTURE.fullmatch(str(message.get('image') or ''))
    if message.get('role') != 'assistant' or not match or not web.conversation_store.owns_media(cid, match[0]):
        raise ToolInputError('请选择当前会话中保存的机器人照片')
    path = web.capture_path(match[1])
    if not path.is_file():
        raise ToolInputError('历史照片已不可用，请重新拍摄第一视角')
    return match[1], path


def compare_views(web, first, third, question):
    from PIL import Image, ImageOps
    from jaka_robot.agent.client import _client
    from jaka_robot.perception.vision import _image_data_url, format_visual_answer
    from jaka_robot.settings import VISION_MODEL

    # Uploaded photos can exceed the model's square canvas. Reduce only the
    # inference copy, preserving the complete field of view and stored photo.
    with Image.open(third) as source:
        upload = ImageOps.exif_transpose(source).convert('RGB')
    upload.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
    inference_copy = BytesIO()
    upload.save(inference_copy, format='JPEG', quality=91)
    inference_copy.seek(0)
    with web.infer_lock:
        content = [{'type': 'image_url', 'image_url': {'url': _image_data_url(source, VISION_MODEL)}}
                   for source in (str(first), inference_copy)]
        content.append({'type': 'text', 'text': (
            '两张输入图按顺序分别是第一视角（机器人相机）和第三视角（外部相机）。'
            '用中文直接回答用户问题，分别写“第一视角”“第三视角”“综合判断”三段，每段最多两句。'
            '综合判断须说明两张照片都支持的结论，或说明第二张如何补充第一张。'
            '用可见物体和场景地标支持判断，区分两个视角各自的左右。'
            '若证据不足以确认同一目标、同一位置或当前状态，明确说无法确认。'
            '不要推断同步拍摄、距离或坐标，不执行移动。\n用户问题：' + question)})
        response = _client().with_options(timeout=45, max_retries=0).chat.completions.create(
            model=VISION_MODEL, messages=[{'role': 'user', 'content': content}],
            temperature=0, max_tokens=512)
    answer = format_visual_answer(response.choices[0].message.content)
    if not answer:
        raise RuntimeError('视觉模型返回空结果')
    return answer


def analyze_turn(web, payload, emit):
    options = payload['viewpoint_analysis']
    reference = payload.get('reference')
    cid = payload.get('conversation_id')
    user_id = valid_id(payload.get('user_message_id'))
    assistant_id = valid_id(payload.get('assistant_message_id'))
    if not isinstance(options, dict) or set(options) - {'first_message_id'} or not web.conversation_store:
        raise ToolInputError('双视角观察请求无效')
    if not isinstance(reference, dict) or not reference.get('image_url'):
        raise ToolInputError('请先上传第三视角照片')
    with web.conversation_store.db() as db:
        available = db.execute('SELECT 1 FROM media_assets WHERE conversation_id=? AND turn_id=? AND url=?',
                               (cid, user_id, reference['image_url'])).fetchone()
    if not available:
        raise ToolInputError('请为本轮观察重新上传第三视角照片')
    third = web.reference_path(reference['reference_id'], reference['suffix'])
    if not third.is_file():
        raise ToolInputError('第三视角照片暂不可读，请重新上传')

    previous = options.get('first_message_id')
    if previous is not None:
        capture_id, first = _saved_first_view(web, cid, previous)
    else:
        if not web.map_transition_lock.acquire(blocking=False):
            raise ToolInputError('机器人正在处理其他操作，请稍后重试')
        try:
            if web.tasks.is_busy() or web.mapping.is_busy():
                raise ToolInputError('请结束当前机器人任务后再拍摄第一视角')
            if emit:
                emit({'type': 'progress', 'text': '正在拍摄第一视角'})
            capture_id, first = web.capture(media_scope={'conversation_id': cid, 'turn_id': user_id})
        finally:
            web.map_transition_lock.release()

    image = '/captures/' + capture_id + '.jpg'
    first_source = '第一视角 · 历史抓拍' if previous is not None else '第一视角 · 机器人相机'
    result = {'image_url': image, 'capture_id': capture_id, 'image_source': first_source,
              'response_kind': 'viewpoint_analysis', 'viewpoint_attachment': {
                  'version': 1, 'conversationId': cid, 'messageId': assistant_id, 'firstImage': image,
                  'thirdImage': reference['image_url'], 'analysisDone': False}}
    if web.mock:
        return {**result, 'text': '模拟模式已显示两张照片，视觉模型未运行。', 'incomplete': True}
    try:
        if emit:
            emit({'type': 'progress', 'text': '正在结合两个视角分析'})
        result['text'] = compare_views(web, first, third, payload['question'])
        result['viewpoint_attachment']['analysisDone'] = True
        result['viewpoint_attachment']['modelImageCount'] = 2
    except Exception as exc:
        _LOG.warning('Two-view vision request failed: %s', type(exc).__name__)
        result.update(text='两张照片已保存，双视角分析暂未完成。请确认视觉模型在线后重试。', incomplete=True)
    return result
