"""Exercise deployed functions without importing/initializing robot hardware."""
import ast
import copy
from contextvars import copy_context
import json
import logging
from pathlib import Path
import re
import threading
import time
from types import SimpleNamespace
import unittest
import uuid
from unittest.mock import Mock

from jaka_robot.agent.routing import _parse_find_object_result

ROOT=Path(__file__).resolve().parents[1]
class TaskCancelled(Exception): pass

def methods():
    tree=ast.parse((ROOT/'src/jaka_robot/web/tasks.py').read_text(encoding='utf-8'))
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='RobotTaskManager')
    names={'_public_find_observation','_find_object_match_value','_announce_find_observation','_start_reference_snapshot_loop','_canceled','_capture_reference_snapshot'}
    env=dict(re=re,copy=copy,copy_context=copy_context,threading=threading,time=time,
             LOGGER=logging.getLogger('find-replay-test'),CATEGORY_ZH_MAP={},TaskCancelled=TaskCancelled,
             check_cancelled=lambda:None,FIND_SNAPSHOT_INTERVAL_SECONDS=.001,FIND_SNAPSHOT_MAX_ERRORS=3,
             uuid=uuid,guarded_call=lambda function,*args: function(*args))
    for node in cls.body:
        if isinstance(node,ast.FunctionDef) and node.name in names:
            node.decorator_list=[]
            exec(compile(ast.Module(body=[node],type_ignores=[]),str(ROOT/'src/jaka_robot/web/tasks.py'),'exec'),env)
    return env

class FindReplayFix(unittest.TestCase):
    def test_found_confidence_and_output_agree(self):
        env=methods()
        for found in [True,False]:
            for confidence in [True,False,'high','medium','low',None,.1]:
                with self.subTest(found=found,confidence=confidence):
                    result=_parse_find_object_result(json.dumps(dict(found=found,confidence=confidence)))
                    self.assertIs(result['found'],found)
                    speech=[]
                    stub=SimpleNamespace(_public_find_observation=env['_public_find_observation'],web=SimpleNamespace(speak=speech.append))
                    obs=env['_find_object_match_value'](stub,88,'saved.jpg',result,{88:{'floor_xy':[0,0],'category_zh':'木柜'}})
                    env['_announce_find_observation'](stub,obs,result)
                    self.assertEqual(obs['verdict'],'match' if found else 'miss')
                    self.assertEqual('未找到' in speech[0],not found)
                    self.assertEqual('未在' in obs['text'],not found)

    def test_invalid_found_is_error_not_miss(self):
        for raw in ['{}','超时','{"found":"false"}','{"found":null}','{"found":1}']:
            with self.subTest(raw=raw),self.assertRaises(ValueError):_parse_find_object_result(raw)

    def test_minor_confidence_format_repair(self):
        for found in ['true','false']:
            result=_parse_find_object_result('{"found":'+found+',"confidence":low}')
            self.assertEqual(result['found'],found=='true')

    def test_two_misplaced_separators_in_one_camera_reply(self):
        for found in ('true', 'false'):
            raw = ('观察完毕。\n```json\n{"found":' + found + ',"candidate_visible":false,'
                   '"candidate_region":"桌子，靠近\\"A区\\"," "confidence": "low," "reason":"外形有差异"}\n```')
            result = _parse_find_object_result(raw)
            self.assertIs(result['found'], found == 'true')
            self.assertEqual(result['candidate_region'], '桌子，靠近"A区"')
            self.assertEqual(result['confidence_raw'], 'low')
            self.assertEqual(result['reason'], '外形有差异')

    def test_mixed_field_separators_and_valid_punctuation(self):
        result = _parse_find_object_result('{"reason":"标记 {A}, B,"，"confidence":=medium "found":false,}')
        self.assertEqual(result['reason'], '标记 {A}, B,')
        self.assertEqual(result['confidence'], 'medium')
        self.assertIs(result['found'], False)
        reason = '文字里有 "found":true, "reason": 和 },'
        result = _parse_find_object_result(json.dumps({'found': False, 'reason': reason}))
        self.assertEqual(result['reason'], reason)
        result = _parse_find_object_result('```json\n{"found":false}"\n```')
        self.assertIs(result['found'], False)

    def test_ambiguous_or_incomplete_answers_stay_unconfirmed(self):
        for raw in ('{"found":false,"found":true}',
                    '{"found":false} {"found":true}',
                    '{"found":false} {"found":',
                    '{"example":{"found":true}}',
                    '[{"found":true}]',
                    '{"found":true,"reason":"未写完',
                    '{"reason":"模型提到了 \\"found\\":true"}',
                    '也许找到了，但没把握。'):
            with self.subTest(raw=raw), self.assertRaisesRegex(ValueError, '寻物识别结果格式异常'):
                _parse_find_object_result(raw)

    def test_arrival_verification_retries_only_unresolved_replies(self):
        env = methods()
        for raw, verdict, calls in (
                ('{"found":false,"confidence":"low," "reason":"形状不同"}', 'miss', 1),
                ('{"found":true,"confidence":"high," "reason":"外观吻合"}', 'match', 1),
                ('{"found":true,"found":false}', 'uncertain', 2)):
            with self.subTest(raw=raw):
                check = Mock(side_effect=lambda *_: _parse_find_object_result(raw))
                task = SimpleNamespace(web=SimpleNamespace(compare_reference=check), task={'id':'test'},
                                       snapshot=lambda:{'id':'test'}, lock=threading.RLock(),
                                       _update=Mock(), _record_capture=Mock(),
                                       _capture=Mock(return_value=('id','scene.jpg')),
                                       _public_find_observation=env['_public_find_observation'])
                task._find_object_match_value = lambda *args: env['_find_object_match_value'](task, *args)
                result = env['_capture_reference_snapshot'](task, None, {}, 1, {1:{'floor_xy':[0,0]}},
                                                            '到达点目标核验', publish_mode='always')
                self.assertEqual(result['observation']['verdict'], verdict)
                task._capture.assert_called_once()
                self.assertEqual(check.call_count, calls)

    def test_real_worker_lifecycle(self):
        env=methods()
        for event in ['normal','arrival','cancel','failed','replacement','inference_error']:
            with self.subTest(event=event):
                stop,entered,released=threading.Event(),threading.Event(),threading.Event()
                calls=[];result={}
                task=SimpleNamespace(task={'id':'first','status':'running','reference':{},'cancel_requested':False},lock=threading.RLock(),_capture_workers=[])
                task.snapshot=lambda:dict(task.task)
                task._canceled=lambda:env['_canceled'](task)
                def capture(*args,**kwargs):
                    entered.set()
                    if not released.wait(3):raise RuntimeError('test release timeout')
                    if event=='inference_error':raise ValueError('invalid response')
                    return dict(matched=True,attempt={},observation={'verdict':'match'},comparison={'found':True},capture_path='saved.jpg')
                task._capture_reference_snapshot=capture
                driver=SimpleNamespace(cancel_move=lambda:calls.append('fake-stop'))
                thread=env['_start_reference_snapshot_loop'](task,driver,88,{},stop,result)
                try:
                    self.assertTrue(entered.wait(3))
                    if event=='arrival':stop.set()
                    elif event=='cancel':task.task['cancel_requested']=True;stop.set()
                    elif event=='failed':task.task['status']='failed';stop.set()
                    elif event=='replacement':task.task['id']='second';stop.set()
                finally:
                    released.set();thread.join(3)
                self.assertFalse(thread.is_alive())
                self.assertEqual('match' in result,event in ['normal','arrival'])
                self.assertEqual(calls,['fake-stop'] if event in ['normal','inference_error'] else [])
                self.assertEqual('error' in result,event=='inference_error')

if __name__=='__main__': unittest.main()
