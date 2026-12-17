"""Inference-only adapter around the existing BoxFusion batch demo/replay.

Never submits READY batches or calls the global-map merger/version publisher.
Only task_map_server's reviewed publication stage can update the shared map.
"""
from pathlib import Path
import json
import os
import subprocess
import sys
import time

from jaka_robot.scene_graph.protocol import atomic_json, digest_file, digest_json, validate_capture


def build_local_map(args, capture, output, manifest):
    import update_map
    from map_update_protocol import preflight_batch, load_and_validate_scene_graph
    capture, output = Path(capture).resolve(), Path(output).resolve()
    verified, _ = validate_capture(capture)
    if digest_json(verified) != digest_json(manifest):
        raise ValueError('局部建图输入不是这批已封存、已校验的正式数据')
    batch = preflight_batch(capture, require_ready=False)
    if batch.frame_count != manifest['frame_count'] or batch.pose_warnings or int(args.every_nth_frame) != 1:
        raise ValueError('必须使用本任务全部合格RGB-D帧建立局部地图')
    marker = output/'LOCAL_COMPLETE.json'
    graph_path, archive_path = output/'zmq_scene_graph.json', output/'zmq_scene_graph.archive.json'
    if marker.exists():
        receipt = json.loads(marker.read_text(encoding='utf-8'))
        if (receipt.get('capture_sha256') != digest_json(manifest)
                or receipt.get('frame_count') != batch.frame_count
                or receipt.get('graph_sha256') != digest_file(graph_path)
                or receipt.get('archive_sha256') != digest_file(archive_path)):
            raise ValueError('封存的局部建图结果发生变化，禁止复用')
        return load_and_validate_scene_graph(graph_path)
    if output.exists():
        raise ValueError('局部建图曾中断，证据保留；等待检查，不重复启动推理')
    output.mkdir(parents=True)
    repo = Path(args.repo_root).resolve()
    demo_command = [sys.executable, '-u', str(repo/'BoxFusion'/'batch_demo.py'),
        '--config', str(args.config), '--model-path', str(args.model_path),
        '--output-dir', str(output), '--device', args.device, '--every-nth-frame', '1',
        '--ready-file', str(output/'DEMO_READY')]
    for field in ('clip_path', 'semantic_mode', 'semantic_base_url', 'semantic_model'):
        if getattr(args, field, None):
            demo_command.extend(['--'+field.replace('_', '-'), str(getattr(args, field))])
    if args.server != 'tcp://127.0.0.1:5555':
        raise ValueError('BoxFusion现有回放仅支持本机5555端口')
    # Fail before touching an existing inference workload.
    import socket
    with socket.socket() as sock:
        if sock.connect_ex(('127.0.0.1', 5555)) == 0:
            raise ValueError('5555端口正在被其他建图流程占用')
    demo = sender = None
    env = {**os.environ, 'PYTHONUNBUFFERED': '1', 'PYTHONPATH': os.pathsep.join(
        (str(repo), str(repo/'BoxFusion'), os.environ.get('PYTHONPATH', '')))}
    try:
        with (output/'stdout.log').open('w', encoding='utf-8') as stdout, \
                (output/'stderr.log').open('w', encoding='utf-8') as stderr:
            demo = subprocess.Popen(demo_command, cwd=repo/'BoxFusion', env=env, stdout=stdout, stderr=stderr)
            deadline = time.monotonic()+args.startup_timeout
            while not (output/'DEMO_READY').is_file():
                if demo.poll() is not None:
                    raise RuntimeError('BoxFusion初始化失败：'+str(demo.returncode))
                if time.monotonic() >= deadline:
                    raise TimeoutError('BoxFusion初始化超时')
                time.sleep(.2)
            sender = subprocess.Popen([sys.executable, '-u', str(repo/'batch_replay.py'),
                str(capture), '--server', args.server, '--interval', str(args.interval)],
                cwd=repo, env=env, stdout=stdout, stderr=stderr)
            sender_code, demo_code = update_map._wait_for_replay(sender, demo,
                process_timeout=args.process_timeout, drain_timeout=args.drain_timeout,
                terminate_timeout=args.terminate_timeout)
            if sender_code != 0 or demo_code != 0:
                raise RuntimeError(f'局部建图失败 sender={sender_code} demo={demo_code}')
        graph = load_and_validate_scene_graph(graph_path)
        load_and_validate_scene_graph(archive_path, allow_dangling_relationships=True)
        if graph.get('coordinate_frame_id') not in (None, manifest['coordinate_frame_id']):
            raise ValueError('局部地图坐标系与已校验采集数据不一致')
        # The production capture has already attested this frame; never use this
        # path to promote a validation-only batch or a conflicting declaration.
        graph['coordinate_frame_id'] = manifest['coordinate_frame_id']
        graph = update_map._decorate_payload(graph, run_id=output.name,
                                            batch_id=manifest['task_id'], every_nth_frame=1)
        atomic_json(graph_path, graph)
        atomic_json(marker, {'schema_version': 1, 'capture_sha256': digest_json(manifest),
            'frame_count': batch.frame_count, 'graph_sha256': digest_file(graph_path),
            'archive_sha256': digest_file(archive_path)})
        return graph
    finally:
        for child in (sender, demo):
            update_map._terminate_process(child, args.terminate_timeout)
