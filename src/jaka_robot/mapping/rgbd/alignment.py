"""Capture one short, stationary RGB-D, IMU and microphone batch on the Pi."""

import argparse
import csv
from datetime import datetime, timezone, timedelta
import json
import math
from pathlib import Path
from statistics import median
import tempfile
import time
from types import SimpleNamespace
from urllib.request import ProxyHandler, build_opener
import wave

from jaka_robot.mapping.agent_interlock import agent_state
from jaka_robot.mapping.workbench import CAMERA_SERIAL, associate_rgbd_packet, check_camera_available
from jaka_robot.mapping.rgbd.session import chassis_pose, read_status


def microphone(sd):
    devices = [(i, device) for i, device in enumerate(sd.query_devices())
               if device['max_input_channels'] and 'aiui' in device['name'].lower()]
    for index, device in devices:
        rate = int(device['default_samplerate'])
        for channels in (1, int(device['max_input_channels'])):
            try:
                sd.check_input_settings(device=index, channels=channels, samplerate=rate, dtype='int16')
                return index, device['name'], rate, channels
            except sd.PortAudioError:
                continue
    raise RuntimeError('无法打开树莓派 AIUI 麦克风')


def imu_frame(frames, kind, frame_type):
    frame = frames.get_frame_by_type(frame_type)
    if frame is None:
        return None
    sample = getattr(frame, 'as_' + kind + '_frame')()
    vector = sample.get_value() if hasattr(sample, 'get_value') else SimpleNamespace(
        x=sample.get_x(), y=sample.get_y(), z=sample.get_z())
    xyz = [float(vector.x), float(vector.y), float(vector.z)]
    if all(math.isfinite(v) for v in xyz):
        return (int(frame.get_timestamp_us()), int(frame.get_system_timestamp_us()), *xyz)
    return None


def audio_window(blocks, rate, first, last, np):
    """Use ADC timestamps on the same host clock, rather than HTTP receipt times."""
    if not blocks:
        raise RuntimeError('麦克风未返回带采样时间的数据')
    offsets = [offset for _, offset, _ in blocks]
    jitter = max(offsets) - min(offsets)
    if jitter > .030:
        raise RuntimeError('麦克风时钟观测不稳定')
    offset = median(offsets)
    pieces = [(adc + offset, samples) for adc, _, samples in blocks]
    for start, samples in pieces:
        if abs(start - first) > 10 or not len(samples):
            raise RuntimeError('麦克风采样时间不可用')
    groups = []
    for start, samples in pieces:
        if not groups or abs(start - groups[-1][1]) > .025:
            groups.append([start, start + len(samples) / rate, [samples]])
        else:
            groups[-1][1] = start + len(samples) / rate
            groups[-1][2].append(samples)
    candidates = [group for group in groups if group[0] + .030 <= first <= last <= group[1] - .030]
    if not candidates:
        raise RuntimeError('图像曝光未落入连续麦克风采样窗口')
    start, end, segments = candidates[0]
    pcm = np.concatenate(segments)
    envelope = [round(float(np.sqrt(np.mean(part.astype(np.float64) ** 2))))
                for part in np.array_split(pcm, min(len(pcm), 64))]
    return {'start': start, 'end': end, 'rate': rate, 'sample_count': len(pcm),
            'clock_observation_span_ms': round(jitter * 1000, 3), 'envelope': envelope}, pcm


def capture(chassis_url):
    import numpy as np
    import sounddevice as sd
    from pyorbbecsdk import OBFrameType
    from jaka_robot.perception.camera import ColorDepthCamera
    from jaka_robot.perception.timing import PoseHistory

    if agent_state(8080) == 'busy':
        raise RuntimeError('机器人正在执行任务')
    check_camera_available()
    opener = build_opener(ProxyHandler({}))

    def pose():
        xyz, stamp = chassis_pose(read_status(opener, chassis_url))
        return list(xyz), stamp, 'robot_status_ts_interpolation'

    mic_index, mic_name, rate, channels = microphone(sd)
    blocks = []

    def audio(samples, frames, timing, status):
        adc, clock = timing.inputBufferAdcTime, timing.currentTime
        if status.input_overflow or not 0 < adc <= clock + .05:
            return
        # First channel of the named microphone, in PortAudio's stream clock.
        blocks.append((adc, time.time() - clock, samples[:, 0].copy()))

    streams = {'accel': [], 'gyro': []}
    pairs = []
    pose_history = PoseHistory(pose)
    camera = ColorDepthCamera(serial=CAMERA_SERIAL, include_imu=True)
    try:
        pose_history.start()
        with sd.InputStream(device=mic_index, channels=channels, samplerate=rate,
                            dtype='int16', blocksize=round(rate / 50), callback=audio):
            begin = time.monotonic()
            while time.monotonic() - begin < 5:
                frames = camera.pipeline.wait_for_frames(80)
                if frames is None:
                    continue
                for kind, frame_type in (('accel', OBFrameType.ACCEL_FRAME), ('gyro', OBFrameType.GYRO_FRAME)):
                    sample = imu_frame(frames, kind, frame_type)
                    rows = streams[kind]
                    if sample and (not rows or sample[0] > rows[-1][0]):
                        rows.append(sample)
                rgb, depth = frames.get_color_frame(), frames.get_depth_frame()
                if (rgb is None or depth is None or time.monotonic() - begin < 1.2
                        or len(pairs) >= 3):
                    continue
                try:
                    timing = camera._capture_times(rgb, depth)
                    if pairs and timing['rgb_timestamp'] - pairs[-1]['rgb_timestamp'] < .55:
                        continue
                    packet = camera.decode_mapping_frames({'frames': frames, **timing})
                    packet, note = associate_rgbd_packet(packet, pose_history, 'multimodal_alignment', timeout=.12)
                    if not note:
                        pairs.append(packet)
                except (RuntimeError, ValueError) as exc:
                    print(f'跳过未能配对的图像组：{exc}', flush=True)
    finally:
        try:
            pose_history.stop()
        finally:
            camera.close()
    if not pairs or any(not rows for rows in streams.values()):
        raise RuntimeError(f'未取得完整的 RGB-D、IMU 和位姿记录，图像组 {len(pairs)}，IMU '
                           f'{[len(rows) for rows in streams.values()]}')
    for packet in reversed(pairs):
        rgb_time, depth_time = packet['rgb_timestamp'], packet['depth_timestamp']
        reference = packet['rgb_device_timestamp_us']
        nearest = {kind: min(rows, key=lambda row: abs(row[0] - reference))
                   for kind, rows in streams.items()}
        if any(abs(row[0] - reference) > 30000 for row in nearest.values()):
            continue
        try:
            recording, pcm = audio_window(blocks, rate, min(rgb_time, depth_time), max(rgb_time, depth_time), np)
        except RuntimeError:
            if packet is pairs[0]:
                raise
            continue
        imu = {kind: {'device_us': row[0], 'offset_ms': (row[0] - reference) / 1000, 'xyz': list(row[2:])}
               for kind, row in nearest.items()}
        return packet, streams, imu, {**recording, 'device': mic_name}, pcm
    raise RuntimeError('没有图像组能同时配对 IMU 和语音')


def save(root, packet, streams, imu, audio, pcm):
    import cv2

    run_id = datetime.now(timezone(timedelta(hours=8))).strftime('IMU-%Y%m%d-%H%M%S')
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.alignment-', dir=root) as work:
        folder = Path(work) / run_id
        folder.mkdir()
        for name, key in (('rgb.jpg', 'color'), ('depth.png', 'depth')):
            if not cv2.imwrite(str(folder / name), packet[key]):
                raise OSError(f'无法保存{name}')
        for kind, rows in streams.items():
            with (folder / (kind + '.csv')).open('w', encoding='utf-8', newline='') as out:
                writer = csv.writer(out)
                writer.writerow(('device_timestamp_us', 'host_received_us', 'x', 'y', 'z'))
                writer.writerows(rows)
        with wave.open(str(folder / 'audio.wav'), 'wb') as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(audio['rate'])
            wav.writeframes(pcm.astype('<i2', copy=False).tobytes())
        manifest = {'run_id': run_id, 'camera': 'Orbbec Gemini 2 L', 'serial': packet['camera_serial'],
                    'streams': {k: {'samples': len(rows)} for k, rows in streams.items()},
                    'units': {'accel': 'm/s^2', 'gyro': 'rad/s', 'depth': 'millimeter'},
                    'alignment_record': {'rgb': packet['rgb_timestamp'], 'depth': packet['depth_timestamp'],
                                         'clock_source': packet['capture_time_source'],
                                         'alignment': packet['alignment'], 'imu': imu, 'audio': audio,
                                         'pose': packet['pose_4x4'], 'pose_before': packet['pose_before_timestamp'],
                                         'pose_after': packet['pose_after_timestamp'],
                                         'rgb_device_us': packet['rgb_device_timestamp_us']}}
        (folder / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, allow_nan=False), encoding='utf-8')
        return folder.rename(root / run_id)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--chassis-status', default='http://192.168.10.10:9001/api/robot_status')
    args = parser.parse_args()
    print(save(args.root, *capture(args.chassis_status)), flush=True)


if __name__ == '__main__':
    main()
