#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""相机拍照 + qwen-vl 推理 —— 自包含最小示例(不碰 agent/planner.py, 也不依赖 demo 的 Camera)。

链路: Orbbec 相机拍一帧彩色(MJPG)→ 存 jpg → qwen-vl 读图回答。
依赖(接相机的机器装): pip install pyorbbecsdk dashscope opencv-python numpy
用法:
    PYTHONPATH=src python -m jaka_robot.perception.camera "桌上有什么东西"
    (不带参数默认问"请描述这张图")
    推理需要 key:  PowerShell  $env:DASHSCOPE_API_KEY="sk-ws-..."
                   bash         export DASHSCOPE_API_KEY=sk-ws-...
    不设 key 时只测拍照, 推理自动跳过。

注意:
- 相机必须插在本机; 关掉 OrbbecViewer 再跑(USB 互斥)。
- 拍照只开彩色流(不开 depth/对齐/同步)——最简配置, 已实测可稳定出真帧。
- 这版 pyorbbecsdk 的 frame.get_data() 返回的是【非连续 ndarray】, 不是 bytes,
  必须先 np.ascontiguousarray 规整成 1D uint8 再 cv2.imdecode; demo 自带的
  frame_to_bgr_image 在这版上是坏的, 所以本文件不依赖它。
"""
from jaka_robot.paths import PROJECT_ROOT
import base64
import mimetypes
import os
import sys
import time
import math
from collections import Counter
import json

import cv2
import dashscope
import numpy as np
from dashscope import MultiModalConversation
from pyorbbecsdk import (Config, OBSensorType, Pipeline, OBAlignMode, Context,
                         AlignFilter, OBStreamType)

from jaka_robot.agent.runtime import CameraFrameUnavailable, check_cancelled

HERE = str(PROJECT_ROOT)
# 当前观察/录像统一使用头部相机。DG 是头部相机；VF 备注为手部相机。
HEAD_CAMERA_SN = os.getenv("JAKA_HEAD_CAM_SN", "SET_HEAD_CAMERA_SERIAL").strip()
HAND_CAMERA_SN = os.getenv("JAKA_HAND_CAM_SN", "SET_HAND_CAMERA_SERIAL").strip()

# 和 agent/planner.py 顶部同一个 key; 没设就只测拍照, 推理自动跳过
dashscope.api_key = os.getenv("DASHSCOPE_API_KEY", "")

JPEG_MAGIC = b"\xff\xd8\xff"
RGBD_WIDTH, RGBD_HEIGHT, RGBD_FPS = 1280, 800, 10


class FrameUnavailable(CameraFrameUnavailable):
    """Transient empty/buffered SDK frame, distinct from a calibration error."""
    def __init__(self, message, diagnostics=None):
        self.diagnostics = diagnostics or {}
        suffix = ('；诊断='+json.dumps(self.diagnostics, ensure_ascii=False, allow_nan=False)) if diagnostics else ''
        super().__init__(message+suffix)


class CaptureTimingError(RuntimeError):
    """Keep the rejection cause instead of silently discarding SDK timing."""
    def __init__(self, reason, message, **details):
        self.reason = reason
        self.details = {key: value for key, value in details.items()
                        if not isinstance(value, float) or math.isfinite(value)}
        super().__init__(message)


def _native_profile(profiles, expected_format):
    """Select the tested native profile; never resize a default stream to fit."""
    for index in range(profiles.get_count()):
        profile = profiles.get_stream_profile_by_index(index).as_video_stream_profile()
        if ((profile.get_width(), profile.get_height(), profile.get_fps())
                == (RGBD_WIDTH, RGBD_HEIGHT, RGBD_FPS)
                and str(profile.get_format()).split('.')[-1] == expected_format):
            return profile
    raise RuntimeError(f'当前相机不支持原生1280×800@10 {expected_format}流；拒绝默认profile回退或拉伸')


def _frame_intrinsics(frame):
    k = frame.get_stream_profile().as_video_stream_profile().get_intrinsic()
    values = [float(k.fx), float(k.fy), float(k.cx), float(k.cy)]
    if not all(math.isfinite(v) for v in values) or min(values[:2]) <= 0:
        raise RuntimeError('相机输出内参无效')
    return [[values[0], 0., values[2]], [0., values[1], values[3]], [0., 0., 1.]]


def _decode_color_frame(frame):
    """彩色帧 → BGR ndarray; 不是合法 JPEG(全 0xFF 占位帧)返回 None。
    兼容这版 pyorbbecsdk: get_data() 可能返回【非连续 ndarray】(不是 bytes),
    需 np.ascontiguousarray 规整成 1D uint8 再 cv2.imdecode。"""
    raw = frame.get_data()
    if isinstance(raw, (bytes, bytearray, memoryview)):
        buf = np.frombuffer(raw, dtype=np.uint8)
    else:
        buf = np.ascontiguousarray(np.asarray(raw, dtype=np.uint8)).ravel()
    if buf[:3].tobytes() != JPEG_MAGIC:          # 全 0xFF 占位帧不是合法 JPEG
        return None
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def _decode_depth_frame(frame):
    """深度帧 → (H,W) uint16(mm), ×depth_scale; 字节数不符返回 None。
    参 LUMI_DEMO-v2/orbbecCamera.py。关键: 深度是【每像素 2 字节】的缓冲, 必须【按字节重解释】成
    uint16(frombuffer/view) —— 不能 asarray(dtype=uint16)(那是值转换, 会把 uint8 字节数组逐字节
    抬成 uint16, 元素数不变 → 翻倍错位)。这版 get_data() 实测返回 uint8 ndarray(size=2·W·H, 可能
    非连续), 故先规整成连续字节流再 frombuffer(uint16)。"""
    w, h = frame.get_width(), frame.get_height()
    scale = float(frame.get_depth_scale())   # 必须读到真实scale，不能猜测单位
    raw = frame.get_data()
    if isinstance(raw, (bytes, bytearray, memoryview)):
        data = bytes(raw)
    else:                                        # ndarray(实测 uint8, 可能非连续)
        data = np.ascontiguousarray(raw).tobytes()
    if len(data) != w * h * 2:                   # 每像素 2 字节(uint16)
        return None
    if not math.isfinite(scale) or scale <= 0:
        raise RuntimeError('无效深度scale，无法归一化毫米单位')
    raw_depth = np.frombuffer(data, dtype=np.uint16).reshape((h, w))
    depth = np.rint(raw_depth.astype(np.float64) * scale)
    depth[(raw_depth == 0) | (raw_depth == 65535) | (depth > 65535)] = 0
    return depth.astype(np.uint16)


def _make_pipeline(serial=None, strict_serial=True):
    """只按头部相机序列号构造 Pipeline，避免多相机环境中误切到手部相机。"""
    serial = str(serial or HEAD_CAMERA_SN).strip()
    if not serial:
        raise RuntimeError("未配置头部相机序列号 JAKA_HEAD_CAM_SN")
    try:
        ctx = Context()
        # Device enumeration can finish asynchronously on USB startup. Retry
        # briefly on this same Context, never fall back to the hand camera.
        for attempt in range(4):
            devs = ctx.query_devices()
            for i in range(devs.get_count()):
                d = devs.get_device_by_index(i)
                try:
                    device_serial = d.get_device_info().get_serial_number()
                except Exception:
                    continue
                if device_serial == serial:
                    print(f"[CAM] 按头部相机序列号锁定 {serial}")
                    # Do not mask a constructor/USB error as 'serial not found'.
                    return Pipeline(d)
            if attempt < 3:
                time.sleep(.25)
        message = f"未找到头部相机序列号 {serial}"
        if strict_serial:
            raise RuntimeError(message)
        print(f"[CAM] {message}, 回退默认设备")
    except Exception as e:
        if strict_serial:
            raise RuntimeError(f"头部相机选择失败: {e}") from e
        print(f"[CAM] 设备选择异常({e}), 回退默认")
    return Pipeline()


class _ReferenceColorStream:
    def grab_reference_color(self):
        """Read a newly delivered native RGB frame for reference comparison."""
        requested_at = time.time()
        deadline = time.monotonic() + 2.0
        rejected = Counter()
        while (remaining := deadline - time.monotonic()) > 0:
            check_cancelled()
            frames = self.pipeline.wait_for_frames(max(1, min(100, math.ceil(remaining * 1000))))
            color = frames.get_color_frame() if frames is not None else None
            if color is None:
                rejected['missing_rgb'] += 1
                continue
            try:
                received = self._receipt_time(color, 'rgb')
            except CaptureTimingError as exc:
                rejected[exc.reason] += 1
                continue
            if received < requested_at or received > time.time():
                rejected['outside_request_window'] += 1
                continue
            image = _decode_color_frame(color)
            if image is not None and image.shape == (RGBD_HEIGHT, RGBD_WIDTH, 3):
                return image
            rejected['invalid_rgb'] += 1
        raise FrameUnavailable('未取得本次核验的新鲜彩色帧', {'rejections': dict(rejected)})

    @staticmethod
    def _receipt_time(frame, stream=None):
        if hasattr(frame, 'get_system_timestamp_us'):
            timestamp = frame.get_system_timestamp_us()/1e6
        elif hasattr(frame, 'get_system_timestamp'):
            timestamp = frame.get_system_timestamp()/1000.0
        else:
            raise RuntimeError('SDK没有可用的主机接收时间戳')
        age_ms = (time.time()-timestamp)*1000
        if not math.isfinite(timestamp) or abs(age_ms) > 200:
            raise CaptureTimingError('receipt_stale', '相机接收时间戳过期或不属于主机Unix时间基准',
                                     stream=stream, receipt_age_ms=age_ms)
        return timestamp


class ColorCamera(_ReferenceColorStream):
    """只开彩色流的最小相机封装(底层 pyorbbecsdk)。"""

    def __init__(self, serial=None, strict_serial=True):
        self.pipeline = _make_pipeline(serial, strict_serial=strict_serial)
        dev = self.pipeline.get_device()
        try:
            info = dev.get_device_info()
            print(f"[CAM] {info.get_name()} | sn={info.get_serial_number()}")
        except Exception as e:
            print(f"[CAM] (读设备信息失败 {e})")
        cfg = Config()
        profiles = self.pipeline.get_stream_profile_list(OBSensorType.COLOR_SENSOR)
        self._profile = _native_profile(profiles, 'MJPG')
        print(f"[CAM] color {self._profile.get_width()}x{self._profile.get_height()}@"
              f"{self._profile.get_fps()}fps {self._profile.get_format()}")
        cfg.enable_stream(self._profile)
        self.pipeline.start(cfg)

    def grab_color(self, max_tries=30):
        """取一帧合法彩色图(BGR ndarray)。共享 _decode_color_frame(跳占位帧 + 兼容非连续 ndarray)。"""
        for _ in range(max_tries):
            fs = self.pipeline.wait_for_frames(1000)
            if fs is None:
                continue
            cf = fs.get_color_frame()
            if cf is None:
                continue
            img = _decode_color_frame(cf)
            if img is not None and img.size:
                return img
        raise FrameUnavailable(f"拍照失败: {max_tries} 次尝试未取得合法 JPEG 帧"
                               f"(排查: OrbbecViewer 是否已关 / USB3 直连 / pyorbbecsdk 依赖是否装全)")

    def close(self):
        self.pipeline.stop()


class ColorDepthCamera(_ReferenceColorStream):
    """One native 1280x800@10 pipeline, with explicit depth-to-color alignment.

    Device capture time and host receipt time are distinct. Synchronize the head
    device clock before streaming; never label USB delivery as exposure time.
    The 10fps stream is not the 2s save rate.
    """

    def __init__(self, align_mode="SW", enable_sync=True, serial=None, strict_serial=True, mapping_config=None):
        self.pipeline = _make_pipeline(serial, strict_serial=strict_serial)
        dev = self.pipeline.get_device()
        self._device = dev
        self._clock_sync = None
        self._clock_error = None
        self._clock_generation = 0
        self._last_host_clock = None
        self._sync_device_clock()
        try:
            info = dev.get_device_info()
            print(f"[CAM] {info.get_name()} | sn={info.get_serial_number()}")
        except Exception as e:
            print(f"[CAM] (读设备信息失败 {e})")
        cfg = Config()
        cprofs = self.pipeline.get_stream_profile_list(OBSensorType.COLOR_SENSOR)
        self._color_profile = self._mapping_profile(cprofs, 'MJPG')
        cfg.enable_stream(self._color_profile)
        dprofs = self.pipeline.get_stream_profile_list(OBSensorType.DEPTH_SENSOR)
        if dprofs is None:
            raise RuntimeError("相机无深度流 profile(被 OrbbecViewer 占用 / 不支持深度?)")
        self._depth_profile = self._mapping_profile(dprofs, 'Y16')
        cfg.enable_stream(self._depth_profile)
        print(f"[CAM] color {self._color_profile.get_width()}x{self._color_profile.get_height()}@"
              f"{self._color_profile.get_fps()}fps {self._color_profile.get_format()} | "
              f"depth {self._depth_profile.get_width()}x{self._depth_profile.get_height()}@"
              f"{self._depth_profile.get_fps()}fps {self._depth_profile.get_format()}")
        # SDK 2.4.8's SW_MODE alone did not align the observed Pi frames. Use
        # raw native streams followed by the tested explicit AlignFilter.
        if align_mode == "HW":
            cfg.set_align_mode(OBAlignMode.HW_MODE)
        else:
            cfg.set_align_mode(OBAlignMode.DISABLE)
        self._aligner = (AlignFilter(align_to_stream=OBStreamType.COLOR_STREAM)
                         if align_mode in ('SW', 'HW') else None)
        if enable_sync:
            self.pipeline.enable_frame_sync()
        self.pipeline.start(cfg)
        self.mapping_config = mapping_config
        self.serial_number = dev.get_device_info().get_serial_number()

    @staticmethod
    def _mapping_profile(profiles, expected_format):
        return _native_profile(profiles, expected_format)

    def _sync_device_clock(self):
        """Scoped to this head device. Fail closed for mapping, not normal vision."""
        self._clock_sync = None
        started = time.time()
        try:
            self._device.timer_sync_with_host()
            finished = time.time()
            if not 0 <= finished-started <= .1:
                raise RuntimeError('相机时钟同步请求超过100ms，不能用于位姿关联')
            self._clock_generation += 1
            self._clock_sync = {'device_clock_sync_started_at': started,
                                'device_clock_sync_finished_at': finished,
                                'monotonic': time.monotonic(), 'generation': self._clock_generation}
            self._clock_error = None
        except Exception as exc:
            self._clock_error = str(exc)

    @staticmethod
    def _hardware_times(frame):
        device = frame.get_timestamp_us() if hasattr(frame, 'get_timestamp_us') else 0
        global_stamp = frame.get_global_timestamp_us() if hasattr(frame, 'get_global_timestamp_us') else 0
        return int(device), int(global_stamp)

    def _capture_times(self, color, depth):
        cr, dr = self._receipt_time(color, 'rgb'), self._receipt_time(depth, 'depth')
        cd, cg = self._hardware_times(color)
        dd, dg = self._hardware_times(depth)
        evidence = {'rgb_received_timestamp': cr, 'depth_received_timestamp': dr,
                    'rgb_device_timestamp_us': cd, 'depth_device_timestamp_us': dd,
                    'rgb_global_timestamp_us': cg, 'depth_global_timestamp_us': dg}
        if cg > 0 and dg > 0:
            ct, dt = cg/1e6, dg/1e6
            evidence['capture_time_source'] = 'sdk_global_timestamp'
        elif self._clock_sync is not None:
            age = time.monotonic()-self._clock_sync['monotonic']
            if not 0 <= age <= 30:
                raise CaptureTimingError('clock_sync_expired', '相机设备时钟同步已过期', sync_age_s=age)
            ct, dt = cd/1e6, dd/1e6
            evidence.update({key: self._clock_sync[key] for key in
                             ('device_clock_sync_started_at', 'device_clock_sync_finished_at')})
            evidence.update(capture_time_source='device_timestamp_synced',
                            device_clock_sync_age_seconds=age,
                            device_clock_sync_generation=self._clock_sync['generation'])
            if min(ct, dt) < self._clock_sync['device_clock_sync_finished_at']:
                raise CaptureTimingError('pre_sync_buffer', '时钟同步前的缓存帧不能用于建图',
                    rgb_timestamp=ct, depth_timestamp=dt,
                    sync_finished_at=self._clock_sync['device_clock_sync_finished_at'])
        else:
            raise CaptureTimingError('hardware_clock_unavailable', '缺少有效的硬件曝光时间戳：'+str(self._clock_error))
        now = time.time()
        details = {'rgb_age_ms':(now-ct)*1000, 'depth_age_ms':(now-dt)*1000,
                   'rgb_depth_skew_ms':abs(ct-dt)*1000,
                   'rgb_delivery_ms':(cr-ct)*1000, 'depth_delivery_ms':(dr-dt)*1000}
        if cd <= 0 or dd <= 0 or not all(math.isfinite(t) for t in (ct, dt)):
            raise CaptureTimingError('hardware_timestamp_invalid', '相机硬件时间戳无效', **details)
        if abs(ct-dt) > .1:
            raise CaptureTimingError('rgb_depth_skew', 'RGB-D曝光不同步（超过100ms）', **details)
        if max(abs(now-t) for t in (ct, dt)) > .2:
            raise CaptureTimingError('exposure_stale', '相机曝光帧过期（超过200ms）', **details)
        if not -.005 <= cr-ct <= .2 or not -.005 <= dr-dt <= .2:
            raise CaptureTimingError('clock_domain_or_delivery', '相机曝光与接收时间基准或延迟不合格', **details)
        return {**evidence, 'rgb_timestamp': ct, 'depth_timestamp': dt, 'timestamp': (ct+dt)/2}

    def acquire_mapping_frames(self, min_timestamp=None, max_tries=64, timeout_seconds=.8):
        return self._acquire_frames(min_timestamp, max_tries, require_capture_time=True,
                                    timeout_seconds=timeout_seconds)

    def _acquire_frames(self, min_timestamp, max_tries, *, require_capture_time, timeout_seconds=.8):
        """Acquisition only; explicit clock evidence retained through decoding."""
        rejected, last_rejection = Counter(), None
        started = time.monotonic()
        if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ValueError('RGB-D采集时间预算必须为正数')
        deadline = started+timeout_seconds
        if require_capture_time:
            now = (time.time(), time.monotonic())
            jumped = (self._last_host_clock is not None and
                      abs((now[0]-self._last_host_clock[0])-(now[1]-self._last_host_clock[1])) > .01)
            if jumped or self._clock_sync is None or now[1]-self._clock_sync['monotonic'] >= 25:
                # A resync may introduce one timestamp discontinuity. Old SDK
                # buffers are excluded by the sync-finished epoch timestamp.
                self._sync_device_clock()
            self._last_host_clock = now
        attempts = 0
        for _ in range(max_tries):
            remaining = deadline-time.monotonic()
            if remaining <= 0:
                rejected['drain_deadline'] += 1
                break
            # wait_for_frames returns queued frames immediately. A 1/2s consumer
            # accumulates more than eight 10fps frames: drain the FIFO, not just
            # eight entries. Bound wall time independently when the stream stalls.
            attempts += 1
            frames = self.pipeline.wait_for_frames(max(1, min(100, math.ceil(remaining*1000))))
            if frames is None:
                rejected['empty_frameset'] += 1
                continue
            color_frame, depth_frame = frames.get_color_frame(), frames.get_depth_frame()
            if color_frame is None or depth_frame is None:
                rejected['missing_rgb' if color_frame is None else 'missing_depth'] += 1
                continue
            try:
                if require_capture_time:
                    times = self._capture_times(color_frame, depth_frame)
                else:
                    # Visual-only snapshots need no chassis association. Receipt
                    # timestamps stay labelled receipt and are NEVER saved as v3.
                    cr, dr = self._receipt_time(color_frame), self._receipt_time(depth_frame)
                    times = {'rgb_timestamp': cr, 'depth_timestamp': dr, 'timestamp': (cr+dr)/2,
                             'rgb_received_timestamp': cr, 'depth_received_timestamp': dr,
                             'capture_time_source': 'host_receipt_visual_only'}
            except RuntimeError as exc:
                # Buffered frames should be drained, not terminate the first sample.
                reason = getattr(exc, 'reason', 'timestamp_error')
                rejected[reason] += 1
                last_rejection = {'reason':reason, 'message':str(exc), **getattr(exc, 'details', {})}
                continue
            if ((min_timestamp is not None and min(times['rgb_timestamp'], times['depth_timestamp']) < min_timestamp)
                    or abs(times['rgb_timestamp']-times['depth_timestamp']) > .1):
                rejected['before_requested_exposure'] += 1
                last_rejection = {'reason':'before_requested_exposure', 'minimum_timestamp':min_timestamp,
                                  'rgb_timestamp':times['rgb_timestamp'], 'depth_timestamp':times['depth_timestamp']}
                continue
            return {'frames': frames, **times}
        raise FrameUnavailable('未得到足够新鲜且同步的RGB-D帧',
            {'rejections':dict(rejected), 'last_rejection':last_rejection,
             'attempts':attempts, 'elapsed_ms':(time.monotonic()-started)*1000,
             'clock_sync_error':self._clock_error if require_capture_time else None})

    def decode_mapping_frames(self, acquired):
        if self._aligner is None:
            raise RuntimeError('建图必须显式将深度对齐到彩色流')
        aligned = self._aligner.process(acquired['frames'])
        if aligned is None:
            raise FrameUnavailable('RGB-D显式对齐未产生输出')
        frames = aligned.as_frame_set()
        color_frame, depth_frame = frames.get_color_frame(), frames.get_depth_frame()
        if color_frame is None or depth_frame is None:
            raise FrameUnavailable('对齐输出缺少彩色或深度帧')
        # Processing time is NOT exposure time. Reject SDKs that lose timestamps.
        for prefix, frame in [('rgb', color_frame), ('depth', depth_frame)]:
            method = 'get_system_timestamp_us' if hasattr(frame, 'get_system_timestamp_us') else 'get_system_timestamp'
            stamp = getattr(frame, method)() / (1e6 if method.endswith('_us') else 1000.)
            if not math.isfinite(stamp) or abs(stamp-acquired[prefix+'_received_timestamp']) > .001:
                raise RuntimeError('对齐后的图像采集时间戳未保留')
            if acquired['capture_time_source'] != 'host_receipt_visual_only':
                device_stamp, global_stamp = self._hardware_times(frame)
                if (device_stamp != acquired[prefix+'_device_timestamp_us']
                        or global_stamp != acquired[prefix+'_global_timestamp_us']):
                    raise RuntimeError('对齐后的硬件曝光时间戳未保留')
        color, depth = _decode_color_frame(color_frame), _decode_depth_frame(depth_frame)
        if color is None or depth is None:
            raise FrameUnavailable('SDK占位帧或图像解码不完整')
        if color.shape != (800, 1280, 3) or depth.shape != (800, 1280):
            raise RuntimeError('对齐输出不是原生1280×800配对图像；不允许拉伸')
        color_k, depth_k = _frame_intrinsics(color_frame), _frame_intrinsics(depth_frame)
        if np.max(np.abs(np.asarray(color_k)-np.asarray(depth_k))) > 1e-4:
            raise RuntimeError('对齐后彩色和深度有效内参不一致')
        return {**{k: v for k,v in acquired.items() if k != 'frames'},
                'color': color, 'depth': depth, 'camera_serial': self.serial_number,
                'depth_unit': 'millimeter', 'alignment': 'depth_to_color',
                'effective_intrinsics_k': color_k, 'aligned_depth_intrinsics_k': depth_k,
                'actual_stream_profiles': {
                    key: {'width': p.get_width(), 'height': p.get_height(), 'fps': p.get_fps(),
                          'format': str(p.get_format()).split('.')[-1]}
                    for key, p in [('color', self._color_profile), ('depth', self._depth_profile)]}}

    def grab_mapping(self, min_timestamp=None, max_tries=30):
        return self.decode_mapping_frames(self.acquire_mapping_frames(min_timestamp, max_tries))

    def grab(self, max_tries=30):
        """Use the SAME aligned decoder for web snapshots and mapping."""
        for _ in range(max_tries):
            try:
                # Keep the old 300ms per-attempt budget, while draining queued
                # frames fast enough for low-rate snapshots and shared video.
                acquired = self._acquire_frames(time.time()-.1, 64, require_capture_time=False,
                                                timeout_seconds=.3)
                packet = self.decode_mapping_frames(acquired)
            except FrameUnavailable:
                continue
            color, depth = packet['color'], packet['depth']
            valid = (depth >= 20) & (depth <= 10000)     # 20mm~10m 算有效; 0xFF 占位帧(65535)排除
            if not valid.any():
                continue
            return color, depth
        raise FrameUnavailable(f"采集失败: {max_tries} 次尝试未取得合法彩色+深度对"
                               f"(排查: OrbbecViewer 是否已关 / USB3 直连 / pyorbbecsdk 依赖装全 / 深度是否被挡)")

    def grab_color(self, max_tries=30):
        """只取彩色(CameraBackedDriver.capture 只需彩色时用, 接口与 ColorCamera 一致)。"""
        color, _ = self.grab(max_tries=max_tries)
        return color

    def close(self):
        self.pipeline.stop()


def capture(cam, path=None, max_tries=30):
    """拍照存盘, 返回路径。这就是接进 qwen_planner 时唯一要写的'拍照'那一步。"""
    if path is None:
        path = os.path.join(HERE, "shot.jpg")   # 默认存项目根目录(Win/Linux 都能写)
    img = cam.grab_color(max_tries=max_tries)
    cv2.imwrite(path, img)
    return path


def _to_data_uri(path):
    """图片 → base64 data URI。比 file:// 更稳(Windows 路径反斜杠不惹事)。"""
    mime = mimetypes.guess_type(path)[0] or "image/jpeg"
    with open(path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode()
    return f"data:{mime};base64,{b64}"


def infer(image_path, question):
    """qwen-vl 读图回答。没设 DASHSCOPE_API_KEY 时自动跳过(只验拍照)。
    注: agent/planner.py 里的 read_image 是等价的 openai 兼容写法,
        集成进导航栈时直接用那个, 不用重写本函数。"""
    if not dashscope.api_key:
        return "(跳过推理: 没设 DASHSCOPE_API_KEY, 见文件顶部注释)"
    messages = [{"role": "user", "content": [
        {"image": _to_data_uri(image_path)},
        {"text": question},
    ]}]
    resp = MultiModalConversation.call(model="qwen-vl-max", messages=messages)
    if resp.status_code != 200:
        raise RuntimeError(f"qwen-vl 调用失败: {resp.code} {resp.message}")
    return resp.output.choices[0].message.content


if __name__ == "__main__":
    question = sys.argv[1] if len(sys.argv) > 1 else "请描述这张图里有什么"
    cam = ColorCamera()
    try:
        path = capture(cam)
        print(f"[拍照] 已保存 → {path}")
        ans = infer(path, question)
        print(f"[推理] 问: {question}\n  答: {ans}")
    finally:
        cam.close()   # 必须释放(pipeline.stop), 否则下次连不上相机
