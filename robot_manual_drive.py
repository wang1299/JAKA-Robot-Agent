"""Bounded, single-owner keyboard control using the chassis joy watchdog."""
import logging
import secrets
import threading
import time


LOGGER = logging.getLogger('jaka_vision.manual_drive')
VELOCITIES = {'w': (0.15, 0), 's': (-0.15, 0), 'a': (0, 0.30), 'd': (0, -0.30), '': (0, 0)}
REFRESH_SECONDS = 0.17
# The chassis normally produces one new status sample every 100 ms.
STATUS_INTERVAL_SECONDS = 0.105
STATUS_MOTION_GUARD_SECONDS = 0.03
STATUS_MAX_AGE_SECONDS = 0.17
MOVING_LEASE_SECONDS = 0.45
IDLE_LEASE_SECONDS = 6.0


class ManualDriveError(RuntimeError):
    """An operator-facing failure of the manual control link."""


class ManualDrive:
    def __init__(self, driver, check_safety, *, initial_status=None, sampled_at=0.0):
        self.driver = driver
        self.check_safety = check_safety
        self.token = secrets.token_urlsafe(24)
        self.condition = threading.Condition()
        self.updated = time.monotonic()
        self.direction = ''
        self.sequence = -1
        self.result = None
        self.needs_neutral = False
        self.stop_pending = False
        self._status = initial_status
        self._sampled_at = sampled_at
        self._next_status_at = sampled_at + STATUS_INTERVAL_SECONDS
        self._io_finished = False

    def _deadline(self):
        return self.updated + (MOVING_LEASE_SECONDS if self.direction else IDLE_LEASE_SECONDS)

    def _expire(self, now):
        if self.result is not None or now < self._deadline():
            return
        if self.direction:
            self.updated = self._deadline()
            self.direction = ''
            self.needs_neutral = self.stop_pending = True
        if now >= self._deadline():
            self.result = ('canceled', '控制连接中断，自由移动已结束')
        self.condition.notify_all()

    def update(self, direction, sequence):
        if not isinstance(direction, str) or direction not in VELOCITIES:
            raise ValueError('移动方向无效')
        if type(sequence) is not int or not 0 <= sequence <= (2**53 - 1):
            raise ValueError('移动指令序号无效')
        with self.condition:
            now = time.monotonic()
            self._expire(now)
            if self.result is not None:
                return {'active': False}
            if sequence > self.sequence:
                self.sequence = sequence
                if not self.needs_neutral or not direction:
                    if self.direction and not direction:
                        self.stop_pending = True
                    self.direction, self.updated = direction, now
                    if not self.stop_pending:
                        self.needs_neutral = False
                    self.condition.notify_all()
            return {'active': True, 'needs_neutral': self.needs_neutral}

    def finish(self, completed):
        with self.condition:
            self._expire(time.monotonic())
            if self.result is None:
                self.result = ('succeeded', None) if completed else ('canceled', None)
                self.condition.notify_all()

    def status_snapshot(self, max_age=0.5):
        with self.condition:
            if time.monotonic() - self._sampled_at <= max_age and self._status is not None:
                return self._status.copy()
            return None

    def _read_status(self):
        started = time.monotonic()
        status = self.driver.robot_status()
        with self.condition:
            self._status, self._sampled_at = status, started
            self._next_status_at = started + STATUS_INTERVAL_SECONDS
        return status

    def pose_status(self):
        with self.condition:
            # After a confirmed stop, only the recorder reads fresh hardware
            # samples during its stationary capture. Web polls still use the cache.
            after_success = self._io_finished and self.result[0] == 'succeeded'
        status = self._read_status() if after_success else self.status_snapshot(STATUS_MAX_AGE_SECONDS)
        if status is None:
            raise ManualDriveError('共享底盘位姿暂不可用')
        return status

    def _next_action(self, sent_direction, sent_time):
        with self.condition:
            while self.result is None:
                now = time.monotonic()
                self._expire(now)
                if self.result is not None:
                    break
                if self.stop_pending or (sent_direction and not self.direction):
                    return 'stop', ''
                next_motion = sent_time + REFRESH_SECONDS
                if self.direction and (self.direction != sent_direction or now >= next_motion):
                    status = self.status_snapshot(STATUS_MAX_AGE_SECONDS)
                    if status is None:
                        return 'status', ''
                    self.check_safety(status)
                    return 'move', self.direction
                next_status = self._next_status_at
                if self.direction and next_motion - STATUS_MOTION_GUARD_SECONDS <= max(now, next_status) < next_motion:
                    next_status = next_motion
                if now >= next_status:
                    return 'status', ''
                wake = min(self._deadline(), next_status)
                if self.direction:
                    wake = min(wake, next_motion)
                self.condition.wait(max(0, wake - now))
            return None, ''

    def _stop(self):
        try:
            self.driver.joy_control(*VELOCITIES[''])
        except Exception:
            LOGGER.warning('Manual drive stop acknowledgement missing; retrying zero speed')
            try:
                self.driver.joy_control(*VELOCITIES[''])
            except Exception as exc:
                LOGGER.exception('Manual drive stop was not acknowledged')
                raise ManualDriveError('底盘未确认停车，请现场检查底盘状态') from exc

    def run(self):
        sent_direction = ''
        sent_time = 0.0
        must_stop = False
        try:
            while True:
                action, direction = self._next_action(sent_direction, sent_time)
                if action is None:
                    break
                if action == 'stop':
                    must_stop = False  # _stop owns bounded retries for this zero command.
                    self._stop()
                    with self.condition:
                        self.stop_pending = False
                    sent_direction = ''
                    continue
                if action == 'status':
                    try:
                        self._read_status()
                    except Exception as exc:
                        with self.condition:
                            self._status = None
                            self._next_status_at = time.monotonic() + STATUS_INTERVAL_SECONDS
                            if must_stop or self.direction:
                                raise ManualDriveError('读取底盘状态失败，自由移动已结束') from exc
                    if must_stop:
                        status = self.status_snapshot(STATUS_MAX_AGE_SECONDS)
                        if status is None:
                            raise ManualDriveError('底盘状态响应过慢，自由移动已结束')
                        self.check_safety(status)
                    continue

                # The mailbox remains available while the worker waits for an
                # acknowledgement. Recheck it immediately before dispatch.
                with self.condition:
                    self._expire(time.monotonic())
                    if self.result is not None or self.stop_pending or direction != self.direction:
                        continue
                    must_stop = True  # The chassis can receive a command whose response times out.
                    sent_direction, sent_time = direction, time.monotonic()
                try:
                    self.driver.joy_control(*VELOCITIES[direction])
                except Exception as exc:
                    raise ManualDriveError('移动指令未收到回执，自由移动已结束') from exc
        except Exception:
            with self.condition:
                self.result = ('error', '底盘安全状态变化或控制失败，自由移动已停止发送指令')
            raise
        finally:
            try:
                if must_stop:
                    self._stop()
            except ManualDriveError:
                with self.condition:
                    self.result = ('error', '底盘未确认停车，请现场检查底盘状态')
                raise
            finally:
                with self.condition:
                    self._io_finished = True
        return self.result
