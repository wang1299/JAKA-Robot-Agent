"""Read on-demand navigation and hardware overlays from the chassis ROS bridge."""

import json
import math
import threading
import time


TOPICS = {
    "/scan": ("sensor_msgs/LaserScan", "laser", 2.4),
    "/tf": ("tf2_msgs/TFMessage", "tf", 0),
    "/tf_static": ("tf2_msgs/TFMessage", "tf", 0),
    "/move_base/NavfnROS/plan": ("nav_msgs/Path", "plan", 5),
    "/particlecloud": ("geometry_msgs/PoseArray", "particles", 3),
    "/sensors_fusion/odom": ("nav_msgs/Odometry", "velocity", 3),
    "/water_uavcan_master/power_status": ("water_uavcan_msgs/PowerStatus", "power", 4),
    "/water_uavcan_master/rx_in_ultrasonic": ("std_msgs/Float64MultiArray", "ultrasonic", 3),
    "/water_uavcan_master/rx_in_ultrasonic_ex": ("std_msgs/Float64MultiArray", "ultrasonic_ex", 3),
}
POWER_FIELDS = ("battery_voltage", "battery_current", "charge_voltage", "host_current", "motor_current",
                "head_current", "other_current", "io_charge_state", "float_charge_protect_is_on")


def coordinates(message, limit, *, stamped=False):
    if message.get("header", {}).get("frame_id", "").strip("/") != "map":
        return None
    poses = message["poses"]
    if not isinstance(poses, list):
        return None
    step = max(1, math.ceil(len(poses) / limit))
    samples = poses[::step]
    if stamped and poses and samples[-1] is not poses[-1]:
        samples[-1] = poses[-1]
    result = []
    for item in samples:
        if stamped:
            item = item.get("pose", {})
        point = item.get("position", {})
        x, y = point.get("x"), point.get("y")
        if type(x) in (int, float) and type(y) in (int, float) and math.isfinite(x) and math.isfinite(y):
            result.append([x, y])
    return result


def sample(key, message):
    if key in ("plan", "particles"):
        return coordinates(message, 1000 if key == "plan" else 400, stamped=key == "plan")
    if key == "velocity":
        twist = message["twist"]["twist"]
        return {"linear": twist["linear"]["x"], "angular": twist["angular"]["z"]}
    if key == "power":
        return {name: value for name in POWER_FIELDS if (value := message.get(name)) is not None}
    if key in ("ultrasonic", "ultrasonic_ex"):
        return [value if type(value) in (int, float) and math.isfinite(value) else None
                for value in message["data"][:24]]


def laser_sample(message, transforms):
    """Return points in base_link, independent of the chassis or proposed map pose."""
    frame = message["header"]["frame_id"].strip("/")
    if not frame or frame not in transforms:
        return None
    dx, dy, yaw = transforms[frame]
    start = float(message["angle_min"]) + yaw
    increment = float(message["angle_increment"])
    low, high = float(message["range_min"]), float(message["range_max"])
    if not all(map(math.isfinite, (start, increment, low, high))) or not 0 <= low < high or not increment:
        return None
    ranges = message["ranges"]
    step = max(1, math.ceil(len(ranges)/1100))
    points = []
    for i in range(0, len(ranges), step):
        value = ranges[i]
        if type(value) not in (int, float) or not low <= value < high or value <= 0:
            continue
        theta = start + i*increment
        points.append([round(dx+value*math.cos(theta), 3), round(dy+value*math.sin(theta), 3)])
    return {"origin":[dx,dy], "points":points, "frame":frame, "stamp":message["header"].get("stamp")}


class MappingTelemetry:
    def __init__(self, url):
        self.url = url
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.thread = None
        self.wanted_until = 0.
        self.values = {}

    def read(self):
        with self.lock:
            now = time.monotonic()
            self.wanted_until = now + 10.
            if not self.thread or not self.thread.is_alive():
                self.thread = threading.Thread(target=self.run, name="MappingTelemetry", daemon=True)
                self.thread.start()
            return {key: value for key, (expiration, value) in self.values.items() if now < expiration}

    def run(self):
        try:
            from websocket import create_connection, WebSocketTimeoutException, WebSocketException
        except ImportError:
            return

        try:
            channel = create_connection(self.url, timeout=3)
            try:
                from jaka_robot.mapping.workspace import pose
                transforms = {"base_link": (0., 0., 0.)}
                for topic, (message_type, _, _) in TOPICS.items():
                    channel.send(json.dumps({"op": "subscribe", "topic": topic, "type": message_type,
                                             "throttle_rate": 0 if topic.startswith("/tf") else 250 if topic=="/scan" else 500,
                                             "queue_length": 32 if topic.startswith("/tf") else 1}))
                channel.settimeout(.8)
                while not self.stop.is_set() and time.monotonic() < self.wanted_until:
                    try:
                        packet = json.loads(channel.recv())
                        topic = packet.get("topic")
                        if packet.get("op") != "publish" or topic not in TOPICS:
                            continue
                        _, key, ttl = TOPICS[topic]
                        msg = packet["msg"]
                        if key == "tf":
                            # Transforms arrive as separate messages. Throttling /tf loses front_laser.
                            for tr in msg["transforms"]:
                                if tr["header"]["frame_id"].strip("/") == "base_link":
                                    tf = tr["transform"]
                                    transforms[tr["child_frame_id"].strip("/")] = pose(tf["translation"],tf["rotation"])
                            continue
                        payload = laser_sample(msg, transforms) if key=="laser" else sample(key, msg)
                        if payload is not None:
                            json.dumps(payload, allow_nan=False)
                            with self.lock:
                                self.values[key] = (time.monotonic() + ttl, payload)
                    except (WebSocketTimeoutException, AttributeError, KeyError, TypeError, ValueError):
                        continue
            finally:
                channel.shutdown()
        except (OSError, WebSocketException):
            return

    def close(self):
        self.stop.set()
        if self.thread:
            self.thread.join(timeout=4)
