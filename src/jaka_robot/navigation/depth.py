"""Depth checks and bounded forward motion."""

import math

from jaka_robot.settings import OBSERVE_MOVE_TOL


def depth_at(depth, cx_norm, cy_norm, color_w=None, color_h=None, patch=15):
    """读目标距离(米)。纯代码, 不碰大模型 —— 模型只给归一化坐标, 距离由深度传感器读。

    cx_norm/cy_norm∈[0,1] 是【彩色】系坐标(qwen-vl 给)。深度可能和彩色分辨率不同(本机
    深度 1280×800 / 彩色 1280×720, 宽一致高不同) → 先 INTER_NEAREST resize 到彩色尺寸对齐,
    再取目标像素周围 patch×patch 内【有效像素(20~10000mm)】的中位数(抗零点/飞点/小对齐误差)。
    返回距离(米)或 None(目标处无有效深度)。"""
    if cx_norm is None or cy_norm is None:
        return None
    import cv2
    import numpy as np
    dh, dw = depth.shape
    if color_w and color_h and (color_h != dh or color_w != dw):
        depth = cv2.resize(depth, (color_w, color_h), interpolation=cv2.INTER_NEAREST)
        dh, dw = color_h, color_w
    px = int(round(cx_norm * (dw - 1)))
    py = int(round(cy_norm * (dh - 1)))
    y0, y1 = max(0, py - patch), min(dh, py + patch + 1)
    x0, x1 = max(0, px - patch), min(dw, px + patch + 1)
    pd = depth[y0:y1, x0:x1]
    valid = pd[(pd >= 20) & (pd <= 10000)]
    if not valid.size:
        return None
    return float(np.median(valid)) / 1000.0


def forward_move(driver, meters, tol=OBSERVE_MOVE_TOL):
    """底盘沿当前朝向平移 meters 米(正=前进, 负=后退): 目标位姿 = 当前 + meters·(cosθ,sinθ), 朝向不变。
    带 distance_tolerance=tol(nudge 实测: 默认容差会吃掉小挪动, 必须显式设小)。
    返回 (wait终态, 沿朝向实际位移): 实际位移 = Δpos 在朝向的投影(前正后负)。若 |actual| 远小于
    |meters| 或反号 → 底盘避障自我保护(掉头/退开, 前方有它看见而相机没看见的障碍), 调用方应据此停车。
    注: forward=(cosθ,sinθ) 已由 nudge 诊断确认(夹角3°)。"""
    x0, y0, th = driver.get_pose()
    tx = x0 + meters * math.cos(th)
    ty = y0 + meters * math.sin(th)
    print(
        f"    [observe-move] start=({x0:.3f},{y0:.3f},{th:.4f}) "
        f"target=({tx:.3f},{ty:.3f},{th:.4f}) requested={meters:+.3f}m tol={tol:.3f}m"
    )
    driver.move_location(tx, ty, th, distance_tolerance=tol)
    st = driver.wait_until_settled()
    x1, y1, _ = driver.get_pose()
    actual = (x1 - x0) * math.cos(th) + (y1 - y0) * math.sin(th)
    print(
        f"    [observe-move] status={st} end=({x1:.3f},{y1:.3f}) "
        f"actual={actual:+.3f}m"
    )
    return st, actual


def forward_clear(depth, step_m, color_w=None, color_h=None, margin=0.05):
    """挪前【深度预检】: 前方(图像中部、身体高度带, 排除底部地面/顶部)是否有物体比本次行程 step_m 更近。
    True=前方净空可挪; False=step 内有障碍, 别动(让调用方停)。看不到有效深度时返 True(由底盘 nav 兜底)。"""
    import cv2
    dh, dw = depth.shape
    if color_w and color_h and (color_h != dh or color_w != dw):
        depth = cv2.resize(depth, (color_w, color_h), interpolation=cv2.INTER_NEAREST)
        dh, dw = color_h, color_w
    x0, x1 = int(dw * 0.35), int(dw * 0.65)          # 中间 30% 宽(正前方)
    y0, y1 = int(dh * 0.30), int(dh * 0.75)          # 身体高度带(避底部地面、顶部天花板)
    band = depth[y0:y1, x0:x1]
    valid = band[(band >= 20) & (band <= 10000)]
    if not valid.size:
        return True
    return float(valid.min()) / 1000.0 > step_m + margin   # 最近物 > 行程 → 净空
