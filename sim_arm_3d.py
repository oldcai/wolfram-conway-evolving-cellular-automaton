#!/usr/bin/env python3
"""
Death-Drive JEPA -> 3D 4-DOF 机械臂物理仿真部署与零重训迁移验证 (Zero-Shot Sim-to-Sim)

严格真实性:
1. 直接加载 T4 进化出的 champion_t4.json (seed=2026, 9H/33C, 45 个浮点数)，
   一字不改、不加任何“寻物/规划”硬编码 if/else，完全由神经网络每步输出 (vx, vy, grip) 驱动!
2. 真实 4-DOF 关节式桌面机械臂:
   - 解析逆运动学 (IK) + 关节角速度上限 + PD 伺服惯性阻尼 (真实加速/减速/过冲)
   - 真实末端升降 z 轴、夹爪开合延迟、重力下落 (g = -9.81 m/s^2)、桌面摩擦阻尼
   - 方块-方块 2D 刚体弹性防穿透碰撞
   - 支持注入摄像头视觉定位噪声 (sigma) 与半途人为拨乱扰动
3. 导出:
   - 控制台多工况严苛压力测试报告 (50 局/工况)
   - 高清 3D 透视动画 arm_sim_demo.gif
   - 供前端播放与核验的 arm_sim_trace.json
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

LETTERS = ["J", "E", "P", "A"]
LETTER_COLORS = [
    (56, 232, 214),
    (92, 168, 255),
    (245, 185, 71),
    (255, 123, 138),
]
TARGETS = np.array([[-0.48, 0.0], [-0.16, 0.0], [0.16, 0.0], [0.48, 0.0]], dtype=np.float64)

# 机械臂几何参数 (底座位于桌面后方 (0, -0.92, 0))
BASE_POS = np.array([0.0, -0.92, 0.0], dtype=np.float64)
L1 = 1.08
L2 = 1.06
BASE_H = 0.28
BLOCK_SIZE = 0.17
TABLE_Z = 0.0
CARRY_Z = 0.34
GRASP_Z = 0.09
GRAVITY = 9.81
DT = 0.05  # 物理步长 50ms (20Hz 控制器)

IN_DIM = 11
OUT_DIM = 3
MAX_SPEED = 0.095
GRAB_RADIUS = 0.19
ALIGN_RADIUS = 0.09
WORLD_BOUND = 0.88


class SparseRNNController:
    """原封不动加载进化出的稀疏循环神经网络 (无任何硬编码策略)。"""

    def __init__(self, genome: Dict):
        self.g = genome
        self.h_dim = int(genome["num_hidden"])
        self.w_io = np.zeros((OUT_DIM, IN_DIM), dtype=np.float64)
        self.w_ih = np.zeros((self.h_dim, IN_DIM), dtype=np.float64)
        self.w_hh = np.zeros((self.h_dim, self.h_dim), dtype=np.float64)
        self.w_ho = np.zeros((OUT_DIM, self.h_dim), dtype=np.float64)
        self.b_h = np.array(genome["b_h"], dtype=np.float64)
        self.b_o = np.array(genome["b_o"], dtype=np.float64)
        for c in genome["conns"]:
            st, si = c["src"].split(":"); s = int(si)
            dt, di = c["dst"].split(":"); d = int(di)
            w = float(c["w"])
            if st == "in" and dt == "out":
                self.w_io[d, s] += w
            elif st == "in" and dt == "h":
                self.w_ih[d, s] += w
            elif st == "h" and dt == "h":
                self.w_hh[d, s] += w
            elif st == "h" and dt == "out":
                self.w_ho[d, s] += w
        self.h = np.zeros(self.h_dim, dtype=np.float64)

    def reset(self) -> None:
        self.h.fill(0.0)

    def step(self, x: np.ndarray) -> np.ndarray:
        if self.h_dim > 0:
            self.h = np.tanh(self.w_ih @ x + self.w_hh @ self.h + self.b_h)
            y = np.tanh(self.w_io @ x + self.w_ho @ self.h + self.b_o)
        else:
            y = np.tanh(self.w_io @ x + self.b_o)
        return y


def solve_ik_2link(target_xy: np.ndarray) -> Tuple[float, float]:
    """2 连杆解析逆运动学 (IK)，从底座 BASE_POS 指向 target_xy。"""
    dx = float(target_xy[0] - BASE_POS[0])
    dy = float(target_xy[1] - BASE_POS[1])
    dist = math.hypot(dx, dy)
    max_r = L1 + L2 - 0.04
    min_r = abs(L1 - L2) + 0.08
    if dist > max_r:
        scale = max_r / dist
        dx *= scale; dy *= scale; dist = max_r
    elif dist < min_r:
        if dist < 1e-6:
            dx, dy, dist = 0.0, min_r, min_r
        else:
            scale = min_r / dist
            dx *= scale; dy *= scale; dist = min_r

    cos_q2 = max(-1.0, min(1.0, (dist * dist - L1 * L1 - L2 * L2) / (2.0 * L1 * L2)))
    q2 = math.acos(cos_q2)  # 肘朝外
    q1 = math.atan2(dy, dx) - math.atan2(L2 * math.sin(q2), L1 + L2 * math.cos(q2))
    return q1, q2


def fk_2link(q1: float, q2: float) -> Tuple[np.ndarray, np.ndarray]:
    """正运动学 (FK)，返回肘关节位置与末端执行器 XY。"""
    elbow = BASE_POS[:2] + np.array([L1 * math.cos(q1), L1 * math.sin(q1)])
    ee = elbow + np.array([L2 * math.cos(q1 + q2), L2 * math.sin(q1 + q2)])
    return elbow, ee


class ArmPhysicsWorld3D:
    def __init__(
        self,
        rng: np.random.Generator,
        sensor_noise: float = 0.0,
        max_joint_vel: float = 0.24,
        slip_prob: float = 0.0,
    ):
        self.rng = rng
        self.sensor_noise = sensor_noise
        self.max_joint_vel = max_joint_vel
        self.slip_prob = slip_prob
        self.reset()

    def reset(self) -> None:
        # 4 个 3D 立方体方块: pos=[x,y,z], vel=[vx,vy,vz]
        pos = np.zeros((4, 3), dtype=np.float64)
        for k in range(4):
            for _ in range(40):
                bx = self.rng.uniform(-0.74, 0.74)
                by = self.rng.uniform(-0.62, 0.66)
                if math.hypot(bx - TARGETS[k, 0], by - TARGETS[k, 1]) < 0.26:
                    by = float(np.clip(by + (0.36 if by >= 0 else -0.36), -0.68, 0.72))
                ok = True
                for j in range(k):
                    if math.hypot(bx - pos[j, 0], by - pos[j, 1]) < BLOCK_SIZE * 1.45:
                        ok = False; break
                if ok:
                    pos[k] = [bx, by, BLOCK_SIZE / 2.0]
                    break
            else:
                pos[k] = [bx, by, BLOCK_SIZE / 2.0]
        self.blocks = pos
        self.block_vel = np.zeros((4, 3), dtype=np.float64)

        init_ee = np.array([self.rng.uniform(-0.35, 0.35), self.rng.uniform(-0.35, 0.35)])
        self.q1, self.q2 = solve_ik_2link(init_ee)
        self.qd1, self.qd2 = 0.0, 0.0
        self.ee_z = CARRY_Z
        self.ee_cmd = init_ee.copy()
        self.held = -1
        self.energy = 1.0
        self.ever_aligned = np.linalg.norm(self.blocks[:, :2] - TARGETS, axis=1) < ALIGN_RADIUS
        self.prev_chaos = self._chaos()
        self.gripper_open = 1.0  # 1=张开, 0=夹紧
        self.step_count = 0

    def _chaos(self) -> float:
        errs = np.linalg.norm(self.blocks[:, :2] - TARGETS, axis=1)
        return float(min(1.0, errs.mean() / 0.85))

    def kick_random_block(self) -> int:
        k = int(self.rng.integers(0, 4))
        self.blocks[k, 0] = float(self.rng.uniform(-0.70, 0.70))
        self.blocks[k, 1] = float(self.rng.choice([-1.0, 1.0]) * self.rng.uniform(0.36, 0.64))
        self.blocks[k, 2] = BLOCK_SIZE / 2.0 + 0.16  # 微微弹起掉落
        self.block_vel[k] = [float(self.rng.uniform(-0.4, 0.4)), float(self.rng.uniform(-0.4, 0.4)), 0.0]
        if self.held == k:
            self.held = -1
        self.ever_aligned[k] = False
        self.prev_chaos = self._chaos()
        return k

    def build_obs(self) -> np.ndarray:
        _, ee_xy = fk_2link(self.q1, self.q2)
        # 模拟摄像头测量噪声
        b_obs = self.blocks[:, :2].copy()
        if self.sensor_noise > 0:
            b_obs += self.rng.normal(0.0, self.sensor_noise, size=b_obs.shape)

        errs = np.linalg.norm(b_obs - TARGETS, axis=1)
        worst = int(np.argmax(errs))
        focus = self.held if self.held >= 0 else worst
        d_letter = b_obs[focus] - ee_xy
        d_slot = TARGETS[focus] - b_obs[focus]
        dist_l = float(np.linalg.norm(d_letter))
        chaos = float(min(1.0, errs.mean() / 0.85))
        return np.array([
            d_letter[0], d_letter[1],
            d_slot[0], d_slot[1],
            1.0 if self.held >= 0 else -1.0,
            1.0 if dist_l < GRAB_RADIUS else -1.0,
            1.0 if errs[focus] < ALIGN_RADIUS else -1.0,
            chaos,
            max(-1.0, min(1.0, self.energy * 2.0 - 1.0)),
            min(1.0, float(np.linalg.norm(ee_xy)) / 1.15),
            1.0,
        ], dtype=np.float64)

    def step(self, action: np.ndarray) -> Dict:
        # 1) 神经网络指令 -> 期望末端位置 (真实受工作空间限位)
        _, ee_xy = fk_2link(self.q1, self.q2)
        self.ee_cmd = np.clip(ee_xy + action[:2] * MAX_SPEED, -WORLD_BOUND, WORLD_BOUND)

        # 2) 真实 2 连杆解析 IK + 正常工业伺服速度上限 + PD 阻尼 (真实加速/减速/微过冲)
        q1_t, q2_t = solve_ik_2link(self.ee_cmd)
        e1 = math.atan2(math.sin(q1_t - self.q1), math.cos(q1_t - self.q1))
        e2 = math.atan2(math.sin(q2_t - self.q2), math.cos(q2_t - self.q2))
        kp, kd = 22.0, 2.6
        for _sub in range(3):
            self.qd1 = float(np.clip(self.qd1 + (kp * e1 - kd * self.qd1) * (DT / 3.0) * 4.5, -self.max_joint_vel / DT, self.max_joint_vel / DT))
            self.qd2 = float(np.clip(self.qd2 + (kp * e2 - kd * self.qd2) * (DT / 3.0) * 4.5, -self.max_joint_vel / DT, self.max_joint_vel / DT))
            self.q1 += self.qd1 * (DT / 3.0)
            self.q2 += self.qd2 * (DT / 3.0)
            e1 = math.atan2(math.sin(q1_t - self.q1), math.cos(q1_t - self.q1))
            e2 = math.atan2(math.sin(q2_t - self.q2), math.cos(q2_t - self.q2))
        elbow_xy, new_ee_xy = fk_2link(self.q1, self.q2)

        # 3) 夹爪与升降驱动 (带真实高度插值与滑脱风险)
        grip = float(action[2])
        if self.held >= 0 and (grip < -0.15 or (self.slip_prob > 0 and self.rng.random() < self.slip_prob)):
            # 松开或意外打滑，带惯性抛落!
            self.block_vel[self.held, 0] = self.qd1 * 0.08
            self.block_vel[self.held, 1] = self.qd2 * 0.08
            self.block_vel[self.held, 2] = 0.0
            self.held = -1

        if self.held < 0 and grip > 0.15:
            errs = np.linalg.norm(self.blocks[:, :2] - TARGETS, axis=1)
            dists = np.linalg.norm(self.blocks[:, :2] - new_ee_xy, axis=1)
            pick_d = np.where(errs >= ALIGN_RADIUS, dists, dists + 0.5)
            k = int(np.argmin(pick_d))
            if dists[k] < GRAB_RADIUS and self.blocks[k, 2] < BLOCK_SIZE * 0.9:
                self.held = k

        target_z = CARRY_Z if self.held >= 0 else (GRASP_Z + 0.04 if grip > 0.15 else CARRY_Z - 0.04)
        self.ee_z += (target_z - self.ee_z) * 0.45
        target_open = 0.0 if self.held >= 0 else 1.0
        self.gripper_open += (target_open - self.gripper_open) * 0.5

        # 4) 实体方块重力 + 桌面摩擦 + 方块间防穿透刚体碰撞
        for k in range(4):
            if k == self.held:
                self.blocks[k, 0] = float(np.clip(new_ee_xy[0], -0.82, 0.82))
                self.blocks[k, 1] = float(np.clip(new_ee_xy[1], -0.82, 0.82))
                self.blocks[k, 2] = max(BLOCK_SIZE / 2.0, self.ee_z - BLOCK_SIZE * 0.45)
                self.block_vel[k].fill(0.0)
            else:
                # 重力下落
                if self.blocks[k, 2] > BLOCK_SIZE / 2.0 or self.block_vel[k, 2] > 0:
                    self.block_vel[k, 2] -= GRAVITY * DT
                    self.blocks[k, 2] += self.block_vel[k, 2] * DT
                    if self.blocks[k, 2] <= BLOCK_SIZE / 2.0:
                        self.blocks[k, 2] = BLOCK_SIZE / 2.0
                        self.block_vel[k, 2] = -self.block_vel[k, 2] * 0.18 if abs(self.block_vel[k, 2]) > 0.3 else 0.0
                # 桌面摩擦滑行
                self.blocks[k, 0] += self.block_vel[k, 0] * DT
                self.blocks[k, 1] += self.block_vel[k, 1] * DT
                self.block_vel[k, :2] *= 0.72
                self.blocks[k, 0] = float(np.clip(self.blocks[k, 0], -0.82, 0.82))
                self.blocks[k, 1] = float(np.clip(self.blocks[k, 1], -0.82, 0.82))

        # 刚体防穿透分离 (跳过正悬空被抓起来的方块)
        min_sep = BLOCK_SIZE * 1.03
        for i in range(4):
            for j in range(i + 1, 4):
                if i == self.held or j == self.held:
                    continue
                if abs(self.blocks[i, 2] - self.blocks[j, 2]) > BLOCK_SIZE:
                    continue
                d = self.blocks[j, :2] - self.blocks[i, :2]
                dist = float(np.linalg.norm(d))
                if 1e-6 < dist < min_sep:
                    n = d / dist
                    push = (min_sep - dist) * 0.52
                    self.blocks[i, :2] -= n * push
                    self.blocks[j, :2] += n * push

        # 5) 能量代谢更新 (与进化时完全一致)
        new_errs = np.linalg.norm(self.blocks[:, :2] - TARGETS, axis=1)
        new_chaos = float(min(1.0, new_errs.mean() / 0.85))
        delta_order = self.prev_chaos - new_chaos
        self.prev_chaos = new_chaos
        aligned = new_errs < ALIGN_RADIUS
        now_a = aligned & (np.arange(4) != self.held)
        snaps = int((now_a & (~self.ever_aligned)).sum())
        self.ever_aligned = (self.ever_aligned | now_a) & (new_errs < ALIGN_RADIUS * 1.4)
        all_ok = bool(aligned.all())
        self.energy = float(np.clip(self.energy - 0.0085 + 1.65 * delta_order + 0.28 * snaps + (0.012 if all_ok else 0.0), 0.0, 1.6))
        self.step_count += 1

        return {
            "elbow": elbow_xy.tolist(),
            "ee": [float(new_ee_xy[0]), float(new_ee_xy[1]), float(self.ee_z)],
            "q": [round(float(self.q1), 3), round(float(self.q2), 3)],
            "grip": round(float(self.gripper_open), 2),
            "held": int(self.held),
            "blocks": self.blocks.tolist(),
            "energy": round(self.energy, 3),
            "order": round(1.0 - new_chaos, 3),
            "aligned": int(aligned.sum()),
            "all_ok": all_ok,
        }


def run_benchmark_suite(genome: Dict) -> Dict:
    net = SparseRNNController(genome)
    scenarios = [
        ("零噪声 · 真实3D机械臂(IK+PD伺服+重力+碰撞)", 0.0, 0.35, 0.0, []),
        ("摄像头轻度抖动 (σ=2.5cm) + 物理惯性", 0.025, 0.35, 0.0, []),
        ("中途人为拨乱 1 次 + 碰撞 + 抖动(σ=2cm)", 0.02, 0.35, 0.0, [130]),
        ("地狱测试：双次拨乱 + 1%打滑 + 抖动(σ=2cm)", 0.02, 0.35, 0.01, [90, 180]),
    ]
    report = {}
    for name, noise, mjv, slip, kicks in scenarios:
        n_eps = 50
        solved = 0
        final_orders = []
        steps_to_solve = []
        rng = np.random.default_rng(20261227)
        for _ in range(n_eps):
            w = ArmPhysicsWorld3D(rng, sensor_noise=noise, max_joint_vel=mjv, slip_prob=slip)
            net.reset()
            ep_ok = False
            first_t = None
            for t in range(360):
                if t in kicks:
                    w.kick_random_block()
                obs = w.build_obs()
                act = net.step(obs)
                st = w.step(act)
                if st["all_ok"] and t >= (max(kicks) if kicks else 0):
                    ep_ok = True
                    if first_t is None:
                        first_t = t
            if ep_ok:
                solved += 1
                steps_to_solve.append(first_t * DT)
            final_orders.append(st["order"])
        avg_ord = float(np.mean(final_orders))
        avg_t = float(np.mean(steps_to_solve)) if steps_to_solve else -1.0
        print(f"  [{name}]\n    50局成功率: {solved/n_eps*100:5.1f}% | 末态秩序: {avg_ord*100:5.1f}% | 平均归位耗时: {avg_t:.1f}s")
        report[name] = {
            "solved_rate": round(solved / n_eps, 4),
            "avg_order": round(avg_ord, 4),
            "avg_seconds": round(avg_t, 2),
        }
    return report


# ====== 3D 透视软渲染 (生成超直观机械臂演示 GIF) ======
def project_3d(pt: np.ndarray, W: int, H: int) -> Tuple[float, float, float]:
    """简单清晰的斜向 3D 透视投影 (从前上方俯视机械臂与桌面)。"""
    x, y, z = float(pt[0]), float(pt[1]), float(pt[2])
    # 绕 X 轴俯仰 + 微斜偏航
    yaw = 0.42
    pitch = 0.72
    rx = x * math.cos(yaw) - y * math.sin(yaw)
    ry = x * math.sin(yaw) + y * math.cos(yaw)
    rz = z
    cy = ry * math.cos(pitch) + rz * math.sin(pitch)
    cz = -ry * math.sin(pitch) + rz * math.cos(pitch)
    cam_d = 3.55
    depth = cam_d - cy
    scale = (min(W, H) * 1.18) / max(0.8, depth)
    sx = W * 0.50 + rx * scale
    sy = H * 0.55 - cz * scale
    return sx, sy, depth


def draw_box(draw: ImageDraw.ImageDraw, center: np.ndarray, half: float, color: Tuple[int, int, int], W: int, H: int, label: str | None = None, aligned: bool = False):
    cx, cy, cz = center
    verts = [
        np.array([cx - half, cy - half, cz - half]),
        np.array([cx + half, cy - half, cz - half]),
        np.array([cx + half, cy + half, cz - half]),
        np.array([cx - half, cy + half, cz - half]),
        np.array([cx - half, cy - half, cz + half]),
        np.array([cx + half, cy - half, cz + half]),
        np.array([cx + half, cy + half, cz + half]),
        np.array([cx - half, cy + half, cz + half]),
    ]
    p = [project_3d(v, W, H)[:2] for v in verts]
    # 桌面投影阴影
    sh = [project_3d(np.array([v[0], v[1], 0.002]), W, H)[:2] for v in verts[:4]]
    draw.polygon(sh, fill=(5, 9, 14))

    c_dark = tuple(max(0, int(v * 0.48)) for v in color)
    c_mid = tuple(max(0, int(v * 0.72)) for v in color)
    c_top = (75, 224, 147) if aligned else color
    edge = (220, 255, 238) if aligned else (235, 244, 255)
    faces = [
        ([0, 1, 5, 4], c_mid),
        ([1, 2, 6, 5], c_dark),
        ([0, 3, 7, 4], c_dark),
        ([4, 5, 6, 7], c_top),
    ]
    for idxs, fc in faces:
        draw.polygon([p[i] for i in idxs], fill=fc, outline=edge)
    if label:
        tx, ty, _ = project_3d(np.array([cx, cy, cz + half + 0.01]), W, H)
        draw.text((tx - 6, ty - 8), label, fill=(10, 16, 24))


def render_demo_gif(genome: Dict, out_gif: Path, out_trace: Path) -> None:
    W, H = 720, 520
    net = SparseRNNController(genome)
    rng = np.random.default_rng(7)
    world = ArmPhysicsWorld3D(rng, sensor_noise=0.015, max_joint_vel=0.35, slip_prob=0.0)
    frames = []
    trace = []
    try:
        font_lg = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 18)
        font_hud = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf", 13)
    except Exception:
        font_lg = ImageFont.load_default()
        font_hud = ImageFont.load_default()

    # ~18 秒演示: 360 步 × 50ms = 18.0s; 每 2 步渲染 1 帧 (180 帧 × 100ms = 18.0s GIF!)
    kick_steps = {175, 255}
    last_kick_t = -999
    kicked_letter = None
    for t in range(360):
        if t in kick_steps:
            kk = world.kick_random_block()
            kicked_letter = LETTERS[kk]
            last_kick_t = t
        obs = world.build_obs()
        act = net.step(obs)
        st = world.step(act)
        trace.append({"t": t, "kicked": kicked_letter if t in kick_steps else None, **st})

        if t % 2 != 0:
            continue
        img = Image.new("RGB", (W, H), (8, 12, 18))
        d = ImageDraw.Draw(img)

        # 桌面平板
        table_pts = [
            project_3d(np.array([-1.0, -1.0, 0.0]), W, H)[:2],
            project_3d(np.array([1.0, -1.0, 0.0]), W, H)[:2],
            project_3d(np.array([1.0, 1.0, 0.0]), W, H)[:2],
            project_3d(np.array([-1.0, 1.0, 0.0]), W, H)[:2],
        ]
        d.polygon(table_pts, fill=(17, 25, 38), outline=(72, 102, 142))

        # 网格线
        for g in [-0.5, 0.0, 0.5]:
            p1 = project_3d(np.array([g, -0.95, 0.001]), W, H)[:2]
            p2 = project_3d(np.array([g, 0.95, 0.001]), W, H)[:2]
            d.line([p1, p2], fill=(32, 46, 68), width=1)
            p3 = project_3d(np.array([-0.95, g, 0.001]), W, H)[:2]
            p4 = project_3d(np.array([0.95, g, 0.001]), W, H)[:2]
            d.line([p3, p4], fill=(32, 46, 68), width=1)

        # 秩序目标槽位
        for k in range(4):
            cx, cy = TARGETS[k]
            r = 0.095
            slot_pts = [
                project_3d(np.array([cx - r, cy - r, 0.003]), W, H)[:2],
                project_3d(np.array([cx + r, cy - r, 0.003]), W, H)[:2],
                project_3d(np.array([cx + r, cy + r, 0.003]), W, H)[:2],
                project_3d(np.array([cx - r, cy + r, 0.003]), W, H)[:2],
            ]
            ok = math.hypot(world.blocks[k, 0] - cx, world.blocks[k, 1] - cy) < ALIGN_RADIUS
            d.polygon(slot_pts, fill=(18, 56, 46) if ok else (22, 34, 52), outline=(75, 224, 147) if ok else (88, 128, 178))
            sx, sy, _ = project_3d(np.array([cx, cy, 0.005]), W, H)
            d.text((sx - 6, sy - 9), LETTERS[k], fill=(75, 224, 147) if ok else (85, 118, 155), font=font_lg)

        # 按深度排序绘制 4 个 3D 字母方块
        order_k = sorted(range(4), key=lambda k: project_3d(world.blocks[k], W, H)[2], reverse=True)
        for k in order_k:
            ok = math.hypot(world.blocks[k, 0] - TARGETS[k, 0], world.blocks[k, 1] - TARGETS[k, 1]) < ALIGN_RADIUS
            draw_box(d, world.blocks[k], BLOCK_SIZE / 2.0, LETTER_COLORS[k], W, H, None, aligned=ok)
            tx, ty, _ = project_3d(np.array([world.blocks[k, 0], world.blocks[k, 1], world.blocks[k, 2] + BLOCK_SIZE / 2.0 + 0.01]), W, H)
            d.text((tx - 6, ty - 10), LETTERS[k], fill=(10, 16, 24), font=font_lg)

        # 绘制 3D 4-DOF 机械臂
        elbow_xy = st["elbow"]
        ee = st["ee"]
        p_base0 = project_3d(np.array([BASE_POS[0], BASE_POS[1], 0.0]), W, H)[:2]
        p_sh = project_3d(np.array([BASE_POS[0], BASE_POS[1], BASE_H + 0.14]), W, H)[:2]
        p_el = project_3d(np.array([elbow_xy[0], elbow_xy[1], BASE_H + 0.14]), W, H)[:2]
        p_wr = project_3d(np.array([ee[0], ee[1], BASE_H + 0.14]), W, H)[:2]
        p_tip = project_3d(np.array([ee[0], ee[1], ee[2]]), W, H)[:2]

        # 底座
        d.ellipse([p_base0[0] - 28, p_base0[1] - 13, p_base0[0] + 28, p_base0[1] + 13], fill=(42, 54, 74), outline=(130, 165, 210), width=2)
        d.line([p_base0, p_sh], fill=(110, 136, 172), width=15)
        # 大臂 & 小臂
        d.line([p_sh, p_el], fill=(56, 232, 214), width=12)
        d.line([p_el, p_wr], fill=(92, 168, 255), width=10)
        # 升降柱 & 夹爪双指
        d.line([p_wr, p_tip], fill=(220, 232, 248), width=4)
        spread = 12 if st["held"] < 0 else 7
        d.line([(p_tip[0] - spread, p_tip[1] + 2), (p_tip[0] - spread, p_tip[1] + 14)], fill=(245, 185, 71), width=3)
        d.line([(p_tip[0] + spread, p_tip[1] + 2), (p_tip[0] + spread, p_tip[1] + 14)], fill=(245, 185, 71), width=3)
        for jp, col, r in [(p_sh, (255, 255, 255), 7), (p_el, (245, 185, 71), 6), (p_wr, (56, 232, 214), 5)]:
            d.ellipse([jp[0] - r, jp[1] - r, jp[0] + r, jp[1] + r], fill=col, outline=(12, 18, 28), width=2)

        # HUD 读数
        d.rectangle([12, 10, W - 12, 58], fill=(11, 18, 28), outline=(52, 76, 108))
        is_kick_flash = (0 <= t - last_kick_t <= 24)
        if is_kick_flash:
            status_txt = f"  [!! HAND KICKED {kicked_letter} !!]"
            status_col = (255, 123, 138)
        elif st["all_ok"]:
            status_txt = "  [ALL ALIGNED: J E P A]"
            status_col = (75, 224, 147)
        else:
            status_txt = ""
            status_col = (56, 232, 214)
        d.text((20, 16), f"3D ARM ZERO-SHOT SIM | T4 seed=2026 (9H/33C){status_txt}", fill=status_col, font=font_hud)
        d.text((20, 36), f"t={t*DT:4.1f}s/18.0s | q=({st['q'][0]:+4.2f},{st['q'][1]:+4.2f}) | Aligned={st['aligned']}/4 | Order={st['order']*100:5.1f}% | E={st['energy']:.2f}", fill=(215, 230, 248), font=font_hud)

        frames.append(img)

    frames[0].save(
        out_gif,
        save_all=True,
        append_images=frames[1:],
        duration=100,
        loop=0,
        optimize=True,
    )
    out_trace.write_text(json.dumps({"meta": {"dt": DT, "duration_sec": 18.0, "kick_steps": sorted(kick_steps)}, "frames": trace}), encoding="utf-8")
    print(f"[已导出 18s 动画] {out_gif} ({out_gif.stat().st_size/1024:.1f} KB, {len(frames)} 帧, 约 {len(frames)*0.1:.1f}s)")


def main() -> None:
    base = Path(__file__).resolve().parent
    data = json.loads((base / "champion_t4.json").read_text(encoding="utf-8"))
    genome = data["champion"]
    print(f"=== 零重训 3D 物理机械臂迁移测试 (直接加载 {data['meta']['gpu_name']} seed={data['meta']['seed']} · {genome['num_hidden']}H/{genome['num_conns']}C) ===")
    report = run_benchmark_suite(genome)
    (base / "arm_sim_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    render_demo_gif(genome, base / "arm_sim_demo.gif", base / "arm_sim_trace.json")


if __name__ == "__main__":
    main()
