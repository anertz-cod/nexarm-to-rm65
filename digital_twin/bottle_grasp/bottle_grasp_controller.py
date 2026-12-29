#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
RM65-BI + BrainCo Revo 2 Basic LEFT Hand + 双外置 Orbbec Astra Pro 竖直水瓶抓取控制台核心后端
-----------------------------------------------------------------------------------------
安全与协议硬不变量（全部已在真机 RM65 + Revo 2 上实测验证）：
  1. 默认强制安全启动在 SIM（MuJoCo 数字孪生）模式，严禁自动连接真机 RM65 (192.168.31.18)。
  2. 只读复用 digital_twin/web_console/robot_controller.py 中的 RealRM65Driver、
     Revo2HardwareHook、RealCameraManager 与 REAL_MIN_FLANGE_Z_M = 0.050，零重复 Modbus 协议栈。
  3. Revo 2 Basic 左手 (Slave ID=126, RM65 RS485 port=1, 无触觉传感器)：
       - 通道映射: ch0=拇指小关节Flex(0°~59°), ch1=拇指大关节Aux(0°~90°),
                   ch2=食指, ch3=中指, ch4=无名指, ch5=小指
       - 位置-时间控制严格走单指寄存器 1052..1054 (num=3, 6 bytes, 25ms 间隔)，严禁写 1010..1021
       - 发力/电流控制严格走单指寄存器 1060..1061 (num=2, 4 bytes, 25ms 间隔)，+ = 闭合夹持力，0 = 立即卸力
       - 电流硬限幅: ch1 <= 480 mA，ch0/2/3/4/5 <= 650 mA
       - 25 s 连续发力过热看门狗: 计时归零自动向全部 6 路下发 0 mA 卸力
  4. RM65 安全围栏：
       - REAL 模式速度硬上限 REAL_MAX_SPEED_DEG_S = 20.0°/s
       - 法兰高度硬围栏 REAL_MIN_FLANGE_Z_M = 0.050 m (50 mm)
       - E-STOP (<10 ms 独立短连接急停) 同步对 Revo 2 全部 6 路下发 0 mA
  5. MuJoCo OpenGL 渲染严格局限在单一专属工作线程内，杜绝 Windows 多线程 GL 上下文崩溃。
"""

import inspect
import json
import math
import os
import queue
import sys
import threading
import time
from typing import Any, Callable, Dict, Generator, List, Optional, Tuple

import cv2
import numpy as np

BOTTLE_GRASP_DIR = os.path.dirname(os.path.abspath(__file__))
DT_DIR = os.path.dirname(BOTTLE_GRASP_DIR)
WEB_CONSOLE_DIR = os.path.join(DT_DIR, "web_console")
SIM_IL_DIR = os.path.join(DT_DIR, "sim_il")
ROOT_DIR = os.path.dirname(DT_DIR)

for _p in (BOTTLE_GRASP_DIR, WEB_CONSOLE_DIR, SIM_IL_DIR, DT_DIR, ROOT_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# 只读复用已真机验证的 RM65 / Revo 2 / Astra Pro 驱动（零重复 Modbus 实现）
from robot_controller import (  # noqa: E402
    DEFAULT_RM65_IP,
    DEFAULT_RM65_PORT,
    REAL_MAX_SPEED_DEG_S,
    REAL_MIN_FLANGE_Z_M,
    RealCameraManager,
    RealRM65Driver,
    Revo2HardwareHook,
)
from rm65_ik_solver import RM65_SOFT_LIMITS_DEG, RM65AlgoSolver  # noqa: E402

# 延迟/容错导入同级专业模块（sim_bottle_env / dual_cam_bottle_locator / calibrate_dual_astra_handeye）
try:
    import sim_bottle_env as _sim_bottle_mod
    from sim_bottle_env import (
        DEFAULT_OPEN_FORCE_MA as _SIM_OPEN_FORCE_MA,
        RM65BottleGraspSimEnv,
        START_ARM_DEG as _SIM_START_ARM_DEG,
    )
except Exception as _exc_sim:
    _sim_bottle_mod = None
    RM65BottleGraspSimEnv = None  # type: ignore[assignment,misc]
    _SIM_START_ARM_DEG = [-18.0, 28.0, 102.0, -48.0, -76.0, -72.0]
    _SIM_OPEN_FORCE_MA = [400, 800, 400, 400, 400, 400]
    _SIM_IMPORT_ERR = str(_exc_sim)
else:
    _SIM_IMPORT_ERR = ""

try:
    import dual_cam_bottle_locator as _locator_mod
except Exception as _exc_loc:
    _locator_mod = None
    _LOCATOR_IMPORT_ERR = str(_exc_loc)
else:
    _LOCATOR_IMPORT_ERR = ""

try:
    import calibrate_dual_astra_handeye as _calib_mod
except Exception as _exc_cal:
    _calib_mod = None
    _CALIB_IMPORT_ERR = str(_exc_cal)
else:
    _CALIB_IMPORT_ERR = ""

# ==============================================================================
# 硬件协议常量、水瓶发力预设与 6 阶段抓取状态机定义
# ==============================================================================
SIM_MAX_SPEED_DEG_S = 60.0
REAL_POLL_INTERVAL_S = 0.12
REVO2_POLL_INTERVAL_S = 0.35

# BrainCo Revo 2 Basic 左手默认参数
REVO2_DEFAULT_DEVICE_ID = 126
REVO2_THUMB_AUX_MAX_POS = [60, 900, 60, 60, 60, 60]
REVO2_FINGER_NAMES = [
    "拇指小关节 Flex (ch0)",
    "拇指大关节 Aux (ch1)",
    "食指 Index (ch2)",
    "中指 Middle (ch3)",
    "无名指 Ring (ch4)",
    "小指 Pinky (ch5)",
]
# 6 通道电流硬上限 (mA): ch1(拇指大关节) <= 480 mA，其余五通道 <= 650 mA
REVO2_MAX_CURRENT_MA = [650, 480, 650, 650, 650, 650]
THERMAL_WATCHDOG_S = 25.0

# 针对不同满水状态水瓶的 1060..1061 发力/电流预设 (mA)
BOTTLE_WRAP_FORCE_PRESETS: Dict[str, Dict[str, Any]] = {
    "empty_pet": {
        "label": "空瓶防压扁 (180mA)",
        "currents_ma": [160, 220, 180, 180, 160, 140],
        "wrap_pos": [340, 900, 500, 520, 500, 460],
        "note": "轻柔包络夹持空 PET 瓶（约 50g），避免捏瘪变形",
    },
    "half_bottle": {
        "label": "半瓶稳握 (280mA)",
        "currents_ma": [240, 280, 280, 280, 240, 200],
        "wrap_pos": [390, 900, 560, 580, 560, 520],
        "note": "均衡防滑夹持半满矿泉水瓶（约 380g），兼顾柔顺与稳固",
    },
    "full_550g": {
        "label": "满瓶 550g 防滑 (380mA)",
        "currents_ma": [340, 360, 380, 380, 340, 280],
        "wrap_pos": [440, 900, 620, 640, 610, 570],
        "note": "高扭矩防滑夹持满瓶 550ml 盒马水瓶（约 580g）",
    },
    "release": {
        "label": "立即卸力 (0mA)",
        "currents_ma": [0, 0, 0, 0, 0, 0],
        "wrap_pos": list(REVO2_THUMB_AUX_MAX_POS),
        "note": "立即归零全部 6 路发力电流并恢复自然预备开度 (ch1=900)",
    },
}

# RM65 -X 侧向抓瓶舒适预备起步位（直接对齐 sim_bottle_env.START_ARM_DEG）
DEFAULT_SIDE_GRASP_START_DEG = list(_SIM_START_ARM_DEG)

# 6 阶段水瓶抓取流程定义
GRASP_STAGES = [
    "PREP_THUMB_AUX_MAX",
    "LOCATE_BOTTLE",
    "PRE_APPROACH",
    "ENVELOP_APPROACH",
    "PROPRIOCEPTIVE_WRAP",
    "LIFT_VERIFY",
]

DEFAULT_DATASET_ROOT = os.path.join(BOTTLE_GRASP_DIR, "datasets", "web_teleop_bottle")
DEFAULT_DATASET_REPO_ID = "local/web_teleop_bottle"
DEFAULT_ACT_CKPT_ROOT = os.path.join(BOTTLE_GRASP_DIR, "outputs", "act_bottle_grasp", "checkpoints")
FALLBACK_CALIB_PATH = os.path.join(BOTTLE_GRASP_DIR, "dual_astra_handeye.json")


def _rot_x(rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=float)


def _rot_y(rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=float)


def _rot_z(rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)


def _euler_xyz_to_rotmat(rx: float, ry: float, rz: float) -> np.ndarray:
    return _rot_z(rz) @ _rot_y(ry) @ _rot_x(rx)


def _rotmat_to_euler_xyz(r: np.ndarray) -> Tuple[float, float, float]:
    sy = -float(r[2, 0])
    sy = max(-1.0, min(1.0, sy))
    ry = math.asin(sy)
    cy = math.cos(ry)
    if abs(cy) > 1e-6:
        rx = math.atan2(float(r[2, 1]), float(r[2, 2]))
        rz = math.atan2(float(r[1, 0]), float(r[0, 0]))
    else:
        rx = math.atan2(-float(r[1, 2]), float(r[1, 1]))
        rz = 0.0
    return rx, ry, rz


def _encode_jpeg(rgb_img: np.ndarray, quality: int = 82) -> bytes:
    if rgb_img is None or rgb_img.size == 0:
        return b""
    bgr = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    return buf.tobytes() if ok else b""


def _make_placeholder_frame(title: str, subtitle: str, width: int = 480, height: int = 360) -> np.ndarray:
    img = np.full((height, width, 3), (13, 17, 23), dtype=np.uint8)
    cv2.rectangle(img, (14, 14), (width - 14, height - 14), (48, 54, 61), 1)
    cv2.putText(img, title, (28, height // 2 - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (230, 237, 243), 2)
    cv2.putText(img, subtitle, (28, height // 2 + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (148, 163, 184), 1)
    return img


def _clamp_currents_ma(currents_6: List[Any]) -> List[int]:
    if len(currents_6) < 6:
        raise ValueError("发力电流指令必须包含 6 通道 (ch0..ch5)")
    out: List[int] = []
    for i in range(6):
        val = int(round(float(currents_6[i])))
        val = max(0, min(REVO2_MAX_CURRENT_MA[i], val))
        out.append(val)
    return out


def _estimate_hand_aperture_mm(hand_pos_6: List[int]) -> Tuple[float, float]:
    """根据 Revo 2 左手 6 通道位置估算大拇指-食中指对握开口宽度（指腹 mm / 指尖 mm）。"""
    if len(hand_pos_6) < 6:
        return 0.0, 0.0
    aux_frac = max(0.0, min(1.0, (float(hand_pos_6[1]) - 60.0) / 840.0))
    flex_open = max(0.0, min(1.0, 1.0 - (float(hand_pos_6[0]) - 60.0) / 840.0))
    finger_avg = sum(float(hand_pos_6[i]) for i in (2, 3, 4, 5)) / 4.0
    fingers_open = max(0.0, min(1.0, 1.0 - (finger_avg - 60.0) / 840.0))
    # ch1=900, ch0=60, ch2..5=60 时精确标定为 105.1 mm 指腹 / 128.7 mm 指尖（对抗 63 mm 瓶身直径）
    open_factor = (0.48 * aux_frac + 0.14 * flex_open + 0.38 * fingers_open)
    pad_mm = 26.0 + 79.1 * open_factor
    tip_mm = 34.0 + 94.7 * open_factor
    return round(pad_mm, 1), round(tip_mm, 1)


def _resolve_act_model_dir(ckpt_root: str = DEFAULT_ACT_CKPT_ROOT) -> Optional[str]:
    """自动定位最新训练好的 ACT 水瓶抓取策略 checkpoint。"""
    last_dir = os.path.join(ckpt_root, "last", "pretrained_model")
    if os.path.isdir(last_dir):
        return last_dir
    if os.path.isdir(ckpt_root):
        subs = sorted(
            d
            for d in os.listdir(ckpt_root)
            if d.isdigit() and os.path.isdir(os.path.join(ckpt_root, d, "pretrained_model"))
        )
        if subs:
            return os.path.join(ckpt_root, subs[-1], "pretrained_model")
    return None


# ==============================================================================
# 12D LeRobot 15 Hz 水瓶抓取演示数据集采集器 (6D RM65 + 6D Revo 2 + 双 Astra RGB)
# ==============================================================================
class BottleGraspRecorder:
    """线程安全 15 Hz LeRobot 12D 数据集采集器（双 Astra Pro 240x320 RGB + 12D 臂手联合状态/动作）。"""

    def __init__(
        self,
        dataset_root: str = DEFAULT_DATASET_ROOT,
        repo_id: str = DEFAULT_DATASET_REPO_ID,
        fps: int = 15,
        img_height: int = 240,
        img_width: int = 320,
    ):
        self.dataset_root = dataset_root
        self.repo_id = repo_id
        self.fps = int(fps)
        self.img_height = int(img_height)
        self.img_width = int(img_width)

        self._lock = threading.Lock()
        self._recording = False
        self._started_at = 0.0
        self._buffer: List[Dict[str, Any]] = []
        self._dataset = None
        self._dataset_finalized = False
        self._last_error = ""
        self._last_saved_msg = ""

        self._saved_episodes, self._saved_frames = self._count_existing()

    def _count_existing(self) -> Tuple[int, int]:
        info_path = os.path.join(self.dataset_root, "meta", "info.json")
        if os.path.isfile(info_path):
            try:
                with open(info_path, "r", encoding="utf-8") as f:
                    info = json.load(f)
                return int(info.get("total_episodes", 0)), int(info.get("total_frames", 0))
            except Exception:
                pass
        # 兼容 fallback npz 模式计数
        ep_dir = os.path.join(self.dataset_root, "episodes_npz")
        if os.path.isdir(ep_dir):
            files = [f for f in os.listdir(ep_dir) if f.endswith(".npz")]
            return len(files), 0
        return 0, 0

    def _resize_rgb(self, img_rgb: Optional[np.ndarray]) -> np.ndarray:
        if img_rgb is None or img_rgb.size == 0:
            return np.zeros((self.img_height, self.img_width, 3), dtype=np.uint8)
        if img_rgb.shape[0] == self.img_height and img_rgb.shape[1] == self.img_width:
            return np.ascontiguousarray(img_rgb, dtype=np.uint8)
        resized = cv2.resize(img_rgb, (self.img_width, self.img_height), interpolation=cv2.INTER_AREA)
        return np.ascontiguousarray(resized, dtype=np.uint8)

    def start(self) -> Dict[str, Any]:
        with self._lock:
            self._buffer = []
            self._recording = True
            self._started_at = time.monotonic()
            self._last_error = ""
            return self.get_status_locked()

    def is_recording(self) -> bool:
        with self._lock:
            return self._recording

    def add_sample(
        self,
        cam_front_rgb: Optional[np.ndarray],
        cam_side_rgb: Optional[np.ndarray],
        state_12: List[float],
        action_12: List[float],
    ) -> None:
        with self._lock:
            if not self._recording:
                return
            self._buffer.append(
                {
                    "cam_front": self._resize_rgb(cam_front_rgb),
                    "cam_side": self._resize_rgb(cam_side_rgb),
                    "state": np.asarray(state_12[:12], dtype=np.float32),
                    "action": np.asarray(action_12[:12], dtype=np.float32),
                }
            )

    def _ensure_dataset_locked(self):
        if self._dataset is not None and not self._dataset_finalized:
            return self._dataset

        from lerobot.datasets.lerobot_dataset import LeRobotDataset

        state_names = [
            "rm65_j1_deg",
            "rm65_j2_deg",
            "rm65_j3_deg",
            "rm65_j4_deg",
            "rm65_j5_deg",
            "rm65_j6_deg",
            "revo2_ch0_flex",
            "revo2_ch1_aux",
            "revo2_ch2_index",
            "revo2_ch3_middle",
            "revo2_ch4_ring",
            "revo2_ch5_pinky",
        ]
        action_names = [f"cmd_{n}" for n in state_names]
        features = {
            "observation.images.cam_front": {
                "dtype": "image",
                "shape": (self.img_height, self.img_width, 3),
                "names": ["height", "width", "channel"],
            },
            "observation.images.cam_side": {
                "dtype": "image",
                "shape": (self.img_height, self.img_width, 3),
                "names": ["height", "width", "channel"],
            },
            "observation.state": {
                "dtype": "float32",
                "shape": (12,),
                "names": state_names,
            },
            "action": {
                "dtype": "float32",
                "shape": (12,),
                "names": action_names,
            },
        }

        info_path = os.path.join(self.dataset_root, "meta", "info.json")
        if os.path.isfile(info_path):
            try:
                ds = LeRobotDataset(repo_id=self.repo_id, root=self.dataset_root)
                self._dataset = ds
                self._dataset_finalized = False
                return ds
            except Exception:
                ts = time.strftime("%Y%m%d_%H%M%S")
                self.dataset_root = f"{self.dataset_root}_{ts}"
                self._saved_episodes = 0
                self._saved_frames = 0

        os.makedirs(os.path.dirname(self.dataset_root), exist_ok=True)
        ds = LeRobotDataset.create(
            repo_id=self.repo_id,
            fps=self.fps,
            features=features,
            root=self.dataset_root,
            robot_type="rm65_bi_revo2_left",
            use_videos=False,
        )
        self._dataset = ds
        self._dataset_finalized = False
        return ds

    def stop(self, save: bool = True, task_text: str = "Grasp and lift the standing water bottle with RM65 and Revo 2 left hand") -> Dict[str, Any]:
        with self._lock:
            was_recording = self._recording
            self._recording = False
            frames = list(self._buffer)
            self._buffer = []
            self._started_at = 0.0

            if not save:
                self._last_saved_msg = f"已丢弃 {len(frames)} 帧录制缓存"
                return {
                    "ok": True,
                    "saved": False,
                    "discarded_frames": len(frames),
                    "was_recording": was_recording,
                    "status": self.get_status_locked(),
                }

            if len(frames) < 2:
                self._last_error = "录制帧数不足 2 帧，未保存"
                return {
                    "ok": False,
                    "saved": False,
                    "error": self._last_error,
                    "status": self.get_status_locked(),
                }

            try:
                ds = self._ensure_dataset_locked()
                for fr in frames:
                    ds.add_frame(
                        {
                            "observation.images.cam_front": fr["cam_front"],
                            "observation.images.cam_side": fr["cam_side"],
                            "observation.state": fr["state"],
                            "action": fr["action"],
                            "task": task_text,
                        }
                    )
                ds.save_episode()
                self._saved_episodes = int(getattr(ds, "num_episodes", self._saved_episodes + 1))
                self._saved_frames = int(getattr(ds, "num_frames", self._saved_frames + len(frames)))
                self._last_error = ""
                self._last_saved_msg = f"已保存第 {self._saved_episodes} 条 12D 演示 (+{len(frames)} 帧)"
                return {
                    "ok": True,
                    "saved": True,
                    "frames_saved": len(frames),
                    "total_episodes": self._saved_episodes,
                    "total_frames": self._saved_frames,
                    "dataset_root": self.dataset_root,
                    "status": self.get_status_locked(),
                }
            except Exception as exc:
                # 若 LeRobotDataset 环境受限，回退落盘标准压缩 npz 避免演示数据丢失
                try:
                    ep_dir = os.path.join(self.dataset_root, "episodes_npz")
                    os.makedirs(ep_dir, exist_ok=True)
                    ep_idx = self._saved_episodes
                    out_npz = os.path.join(ep_dir, f"episode_{ep_idx:04d}.npz")
                    np.savez_compressed(
                        out_npz,
                        cam_front=np.stack([fr["cam_front"] for fr in frames], axis=0),
                        cam_side=np.stack([fr["cam_side"] for fr in frames], axis=0),
                        state=np.stack([fr["state"] for fr in frames], axis=0),
                        action=np.stack([fr["action"] for fr in frames], axis=0),
                        fps=np.int32(self.fps),
                    )
                    self._saved_episodes += 1
                    self._saved_frames += len(frames)
                    self._last_error = f"LeRobot 写入回退 NPZ ({exc})"
                    self._last_saved_msg = f"已以 NPZ 格式保存第 {self._saved_episodes} 条演示 (+{len(frames)} 帧)"
                    return {
                        "ok": True,
                        "saved": True,
                        "frames_saved": len(frames),
                        "total_episodes": self._saved_episodes,
                        "total_frames": self._saved_frames,
                        "dataset_root": out_npz,
                        "status": self.get_status_locked(),
                    }
                except Exception as exc2:
                    self._last_error = f"演示写入失败: {exc} | {exc2}"
                    return {
                        "ok": False,
                        "saved": False,
                        "error": self._last_error,
                        "status": self.get_status_locked(),
                    }

    def finalize(self) -> None:
        with self._lock:
            if self._dataset is not None and not self._dataset_finalized:
                try:
                    self._dataset.finalize()
                except Exception:
                    pass
                self._dataset_finalized = True

    def get_status_locked(self) -> Dict[str, Any]:
        dur = (time.monotonic() - self._started_at) if self._recording and self._started_at > 0 else 0.0
        return {
            "recording": self._recording,
            "current_frames": len(self._buffer),
            "duration_s": round(dur, 1),
            "fps": self.fps,
            "state_dim": 12,
            "action_dim": 12,
            "saved_episodes": self._saved_episodes,
            "saved_frames": self._saved_frames,
            "dataset_root": self.dataset_root,
            "repo_id": self.repo_id,
            "last_error": self._last_error,
            "last_saved_msg": self._last_saved_msg,
        }

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            return self.get_status_locked()


# ==============================================================================
# 核心水瓶抓取控制台协调器
# ==============================================================================
class BottleGraspController:
    """
    RM65-BI + BrainCo Revo 2 左手 + 双 Astra Pro 竖直水瓶抓取控制台核心后端。
    特点：
      - 单一专属 MuJoCo OpenGL 线程（安全渲染 front / side / overview 三路视角）；
      - SIM / REAL 安全切换（REAL 需 confirm=="YES" 且支持 readonly 模式）；
      - Revo 2 单指位置 (1052..1054) + 发力电流 (1060..1061) + 25s 过热看门狗；
      - 双 Astra Pro 点击 3D 三角定位 + 眼在手外手眼标定；
      - 6 阶段可中断自动抓瓶状态机 + LeRobot 12D 录制 + ACT 闭环仿真评估钩子。
    """

    def __init__(self, stream_width: int = 480, stream_height: int = 360):
        self.stream_width = int(stream_width)
        self.stream_height = int(stream_height)

        self._state_lock = threading.RLock()
        self._frame_lock = threading.Lock()
        self._cmd_queue: "queue.Queue[Tuple[Callable[[Any], Any], threading.Event, Dict[str, Any]]]" = queue.Queue()
        self._stop_evt = threading.Event()
        self._ready_evt = threading.Event()
        self._estop_evt = threading.Event()
        self._cancel_motion_evt = threading.Event()

        self._active_motion_gen: Optional[Generator[float, None, None]] = None
        self._active_motion_name: str = ""
        self._real_task_thread: Optional[threading.Thread] = None

        # 模式与安全状态（默认强制安全 SIM）
        self._mode: str = "SIM"
        self._readonly: bool = False
        self._camera_source: str = "SIM"
        self._rm65_ip: str = DEFAULT_RM65_IP
        self._rm65_port: int = DEFAULT_RM65_PORT
        self._cam_indices: List[int] = [1, 2]
        self._exposure_lock: bool = False
        self._exposure_val: float = -6.0
        self._speed_cap_deg_s: float = 36.0

        # 真机驱动对象（按需在 REAL confirm=="YES" 后建立）
        self._real_arm: Optional[RealRM65Driver] = None
        self._real_cams = RealCameraManager()
        self._revo2_hook = Revo2HardwareHook()
        self._ik_solver: Optional[RM65AlgoSolver] = None
        self._last_real_poll_ts: float = 0.0
        self._last_revo2_poll_ts: float = 0.0
        self._real_poll_fail_cnt: int = 0

        # 臂手指令缓存
        self._arm_deg: List[float] = list(DEFAULT_SIDE_GRASP_START_DEG)
        self._target_arm_deg: List[float] = list(DEFAULT_SIDE_GRASP_START_DEG)
        self._hand_pos: List[int] = list(REVO2_THUMB_AUX_MAX_POS)
        self._hand_target_pos: List[int] = list(REVO2_THUMB_AUX_MAX_POS)
        self._hand_currents_ma: List[int] = [0, 0, 0, 0, 0, 0]
        self._hand_force_cmd_ma: List[int] = [0, 0, 0, 0, 0, 0]
        self._active_force_preset: str = "release"
        self._contact_forces_n: List[float] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

        # 25 s 连续发力过热看门狗
        self._thermal_lock = threading.Lock()
        self._thermal_active: bool = False
        self._thermal_deadline: float = 0.0
        self._thermal_timer: Optional[threading.Timer] = None

        # 双相机定位与眼在手外标定状态
        self._manual_clicks: Dict[str, Optional[Dict[str, float]]] = {"front": None, "side": None}
        self._bottle_3d_m: Optional[List[float]] = None
        self._bottle_3d_source: str = "none"
        self._bottle_ray_gap_mm: Optional[float] = None
        self._bottle_true_xy_m: Optional[List[float]] = None
        self._bottle_mass_kg: float = 0.38
        self._bottle_lift_mm: float = 0.0
        self._bottle_tilt_deg: float = 0.0
        self._bottle_knocked: bool = False
        self._last_det_front: Any = None
        self._last_det_side: Any = None
        self._scanned_cameras: List[Dict[str, Any]] = []

        self._calib_path: str = (
            str(getattr(_calib_mod, "DEFAULT_CALIB_PATH", FALLBACK_CALIB_PATH))
            if _calib_mod is not None
            else FALLBACK_CALIB_PATH
        )
        self._real_calib: Optional[Dict[str, Any]] = None
        self._calib_samples: List[Dict[str, Any]] = []
        self._calib_rms_px: Optional[float] = None
        self._calib_err_3d_mm: Optional[float] = None
        self._load_existing_calibration()

        # 6 阶段状态机遥测
        self._task_stage: str = "IDLE"
        self._stage_index: int = 0
        self._stage_progress: float = 0.0
        self._logs: List[Dict[str, str]] = []
        self._push_log("系统已初始化，默认运行在安全 SIM 数字孪生模式（未连接真机 RM65）", level="info")

        # LeRobot 15 Hz 12D 录制器
        self.recorder = BottleGraspRecorder(fps=15, img_height=240, img_width=320)

        # 三路画面与 MJPEG 帧缓冲
        ph_f = _make_placeholder_frame("CAM 1: Front-Oblique Astra Pro", "Initializing MuJoCo engine...", stream_width, stream_height)
        ph_s = _make_placeholder_frame("CAM 2: Side-Oblique Astra Pro", "Initializing MuJoCo engine...", stream_width, stream_height)
        ph_o = _make_placeholder_frame("3D Overview Camera", "Initializing MuJoCo engine...", stream_width, stream_height)
        self._raw_front_rgb = ph_f
        self._raw_side_rgb = ph_s
        self._front_jpeg = _encode_jpeg(ph_f)
        self._side_jpeg = _encode_jpeg(ph_s)
        self._overview_jpeg = _encode_jpeg(ph_o)
        self._fps_front = 0.0
        self._fps_side = 0.0
        self._frame_seq = 0
        self._frame_cond = threading.Condition(self._frame_lock)

        # MuJoCo 相机名称映射缓存（对齐 build_bottle_grasp_scene.CAMERA_NAMES）
        self._sim_cam_names: Dict[str, str] = {
            "front": "astra_front_cam",
            "side": "astra_side_cam",
            "overview": "overview_cam",
        }

        self._init_error: Optional[str] = None
        self._sim_thread = threading.Thread(
            target=self._sim_owner_loop,
            name="BottleSimOwnerThread",
            daemon=True,
        )

    # ------------------------------------------------------------------
    # 生命周期管理
    # ------------------------------------------------------------------
    def start(self, wait_timeout: float = 25.0) -> None:
        if RM65BottleGraspSimEnv is None:
            raise RuntimeError(f"无法导入 sim_bottle_env.RM65BottleGraspSimEnv: {_SIM_IMPORT_ERR}")
        self._sim_thread.start()
        if not self._ready_evt.wait(timeout=wait_timeout):
            raise RuntimeError("MuJoCo 水瓶抓取仿真引擎初始化超时")
        if self._init_error:
            raise RuntimeError(f"MuJoCo 水瓶抓取引擎初始化失败: {self._init_error}")

    def shutdown(self) -> None:
        self._stop_evt.set()
        self._cancel_motion_evt.set()
        self._cancel_thermal_timer()
        try:
            if self.recorder.is_recording():
                self.recorder.stop(save=False)
            self.recorder.finalize()
        except Exception:
            pass
        try:
            self._real_cams.stop()
        except Exception:
            pass
        if self._real_arm is not None:
            try:
                self._zero_real_revo2_currents_best_effort()
                self._real_arm.close()
            except Exception:
                pass
            self._real_arm = None
        if self._sim_thread.is_alive():
            self._sim_thread.join(timeout=3.5)

    def _push_log(self, msg: str, level: str = "info") -> None:
        ts = time.strftime("%H:%M:%S")
        with self._state_lock:
            self._logs.append({"time": ts, "level": level, "msg": str(msg)})
            if len(self._logs) > 60:
                del self._logs[:-60]

    def _set_stage(self, stage: str, progress: float = 0.0) -> None:
        idx = (GRASP_STAGES.index(stage) + 1) if stage in GRASP_STAGES else 0
        with self._state_lock:
            self._task_stage = stage
            self._stage_index = idx
            self._stage_progress = round(max(0.0, min(1.0, float(progress))), 3)

    def _effective_speed_deg_s(self, override: Optional[float] = None) -> float:
        with self._state_lock:
            cap = self._speed_cap_deg_s if override is None else float(override)
            hard_max = REAL_MAX_SPEED_DEG_S if self._mode == "REAL" else SIM_MAX_SPEED_DEG_S
            return round(max(2.0, min(hard_max, cap)), 1)

    def _ensure_ik_solver(self) -> RM65AlgoSolver:
        if self._ik_solver is None:
            self._ik_solver = RM65AlgoSolver(max_joint_jump_deg=28.0)
        return self._ik_solver

    def _check_writable(self, action_desc: str = "运动控制") -> Optional[Dict[str, Any]]:
        if self._estop_evt.is_set():
            return {"ok": False, "error": f"当前处于 E-STOP 急停锁定状态，无法执行{action_desc}，请先解除急停！"}
        with self._state_lock:
            if self._mode == "REAL" and self._readonly:
                return {"ok": False, "error": f"当前 REAL 模式处于只读监测 (readonly=True)，已拦截{action_desc}！"}
        return None

    # ------------------------------------------------------------------
    # 25 s 连续发力过热看门狗
    # ------------------------------------------------------------------
    def _cancel_thermal_timer(self) -> None:
        with self._thermal_lock:
            if self._thermal_timer is not None:
                try:
                    self._thermal_timer.cancel()
                except Exception:
                    pass
                self._thermal_timer = None
            self._thermal_active = False
            self._thermal_deadline = 0.0

    def _arm_thermal_watchdog(self) -> None:
        with self._thermal_lock:
            if self._thermal_timer is not None:
                try:
                    self._thermal_timer.cancel()
                except Exception:
                    pass
            self._thermal_active = True
            self._thermal_deadline = time.monotonic() + THERMAL_WATCHDOG_S
            t = threading.Timer(THERMAL_WATCHDOG_S, self._on_thermal_timeout)
            t.daemon = True
            self._thermal_timer = t
            t.start()

    def _on_thermal_timeout(self) -> None:
        self._push_log(
            f"Revo 2 连续发力达到 {THERMAL_WATCHDOG_S:.0f}s 过热安全上限，看门狗已自动向全部 6 路下发 0 mA 卸力！",
            level="warn",
        )
        try:
            self.release_hand_force()
        except Exception as exc:
            self._push_log(f"过热看门狗卸力异常: {exc}", level="error")

    def _get_thermal_state(self) -> Tuple[bool, float]:
        with self._thermal_lock:
            if not self._thermal_active:
                return False, THERMAL_WATCHDOG_S
            rem = max(0.0, self._thermal_deadline - time.monotonic())
            return True, round(rem, 1)

    def _zero_real_revo2_currents_best_effort(self) -> None:
        if self._real_arm is None:
            return
        dev_id = int(self._revo2_hook.device_id or REVO2_DEFAULT_DEVICE_ID)
        for idx in (2, 3, 4, 5, 0, 1):
            try:
                self._real_arm.set_revo2_single_current(idx, 0, device=dev_id, port=1)
                time.sleep(0.025)
            except Exception:
                pass

    # ------------------------------------------------------------------
    # MuJoCo 专属工作线程（单一 GL 上下文 + 物理步进 + 状态机 + 15Hz 录制）
    # ------------------------------------------------------------------
    def _create_sim_env(self):
        sig = inspect.signature(RM65BottleGraspSimEnv.__init__)
        kwargs: Dict[str, Any] = {}
        if "img_height" in sig.parameters:
            kwargs["img_height"] = self.stream_height
        if "img_width" in sig.parameters:
            kwargs["img_width"] = self.stream_width
        if "fps" in sig.parameters:
            kwargs["fps"] = 15
        return RM65BottleGraspSimEnv(**kwargs)

    def _resolve_sim_cam_names(self, env: Any) -> None:
        candidates = {
            "front": ["front", "astra_front_cam", "cam_front", "front_cam"],
            "side": ["side", "astra_side_cam", "cam_side", "side_cam"],
            "overview": ["overview", "overview_cam", "cam_overview", "top_cam", "front"],
        }
        model_cams: List[str] = []
        if hasattr(env, "model"):
            try:
                import mujoco
                for cid in range(env.model.ncam):
                    nm = mujoco.mj_id2name(env.model, mujoco.mjtObj.mjOBJ_CAMERA, cid)
                    if nm:
                        model_cams.append(nm)
            except Exception:
                pass
        for key, cand_list in candidates.items():
            chosen = cand_list[0]
            for c in cand_list:
                if c in model_cams:
                    chosen = c
                    break
            else:
                # 某些封装 render_camera 接受逻辑名 "front"/"side"/"overview"
                try:
                    test_img = env.render_camera(key, width=64, height=48)
                    if isinstance(test_img, np.ndarray) and test_img.size > 0:
                        chosen = key
                except Exception:
                    if model_cams:
                        chosen = model_cams[0]
            self._sim_cam_names[key] = chosen

    def _sim_owner_loop(self) -> None:
        env: Any = None
        try:
            env = self._create_sim_env()
            env.reset(bottle_xy=None, bottle_mass_kg=self._bottle_mass_kg)
            self._resolve_sim_cam_names(env)
            # 尝试采用环境自身定义的舒适 -X 侧向起步位
            init_obs = self._safe_get_obs(env, render_cameras=False)
            arm_init = self._extract_arm_deg(env, init_obs)
            if arm_init is not None:
                with self._state_lock:
                    self._arm_deg = list(arm_init)
                    self._target_arm_deg = list(arm_init)
            hand_init = self._extract_hand_pos(env, init_obs)
            if hand_init is not None:
                with self._state_lock:
                    self._hand_pos = list(hand_init)
                    self._hand_target_pos = list(hand_init)
            self._sync_telemetry_and_frames(env, sim_fps=15.0)
            self._ready_evt.set()
        except Exception as exc:
            self._init_error = str(exc)
            self._ready_evt.set()
            return

        fps_cnt = 0
        t_fps = time.monotonic()
        sim_fps = 15.0
        last_rec_ts = 0.0
        rec_interval = 1.0 / float(self.recorder.fps)

        try:
            while not self._stop_evt.is_set():
                t_loop = time.monotonic()

                # 1. 处理外部线程投递到 MuJoCo 线程的同步指令
                while True:
                    try:
                        fn, done_evt, box = self._cmd_queue.get_nowait()
                    except queue.Empty:
                        break
                    try:
                        box["result"] = fn(env)
                    except Exception as exc:
                        box["error"] = str(exc)
                    finally:
                        done_evt.set()

                # 2. 若触发 E-STOP，立刻中断生成器并冻结臂手目标与发力
                if self._estop_evt.is_set():
                    if self._active_motion_gen is not None:
                        self._active_motion_gen = None
                        self._active_motion_name = ""
                    if self._mode == "SIM":
                        obs_now = self._safe_get_obs(env, render_cameras=False)
                        q_now = self._extract_arm_deg(env, obs_now) or list(self._arm_deg)
                        h_now = self._extract_hand_pos(env, obs_now) or list(self._hand_pos)
                        try:
                            env.set_arm_and_hand(
                                q_now,
                                h_now,
                                hand_force_ma_6=list(_SIM_OPEN_FORCE_MA),
                                n_substeps=0,
                                render_cameras=False,
                            )
                        except Exception:
                            pass
                        with self._state_lock:
                            self._target_arm_deg = list(q_now)
                            self._hand_force_cmd_ma = [0, 0, 0, 0, 0, 0]
                            self._task_stage = "ESTOP"

                # 3. 处理非急停取消动作请求
                if self._cancel_motion_evt.is_set():
                    self._cancel_motion_evt.clear()
                    if self._active_motion_gen is not None:
                        self._active_motion_gen = None
                        self._active_motion_name = ""
                        if not self._estop_evt.is_set():
                            self._set_stage("IDLE", 0.0)
                        self._push_log("已取消当前自动抓瓶/策略任务", level="warn")

                # 4. 推进当前活动状态机单步
                step_wait = 0.045
                if self._active_motion_gen is not None and not self._estop_evt.is_set():
                    try:
                        yielded = next(self._active_motion_gen)
                        if isinstance(yielded, (int, float)) and yielded >= 0:
                            step_wait = float(yielded)
                    except StopIteration:
                        self._active_motion_gen = None
                        self._active_motion_name = ""
                    except Exception as exc:
                        self._active_motion_gen = None
                        self._active_motion_name = ""
                        if not self._estop_evt.is_set():
                            self._set_stage("IDLE", 0.0)
                        self._push_log(f"自动任务执行中断: {exc}", level="error")
                else:
                    # SIM 空闲时维持温和物理步进（支撑发力夹持时的接触力响应）
                    if self._mode == "SIM" and not self._estop_evt.is_set():
                        with self._state_lock:
                            tgt_a = list(self._target_arm_deg)
                            tgt_h = list(self._hand_target_pos)
                            frc_h = list(self._hand_force_cmd_ma)
                        has_force = any(v > 0 for v in frc_h)
                        try:
                            if has_force:
                                env.step_action(
                                    tgt_a + [float(v) for v in tgt_h],
                                    hand_force_ma_6=frc_h,
                                    render_cameras=False,
                                )
                            elif hasattr(env, "model") and hasattr(env, "data"):
                                import mujoco
                                for _ in range(3):
                                    mujoco.mj_step(env.model, env.data)
                        except Exception:
                            pass

                # 5. 刷新三路画面与完整遥测
                fps_cnt += 1
                now = time.monotonic()
                if now - t_fps >= 1.0:
                    sim_fps = round(fps_cnt / (now - t_fps), 1)
                    fps_cnt = 0
                    t_fps = now
                self._sync_telemetry_and_frames(env, sim_fps=sim_fps)

                # 6. 15 Hz LeRobot 12D 录制采样
                if self.recorder.is_recording() and (now - last_rec_ts >= rec_interval - 0.005):
                    last_rec_ts = now
                    with self._frame_lock:
                        f_front = self._raw_front_rgb.copy()
                        f_side = self._raw_side_rgb.copy()
                    with self._state_lock:
                        st12 = list(self._arm_deg) + [float(v) for v in self._hand_pos]
                        act12 = list(self._target_arm_deg) + [float(v) for v in self._hand_target_pos]
                    self.recorder.add_sample(f_front, f_side, st12, act12)

                elapsed = time.monotonic() - t_loop
                rem = step_wait - elapsed
                if rem > 0.002:
                    time.sleep(min(rem, 0.05))
        finally:
            if env is not None:
                try:
                    env.close()
                except Exception:
                    pass

    def _run_on_sim_thread(self, fn: Callable[[Any], Any], timeout: float = 12.0) -> Any:
        done = threading.Event()
        box: Dict[str, Any] = {}
        self._cmd_queue.put((fn, done, box))
        if not done.wait(timeout=timeout):
            raise TimeoutError("仿真工作线程响应超时")
        if "error" in box:
            raise RuntimeError(box["error"])
        return box.get("result")

    # ------------------------------------------------------------------
    # 环境观测容错解析与画面渲染叠加
    # ------------------------------------------------------------------
    @staticmethod
    def _safe_get_obs(env: Any, render_cameras: bool = False) -> Dict[str, Any]:
        try:
            obs = env.get_obs(render_cameras=render_cameras)
            return obs if isinstance(obs, dict) else {}
        except TypeError:
            try:
                obs = env.get_obs()
                return obs if isinstance(obs, dict) else {}
            except Exception:
                return {}
        except Exception:
            return {}

    @staticmethod
    def _extract_arm_deg(env: Any, obs: Dict[str, Any]) -> Optional[List[float]]:
        for k in ("arm_deg", "arm_qpos_deg", "joints_deg"):
            v = obs.get(k)
            if v is not None and len(v) >= 6:
                return [round(float(x), 2) for x in v[:6]]
        st = obs.get("state")
        if st is not None and len(st) >= 6:
            return [round(float(x), 2) for x in st[:6]]
        if hasattr(env, "get_arm_qpos_deg"):
            try:
                return [round(float(x), 2) for x in env.get_arm_qpos_deg()[:6]]
            except Exception:
                pass
        return None

    @staticmethod
    def _extract_hand_pos(env: Any, obs: Dict[str, Any]) -> Optional[List[int]]:
        for k in ("hand_pos", "hand_pos_6", "revo2_pos"):
            v = obs.get(k)
            if v is not None and len(v) >= 6:
                return [int(round(float(x))) for x in v[:6]]
        st = obs.get("state")
        if st is not None and len(st) >= 12:
            vals = [float(x) for x in st[6:12]]
            # 若环境状态归一化在 0..1.5 区间，映射到 0..1000
            if max(abs(x) for x in vals) <= 2.0:
                return [int(round(max(0.0, min(1.0, x)) * 1000.0)) for x in vals]
            return [int(round(x)) for x in vals]
        return None

    def _draw_overlay_markers(self, rgb: np.ndarray, cam_key: str) -> np.ndarray:
        """在不污染原始采集帧的前提下，叠加检测框、点击准星与标定采样点。"""
        out = rgb.copy()
        h, w = out.shape[:2]
        with self._state_lock:
            click = self._manual_clicks.get(cam_key)
            det = self._last_det_front if cam_key == "front" else self._last_det_side
            samples = list(self._calib_samples)

        # 1. 自动视觉检测叠加（若 locator 提供 draw_detection_overlay）
        if det is not None and _locator_mod is not None and hasattr(_locator_mod, "draw_detection_overlay"):
            try:
                sig = inspect.signature(_locator_mod.draw_detection_overlay)
                if len(sig.parameters) >= 2:
                    drawn = _locator_mod.draw_detection_overlay(out, det)
                    if isinstance(drawn, np.ndarray) and drawn.shape[:2] == out.shape[:2]:
                        out = drawn
            except Exception:
                pass

        # 2. 标定历史采样点标记 (青蓝色编号圆点)
        uv_field = "uv1_px" if cam_key == "front" else "uv2_px"
        for idx, smp in enumerate(samples):
            uv = smp.get(uv_field)
            if uv and len(uv) >= 2:
                px, py = int(round(uv[0])), int(round(uv[1]))
                if 0 <= px < w and 0 <= py < h:
                    cv2.circle(out, (px, py), 5, (56, 189, 248), -1)
                    cv2.putText(out, f"P{idx+1}", (px + 6, py - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (56, 189, 248), 1)

        # 3. 手动点击十字准星（琥珀/翠绿高对比标线）
        if click is not None:
            px = int(round(click["u_norm"] * w))
            py = int(round(click["v_norm"] * h))
            px = max(0, min(w - 1, px))
            py = max(0, min(h - 1, py))
            color = (16, 185, 129)  # Emerald RGB
            cv2.drawMarker(out, (px, py), color, markerType=cv2.MARKER_CROSS, markerSize=22, thickness=2)
            cv2.circle(out, (px, py), 10, color, 1)
            cv2.putText(
                out,
                f"({px},{py})",
                (min(w - 82, px + 12), max(16, py - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                color,
                1,
            )
        return out

    def _render_sim_cam_safe(self, env: Any, cam_key: str) -> np.ndarray:
        cname = self._sim_cam_names.get(cam_key, cam_key)
        try:
            img = env.render_camera(cname, width=self.stream_width, height=self.stream_height)
            if isinstance(img, np.ndarray) and img.ndim == 3 and img.size > 0:
                return np.ascontiguousarray(img, dtype=np.uint8)
        except Exception:
            pass
        return _make_placeholder_frame(f"SIM {cam_key.upper()}", f"Camera '{cname}' unavailable", self.stream_width, self.stream_height)

    def _sync_telemetry_and_frames(self, env: Any, sim_fps: float) -> None:
        with self._state_lock:
            cam_src = self._camera_source
            mode = self._mode

        if cam_src == "REAL":
            rf0, rf1, fps0, fps1 = self._real_cams.get_frames()
            raw_front = rf0 if rf0 is not None else _make_placeholder_frame("CAM 1: Hardware Astra Pro", "Waiting for frames...", self.stream_width, self.stream_height)
            raw_side = rf1 if rf1 is not None else _make_placeholder_frame("CAM 2: Hardware Astra Pro", "Waiting for frames...", self.stream_width, self.stream_height)
            raw_overview = self._render_sim_cam_safe(env, "overview")
            out_fps_f, out_fps_s = fps0, fps1
        else:
            raw_front = self._render_sim_cam_safe(env, "front")
            raw_side = self._render_sim_cam_safe(env, "side")
            raw_overview = self._render_sim_cam_safe(env, "overview")
            out_fps_f, out_fps_s = sim_fps, sim_fps

        disp_front = self._draw_overlay_markers(raw_front, "front")
        disp_side = self._draw_overlay_markers(raw_side, "side")

        jpg_f = _encode_jpeg(disp_front)
        jpg_s = _encode_jpeg(disp_side)
        jpg_o = _encode_jpeg(raw_overview)

        with self._frame_lock:
            self._raw_front_rgb = raw_front
            self._raw_side_rgb = raw_side
            if jpg_f:
                self._front_jpeg = jpg_f
            if jpg_s:
                self._side_jpeg = jpg_s
            if jpg_o:
                self._overview_jpeg = jpg_o
            self._fps_front = out_fps_f
            self._fps_side = out_fps_s
            self._frame_seq += 1
            self._frame_cond.notify_all()

        # 更新机器人与水瓶遥测
        if mode == "SIM":
            obs = self._safe_get_obs(env, render_cameras=False)
            arm_q = self._extract_arm_deg(env, obs)
            hand_p = self._extract_hand_pos(env, obs)
            cforces = obs.get("contact_forces_n") or obs.get("finger_forces_n")
            cur_ma = obs.get("hand_currents_ma")
            b_lift = obs.get("bottle_lift_mm")
            b_tilt = obs.get("bottle_tilt_deg")
            b_knock = obs.get("bottle_knocked")
            b_true = obs.get("bottle_pos") or obs.get("bottle_xyz") or obs.get("bottle_xy")
            if b_true is None and hasattr(env, "bottle_xy"):
                b_true = getattr(env, "bottle_xy")

            with self._state_lock:
                if arm_q is not None:
                    self._arm_deg = arm_q
                if hand_p is not None:
                    self._hand_pos = hand_p
                if isinstance(cforces, dict):
                    self._contact_forces_n = [
                        round(float(cforces.get("thumb", 0.0)), 2),
                        round(float(cforces.get("palm", 0.0)), 2),
                        round(float(cforces.get("index", 0.0)), 2),
                        round(float(cforces.get("middle", 0.0)), 2),
                        round(float(cforces.get("ring", 0.0)), 2),
                        round(float(cforces.get("pinky", 0.0)), 2),
                    ]
                elif cforces is not None and len(cforces) >= 6:
                    self._contact_forces_n = [round(float(x), 2) for x in cforces[:6]]
                elif isinstance(cforces, (int, float)):
                    self._contact_forces_n = [round(float(cforces), 2)] + [0.0] * 5
                if cur_ma is not None and len(cur_ma) >= 6:
                    self._hand_currents_ma = [int(round(float(x))) for x in cur_ma[:6]]
                else:
                    # 根据指令电流 + 物理接触力合成逼真的仿真电机电流读数
                    self._hand_currents_ma = [
                        int(round(self._hand_force_cmd_ma[i] + min(180.0, self._contact_forces_n[i] * 35.0)))
                        for i in range(6)
                    ]
                if b_lift is not None:
                    self._bottle_lift_mm = round(float(b_lift), 1)
                if b_tilt is not None:
                    self._bottle_tilt_deg = round(float(b_tilt), 1)
                if b_knock is not None:
                    self._bottle_knocked = bool(b_knock)
                if b_true is not None and len(b_true) >= 2:
                    self._bottle_true_xy_m = [round(float(b_true[0]), 4), round(float(b_true[1]), 4)]
        else:
            # REAL 模式：非阻塞节流轮询 RM65 关节与 Revo 2 RS485 位置/电流
            now_p = time.monotonic()
            if self._real_arm is not None and (now_p - self._last_real_poll_ts >= REAL_POLL_INTERVAL_S):
                self._last_real_poll_ts = now_p
                try:
                    q_real = self._real_arm.try_get_joints_deg()
                    if q_real is not None:
                        self._real_poll_fail_cnt = 0
                        with self._state_lock:
                            self._arm_deg = [round(float(v), 2) for v in q_real[:6]]
                        # 同步镜像到数字孪生以提供 3D Overview 实时视图
                        try:
                            env.set_arm_and_hand(self._arm_deg, self._hand_pos, hand_force_ma_6=[0] * 6)
                        except Exception:
                            pass
                except Exception as exc:
                    self._real_poll_fail_cnt += 1
                    if self._real_poll_fail_cnt == 5:
                        self._push_log(f"真机 RM65 状态轮询连续失败 5 次: {exc}", level="warn")

            if (
                self._real_arm is not None
                and self._revo2_hook.device_id is not None
                and (now_p - self._last_revo2_poll_ts >= REVO2_POLL_INTERVAL_S)
            ):
                self._last_revo2_poll_ts = now_p
                try:
                    rtel = self._real_arm.try_read_revo2_telemetry(device=int(self._revo2_hook.device_id))
                    if rtel is not None:
                        self._revo2_hook.update_from_rm65_telemetry(rtel)
                        with self._state_lock:
                            if len(rtel.get("positions", [])) >= 6:
                                self._hand_pos = [int(v) for v in rtel["positions"][:6]]
                            if len(rtel.get("currents_ma", [])) >= 6:
                                self._hand_currents_ma = [int(v) for v in rtel["currents_ma"][:6]]
                except Exception:
                    pass

    # ------------------------------------------------------------------
    # 1. 模式切换与全局急停
    # ------------------------------------------------------------------
    def switch_mode(
        self,
        mode: str,
        confirm: str = "",
        ip: str = DEFAULT_RM65_IP,
        port: int = DEFAULT_RM65_PORT,
        cam_indices: Optional[List[int]] = None,
        readonly: bool = False,
    ) -> Dict[str, Any]:
        target = str(mode).upper().strip()
        if target not in ("SIM", "REAL"):
            return {"ok": False, "error": f"不支持的运行模式: {mode}"}

        if target == "SIM":
            self._cancel_motion_evt.set()
            self._cancel_thermal_timer()
            if self._real_arm is not None:
                try:
                    self._zero_real_revo2_currents_best_effort()
                    self._real_arm.close()
                except Exception:
                    pass
                self._real_arm = None
            self._revo2_hook.disconnect()
            self._real_cams.stop()
            with self._state_lock:
                self._mode = "SIM"
                self._readonly = False
                self._camera_source = "SIM"
                self._hand_force_cmd_ma = [0, 0, 0, 0, 0, 0]
                self._active_force_preset = "release"
                if self._speed_cap_deg_s <= REAL_MAX_SPEED_DEG_S:
                    self._speed_cap_deg_s = 36.0
            self._push_log("已安全切换回 SIM 数字孪生仿真模式", level="info")
            return {"ok": True, "mode": "SIM", "readonly": False}

        # REAL 模式强确认
        if str(confirm).strip() != "YES":
            return {"ok": False, "error": "安全拦截：切换至 REAL 真机模式必须明确确认 confirm == 'YES'！"}

        rm_ip = (ip or self._rm65_ip or DEFAULT_RM65_IP).strip()
        rm_port = int(port or DEFAULT_RM65_PORT)
        indices = (
            [int(cam_indices[0]), int(cam_indices[1])]
            if (cam_indices and len(cam_indices) >= 2)
            else list(self._cam_indices)
        )

        drv = RealRM65Driver(ip=rm_ip, port=rm_port, timeout=2.0)
        try:
            drv.connect()
            q_real = drv.get_joints_deg()
        except Exception as exc:
            drv.close()
            err = f"连接真机 RM65 ({rm_ip}:{rm_port}) 失败，已保持在安全 SIM 模式: {exc}"
            self._push_log(err, level="error")
            return {"ok": False, "error": err, "mode": "SIM"}

        self._cancel_motion_evt.set()
        self._estop_evt.clear()
        self._cancel_thermal_timer()
        self._real_arm = drv
        self._last_real_poll_ts = 0.0
        self._last_revo2_poll_ts = 0.0
        self._real_poll_fail_cnt = 0

        # 只读探测 RM65 末端 RS485 port=1 上的 Revo 2
        revo2_msg = "未探测到末端 Revo 2 (ID=126/127)"
        try:
            dev_id = drv.probe_revo2_device()
            if dev_id is not None:
                rtel = drv.read_revo2_telemetry(device=dev_id)
                self._revo2_hook.update_from_rm65_telemetry(rtel)
                if rtel is not None:
                    self._revo2_hook.set_baseline_currents(rtel["currents_ma"])
                    with self._state_lock:
                        self._hand_pos = list(rtel["positions"][:6])
                        self._hand_target_pos = list(rtel["positions"][:6])
                        self._hand_currents_ma = list(rtel["currents_ma"][:6])
                    revo2_msg = f"Revo 2 {rtel['hand_side']} (ID={dev_id}) 在线"
            else:
                self._revo2_hook.disconnect()
        except Exception as exc:
            self._revo2_hook.disconnect()
            revo2_msg = f"Revo 2 探测异常: {exc}"

        cam_ok, cam_msg = self._real_cams.start(
            indices, exposure_lock=self._exposure_lock, exposure_val=self._exposure_val
        )
        with self._state_lock:
            self._mode = "REAL"
            self._readonly = bool(readonly)
            self._rm65_ip = rm_ip
            self._rm65_port = rm_port
            self._cam_indices = indices
            self._camera_source = "REAL" if cam_ok else self._camera_source
            self._arm_deg = [round(float(v), 2) for v in q_real[:6]]
            self._target_arm_deg = [round(float(v), 2) for v in q_real[:6]]
            self._hand_force_cmd_ma = [0, 0, 0, 0, 0, 0]
            self._speed_cap_deg_s = min(self._speed_cap_deg_s, REAL_MAX_SPEED_DEG_S)
            self._task_stage = "IDLE"

        ro_tag = " [只读监测模式]" if readonly else f" [限速 <= {REAL_MAX_SPEED_DEG_S:.0f}°/s]"
        self._push_log(f"已连接真机 RM65 ({rm_ip}:{rm_port}){ro_tag} | {revo2_msg} | {cam_msg}", level="warn")
        return {
            "ok": True,
            "mode": "REAL",
            "readonly": bool(readonly),
            "rm65_ip": rm_ip,
            "revo2_note": revo2_msg,
            "camera_note": cam_msg,
            "arm_deg": [round(float(v), 2) for v in q_real[:6]],
        }

    def emergency_stop(self) -> Dict[str, Any]:
        self._estop_evt.set()
        self._cancel_motion_evt.set()
        self._cancel_thermal_timer()

        # 急停同步停止录制
        if self.recorder.is_recording():
            try:
                self.recorder.stop(save=False)
            except Exception:
                pass

        real_msg = ""
        if self._mode == "REAL" and self._real_arm is not None:
            _, real_msg = self._real_arm.emergency_stop()
            self._zero_real_revo2_currents_best_effort()

        with self._state_lock:
            self._hand_force_cmd_ma = [0, 0, 0, 0, 0, 0]
            self._active_force_preset = "release"
            self._task_stage = "ESTOP"
            self._stage_index = 0
            self._stage_progress = 0.0

        msg = f"全局急停 E-STOP 已触发！已同步归零 Revo 2 全部 6 路发力电流。{real_msg}".strip()
        self._push_log(msg, level="error")
        return {"ok": True, "estop": True, "task_stage": "ESTOP", "message": msg}

    def clear_estop(self) -> Dict[str, Any]:
        self._estop_evt.clear()
        self._cancel_motion_evt.clear()
        self._set_stage("IDLE", 0.0)
        self._push_log("已手动解除 E-STOP 急停锁定，系统恢复待命 (IDLE)", level="info")
        return {"ok": True, "estop": False, "task_stage": "IDLE"}

    def cancel_motion(self) -> Dict[str, Any]:
        self._cancel_motion_evt.set()
        return {"ok": True, "message": "已发送动作取消信号"}

    # ------------------------------------------------------------------
    # 2. RM65 遥操作 (关节 / 笛卡尔点动 / 起步位 / SIM 重置水瓶)
    # ------------------------------------------------------------------
    def set_speed_cap(self, speed_deg_s: float) -> Dict[str, Any]:
        with self._state_lock:
            hard_max = REAL_MAX_SPEED_DEG_S if self._mode == "REAL" else SIM_MAX_SPEED_DEG_S
            val = round(max(2.0, min(hard_max, float(speed_deg_s))), 1)
            self._speed_cap_deg_s = val
        return {"ok": True, "speed_cap_deg_s": val}

    def _compute_flange_pose(self, joints_6: List[float]) -> Optional[List[float]]:
        try:
            solver = self._ensure_ik_solver()
            return solver.fk(joints_6)
        except Exception:
            return None

    def set_joints_deg(self, joints_6: List[float], speed_deg_s: Optional[float] = None) -> Dict[str, Any]:
        blocked = self._check_writable("关节移动")
        if blocked:
            return blocked
        if not isinstance(joints_6, (list, tuple)) or len(joints_6) < 6:
            return {"ok": False, "error": "joints_6 必须包含 6 个关节角度 (deg)"}

        clamped: List[float] = []
        for i in range(6):
            lo, hi = RM65_SOFT_LIMITS_DEG[i]
            clamped.append(round(max(lo, min(hi, float(joints_6[i]))), 2))

        # 法兰 Z >= 50 mm 硬安全围栏
        fp = self._compute_flange_pose(clamped)
        if fp is not None and fp[2] < REAL_MIN_FLANGE_Z_M:
            err = (
                f"50 mm 法兰安全围栏拦截：目标关节法兰高度 Z={fp[2]*1000:.1f} mm "
                f"< 安全下限 {REAL_MIN_FLANGE_Z_M*1000:.0f} mm，已拒绝下发！"
            )
            self._push_log(err, level="error")
            return {"ok": False, "error": err}

        spd = self._effective_speed_deg_s(speed_deg_s)

        if self._mode == "REAL":
            if self._real_arm is None:
                return {"ok": False, "error": "真机 RM65 未连接"}
            try:
                self._real_arm.movej_safe(clamped, max_speed_deg_s=spd)
                q_real = self._real_arm.get_joints_deg()
            except Exception as exc:
                return {"ok": False, "error": f"真机 RM65 movej 失败: {exc}"}
            with self._state_lock:
                self._arm_deg = [round(v, 2) for v in q_real[:6]]
                self._target_arm_deg = list(clamped)
            return {"ok": True, "arm_deg": list(self._arm_deg), "speed_deg_s": spd}

        def _do_sim_joints(env: Any):
            self._active_motion_gen = None
            self._active_motion_name = ""
            obs0 = self._safe_get_obs(env, render_cameras=False)
            q0 = self._extract_arm_deg(env, obs0) or list(self._arm_deg)
            with self._state_lock:
                h_tgt = list(self._hand_target_pos)
                f_cmd = list(self._hand_force_cmd_ma)
            max_diff = max(abs(clamped[i] - q0[i]) for i in range(6))
            n_steps = max(2, min(14, int(math.ceil(max_diff / max(2.5, spd * 0.14)))))
            for k in range(1, n_steps + 1):
                u = k / float(n_steps)
                q_mid = [q0[i] + u * (clamped[i] - q0[i]) for i in range(6)]
                env.step_action(
                    q_mid + [float(v) for v in h_tgt],
                    hand_force_ma_6=f_cmd if any(f_cmd) else list(_SIM_OPEN_FORCE_MA),
                    render_cameras=False,
                )
            with self._state_lock:
                self._target_arm_deg = list(clamped)
            obs1 = self._safe_get_obs(env, render_cameras=False)
            return self._extract_arm_deg(env, obs1) or list(clamped)

        q_after = self._run_on_sim_thread(_do_sim_joints)
        with self._state_lock:
            self._arm_deg = list(q_after)
        return {"ok": True, "arm_deg": q_after, "target_arm_deg": clamped, "speed_deg_s": spd}

    def jog_cartesian(
        self,
        dx_mm: float = 0.0,
        dy_mm: float = 0.0,
        dz_mm: float = 0.0,
        dyaw_deg: float = 0.0,
        speed_deg_s: Optional[float] = None,
    ) -> Dict[str, Any]:
        blocked = self._check_writable("笛卡尔点动")
        if blocked:
            return blocked

        dx_m = float(dx_mm) / 1000.0
        dy_m = float(dy_mm) / 1000.0
        dz_m = float(dz_mm) / 1000.0
        dyaw_rad = math.radians(float(dyaw_deg))

        solver = self._ensure_ik_solver()
        with self._state_lock:
            q_cur = list(self._arm_deg)
        if self._mode == "REAL" and self._real_arm is not None:
            try:
                q_cur = self._real_arm.get_joints_deg()
            except Exception as exc:
                return {"ok": False, "error": f"读取真机关节失败: {exc}"}

        pose = solver.fk(q_cur)
        rot_cur = _euler_xyz_to_rotmat(pose[3], pose[4], pose[5])
        rot_new = _rot_z(dyaw_rad) @ rot_cur
        flange_new = [pose[0] + dx_m, pose[1] + dy_m, pose[2] + dz_m]

        if flange_new[2] < REAL_MIN_FLANGE_Z_M:
            err = (
                f"50 mm 法兰安全围栏拦截：点动目标高度 Z={flange_new[2]*1000:.1f} mm "
                f"< {REAL_MIN_FLANGE_Z_M*1000:.0f} mm，已阻止下降！"
            )
            self._push_log(err, level="error")
            return {"ok": False, "error": err}

        rx, ry, rz = _rotmat_to_euler_xyz(rot_new)
        target_pose = [flange_new[0], flange_new[1], flange_new[2], rx, ry, rz]
        ok, q_sol, reason = solver.ik(
            q_cur,
            target_pose,
            max_jump_override=(20.0 if self._mode == "REAL" else 35.0),
        )
        if not ok or q_sol is None:
            msg = f"IK 点动保护拦截: {reason}"
            self._push_log(msg, level="warn")
            return {"ok": False, "error": msg}

        return self.set_joints_deg(q_sol, speed_deg_s=speed_deg_s)

    def go_start_pose(self) -> Dict[str, Any]:
        blocked = self._check_writable("返回侧向抓瓶预备位")
        if blocked:
            return blocked

        # 先确保卸载夹持发力，再将大拇指大关节掰至最大位 ch1=900
        self.release_hand_force()
        start_deg = list(DEFAULT_SIDE_GRASP_START_DEG)

        if self._mode == "SIM":
            def _sim_go_start(env: Any):
                self._active_motion_gen = None
                self._active_motion_name = ""
                for attr in ("START_ARM_DEG", "start_arm_deg", "default_arm_deg"):
                    val = getattr(env, attr, None)
                    if val is not None and len(val) >= 6:
                        start_deg[:] = [float(x) for x in val[:6]]
                        break
                env.set_arm_and_hand(
                    start_deg,
                    list(REVO2_THUMB_AUX_MAX_POS),
                    hand_force_ma_6=list(_SIM_OPEN_FORCE_MA),
                    render_cameras=False,
                )
                obs = self._safe_get_obs(env, render_cameras=False)
                return self._extract_arm_deg(env, obs) or start_deg

            q_after = self._run_on_sim_thread(_sim_go_start)
            with self._state_lock:
                self._arm_deg = list(q_after)
                self._target_arm_deg = list(q_after)
                self._hand_pos = list(REVO2_THUMB_AUX_MAX_POS)
                self._hand_target_pos = list(REVO2_THUMB_AUX_MAX_POS)
                self._task_stage = "IDLE"
            self._push_log("已回退至 -X 侧向抓瓶舒适预备位，且 Revo 2 大拇指大关节就绪 (ch1=900)", level="success")
            return {"ok": True, "arm_deg": q_after, "hand_pos": list(REVO2_THUMB_AUX_MAX_POS)}

        # REAL 模式
        res_arm = self.set_joints_deg(start_deg)
        if not res_arm.get("ok"):
            return res_arm
        res_hand = self.set_thumb_aux_max()
        self._push_log("真机已限速回到侧向抓瓶预备位，并下发大拇指大关节最大位 (ch1=900)", level="success")
        return {"ok": True, "arm_deg": res_arm.get("arm_deg"), "hand": res_hand}

    def reset_sim_bottle(
        self,
        bottle_xy: Optional[List[float]] = None,
        bottle_mass_kg: float = 0.38,
    ) -> Dict[str, Any]:
        if self._mode != "SIM":
            return {"ok": False, "error": "重置/随机水瓶质量与位置仅在 SIM 仿真模式可用"}

        mass = max(0.03, min(1.2, float(bottle_mass_kg)))
        bxy_arg = (float(bottle_xy[0]), float(bottle_xy[1])) if (bottle_xy and len(bottle_xy) >= 2) else None
        self._estop_evt.clear()
        self._cancel_thermal_timer()

        def _do_reset(env: Any):
            self._active_motion_gen = None
            self._active_motion_name = ""
            env.reset(bottle_xy=bxy_arg, bottle_mass_kg=mass)
            obs = self._safe_get_obs(env, render_cameras=False)
            q_now = self._extract_arm_deg(env, obs) or list(DEFAULT_SIDE_GRASP_START_DEG)
            h_now = self._extract_hand_pos(env, obs) or list(REVO2_THUMB_AUX_MAX_POS)
            b_pos = obs.get("bottle_pos") or obs.get("bottle_xyz") or getattr(env, "bottle_xy", None)
            return q_now, h_now, b_pos

        q_now, h_now, b_pos = self._run_on_sim_thread(_do_reset)
        with self._state_lock:
            self._arm_deg = list(q_now)
            self._target_arm_deg = list(q_now)
            self._hand_pos = list(h_now)
            self._hand_target_pos = list(h_now)
            self._hand_force_cmd_ma = [0, 0, 0, 0, 0, 0]
            self._active_force_preset = "release"
            self._bottle_mass_kg = round(mass, 3)
            self._bottle_lift_mm = 0.0
            self._bottle_tilt_deg = 0.0
            self._bottle_knocked = False
            self._manual_clicks = {"front": None, "side": None}
            self._last_det_front = None
            self._last_det_side = None
            self._task_stage = "IDLE"
            if b_pos is not None and len(b_pos) >= 2:
                self._bottle_true_xy_m = [round(float(b_pos[0]), 4), round(float(b_pos[1]), 4)]
        b_str = (
            f"({self._bottle_true_xy_m[0]*1000:.0f}, {self._bottle_true_xy_m[1]*1000:+.0f}) mm"
            if self._bottle_true_xy_m
            else "随机位"
        )
        self._push_log(f"SIM 水瓶已重置：位置 {b_str}，质量 {mass*1000:.0f} g", level="info")
        return {
            "ok": True,
            "bottle_xy_m": self._bottle_true_xy_m,
            "bottle_mass_kg": self._bottle_mass_kg,
            "arm_deg": q_now,
        }

    # ------------------------------------------------------------------
    # 3. BrainCo Revo 2 左手位置 (1052..1054) 与发力电流 (1060..1061) 控制
    # ------------------------------------------------------------------
    def set_thumb_aux_max(self) -> Dict[str, Any]:
        blocked = self._check_writable("大拇指大关节预备位")
        if blocked:
            return blocked
        self.release_hand_force()
        res = self.set_hand_positions(list(REVO2_THUMB_AUX_MAX_POS), time_ms=650)
        if res.get("ok"):
            self._push_log(
                "已执行大拇指大关节最大位 (ch1=900, ch0=60, ch2..5=60)，C 型开口就绪 (~105.1mm 指腹 / 128.7mm 指尖)",
                level="success",
            )
        return res

    def set_hand_single_finger(self, finger_idx: int, pos: int, time_ms: int = 400) -> Dict[str, Any]:
        blocked = self._check_writable("Revo 2 单指位置控制")
        if blocked:
            return blocked

        idx = max(0, min(5, int(finger_idx)))
        p_clamped = max(55, min(950, int(pos)))
        t_clamped = max(300, min(2000, int(time_ms)))

        if self._mode == "REAL":
            if self._real_arm is None:
                return {"ok": False, "error": "真机 RM65 未连接"}
            dev_id = int(self._revo2_hook.device_id or REVO2_DEFAULT_DEVICE_ID)
            # 严格使用官方 1052..1054 (num=3, 6 bytes) 单指控制，绝不写 1010..1021
            ok, resp = self._real_arm.set_revo2_single_finger(
                finger_idx=idx, position=p_clamped, time_ms=t_clamped, device=dev_id, port=1
            )
            if not ok:
                return {"ok": False, "error": f"Revo 2 单指写入失败 (1052..1054): {resp}"}
            with self._state_lock:
                self._hand_target_pos[idx] = p_clamped
                self._hand_force_cmd_ma[idx] = 0
            return {"ok": True, "finger_idx": idx, "pos": p_clamped, "time_ms": t_clamped}

        with self._state_lock:
            tgt_h = list(self._hand_target_pos)
            tgt_h[idx] = p_clamped
            self._hand_target_pos = tgt_h
            self._hand_force_cmd_ma[idx] = 0
            if not any(self._hand_force_cmd_ma):
                self._cancel_thermal_timer()
            tgt_a = list(self._arm_deg)
            f_cmd = list(self._hand_force_cmd_ma)

        def _sim_single(env: Any):
            frc_use = f_cmd if any(f_cmd) else list(_SIM_OPEN_FORCE_MA)
            env.set_arm_and_hand(tgt_a, tgt_h, hand_force_ma_6=frc_use, render_cameras=False)
            for _ in range(3):
                env.step_action(tgt_a + [float(v) for v in tgt_h], hand_force_ma_6=frc_use, render_cameras=False)
            return self._extract_hand_pos(env, self._safe_get_obs(env, render_cameras=False)) or tgt_h

        h_after = self._run_on_sim_thread(_sim_single)
        with self._state_lock:
            self._hand_pos = list(h_after)
        return {"ok": True, "finger_idx": idx, "pos": p_clamped, "hand_pos": h_after}

    def set_hand_positions(self, positions_6: List[int], time_ms: int = 600) -> Dict[str, Any]:
        blocked = self._check_writable("Revo 2 六通道位置控制")
        if blocked:
            return blocked
        if len(positions_6) < 6:
            return {"ok": False, "error": "positions_6 必须包含 6 通道位置 (55..950)"}

        pos_clamped = [max(55, min(950, int(round(float(v))))) for v in positions_6[:6]]
        t_clamped = max(300, min(2000, int(time_ms)))

        if self._mode == "REAL":
            if self._real_arm is None:
                return {"ok": False, "error": "真机 RM65 未连接"}
            dev_id = int(self._revo2_hook.device_id or REVO2_DEFAULT_DEVICE_ID)
            for idx in range(6):
                if idx > 0:
                    time.sleep(0.025)
                ok, resp = self._real_arm.set_revo2_single_finger(
                    finger_idx=idx, position=pos_clamped[idx], time_ms=t_clamped, device=dev_id, port=1
                )
                if not ok:
                    return {"ok": False, "error": f"Revo 2 ch{idx} 位置写入失败: {resp}"}
            with self._state_lock:
                self._hand_target_pos = list(pos_clamped)
                self._hand_force_cmd_ma = [0, 0, 0, 0, 0, 0]
                self._active_force_preset = "release"
            self._cancel_thermal_timer()
            return {"ok": True, "hand_pos": pos_clamped, "time_ms": t_clamped}

        with self._state_lock:
            self._hand_target_pos = list(pos_clamped)
            self._hand_force_cmd_ma = [0, 0, 0, 0, 0, 0]
            self._active_force_preset = "release"
            tgt_a = list(self._arm_deg)
        self._cancel_thermal_timer()

        def _sim_pos(env: Any):
            env.set_arm_and_hand(tgt_a, pos_clamped, hand_force_ma_6=list(_SIM_OPEN_FORCE_MA), render_cameras=False)
            for _ in range(4):
                env.step_action(
                    tgt_a + [float(v) for v in pos_clamped],
                    hand_force_ma_6=list(_SIM_OPEN_FORCE_MA),
                    render_cameras=False,
                )
            return self._extract_hand_pos(env, self._safe_get_obs(env, render_cameras=False)) or pos_clamped

        h_after = self._run_on_sim_thread(_sim_pos)
        with self._state_lock:
            self._hand_pos = list(h_after)
        return {"ok": True, "hand_pos": h_after}

    def set_hand_force_currents(self, currents_ma_6: List[int], preset_tag: str = "custom") -> Dict[str, Any]:
        """下发 Revo 2 单指发力/电流控制 (1060..1061)，带 ch1<=480 / 其余<=650 硬限幅与 25s 过热看门狗。"""
        blocked = self._check_writable("Revo 2 发力电流控制")
        if blocked:
            return blocked

        try:
            clamped = _clamp_currents_ma(currents_ma_6)
        except ValueError as exc:
            return {"ok": False, "error": str(exc)}

        if all(c == 0 for c in clamped):
            return self.release_hand_force()

        if self._mode == "REAL":
            if self._real_arm is None:
                return {"ok": False, "error": "真机 RM65 未连接"}
            dev_id = int(self._revo2_hook.device_id or REVO2_DEFAULT_DEVICE_ID)
            for idx in range(6):
                if idx > 0:
                    time.sleep(0.025)
                ok, resp = self._real_arm.set_revo2_single_current(
                    finger_idx=idx, current_val=clamped[idx], device=dev_id, port=1
                )
                if not ok:
                    self._zero_real_revo2_currents_best_effort()
                    self._cancel_thermal_timer()
                    return {"ok": False, "error": f"Revo 2 ch{idx} 发力电流写入失败 (1060..1061): {resp}"}
            with self._state_lock:
                self._hand_force_cmd_ma = list(clamped)
                self._active_force_preset = preset_tag
            self._arm_thermal_watchdog()
            self._push_log(f"真机 Revo 2 已下发发力电流 (1060..1061): {clamped} mA（25s 过热看门狗启动）", level="warn")
            return {"ok": True, "hand_force_cmd_ma": clamped, "thermal_limit_s": THERMAL_WATCHDOG_S}

        # SIM 模式：动态闭合夹持力 + 模拟电流遥测 + 25s 看门狗
        with self._state_lock:
            self._hand_force_cmd_ma = list(clamped)
            self._active_force_preset = preset_tag
            tgt_a = list(self._arm_deg)
            # 若发力但手指仍完全张开，向合理包络位靠拢以便在物理引擎中建立稳定法向接触力
            tgt_h = list(self._hand_target_pos)
            for i in range(6):
                if clamped[i] > 0:
                    if i == 1:
                        tgt_h[1] = max(tgt_h[1], 880)
                    else:
                        boost = int(round(360 + (clamped[i] / 650.0) * 340))
                        tgt_h[i] = max(tgt_h[i], min(820, boost))
            self._hand_target_pos = list(tgt_h)

        def _sim_force(env: Any):
            env.set_arm_and_hand(tgt_a, tgt_h, hand_force_ma_6=clamped, render_cameras=False)
            for _ in range(6):
                env.step_action(tgt_a + [float(v) for v in tgt_h], hand_force_ma_6=clamped, render_cameras=False)
            return self._extract_hand_pos(env, self._safe_get_obs(env, render_cameras=False)) or tgt_h

        h_after = self._run_on_sim_thread(_sim_force)
        with self._state_lock:
            self._hand_pos = list(h_after)
        self._arm_thermal_watchdog()
        self._push_log(f"SIM Revo 2 已施加发力夹持指令: {clamped} mA（25s 过热保护计时开始）", level="info")
        return {"ok": True, "hand_force_cmd_ma": clamped, "hand_pos": h_after, "thermal_limit_s": THERMAL_WATCHDOG_S}

    def release_hand_force(self) -> Dict[str, Any]:
        """立即向全部 6 通道下发 0 mA 卸力并清除 25s 过热看门狗。"""
        self._cancel_thermal_timer()
        if self._mode == "REAL" and self._real_arm is not None:
            if not self._readonly:
                self._zero_real_revo2_currents_best_effort()
        elif self._mode == "SIM":
            with self._state_lock:
                tgt_a = list(self._arm_deg)
                tgt_h = list(self._hand_pos)
            try:
                def _sim_zero(env: Any):
                    env.set_arm_and_hand(
                        tgt_a,
                        tgt_h,
                        hand_force_ma_6=list(_SIM_OPEN_FORCE_MA),
                        n_substeps=0,
                        render_cameras=False,
                    )
                    return True
                self._run_on_sim_thread(_sim_zero, timeout=4.0)
            except Exception:
                pass

        with self._state_lock:
            self._hand_force_cmd_ma = [0, 0, 0, 0, 0, 0]
            self._active_force_preset = "release"
        self._push_log("Revo 2 全部 6 路发力电流已归零卸力 (0 mA)", level="info")
        return {"ok": True, "hand_force_cmd_ma": [0, 0, 0, 0, 0, 0]}

    def apply_bottle_wrap_preset(self, preset_name: str) -> Dict[str, Any]:
        key = str(preset_name).strip().lower()
        if key not in BOTTLE_WRAP_FORCE_PRESETS:
            return {
                "ok": False,
                "error": f"未知发力预设 '{preset_name}'，可选: {list(BOTTLE_WRAP_FORCE_PRESETS.keys())}",
            }
        preset = BOTTLE_WRAP_FORCE_PRESETS[key]
        if key == "release":
            self.release_hand_force()
            if self._check_writable("自然预备开度恢复") is None:
                self.set_hand_positions(list(REVO2_THUMB_AUX_MAX_POS), time_ms=650)
            self._push_log("已执行「立即卸力」：电流归零并恢复自然预备开度 (ch1=900)", level="success")
            return {
                "ok": True,
                "preset": "release",
                "hand_force_cmd_ma": [0, 0, 0, 0, 0, 0],
                "hand_pos": list(REVO2_THUMB_AUX_MAX_POS),
            }

        res = self.set_hand_force_currents(list(preset["currents_ma"]), preset_tag=key)
        if res.get("ok"):
            self._push_log(f"已应用水瓶发力预设 [{preset['label']}]: {preset['currents_ma']} mA", level="success")
            res["preset"] = key
            res["label"] = preset["label"]
        return res

    # ------------------------------------------------------------------
    # 4. 双 Astra Pro 视觉扫描、点击 3D 定位与眼在手外手眼标定
    # ------------------------------------------------------------------
    def scan_cameras(self) -> Dict[str, Any]:
        if _locator_mod is not None and hasattr(_locator_mod, "scan_available_cameras"):
            try:
                found = _locator_mod.scan_available_cameras(max_idx=6)
                with self._state_lock:
                    self._scanned_cameras = list(found) if isinstance(found, list) else []
                self._push_log(f"双相机扫描完成：发现 {len(self._scanned_cameras)} 路可用摄像头", level="info")
                return {"ok": True, "cameras": self._scanned_cameras}
            except Exception as exc:
                return {"ok": False, "error": f"摄像头扫描失败: {exc}"}

        # 轻量兜底 OpenCV 索引扫描
        found_list: List[Dict[str, Any]] = []
        for idx in range(6):
            cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
            if cap.isOpened():
                ok, frame = cap.read()
                if ok and frame is not None:
                    h, w = frame.shape[:2]
                    found_list.append({"index": idx, "width": int(w), "height": int(h), "status": "OK"})
            cap.release()
        with self._state_lock:
            self._scanned_cameras = found_list
        self._push_log(f"OpenCV 摄像头扫描完成：发现 {len(found_list)} 路可用设备", level="info")
        return {"ok": True, "cameras": found_list}

    def set_camera_config(
        self,
        indices: Optional[List[int]] = None,
        exposure_lock: Optional[bool] = None,
        exposure_val: Optional[float] = None,
        source: Optional[str] = None,
    ) -> Dict[str, Any]:
        with self._state_lock:
            cur_idx = list(self._cam_indices)
            cur_lock = self._exposure_lock
            cur_val = self._exposure_val
            cur_src = self._camera_source

        new_idx = [int(indices[0]), int(indices[1])] if (indices and len(indices) >= 2) else cur_idx
        new_lock = cur_lock if exposure_lock is None else bool(exposure_lock)
        new_val = cur_val if exposure_val is None else max(-11.0, min(-1.0, float(exposure_val)))
        new_src = cur_src if source is None else str(source).upper()
        if new_src not in ("SIM", "REAL"):
            return {"ok": False, "error": f"不支持的相机源: {new_src}"}

        if new_src == "REAL":
            if cur_src != "REAL" or new_idx != cur_idx:
                ok, msg = self._real_cams.start(new_idx, exposure_lock=new_lock, exposure_val=new_val)
                if not ok:
                    self._push_log(msg, level="error")
                    return {"ok": False, "error": msg}
                self._push_log(msg, level="info")
            else:
                self._real_cams.set_exposure(new_lock, new_val)
        else:
            if cur_src == "REAL":
                self._real_cams.stop()
                self._push_log("已切换回 MuJoCo 虚拟双 Astra Pro 相机源", level="info")

        with self._state_lock:
            self._cam_indices = new_idx
            self._exposure_lock = new_lock
            self._exposure_val = new_val
            self._camera_source = new_src

        return {
            "ok": True,
            "camera_source": new_src,
            "cam_indices": new_idx,
            "exposure_lock": new_lock,
            "exposure_val": new_val,
        }

    def _get_active_calibration(self) -> Optional[Dict[str, Any]]:
        if self._camera_source == "SIM":
            def _fetch_sim_calib(env: Any):
                w = self._raw_front_rgb.shape[1]
                h = self._raw_front_rgb.shape[0]
                c1 = env.get_camera_calibration(self._sim_cam_names["front"], w, h)
                c2 = env.get_camera_calibration(self._sim_cam_names["side"], w, h)
                return {"cam1": c1, "cam2": c2, "front": c1, "side": c2}
            try:
                return self._run_on_sim_thread(_fetch_sim_calib, timeout=4.0)
            except Exception:
                return None
        with self._state_lock:
            return self._real_calib

    def set_manual_bottle_click(self, cam_key: str, u_norm: float, v_norm: float) -> Dict[str, Any]:
        ck = str(cam_key).strip().lower()
        if ck not in ("front", "side"):
            return {"ok": False, "error": f"无效相机标识 '{cam_key}'，仅支持 'front' 或 'side'"}
        u = max(0.0, min(1.0, float(u_norm)))
        v = max(0.0, min(1.0, float(v_norm)))
        with self._frame_lock:
            img = self._raw_front_rgb if ck == "front" else self._raw_side_rgb
            h, w = img.shape[:2]
        px = round(u * w, 1)
        py = round(v * h, 1)

        with self._state_lock:
            self._manual_clicks[ck] = {"u_norm": round(u, 4), "v_norm": round(v, 4), "u_px": px, "v_px": py}
            both_set = self._manual_clicks["front"] is not None and self._manual_clicks["side"] is not None

        self._push_log(f"已在 {ck.upper()} 画面标注点 ({px:.1f}, {py:.1f}) px", level="info")
        loc_res = None
        if both_set:
            loc_res = self.locate_bottle_now()
        return {
            "ok": True,
            "cam_key": ck,
            "click": self._manual_clicks[ck],
            "triangulated": loc_res,
        }

    def clear_manual_clicks(self) -> Dict[str, Any]:
        with self._state_lock:
            self._manual_clicks = {"front": None, "side": None}
            self._last_det_front = None
            self._last_det_side = None
        self._push_log("已清除双视图手动点击标注点", level="info")
        return {"ok": True}

    def locate_bottle_now(self) -> Dict[str, Any]:
        with self._frame_lock:
            rgb1 = self._raw_front_rgb.copy()
            rgb2 = self._raw_side_rgb.copy()
        with self._state_lock:
            c1 = self._manual_clicks.get("front")
            c2 = self._manual_clicks.get("side")
        m_uv1 = (c1["u_px"], c1["v_px"]) if c1 is not None else None
        m_uv2 = (c2["u_px"], c2["v_px"]) if c2 is not None else None

        calib = self._get_active_calibration()
        if calib is None:
            return {
                "ok": False,
                "error": "当前尚未加载有效双相机标定参数（REAL 模式请先在「双相机标定」页解算并保存 dual_astra_handeye.json）",
            }

        if _locator_mod is not None and hasattr(_locator_mod, "locate_bottle_3d_dual_view"):
            try:
                res = _locator_mod.locate_bottle_3d_dual_view(
                    rgb1, rgb2, calib, manual_uv1=m_uv1, manual_uv2=m_uv2
                )
                if isinstance(res, dict):
                    xyz = (
                        res.get("xyz_base_m")
                        or res.get("xyz_m")
                        or res.get("bottle_3d_m")
                        or res.get("pos_3d_m")
                        or res.get("point_3d")
                    )
                    ok = bool(res.get("ok", xyz is not None))
                    gap = res.get("ray_gap_mm", res.get("epipolar_gap_mm"))
                    src = "manual" if (m_uv1 is not None and m_uv2 is not None) else str(res.get("source", "auto"))
                    with self._state_lock:
                        self._last_det_front = res.get("cam1_det") or res.get("det1") or res.get("det_front")
                        self._last_det_side = res.get("cam2_det") or res.get("det2") or res.get("det_side")
                        if ok and xyz is not None and len(xyz) >= 3:
                            self._bottle_3d_m = [round(float(xyz[0]), 4), round(float(xyz[1]), 4), round(float(xyz[2]), 4)]
                            self._bottle_3d_source = src
                            self._bottle_ray_gap_mm = None if gap is None else round(float(gap), 2)
                    if ok and self._bottle_3d_m is not None:
                        p = self._bottle_3d_m
                        g_txt = f", 射线间距={self._bottle_ray_gap_mm:.1f}mm" if self._bottle_ray_gap_mm is not None else ""
                        warn_txt = f" | {res['warning']}" if res.get("warning") else ""
                        self._push_log(
                            f"双目 3D 定位成功 ({src}): X={p[0]*1000:.1f}, Y={p[1]*1000:+.1f}, Z={p[2]*1000:.1f} mm{g_txt}{warn_txt}",
                            level="warn" if warn_txt else "success",
                        )
                        return {
                            "ok": True,
                            "bottle_3d_m": list(self._bottle_3d_m),
                            "ray_gap_mm": self._bottle_ray_gap_mm,
                            "source": src,
                            "in_workspace": bool(res.get("in_workspace", True)),
                            "warning": res.get("warning", ""),
                        }
                    return {"ok": False, "error": str(res.get("error", "双目视觉未能锁定水瓶，请在双画面中点击水瓶中部"))}
            except Exception as exc:
                self._push_log(f"双目定位调用异常: {exc}", level="error")
                return {"ok": False, "error": f"双目定位异常: {exc}"}

        # 若定位模块尚未就绪且在 SIM 模式下，使用环境水瓶位置作开发期容错反馈
        if self._mode == "SIM" and self._bottle_true_xy_m is not None:
            bx, by = self._bottle_true_xy_m[0], self._bottle_true_xy_m[1]
            with self._state_lock:
                self._bottle_3d_m = [bx, by, 0.11]
                self._bottle_3d_source = "sim_fallback"
                self._bottle_ray_gap_mm = 0.0
            return {"ok": True, "bottle_3d_m": [bx, by, 0.11], "ray_gap_mm": 0.0, "source": "sim_fallback"}

        return {"ok": False, "error": f"dual_cam_bottle_locator 未加载: {_LOCATOR_IMPORT_ERR}"}

    # --- 眼在手外双相机手眼标定 ---
    def _extract_calib_metrics(self, cal: Dict[str, Any]) -> Tuple[Optional[float], Optional[float]]:
        rms_px = cal.get("rms_reproj_px") or cal.get("rms_px")
        if rms_px is None:
            r1 = cal.get("reproj_rmse_cam1_px")
            r2 = cal.get("reproj_rmse_cam2_px")
            if r1 is None and isinstance(cal.get("cam1"), dict):
                r1 = cal["cam1"].get("reproj_rmse_px") or cal["cam1"].get("reproj_rms_px")
            if r2 is None and isinstance(cal.get("cam2"), dict):
                r2 = cal["cam2"].get("reproj_rmse_px") or cal["cam2"].get("reproj_rms_px")
            if r1 is not None and r2 is not None:
                rms_px = (float(r1) + float(r2)) / 2.0
        err_3d = cal.get("triang_3d_rmse_mm") or cal.get("mean_3d_err_mm") or cal.get("err_3d_mm")
        return (
            None if rms_px is None else round(float(rms_px), 2),
            None if err_3d is None else round(float(err_3d), 2),
        )

    def _load_existing_calibration(self) -> None:
        if _calib_mod is not None and hasattr(_calib_mod, "load_calibration"):
            try:
                if os.path.isfile(self._calib_path):
                    cal = _calib_mod.load_calibration(self._calib_path)
                    if cal:
                        self._real_calib = cal
                        self._calib_rms_px, self._calib_err_3d_mm = self._extract_calib_metrics(cal)
                        return
            except Exception:
                pass
        if os.path.isfile(self._calib_path):
            try:
                with open(self._calib_path, "r", encoding="utf-8") as f:
                    cal = json.load(f)
                self._real_calib = cal
                self._calib_rms_px, self._calib_err_3d_mm = self._extract_calib_metrics(cal)
            except Exception:
                pass

    def calib_add_sample(
        self,
        uv1_px: Optional[List[float]] = None,
        uv2_px: Optional[List[float]] = None,
    ) -> Dict[str, Any]:
        with self._state_lock:
            c1 = self._manual_clicks.get("front")
            c2 = self._manual_clicks.get("side")
            q_now = list(self._arm_deg)

        p1 = [float(uv1_px[0]), float(uv1_px[1])] if (uv1_px and len(uv1_px) >= 2) else ([c1["u_px"], c1["v_px"]] if c1 else None)
        p2 = [float(uv2_px[0]), float(uv2_px[1])] if (uv2_px and len(uv2_px) >= 2) else ([c2["u_px"], c2["v_px"]] if c2 else None)

        if p1 is None or p2 is None:
            return {"ok": False, "error": "请先分别在 CAM 1 与 CAM 2 画面中点击机械臂法兰标定中心点，再采集样本！"}

        fp = self._compute_flange_pose(q_now)
        if fp is None:
            return {"ok": False, "error": "RM65 正运动学 FK 求解失败，无法记录法兰 3D 坐标"}

        sample = {
            "index": len(self._calib_samples) + 1,
            "flange_xyz_m": [round(float(fp[0]), 5), round(float(fp[1]), 5), round(float(fp[2]), 5)],
            "joints_deg": [round(float(v), 2) for v in q_now],
            "uv1_px": [round(p1[0], 1), round(p1[1], 1)],
            "uv2_px": [round(p2[0], 1), round(p2[1], 1)],
        }
        with self._state_lock:
            self._calib_samples.append(sample)
            cnt = len(self._calib_samples)
        self._push_log(
            f"已采集第 {cnt} 组手眼标定样本：法兰=({fp[0]*1000:.1f},{fp[1]*1000:+.1f},{fp[2]*1000:.1f})mm",
            level="info",
        )
        return {"ok": True, "sample": sample, "count": cnt}

    def calib_clear_samples(self) -> Dict[str, Any]:
        with self._state_lock:
            self._calib_samples = []
        self._push_log("已清空全部手眼标定采样点", level="info")
        return {"ok": True, "count": 0}

    def calib_solve_and_save(self) -> Dict[str, Any]:
        with self._state_lock:
            samples = list(self._calib_samples)
        if len(samples) < 6:
            return {"ok": False, "error": f"手眼标定至少需要 6 组非共面样本，当前仅采集 {len(samples)} 组"}

        if _calib_mod is None or not hasattr(_calib_mod, "solve_dual_camera_handeye"):
            return {"ok": False, "error": f"calibrate_dual_astra_handeye 模块不可用: {_CALIB_IMPORT_ERR}"}

        with self._frame_lock:
            h, w = self._raw_front_rgb.shape[:2]

        pts_3d = np.array([s["flange_xyz_m"] for s in samples], dtype=np.float64)
        uvs_1 = np.array([s["uv1_px"] for s in samples], dtype=np.float64)
        uvs_2 = np.array([s["uv2_px"] for s in samples], dtype=np.float64)

        try:
            sig = inspect.signature(_calib_mod.solve_dual_camera_handeye)
            params = list(sig.parameters.keys())
            kwargs: Dict[str, Any] = {}
            if "img_size" in params:
                kwargs["img_size"] = (w, h)
            elif "image_size" in params:
                kwargs["image_size"] = (w, h)
            elif "width" in params and "height" in params:
                kwargs["width"] = w
                kwargs["height"] = h
            calib_res = _calib_mod.solve_dual_camera_handeye(pts_3d, uvs_1, uvs_2, **kwargs)
            if isinstance(calib_res, dict) and calib_res.get("ok") is False:
                err_msg = str(calib_res.get("error", "PnP 标定解算未收敛"))
                self._push_log(f"双相机手眼标定失败: {err_msg}", level="error")
                return {"ok": False, "error": err_msg}
            if hasattr(_calib_mod, "save_calibration"):
                _calib_mod.save_calibration(calib_res, self._calib_path)
            else:
                with open(self._calib_path, "w", encoding="utf-8") as f:
                    json.dump(calib_res, f, indent=2, ensure_ascii=False)
        except Exception as exc:
            self._push_log(f"双相机手眼标定解算失败: {exc}", level="error")
            return {"ok": False, "error": f"双相机手眼标定解算失败: {exc}"}

        rms_px, err_3d = self._extract_calib_metrics(calib_res) if isinstance(calib_res, dict) else (None, None)

        with self._state_lock:
            self._real_calib = calib_res
            self._calib_rms_px = rms_px
            self._calib_err_3d_mm = err_3d

        self._push_log(
            f"双相机手眼标定解算并保存成功！RMS={self._calib_rms_px} px, 3D误差={self._calib_err_3d_mm} mm -> {self._calib_path}",
            level="success",
        )
        return {
            "ok": True,
            "calib_path": self._calib_path,
            "rms_px": self._calib_rms_px,
            "err_3d_mm": self._calib_err_3d_mm,
        }

    # ------------------------------------------------------------------
    # 5. 6 阶段竖直水瓶抓取自动化状态机（可随时 E-STOP 中断）
    # ------------------------------------------------------------------
    def _build_stage_waypoints_from_env(self, env: Any, bottle_xy: Optional[Tuple[float, float]]) -> Dict[str, List[Dict[str, Any]]]:
        """优先复用 sim_bottle_env.compute_expert_trajectory，并按阶段规整为统一步进字典列表。"""
        stages: Dict[str, List[Dict[str, Any]]] = {s: [] for s in GRASP_STAGES}
        if hasattr(env, "compute_expert_trajectory"):
            try:
                traj = env.compute_expert_trajectory(bottle_xy=bottle_xy)
                if isinstance(traj, dict):
                    # 优先适配 sim_bottle_env.compute_expert_trajectory -> {"ok": True, "waypoints": [...]}
                    if isinstance(traj.get("waypoints"), list) and traj.get("ok", True):
                        stage_alias = {
                            "PREP_THUMB_AUX_MAX": "PREP_THUMB_AUX_MAX",
                            "PRE_APPROACH": "PRE_APPROACH",
                            "ENVELOP_APPROACH": "ENVELOP_APPROACH",
                            "PROPRIOCEPTIVE_WRAP": "PROPRIOCEPTIVE_WRAP",
                            "CURRENT_HOLD": "PROPRIOCEPTIVE_WRAP",
                            "LIFT_VERIFY": "LIFT_VERIFY",
                        }
                        for item in traj["waypoints"]:
                            if not isinstance(item, dict):
                                continue
                            raw_s = str(item.get("stage", "")).upper()
                            st = stage_alias.get(raw_s)
                            if st:
                                stages[st].append(item)
                        if any(stages[s] for s in ("PRE_APPROACH", "ENVELOP_APPROACH", "LIFT_VERIFY")):
                            return stages
                    # 兼容按阶段分组的 dict
                    alias_map = {
                        "prep": "PREP_THUMB_AUX_MAX",
                        "PREP_THUMB_AUX_MAX": "PREP_THUMB_AUX_MAX",
                        "pre_approach": "PRE_APPROACH",
                        "PRE_APPROACH": "PRE_APPROACH",
                        "envelop": "ENVELOP_APPROACH",
                        "envelop_approach": "ENVELOP_APPROACH",
                        "ENVELOP_APPROACH": "ENVELOP_APPROACH",
                        "wrap": "PROPRIOCEPTIVE_WRAP",
                        "grasp": "PROPRIOCEPTIVE_WRAP",
                        "PROPRIOCEPTIVE_WRAP": "PROPRIOCEPTIVE_WRAP",
                        "CURRENT_HOLD": "PROPRIOCEPTIVE_WRAP",
                        "lift": "LIFT_VERIFY",
                        "LIFT_VERIFY": "LIFT_VERIFY",
                    }
                    for k, seq in traj.items():
                        st = alias_map.get(k)
                        if st and isinstance(seq, list):
                            for item in seq:
                                if isinstance(item, dict):
                                    stages[st].append(item)
                                elif hasattr(item, "__len__") and len(item) >= 12:
                                    stages[st].append(
                                        {
                                            "arm_deg": [float(x) for x in item[:6]],
                                            "hand_pos": [int(round(float(x))) for x in item[6:12]],
                                        }
                                    )
                    if any(stages[s] for s in ("PRE_APPROACH", "ENVELOP_APPROACH", "LIFT_VERIFY")):
                        return stages
                elif isinstance(traj, list) and len(traj) > 0:
                    # 列表形式：若含 stage 字段则按字段拆分，否则按比例切分到各阶段
                    has_stage_tag = isinstance(traj[0], dict) and ("stage" in traj[0] or "phase" in traj[0])
                    if has_stage_tag:
                        for item in traj:
                            raw_s = str(item.get("stage", item.get("phase", ""))).upper()
                            matched = next((g for g in GRASP_STAGES if g in raw_s or raw_s in g), None)
                            if matched:
                                stages[matched].append(item)
                    else:
                        n = len(traj)
                        norm_list = [
                            item
                            if isinstance(item, dict)
                            else {
                                "arm_deg": [float(x) for x in item[:6]],
                                "hand_pos": [int(round(float(x))) for x in item[6:12]],
                            }
                            for item in traj
                        ]
                        i1 = max(1, int(n * 0.10))
                        i2 = max(i1 + 1, int(n * 0.38))
                        i3 = max(i2 + 1, int(n * 0.62))
                        i4 = max(i3 + 1, int(n * 0.80))
                        stages["PREP_THUMB_AUX_MAX"] = norm_list[:i1]
                        stages["PRE_APPROACH"] = norm_list[i1:i2]
                        stages["ENVELOP_APPROACH"] = norm_list[i2:i3]
                        stages["PROPRIOCEPTIVE_WRAP"] = norm_list[i3:i4]
                        stages["LIFT_VERIFY"] = norm_list[i4:]
                    return stages
            except Exception as exc:
                self._push_log(f"读取专家轨迹回退至 IK 实时规划: {exc}", level="warn")
        return stages

    def _ik_interp_to_flange(
        self,
        q_start: List[float],
        target_xyz: List[float],
        n_steps: int = 18,
    ) -> Optional[List[List[float]]]:
        """基于当前法兰姿态做平滑线性 IK 插值，强制校验 50 mm Z 围栏。"""
        if target_xyz[2] < REAL_MIN_FLANGE_Z_M:
            raise RuntimeError(f"50mm 安全围栏拦截：规划高度 Z={target_xyz[2]*1000:.1f}mm 过低")
        solver = self._ensure_ik_solver()
        p0 = solver.fk(q_start)
        waypoints: List[List[float]] = []
        q_seed = list(q_start)
        for k in range(1, n_steps + 1):
            u = k / float(n_steps)
            px = p0[0] + u * (target_xyz[0] - p0[0])
            py = p0[1] + u * (target_xyz[1] - p0[1])
            pz = p0[2] + u * (target_xyz[2] - p0[2])
            ok, q_sol, reason = solver.ik(q_seed, [px, py, pz, p0[3], p0[4], p0[5]], max_jump_override=25.0)
            if not ok or q_sol is None:
                raise RuntimeError(f"阶段 IK 插值失败 (step {k}/{n_steps}): {reason}")
            waypoints.append(q_sol)
            q_seed = q_sol
        return waypoints

    def _gen_execute_stages(
        self,
        env: Any,
        stage_list: List[str],
        force_preset: str = "half_bottle",
    ) -> Generator[float, None, None]:
        preset_key = force_preset if force_preset in BOTTLE_WRAP_FORCE_PRESETS else "half_bottle"
        preset = BOTTLE_WRAP_FORCE_PRESETS[preset_key]
        target_currents = list(preset["currents_ma"])
        wrap_pos = list(preset["wrap_pos"])
        traj_cache: Optional[Dict[str, List[Dict[str, Any]]]] = None

        for st_name in stage_list:
            if self._estop_evt.is_set() or self._cancel_motion_evt.is_set():
                return

            self._set_stage(st_name, 0.05)
            self._push_log(f"进入抓取阶段 [{st_name}]", level="info")

            if st_name == "PREP_THUMB_AUX_MAX":
                self._cancel_thermal_timer()
                with self._state_lock:
                    q_now = list(self._arm_deg)
                    self._hand_force_cmd_ma = [0, 0, 0, 0, 0, 0]
                    self._hand_target_pos = list(REVO2_THUMB_AUX_MAX_POS)
                for step in range(6):
                    if self._estop_evt.is_set():
                        return
                    env.step_action(
                        q_now + [float(v) for v in REVO2_THUMB_AUX_MAX_POS],
                        hand_force_ma_6=list(_SIM_OPEN_FORCE_MA),
                        render_cameras=False,
                    )
                    self._set_stage(st_name, (step + 1) / 6.0)
                    yield 0.035
                self._push_log("阶段 1 完成：大拇指大关节最大位就绪 (ch1=900)", level="success")

            elif st_name == "LOCATE_BOTTLE":
                # 在 MuJoCo 线程内直接获取标定并调用双目定位（避免递归投递队列死锁）
                with self._frame_lock:
                    rgb1 = self._raw_front_rgb.copy()
                    rgb2 = self._raw_side_rgb.copy()
                with self._state_lock:
                    c1 = self._manual_clicks.get("front")
                    c2 = self._manual_clicks.get("side")
                m_uv1 = (c1["u_px"], c1["v_px"]) if c1 is not None else None
                m_uv2 = (c2["u_px"], c2["v_px"]) if c2 is not None else None
                located = None
                try:
                    w, h = rgb1.shape[1], rgb1.shape[0]
                    cal1 = env.get_camera_calibration(self._sim_cam_names["front"], w, h)
                    cal2 = env.get_camera_calibration(self._sim_cam_names["side"], w, h)
                    calib = {"cam1": cal1, "cam2": cal2, "front": cal1, "side": cal2}
                    if _locator_mod is not None and hasattr(_locator_mod, "locate_bottle_3d_dual_view"):
                        res = _locator_mod.locate_bottle_3d_dual_view(
                            rgb1, rgb2, calib, manual_uv1=m_uv1, manual_uv2=m_uv2
                        )
                        if isinstance(res, dict):
                            xyz = (
                                res.get("xyz_base_m")
                                or res.get("xyz_m")
                                or res.get("bottle_3d_m")
                                or res.get("pos_3d_m")
                                or res.get("point_3d")
                            )
                            if xyz is not None and len(xyz) >= 3:
                                located = [round(float(xyz[0]), 4), round(float(xyz[1]), 4), round(float(xyz[2]), 4)]
                                gap = res.get("ray_gap_mm", res.get("epipolar_gap_mm"))
                                with self._state_lock:
                                    self._bottle_3d_m = located
                                    self._bottle_3d_source = "manual" if (m_uv1 and m_uv2) else str(res.get("source", "auto"))
                                    self._bottle_ray_gap_mm = None if gap is None else round(float(gap), 2)
                                    self._last_det_front = res.get("cam1_det") or res.get("det1") or res.get("det_front")
                                    self._last_det_side = res.get("cam2_det") or res.get("det2") or res.get("det_side")
                except Exception:
                    pass
                if located is None and self._bottle_true_xy_m is not None:
                    located = [self._bottle_true_xy_m[0], self._bottle_true_xy_m[1], 0.11]
                    with self._state_lock:
                        self._bottle_3d_m = located
                        self._bottle_3d_source = "sim_gt"
                        self._bottle_ray_gap_mm = 0.0
                self._set_stage(st_name, 1.0)
                yield 0.04
                if located is not None:
                    self._push_log(
                        f"阶段 2 完成：水瓶 3D 坐标=({located[0]*1000:.1f}, {located[1]*1000:+.1f}, {located[2]*1000:.1f}) mm",
                        level="success",
                    )

            elif st_name in ("PRE_APPROACH", "ENVELOP_APPROACH", "PROPRIOCEPTIVE_WRAP", "LIFT_VERIFY"):
                if traj_cache is None:
                    bxy_t: Optional[Tuple[float, float]] = None
                    with self._state_lock:
                        if self._bottle_3d_m is not None:
                            bxy_t = (self._bottle_3d_m[0], self._bottle_3d_m[1])
                        elif self._bottle_true_xy_m is not None:
                            bxy_t = (self._bottle_true_xy_m[0], self._bottle_true_xy_m[1])
                    traj_cache = self._build_stage_waypoints_from_env(env, bxy_t)

                wps = traj_cache.get(st_name, [])
                if wps:
                    n_wp = len(wps)
                    for k, wp in enumerate(wps):
                        if self._estop_evt.is_set():
                            return
                        arm_w = [float(x) for x in wp.get("arm_deg", self._arm_deg)[:6]]
                        hand_w = [int(round(float(x))) for x in wp.get("hand_pos", self._hand_target_pos)[:6]]
                        frc_w = wp.get("hand_force_ma")
                        if st_name == "PROPRIOCEPTIVE_WRAP" and k >= int(n_wp * 0.55):
                            frc_w = target_currents
                        elif st_name == "LIFT_VERIFY" and frc_w is None:
                            frc_w = target_currents
                        if frc_w is not None and any(frc_w):
                            frc_clamped = _clamp_currents_ma(frc_w)
                            if st_name in ("PROPRIOCEPTIVE_WRAP", "LIFT_VERIFY"):
                                with self._state_lock:
                                    self._hand_force_cmd_ma = frc_clamped
                                    self._active_force_preset = preset_key
                                self._arm_thermal_watchdog()
                            env.step_action(
                                arm_w + [float(v) for v in hand_w],
                                hand_force_ma_6=frc_clamped,
                                render_cameras=False,
                            )
                        else:
                            env.step_action(
                                arm_w + [float(v) for v in hand_w],
                                hand_force_ma_6=list(_SIM_OPEN_FORCE_MA),
                                render_cameras=False,
                            )
                        with self._state_lock:
                            self._target_arm_deg = [round(v, 2) for v in arm_w]
                            self._hand_target_pos = list(hand_w)
                        self._set_stage(st_name, (k + 1) / float(n_wp))
                        yield 0.038
                else:
                    # 无预生成轨迹时，使用实时 IK + 柔顺发力原语执行
                    with self._state_lock:
                        q_now = list(self._arm_deg)
                        b3d = list(self._bottle_3d_m) if self._bottle_3d_m else (
                            [self._bottle_true_xy_m[0], self._bottle_true_xy_m[1], 0.11]
                            if self._bottle_true_xy_m
                            else [0.34, 0.0, 0.11]
                        )
                    # 按径向基座->水瓶方向自动计算退距，兼容 -X 与任意方位水瓶
                    r_xy = max(0.15, math.hypot(b3d[0], b3d[1]))
                    ux, uy = b3d[0] / r_xy, b3d[1] / r_xy
                    if st_name == "PRE_APPROACH":
                        q_wps = self._ik_interp_to_flange(
                            q_now, [b3d[0] - 0.17 * ux, b3d[1] - 0.17 * uy, max(0.11, b3d[2])], n_steps=16
                        ) or []
                        for k, qw in enumerate(q_wps):
                            if self._estop_evt.is_set():
                                return
                            env.step_action(
                                qw + [float(v) for v in REVO2_THUMB_AUX_MAX_POS],
                                hand_force_ma_6=list(_SIM_OPEN_FORCE_MA),
                                render_cameras=False,
                            )
                            with self._state_lock:
                                self._target_arm_deg = [round(v, 2) for v in qw]
                            self._set_stage(st_name, (k + 1) / float(len(q_wps)))
                            yield 0.04
                    elif st_name == "ENVELOP_APPROACH":
                        q_wps = self._ik_interp_to_flange(
                            q_now, [b3d[0] - 0.075 * ux, b3d[1] - 0.075 * uy, max(0.11, b3d[2])], n_steps=14
                        ) or []
                        for k, qw in enumerate(q_wps):
                            if self._estop_evt.is_set():
                                return
                            env.step_action(
                                qw + [float(v) for v in REVO2_THUMB_AUX_MAX_POS],
                                hand_force_ma_6=list(_SIM_OPEN_FORCE_MA),
                                render_cameras=False,
                            )
                            with self._state_lock:
                                self._target_arm_deg = [round(v, 2) for v in qw]
                            self._set_stage(st_name, (k + 1) / float(len(q_wps)))
                            yield 0.04
                    elif st_name == "PROPRIOCEPTIVE_WRAP":
                        h0 = list(self._hand_pos)
                        for k in range(1, 13):
                            if self._estop_evt.is_set():
                                return
                            u = k / 12.0
                            h_mid = [int(round(h0[i] + u * (wrap_pos[i] - h0[i]))) for i in range(6)]
                            frc = target_currents if k >= 7 else list(_SIM_OPEN_FORCE_MA)
                            if k >= 7:
                                with self._state_lock:
                                    self._hand_force_cmd_ma = list(target_currents)
                                    self._active_force_preset = preset_key
                                self._arm_thermal_watchdog()
                            env.step_action(
                                q_now + [float(v) for v in h_mid],
                                hand_force_ma_6=frc,
                                render_cameras=False,
                            )
                            with self._state_lock:
                                self._hand_target_pos = list(h_mid)
                            self._set_stage(st_name, u)
                            yield 0.04
                    elif st_name == "LIFT_VERIFY":
                        solver = self._ensure_ik_solver()
                        p_cur = solver.fk(q_now)
                        q_wps = self._ik_interp_to_flange(q_now, [p_cur[0], p_cur[1], p_cur[2] + 0.11], n_steps=18) or []
                        with self._state_lock:
                            h_hold = list(self._hand_target_pos)
                        for k, qw in enumerate(q_wps):
                            if self._estop_evt.is_set():
                                return
                            env.step_action(
                                qw + [float(v) for v in h_hold],
                                hand_force_ma_6=target_currents,
                                render_cameras=False,
                            )
                            with self._state_lock:
                                self._target_arm_deg = [round(v, 2) for v in qw]
                            self._set_stage(st_name, (k + 1) / float(len(q_wps)))
                            yield 0.045

                if st_name == "LIFT_VERIFY":
                    with self._state_lock:
                        lift_mm = self._bottle_lift_mm
                        tilt_deg = self._bottle_tilt_deg
                        knocked = self._bottle_knocked
                    status_ok = (lift_mm >= 40.0) and (not knocked)
                    self._push_log(
                        f"阶段 6 抬升验证完成：抬升 {lift_mm:.1f} mm，倾角 {tilt_deg:.1f}°，{'稳固抓起' if status_ok else '请检查夹持力度/对准'}",
                        level="success" if status_ok else "warn",
                    )

        self._set_stage("DONE", 1.0)
        self._push_log("水瓶抓取流程执行完成 (DONE)", level="success")

    def _run_real_stages_worker(self, stage_list: List[str], force_preset: str) -> None:
        """REAL 真机模式 6 阶段受控执行线程（20°/s 硬限速 + 50mm 围栏 + 可随时 E-STOP 中断）。"""
        preset_key = force_preset if force_preset in BOTTLE_WRAP_FORCE_PRESETS else "half_bottle"
        preset = BOTTLE_WRAP_FORCE_PRESETS[preset_key]
        try:
            for st_name in stage_list:
                if self._estop_evt.is_set() or self._cancel_motion_evt.is_set():
                    return
                self._set_stage(st_name, 0.1)
                self._push_log(f"[REAL] 进入抓取阶段 [{st_name}]", level="warn")
                if st_name == "PREP_THUMB_AUX_MAX":
                    r = self.set_thumb_aux_max()
                    if not r.get("ok"):
                        raise RuntimeError(r.get("error", "大拇指预备失败"))
                elif st_name == "LOCATE_BOTTLE":
                    r = self.locate_bottle_now()
                    if not r.get("ok"):
                        raise RuntimeError(r.get("error", "双目定位失败"))
                elif st_name == "PRE_APPROACH":
                    with self._state_lock:
                        b3d = list(self._bottle_3d_m) if self._bottle_3d_m else None
                        q_now = list(self._arm_deg)
                    if b3d is None:
                        raise RuntimeError("请先完成 LOCATE_BOTTLE 定位水瓶 3D 坐标")
                    r_xy = max(0.15, math.hypot(b3d[0], b3d[1]))
                    ux, uy = b3d[0] / r_xy, b3d[1] / r_xy
                    q_wps = self._ik_interp_to_flange(
                        q_now, [b3d[0] - 0.16 * ux, b3d[1] - 0.16 * uy, max(0.11, b3d[2])], n_steps=3
                    ) or []
                    for qw in q_wps:
                        if self._estop_evt.is_set():
                            return
                        r = self.set_joints_deg(qw)
                        if not r.get("ok"):
                            raise RuntimeError(r.get("error", "PRE_APPROACH 移动失败"))
                elif st_name == "ENVELOP_APPROACH":
                    with self._state_lock:
                        b3d = list(self._bottle_3d_m) if self._bottle_3d_m else None
                        q_now = list(self._arm_deg)
                    if b3d is None:
                        raise RuntimeError("请先完成 LOCATE_BOTTLE 定位水瓶 3D 坐标")
                    r_xy = max(0.15, math.hypot(b3d[0], b3d[1]))
                    ux, uy = b3d[0] / r_xy, b3d[1] / r_xy
                    q_wps = self._ik_interp_to_flange(
                        q_now, [b3d[0] - 0.065 * ux, b3d[1] - 0.065 * uy, max(0.11, b3d[2])], n_steps=3
                    ) or []
                    for qw in q_wps:
                        if self._estop_evt.is_set():
                            return
                        r = self.set_joints_deg(qw)
                        if not r.get("ok"):
                            raise RuntimeError(r.get("error", "ENVELOP_APPROACH 移动失败"))
                elif st_name == "PROPRIOCEPTIVE_WRAP":
                    r_pos = self.set_hand_positions(list(preset["wrap_pos"]), time_ms=700)
                    if not r_pos.get("ok"):
                        raise RuntimeError(r_pos.get("error", "包络闭合失败"))
                    time.sleep(0.55)
                    if self._estop_evt.is_set():
                        return
                    r_frc = self.set_hand_force_currents(list(preset["currents_ma"]), preset_tag=preset_key)
                    if not r_frc.get("ok"):
                        raise RuntimeError(r_frc.get("error", "1060 柔顺发力失败"))
                elif st_name == "LIFT_VERIFY":
                    r = self.jog_cartesian(dz_mm=110.0)
                    if not r.get("ok"):
                        raise RuntimeError(r.get("error", "垂直抬升 +110mm 失败"))
                self._set_stage(st_name, 1.0)
            self._set_stage("DONE", 1.0)
            self._push_log("[REAL] 抓取阶段执行完成 (DONE)", level="success")
        except Exception as exc:
            if not self._estop_evt.is_set():
                self._set_stage("IDLE", 0.0)
            self._push_log(f"[REAL] 抓取任务中断: {exc}", level="error")

    def run_grasp_stage(self, stage_name: str, force_preset: str = "half_bottle") -> Dict[str, Any]:
        blocked = self._check_writable(f"抓取阶段 {stage_name}")
        if blocked:
            return blocked
        st = str(stage_name).strip().upper()
        if st not in GRASP_STAGES:
            return {"ok": False, "error": f"未知抓取阶段 '{stage_name}'，可选: {GRASP_STAGES}"}

        self._cancel_motion_evt.clear()
        if self._mode == "REAL":
            if self._real_task_thread is not None and self._real_task_thread.is_alive():
                return {"ok": False, "error": "真机当前正在执行动作，请等待完成或先取消"}
            t = threading.Thread(
                target=self._run_real_stages_worker,
                args=([st], force_preset),
                name=f"RealGraspStage-{st}",
                daemon=True,
            )
            self._real_task_thread = t
            t.start()
            return {"ok": True, "task_stage": st, "mode": "REAL"}

        def _launch(env: Any):
            self._active_motion_name = f"STAGE:{st}"
            self._active_motion_gen = self._gen_execute_stages(env, [st], force_preset=force_preset)
            return True

        self._run_on_sim_thread(_launch)
        return {"ok": True, "task_stage": st, "mode": "SIM"}

    def run_full_bottle_grasp(self, force_preset: str = "half_bottle") -> Dict[str, Any]:
        blocked = self._check_writable("一键按序抓瓶")
        if blocked:
            return blocked
        self._cancel_motion_evt.clear()

        if self._mode == "REAL":
            if self._real_task_thread is not None and self._real_task_thread.is_alive():
                return {"ok": False, "error": "真机当前正在执行动作，请等待完成或先取消"}
            t = threading.Thread(
                target=self._run_real_stages_worker,
                args=(list(GRASP_STAGES), force_preset),
                name="RealFullBottleGrasp",
                daemon=True,
            )
            self._real_task_thread = t
            t.start()
            return {"ok": True, "task_stage": GRASP_STAGES[0], "mode": "REAL", "force_preset": force_preset}

        def _launch(env: Any):
            self._active_motion_name = "FULL_BOTTLE_GRASP"
            self._active_motion_gen = self._gen_execute_stages(env, list(GRASP_STAGES), force_preset=force_preset)
            return True

        self._run_on_sim_thread(_launch)
        return {"ok": True, "task_stage": GRASP_STAGES[0], "mode": "SIM", "force_preset": force_preset}

    # ------------------------------------------------------------------
    # 6. LeRobot 15 Hz 录制与 ACT 仿真闭环推理钩子
    # ------------------------------------------------------------------
    def start_recording(self) -> Dict[str, Any]:
        st = self.recorder.start()
        self._push_log("已开启 15 Hz LeRobot 12D 演示录制 (6D RM65 + 6D Revo 2 + 双 Astra RGB)", level="info")
        return {"ok": True, "rec_status": st}

    def stop_recording(self, save: bool = True) -> Dict[str, Any]:
        res = self.recorder.stop(save=bool(save))
        msg = res.get("status", {}).get("last_saved_msg") or res.get("error") or "录制已停止"
        self._push_log(msg, level="success" if res.get("ok") else "error")
        return res

    def run_act_sim_rollout(self, max_steps: int = 120) -> Dict[str, Any]:
        if self._mode != "SIM":
            return {"ok": False, "error": "ACT 闭环策略预览仅支持在安全 SIM 仿真模式运行"}
        blocked = self._check_writable("ACT 策略仿真推理")
        if blocked:
            return blocked

        model_dir = _resolve_act_model_dir()
        if model_dir is None:
            return {
                "ok": False,
                "error": f"尚未检测到已训练的 ACT 水瓶抓取权重（期望路径: {DEFAULT_ACT_CKPT_ROOT}）",
            }

        def _launch(env: Any):
            self._active_motion_name = "ACT_SIM_ROLLOUT"
            self._active_motion_gen = self._gen_act_rollout(env, model_dir, max_steps=int(max_steps))
            return True

        self._run_on_sim_thread(_launch)
        self._push_log(f"已启动 ACT 水瓶抓取仿真闭环推理: {model_dir}", level="info")
        return {"ok": True, "model_dir": model_dir, "task_stage": "ACT_ROLLOUT"}

    def _gen_act_rollout(self, env: Any, model_dir: str, max_steps: int = 120) -> Generator[float, None, None]:
        import torch
        from lerobot.policies.act.modeling_act import ACTPolicy
        from lerobot.policies.factory import make_pre_post_processors

        self._set_stage("ACT_ROLLOUT", 0.02)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        policy = ACTPolicy.from_pretrained(model_dir)
        policy.to(device)
        policy.eval()
        preprocessor, postprocessor = make_pre_post_processors(policy_cfg=policy.config, pretrained_path=model_dir)
        policy.reset()
        self._push_log(f"ACT 模型加载完成 (device={device})，开始闭环推理", level="info")

        for step in range(max_steps):
            if self._estop_evt.is_set() or self._cancel_motion_evt.is_set():
                return
            with self._frame_lock:
                f_rgb = cv2.resize(self._raw_front_rgb, (320, 240), interpolation=cv2.INTER_AREA)
                s_rgb = cv2.resize(self._raw_side_rgb, (320, 240), interpolation=cv2.INTER_AREA)
            with self._state_lock:
                st12 = np.asarray(self._arm_deg + [float(v) for v in self._hand_pos], dtype=np.float32)

            batch = {
                "observation.images.cam_front": (torch.from_numpy(f_rgb).permute(2, 0, 1).float() / 255.0).unsqueeze(0),
                "observation.images.cam_side": (torch.from_numpy(s_rgb).permute(2, 0, 1).float() / 255.0).unsqueeze(0),
                "observation.state": torch.from_numpy(st12).unsqueeze(0),
            }
            batch = preprocessor(batch)
            with torch.inference_mode():
                act_norm = policy.select_action(batch)
            act = postprocessor(act_norm).squeeze(0).detach().cpu().numpy().tolist()

            if len(act) >= 12:
                arm_cmd = [float(x) for x in act[:6]]
                hand_cmd = [int(round(max(55.0, min(950.0, float(x))))) for x in act[6:12]]
            else:
                arm_cmd = [float(x) for x in act[:6]]
                hand_cmd = list(self._hand_target_pos)

            env.step_action(
                arm_cmd + [float(v) for v in hand_cmd],
                hand_force_ma_6=list(_SIM_OPEN_FORCE_MA),
                render_cameras=False,
            )
            with self._state_lock:
                self._target_arm_deg = [round(v, 2) for v in arm_cmd]
                self._hand_target_pos = list(hand_cmd)
            self._set_stage("ACT_ROLLOUT", (step + 1) / float(max_steps))
            yield 0.05

        self._set_stage("DONE", 1.0)
        self._push_log(
            f"ACT 仿真闭环推理结束 ({max_steps} 步) | 水瓶抬升={self._bottle_lift_mm:.1f}mm, 倾角={self._bottle_tilt_deg:.1f}°",
            level="success",
        )

    # ------------------------------------------------------------------
    # 7. MJPEG 流生成器与完整状态遥测 JSON
    # ------------------------------------------------------------------
    def get_latest_jpeg(self, cam_key: str, last_seq: int = -1, timeout: float = 0.5) -> Tuple[bytes, int]:
        ck = str(cam_key).lower()
        with self._frame_cond:
            if self._frame_seq == last_seq:
                self._frame_cond.wait(timeout=timeout)
            if ck == "front":
                data = self._front_jpeg
            elif ck == "side":
                data = self._side_jpeg
            else:
                data = self._overview_jpeg
            return data, self._frame_seq

    def mjpeg_generator(self, cam_key: str) -> Generator[bytes, None, None]:
        last_seq = -1
        while not self._stop_evt.is_set():
            jpg, last_seq = self.get_latest_jpeg(cam_key, last_seq=last_seq, timeout=0.5)
            if not jpg:
                continue
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n"
                + f"Content-Length: {len(jpg)}\r\n\r\n".encode("ascii")
                + jpg
                + b"\r\n"
            )

    def get_state(self) -> Dict[str, Any]:
        thermal_active, thermal_rem = self._get_thermal_state()
        act_path = _resolve_act_model_dir()

        with self._state_lock:
            arm_q = list(self._arm_deg)
            tgt_arm = list(self._target_arm_deg)
            hand_p = list(self._hand_pos)
            hand_tgt = list(self._hand_target_pos)
            hand_cur = list(self._hand_currents_ma)
            hand_frc = list(self._hand_force_cmd_ma)
            cforces = list(self._contact_forces_n)
            mode = self._mode
            readonly = self._readonly
            task_stage = self._task_stage
            stage_idx = self._stage_index
            stage_prog = self._stage_progress
            speed_cap = self._speed_cap_deg_s
            b3d = None if self._bottle_3d_m is None else list(self._bottle_3d_m)
            b3d_src = self._bottle_3d_source
            b_gap = self._bottle_ray_gap_mm
            b_true = None if self._bottle_true_xy_m is None else list(self._bottle_true_xy_m)
            b_mass = self._bottle_mass_kg
            b_lift = self._bottle_lift_mm
            b_tilt = self._bottle_tilt_deg
            b_knock = self._bottle_knocked
            clicks = {k: (dict(v) if v else None) for k, v in self._manual_clicks.items()}
            cam_src = self._camera_source
            cam_idx = list(self._cam_indices)
            scanned = list(self._scanned_cameras)
            exp_lock = self._exposure_lock
            exp_val = self._exposure_val
            calib_loaded = self._real_calib is not None
            calib_samples = list(self._calib_samples)
            calib_rms = self._calib_rms_px
            calib_3d = self._calib_err_3d_mm
            calib_path = self._calib_path
            preset_active = self._active_force_preset
            logs = list(self._logs[-24:])
            rm65_ip = self._rm65_ip

        fp = self._compute_flange_pose(arm_q)
        if fp is not None:
            flange_xyz_mm = [round(fp[0] * 1000.0, 1), round(fp[1] * 1000.0, 1), round(fp[2] * 1000.0, 1)]
            flange_rpy_deg = [round(math.degrees(fp[3]), 1), round(math.degrees(fp[4]), 1), round(math.degrees(fp[5]), 1)]
            flange_z_safe = bool(fp[2] >= REAL_MIN_FLANGE_Z_M)
        else:
            flange_xyz_mm = [0.0, 0.0, 0.0]
            flange_rpy_deg = [0.0, 0.0, 0.0]
            flange_z_safe = True

        pad_mm, tip_mm = _estimate_hand_aperture_mm(hand_p)
        thumb_aux_ready = bool(hand_p[1] >= 840) if len(hand_p) >= 2 else False
        contact_flags = [bool(abs(hand_cur[i]) >= 140 or cforces[i] >= 0.4) for i in range(6)]
        motion_busy = (self._active_motion_gen is not None) or (
            self._real_task_thread is not None and self._real_task_thread.is_alive()
        )

        with self._frame_lock:
            fps_f = self._fps_front
            fps_s = self._fps_side

        return {
            "mode": mode,
            "readonly": readonly,
            "estop": self._estop_evt.is_set(),
            "task_stage": task_stage,
            "stage_index": stage_idx,
            "stage_progress": stage_prog,
            "stages": list(GRASP_STAGES),
            "motion_busy": motion_busy,
            "motion_name": self._active_motion_name,
            "arm_deg": arm_q,
            "target_arm_deg": tgt_arm,
            "joint_limits": [list(pair) for pair in RM65_SOFT_LIMITS_DEG],
            "speed_cap_deg_s": speed_cap,
            "max_speed_allowed_deg_s": REAL_MAX_SPEED_DEG_S if mode == "REAL" else SIM_MAX_SPEED_DEG_S,
            "flange_xyz_mm": flange_xyz_mm,
            "flange_rpy_deg": flange_rpy_deg,
            "flange_z_safe": flange_z_safe,
            "min_flange_z_mm": round(REAL_MIN_FLANGE_Z_M * 1000.0, 1),
            "hand_pos": hand_p,
            "hand_target_pos": hand_tgt,
            "hand_currents_ma": hand_cur,
            "hand_force_cmd_ma": hand_frc,
            "hand_max_current_ma": list(REVO2_MAX_CURRENT_MA),
            "hand_contact_flags": contact_flags,
            "active_force_preset": preset_active,
            "force_presets": {
                k: {"label": v["label"], "currents_ma": list(v["currents_ma"]), "note": v["note"]}
                for k, v in BOTTLE_WRAP_FORCE_PRESETS.items()
            },
            "thumb_aux_ready": thumb_aux_ready,
            "aperture_pad_mm": pad_mm,
            "aperture_tip_mm": tip_mm,
            "thermal_active": thermal_active,
            "thermal_remaining_s": thermal_rem,
            "thermal_limit_s": THERMAL_WATCHDOG_S,
            "contact_forces_n": cforces,
            "bottle_3d_m": b3d,
            "bottle_3d_source": b3d_src,
            "bottle_ray_gap_mm": b_gap,
            "bottle_true_xy_m": b_true,
            "bottle_mass_kg": b_mass,
            "bottle_lift_mm": b_lift,
            "bottle_tilt_deg": b_tilt,
            "bottle_knocked": b_knock,
            "manual_clicks": clicks,
            "camera_source": cam_src,
            "cam_indices": cam_idx,
            "scanned_cameras": scanned,
            "exposure_lock": exp_lock,
            "exposure_val": exp_val,
            "fps_front": fps_f,
            "fps_side": fps_s,
            "calib_status": {
                "loaded": calib_loaded,
                "mode_active": "SIM_EXACT" if cam_src == "SIM" else ("REAL_JSON" if calib_loaded else "UNCALIBRATED"),
                "sample_count": len(calib_samples),
                "min_required": 6,
                "rms_px": calib_rms,
                "err_3d_mm": calib_3d,
                "calib_path": calib_path,
            },
            "calib_samples": calib_samples,
            "rec_status": self.recorder.get_status(),
            "act_model_available": act_path is not None,
            "act_model_path": act_path,
            "rm65_connected": bool(self._real_arm is not None) if mode == "REAL" else True,
            "rm65_ip": rm65_ip,
            "revo2_connected": bool(self._revo2_hook.connected) if mode == "REAL" else True,
            "revo2_device_id": self._revo2_hook.device_id if mode == "REAL" else REVO2_DEFAULT_DEVICE_ID,
            "revo2_voltage_v": self._revo2_hook.voltage_v,
            "logs": logs,
        }
