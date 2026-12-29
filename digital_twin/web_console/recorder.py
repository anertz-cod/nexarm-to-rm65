#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LeRobot 15 Hz 无 NexArm 网页遥操作数据集采集器
---------------------------------------------------------------------------
特性：
  - 纯 6D 状态（RM65-B 6 轴关节角，度）+ 6D 动作（目标 6 轴角，度）+ 双路 Astra Pro RGB (240x320)
  - 不强依赖 Unitree L2 激光雷达，可直接用于仿真演示采数或真机网页遥操作采数
  - 录制时仅缓存在内存；点「保存」后写入标准 LeRobotDataset，点「丢弃」零垃圾残留
  - 保存目录：E:\rm65\digital_twin\sim_il\datasets\web_teleop_align_cap
"""

import json
import os
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

WEB_CONSOLE_DIR = os.path.dirname(os.path.abspath(__file__))
DT_DIR = os.path.dirname(WEB_CONSOLE_DIR)
DEFAULT_DATASET_ROOT = os.path.join(DT_DIR, "sim_il", "datasets", "web_teleop_align_cap")
DEFAULT_REPO_ID = "local/web_teleop_align_cap"
DEFAULT_TASK_TEXT = "Teleoperate RM65-B with Revo 2 to align above the bottle cap for unscrewing"


def _count_existing_episodes(dataset_root: str) -> Tuple[int, int]:
    """从已有 LeRobot meta/info.json 读取累计轨迹数与帧数。"""
    info_path = os.path.join(dataset_root, "meta", "info.json")
    if not os.path.isfile(info_path):
        return 0, 0
    try:
        with open(info_path, "r", encoding="utf-8") as f:
            info = json.load(f)
        return int(info.get("total_episodes", 0)), int(info.get("total_frames", 0))
    except Exception:
        return 0, 0


class WebTeleopRecorder:
    """线程安全的 LeRobot 15 Hz 内存缓冲 + 标准落盘采集器。"""

    def __init__(
        self,
        dataset_root: str = DEFAULT_DATASET_ROOT,
        repo_id: str = DEFAULT_REPO_ID,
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
        self._idle_filter_enabled: bool = True
        self._idle_threshold_deg: float = 0.12
        self._tail_hold_frames: int = 6
        self._skipped_idle_frames: int = 0
        self._last_kept_state: Optional[np.ndarray] = None
        self._last_kept_action: Optional[np.ndarray] = None
        self._last_seen_sample: Optional[Dict[str, Any]] = None
        self._dataset = None
        self._dataset_finalized = False
        self._last_error = ""
        self._last_saved_msg = ""

        ep_cnt, fr_cnt = _count_existing_episodes(self.dataset_root)
        self._saved_episodes = ep_cnt
        self._saved_frames = fr_cnt

    def _resize_rgb(self, img_rgb: np.ndarray) -> np.ndarray:
        if img_rgb is None:
            return np.zeros((self.img_height, self.img_width, 3), dtype=np.uint8)
        if img_rgb.shape[0] == self.img_height and img_rgb.shape[1] == self.img_width:
            return np.ascontiguousarray(img_rgb, dtype=np.uint8)
        resized = cv2.resize(img_rgb, (self.img_width, self.img_height), interpolation=cv2.INTER_AREA)
        return np.ascontiguousarray(resized, dtype=np.uint8)

    def set_idle_filter(self, enabled: bool) -> Dict[str, Any]:
        with self._lock:
            self._idle_filter_enabled = bool(enabled)
            return self.get_status_locked()

    def start(self, idle_filter_enabled: Optional[bool] = None) -> Dict[str, Any]:
        with self._lock:
            if idle_filter_enabled is not None:
                self._idle_filter_enabled = bool(idle_filter_enabled)
            self._buffer = []
            self._skipped_idle_frames = 0
            self._last_kept_state = None
            self._last_kept_action = None
            self._last_seen_sample = None
            self._recording = True
            self._started_at = time.monotonic()
            self._last_error = ""
            return self.get_status_locked()

    def is_recording(self) -> bool:
        with self._lock:
            return self._recording

    def add_sample(
        self,
        cam_front_rgb: np.ndarray,
        cam_side_rgb: np.ndarray,
        state_6d_deg: List[float],
        action_6d_deg: List[float],
        is_moving: bool = False,
    ) -> None:
        with self._lock:
            if not self._recording:
                return
            st = np.asarray(state_6d_deg[:6], dtype=np.float32)
            act = np.asarray(action_6d_deg[:6], dtype=np.float32)
            sample = {
                "cam_front": self._resize_rgb(cam_front_rgb),
                "cam_side": self._resize_rgb(cam_side_rgb),
                "state": st,
                "action": act,
            }
            self._last_seen_sample = sample

            if (
                self._idle_filter_enabled
                and self._last_kept_state is not None
                and self._last_kept_action is not None
                and not is_moving
            ):
                dq_state = float(np.max(np.abs(st - self._last_kept_state)))
                dq_action = float(np.max(np.abs(act - self._last_kept_action)))
                if dq_state < self._idle_threshold_deg and dq_action < self._idle_threshold_deg:
                    self._skipped_idle_frames += 1
                    return

            self._buffer.append(sample)
            self._last_kept_state = st.copy()
            self._last_kept_action = act.copy()

    def _ensure_dataset_locked(self):
        if self._dataset is not None and not self._dataset_finalized:
            return self._dataset

        from lerobot.datasets.lerobot_dataset import LeRobotDataset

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
                "shape": (6,),
                "names": [
                    "rm65_b_j1_deg",
                    "rm65_b_j2_deg",
                    "rm65_b_j3_deg",
                    "rm65_b_j4_deg",
                    "rm65_b_j5_deg",
                    "rm65_b_j6_deg",
                ],
            },
            "action": {
                "dtype": "float32",
                "shape": (6,),
                "names": [
                    "cmd_j1_deg",
                    "cmd_j2_deg",
                    "cmd_j3_deg",
                    "cmd_j4_deg",
                    "cmd_j5_deg",
                    "cmd_j6_deg",
                ],
            },
        }

        info_path = os.path.join(self.dataset_root, "meta", "info.json")
        if os.path.isfile(info_path):
            # 已有数据集时直接追加加载；若结构不兼容则回退到带时间戳的新副本避免覆盖丢失
            try:
                ds = LeRobotDataset(
                    repo_id=self.repo_id,
                    root=self.dataset_root,
                )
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
            robot_type="rm65_b_revo2",
            use_videos=False,
        )
        self._dataset = ds
        self._dataset_finalized = False
        return ds

    def stop(self, save: bool = True, task_text: str = DEFAULT_TASK_TEXT) -> Dict[str, Any]:
        with self._lock:
            was_recording = self._recording
            self._recording = False
            frames = list(self._buffer)
            last_seen = self._last_seen_sample
            skipped = self._skipped_idle_frames
            idle_enabled = self._idle_filter_enabled
            self._buffer = []
            self._last_kept_state = None
            self._last_kept_action = None
            self._last_seen_sample = None
            self._skipped_idle_frames = 0
            self._started_at = 0.0

            if not save:
                self._last_saved_msg = f"已丢弃 {len(frames)} 帧有效录制（另过滤静止 {skipped} 帧）"
                return {
                    "ok": True,
                    "saved": False,
                    "discarded_frames": len(frames),
                    "skipped_idle_frames": skipped,
                    "was_recording": was_recording,
                    "status": self.get_status_locked(),
                }

            # 静止帧过滤开启时，保存前自动补录末尾 6 帧到位停稳帧，确保 ACT 学会在瓶盖上方稳停
            tail_appended = 0
            if idle_enabled and last_seen is not None and len(frames) >= 1:
                hold_st = last_seen["state"].copy()
                for _ in range(self._tail_hold_frames):
                    frames.append(
                        {
                            "cam_front": last_seen["cam_front"].copy(),
                            "cam_side": last_seen["cam_side"].copy(),
                            "state": hold_st.copy(),
                            "action": hold_st.copy(),
                        }
                    )
                tail_appended = self._tail_hold_frames

            if len(frames) < 2:
                self._last_error = "有效录制帧数过少（至少需要 2 帧），未写入数据集"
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
                # 每次保存后刷新统计，确保即使中途退出也能保留 meta
                self._saved_episodes = int(getattr(ds, "num_episodes", self._saved_episodes + 1))
                self._saved_frames = int(getattr(ds, "num_frames", self._saved_frames + len(frames)))
                self._last_error = ""
                self._last_saved_msg = (
                    f"已保存第 {self._saved_episodes} 条成功演示（+{len(frames)} 帧，"
                    f"含末尾补录 {tail_appended} 帧稳停，已过滤静止 {skipped} 帧）"
                )
                return {
                    "ok": True,
                    "saved": True,
                    "frames_saved": len(frames),
                    "tail_hold_appended": tail_appended,
                    "skipped_idle_frames": skipped,
                    "total_episodes": self._saved_episodes,
                    "total_frames": self._saved_frames,
                    "dataset_root": self.dataset_root,
                    "status": self.get_status_locked(),
                }
            except Exception as exc:
                self._last_error = f"LeRobot 写入失败: {exc}"
                return {
                    "ok": False,
                    "saved": False,
                    "error": self._last_error,
                    "status": self.get_status_locked(),
                }

    def finalize(self):
        with self._lock:
            if self._dataset is not None and not self._dataset_finalized:
                try:
                    self._dataset.finalize()
                except Exception:
                    pass
                self._dataset_finalized = True

    def get_train_command(self) -> Dict[str, Any]:
        rel_root = r".\digital_twin\sim_il\datasets\web_teleop_align_cap"
        out_dir = r".\digital_twin\sim_il\outputs\act_web_teleop_cap"
        cmd_ps = (
            "E:\\rm65\\il_env\\Scripts\\lerobot-train.exe `\n"
            f"  --dataset.repo_id={self.repo_id} `\n"
            f'  --dataset.root="{rel_root}" `\n'
            "  --policy.type=act --policy.chunk_size=25 --policy.n_action_steps=8 `\n"
            "  --policy.device=cuda --policy.use_amp=true `\n"
            "  --policy.optimizer_lr=1e-4 --policy.optimizer_lr_backbone=2e-5 `\n"
            "  --policy.push_to_hub=false `\n"
            f'  --output_dir="{out_dir}" `\n'
            "  --batch_size=16 --steps=2000 --save_freq=1000 --log_freq=200 `\n"
            "  --num_workers=4 --wandb.enable=false"
        )
        return {
            "repo_id": self.repo_id,
            "dataset_root": self.dataset_root,
            "output_dir": os.path.join(DT_DIR, "sim_il", "outputs", "act_web_teleop_cap"),
            "command": cmd_ps,
            "fps": self.fps,
            "state_dim": 6,
            "action_dim": 6,
            "saved_episodes": self._saved_episodes,
            "saved_frames": self._saved_frames,
        }

    def get_status_locked(self) -> Dict[str, Any]:
        dur = (time.monotonic() - self._started_at) if self._recording and self._started_at > 0 else 0.0
        eff_frames = len(self._buffer)
        eff_dur = round(eff_frames / float(self.fps), 1)
        return {
            "recording": self._recording,
            "current_frames": eff_frames,
            "effective_frames": eff_frames,
            "effective_duration_s": eff_dur,
            "duration_s": round(dur, 1),
            "elapsed_duration_s": round(dur, 1),
            "skipped_idle_frames": self._skipped_idle_frames,
            "idle_filter_enabled": self._idle_filter_enabled,
            "idle_threshold_deg": self._idle_threshold_deg,
            "tail_hold_frames": self._tail_hold_frames,
            "recommended_frames_min": 90,
            "recommended_frames_max": 225,
            "fps": self.fps,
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
