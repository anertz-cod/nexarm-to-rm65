# 双外置 Orbbec Astra Pro 手眼标定数据说明

本目录用于保存 **RM65-BI + BrainCo Revo 2 左手 + 双外置 Orbbec Astra Pro** 抓瓶系统的 Eye-to-Hand 标定文件，默认路径为：

`E:\rm65\digital_twin\bottle_grasp\calibration\dual_astra_handeye.json`

---

## 1. 坐标系约定

- **RM65 基座坐标系 (`base`)**：右手系，单位 **米 (`m`)**，`+Z` 竖直向上。
- **OpenCV 相机坐标系 (`cam`)**：右手系，单位 **米 (`m`)**，`+X` 向右、`+Y` 向下、`+Z` 沿光轴向前。
- **外参矩阵定义 (`T_base_cam`)**：4×4 齐次变换矩阵，将相机系三维点映射至 RM65 基座系：
  $$P_{\text{base}} = R_{bc} \, P_{\text{cam}} + t_{bc}$$
  其中 `T_base_cam[:3, 3]` 即相机光心在 RM65 基座系下的三维坐标；`T_cam_base = inv(T_base_cam)` 对应 OpenCV `solvePnP` 求解结果。

---

## 2. `dual_astra_handeye.json` 数据结构

```json
{
  "schema_version": "1.0",
  "ok": true,
  "method": "flange_pnp",
  "timestamp_utc": "2026-04-01T08:00:00Z",
  "frame_convention": "P_base = R_bc @ P_cam + t_bc; OpenCV cam (+X right, +Y down, +Z forward); RM65 base (m)",
  "cam1": {
    "name": "astra_cam1",
    "img_size": [640, 480],
    "K": [[520.55, 0.0, 320.0], [0.0, 520.55, 240.0], [0.0, 0.0, 1.0]],
    "dist": [0.0, 0.0, 0.0, 0.0, 0.0],
    "T_base_cam": [[...], [...], [...], [0, 0, 0, 1]],
    "T_cam_base": [[...], [...], [...], [0, 0, 0, 1]],
    "camera_pos_base_m": [-0.08, -0.38, 0.42],
    "reproj_rmse_px": 0.65,
    "max_reproj_err_px": 1.12,
    "per_point_err_px": [...],
    "inliers_count": 10,
    "total_points": 10
  },
  "cam2": {
    "name": "astra_cam2",
    "...": "同 cam1 字段结构"
  },
  "stereo_metrics": {
    "baseline_m": 0.76,
    "stereo_cross_angle_deg": 77.4,
    "optical_axis_angle_deg": 77.4,
    "triang_3d_rmse_mm": 0.88,
    "max_3d_err_mm": 1.54,
    "mean_ray_gap_mm": 0.45,
    "per_point_3d_err_mm": [...],
    "triangulated_points_base_m": [...]
  },
  "baseline_m": 0.76,
  "stereo_cross_angle_deg": 77.4,
  "triang_3d_rmse_mm": 0.88,
  "max_3d_err_mm": 1.54,
  "reproj_rmse_cam1_px": 0.65,
  "reproj_rmse_cam2_px": 0.68,
  "warnings": [],
  "error": ""
}
```

> **质量参考指标**：重投影误差 `reproj_rmse_px < 1.5 px`、双目交叉角 `35° ~ 135°`（推荐 `65° ~ 95°`）、三角化误差 `triang_3d_rmse_mm < 3.0 mm`。

---

## 3. 两种标定流程

### 方式一：`flange-pnp`（推荐，免打印棋盘格、最快上手）

直接将 RM65 末端法兰参考点移动到抓瓶工作区（`x ∈ [-0.60, -0.40] m, y ∈ [-0.15, 0.15] m, z ∈ [0.08, 0.35] m`）内 **8 ~ 12 个非共面空间点**，在双路画面中点击对应像素，自动通过 PnP-RANSAC + 迭代优化求解双相机外参并输出三角化误差。

```powershell
# 交互式真机标定（只读查询 RM65 正解，不发送任何运动指令）
E:\rm65\il_env\Scripts\python.exe E:\rm65\digital_twin\bottle_grasp\calibrate_dual_astra_handeye.py `
  --mode flange-pnp --cam-indices 1 2 --rm65-ip 192.168.31.18

# 或从已记录的 JSON/CSV 点表离线重算
E:\rm65\il_env\Scripts\python.exe E:\rm65\digital_twin\bottle_grasp\calibrate_dual_astra_handeye.py `
  --mode flange-pnp --points-file recorded_points.json
```

### 方式二：`board`（棋盘格内参 + 3~4 角点触碰 Kabsch 刚体配准）

适合需要同步标定镜头畸变内参 `K / dist` 的高精度场景：
1. 分别采集双相机多角度棋盘格图像（建议各 12~20 张）求解精确内参；
2. 将棋盘格平放固定在抓瓶桌面，双相机各拍 1 张同帧棋盘格图；
3. 用机械臂尖端依次轻触棋盘格 **3 ~ 4 个非共线内角点**，记录基座坐标写入 `touch.json`（含 `board_pts_3d` 与 `robot_touch_pts_3d`），经 Kabsch SVD 求解 `T_base_board` 并合成双目外参。

```powershell
E:\rm65\il_env\Scripts\python.exe E:\rm65\digital_twin\bottle_grasp\calibrate_dual_astra_handeye.py `
  --mode board --board-cols 9 --board-rows 6 --square-size-m 0.025 `
  --cam1-imgs "calib_imgs/cam1/*.png" --cam2-imgs "calib_imgs/cam2/*.png" `
  --cam1-board-img "calib_imgs/board_cam1.png" --cam2-board-img "calib_imgs/board_cam2.png" `
  --touch-file "calib_imgs/touch.json"
```

---

## 4. 无硬件快速自检命令

```powershell
E:\rm65\il_env\Scripts\python.exe E:\rm65\digital_twin\bottle_grasp\calibrate_dual_astra_handeye.py --selftest
E:\rm65\il_env\Scripts\python.exe E:\rm65\digital_twin\bottle_grasp\dual_cam_bottle_locator.py --selftest
```
