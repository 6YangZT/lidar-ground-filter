# -*- coding: utf-8 -*-
"""
RANSAC 全局平面拟合 —— 地面点云滤波（算法 A）

原理：
    假设整帧地面近似一个平面 z = a*x + b*y + c，
    用 RANSAC 随机采样 3 点拟合平面，统计内点，
    迭代保留内点最多的一组，内点即地面点。
    实现用 scikit-learn 的 RANSACRegressor。

低点先验（默认开启）：
    走廊场景里雷达朝上，天花板/上部墙面点占 81%，真实地面仅 19%。
    直接对全部点做 RANSAC 会被更大的上方平面吸走，把天花板判成地面。
    开启低点先验后，只在"XY 分块低点"上拟合平面（见 low_prior.py），
    平面锁定真实地面，再对全部点分类。
    关闭用 --no-low-prior，即标准全域 RANSAC。

注意（Numpy 2.x）：
    求"非地面点"不要用 np.setdiff1d(..., axis=)，2.x 已移除 axis 参数。
    本模块统一用布尔掩码取反，等价且更快。

单独运行：
    python ransac_ground.py                      # 低点先验模式
    python ransac_ground.py --no-low-prior       # 标准全域 RANSAC
    python ransac_ground.py --save
"""
import argparse
import os
import sys
import time

import numpy as np
import open3d as o3d
from sklearn.linear_model import LinearRegression, RANSACRegressor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from low_prior import fit_ground_plane, plane_height  # noqa: E402

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")

# 默认参数
RESIDUAL_THRESHOLD = 0.20   # 内点残差阈值 m（低点先验模式下走廊实测 0.20 最平衡）
MAX_TRIALS = 1000           # 标准模式 RANSAC 最大迭代
RANDOM_STATE = 42
USE_LOW_PRIOR = True        # 低点先验开关
SEED_CELL = 3.0             # 低点先验分块边长 m
SEED_QUANTILE = 0.05        # 每块取 z 的该分位点


def ransac_ground(points, residual_threshold=RESIDUAL_THRESHOLD,
                  max_trials=MAX_TRIALS, random_state=RANDOM_STATE,
                  low_prior=USE_LOW_PRIOR, seed_cell=SEED_CELL,
                  seed_quantile=SEED_QUANTILE):
    """
    参数:
        points: (N, 3) float ndarray，预处理后的点云
        low_prior: True=用分块低点估计平面；False=标准全点 RANSAC
    返回:
        ground_mask: (N,) bool，True=地面
        info: dict，平面参数与统计
    """
    n = len(points)
    if n < 3:
        return np.zeros(n, dtype=bool), {"n_ground": 0, "ratio": 0.0, "plane": None}

    if low_prior:
        coef, intercept = fit_ground_plane(
            points, cell=seed_cell, quantile=seed_quantile,
            random_state=random_state
        )
        a, b = coef
        c = intercept
        pred = plane_height(points, coef, intercept)
        ground_mask = np.abs(points[:, 2] - pred) < residual_threshold
    else:
        xy = points[:, :2]
        z = points[:, 2]
        model = RANSACRegressor(
            estimator=LinearRegression(),
            residual_threshold=residual_threshold,
            min_samples=3,
            max_trials=max_trials,
            random_state=random_state,
        )
        model.fit(xy, z)
        ground_mask = model.inlier_mask_.copy()
        a, b = model.estimator_.coef_
        c = model.estimator_.intercept_
        pred = model.predict(xy)

    # 平面倾角：法向量与竖直方向夹角，0° 表示完全水平
    tilt_deg = float(np.degrees(np.arctan(np.hypot(a, b))))

    resid = points[:, 2] - pred
    rms = float(np.sqrt(np.mean(resid[ground_mask] ** 2))) if ground_mask.any() else 0.0

    info = {
        "plane": (float(a), float(b), float(c)),
        "tilt_deg": tilt_deg,
        "rms": rms,
        "n_ground": int(ground_mask.sum()),
        "n_nonground": int((~ground_mask).sum()),
        "ratio": float(ground_mask.mean()),
        "threshold": float(residual_threshold),
        "low_prior": bool(low_prior),
        "seed_cell": float(seed_cell) if low_prior else None,
        "seed_quantile": float(seed_quantile) if low_prior else None,
    }
    return ground_mask, info


def _load_points(path):
    pcd = o3d.io.read_point_cloud(path)
    pts = np.asarray(pcd.points, dtype=np.float64)
    if pts.size == 0:
        raise SystemExit(f"点云为空或读取失败: {path}")
    return pts


def _save_split(pts, mask, out_dir, stem):
    os.makedirs(out_dir, exist_ok=True)
    g = o3d.geometry.PointCloud()
    g.points = o3d.utility.Vector3dVector(pts[mask])
    ng = o3d.geometry.PointCloud()
    ng.points = o3d.utility.Vector3dVector(pts[~mask])
    gp = os.path.join(out_dir, f"{stem}_ground.pcd")
    np_ = os.path.join(out_dir, f"{stem}_nonground.pcd")
    o3d.io.write_point_cloud(gp, g, write_ascii=False)
    o3d.io.write_point_cloud(np_, ng, write_ascii=False)
    return gp, np_


def main():
    ap = argparse.ArgumentParser(description="RANSAC 全局平面拟合地面滤波")
    ap.add_argument("--pcd", default=os.path.join(DATA_DIR, "clean", "frame_0000_clean.pcd"))
    ap.add_argument("--threshold", type=float, default=RESIDUAL_THRESHOLD)
    ap.add_argument("--no-low-prior", action="store_true",
                    help="关闭低点先验，使用标准全域 RANSAC")
    ap.add_argument("--seed-cell", type=float, default=SEED_CELL)
    ap.add_argument("--seed-q", type=float, default=SEED_QUANTILE)
    ap.add_argument("--save", action="store_true", help="保存地面/非地面 PCD")
    args = ap.parse_args()

    pts = _load_points(args.pcd)
    t0 = time.perf_counter()
    mask, info = ransac_ground(
        pts, residual_threshold=args.threshold,
        low_prior=not args.no_low_prior,
        seed_cell=args.seed_cell, seed_quantile=args.seed_q,
    )
    ms = (time.perf_counter() - t0) * 1000

    a, b, c = info["plane"]
    print(f"输入       : {args.pcd}")
    print(f"总点数     : {len(pts):,}")
    if info["low_prior"]:
        print(f"低点先验   : 开启  (分块 {info['seed_cell']:.1f} m / {info['seed_quantile']:.2f} 分位)")
    else:
        print("低点先验   : 关闭  (标准全域 RANSAC)")
    print(f"平面模型   : z = {a:+.5f}*x {b:+.5f}*y {c:+.5f}")
    print(f"平面倾角   : {info['tilt_deg']:.2f}°   (0°=水平)")
    print(f"内点 RMS   : {info['rms']*100:.2f} cm")
    print(f"地面点     : {info['n_ground']:,}  ({info['ratio']*100:.1f}%)")
    print(f"非地面点   : {info['n_nonground']:,}  ({(1-info['ratio'])*100:.1f}%)")
    print(f"耗时       : {ms:.1f} ms")

    if args.save:
        stem = os.path.splitext(os.path.basename(args.pcd))[0]
        gp, np_ = _save_split(pts, mask, os.path.join(DATA_DIR, "result", "ransac"), stem)
        print(f"已保存     : {gp}")
        print(f"             {np_}")


if __name__ == "__main__":
    main()
