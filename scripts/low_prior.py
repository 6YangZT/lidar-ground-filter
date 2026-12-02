# -*- coding: utf-8 -*-
"""
低点先验（low-point prior）—— 地面平面估计

为什么需要：
    走廊场景里雷达朝上拍到了大量天花板/上部墙面，实测一帧中
    z>=0 的结构点占 81%，真实地面（z<0）只占 19%。
    标准 RANSAC 找"内点最多的平面"，会被更大的上方平面吸走，
    把天花板当地面（地面占比 48%，但判的是上方）。
    TIN 的"每格最低点"种子也会取到上方结构的底部。

做法：
    1. XY 平面按较大网格（默认 3 m）分块
    2. 每块取 z 的低分位点（默认 5%），这些点大概率落在真实地面
    3. 用这些低点拟合平面（RANSAC 抗残余异常）
    4. 该平面即"地面参考面"，供两个算法使用

    分块要够大：格子小的时候每格最低点仍是局部结构的下沿，
    实测 1.5 m 网格估出的平面跑到上方（z@x=0 约 0.94），
    3.0 m 网格才能锁定下方真实地面（z@x=0 约 -0.05）。

合理性校验（重要）：
    低点只有十几个时，RANSAC 可能抽到近似共线的 3 个 (x,y)，
    平面病态、外推发散。实测 frame_0388 拟合出 z@x=0 = -10.85，
    而该帧最低点只有 -1.44。因此拟合后校验两条：
        · 平面在点云质心处的高度与 z 的 25% 分位相差不超过 1.5 m
        · 倾角不超过 45°
    任一不满足则回退到"全局 z 低分位点"拟合。
"""
import numpy as np
from sklearn.linear_model import LinearRegression, RANSACRegressor

PRIOR_CELL = 3.0            # 分块边长 m
PRIOR_QUANTILE = 0.05       # 每块取 z 的该分位点
PRIOR_FIT_THRESHOLD = 0.15  # 拟合时 RANSAC 残差阈值
RANDOM_STATE = 42

MAX_TILT_DEG = 45.0         # 平面倾角上限
MAX_HEIGHT_DEV = 1.5        # 质心处平面高度与 z 参考分位的最大偏差 m
FALLBACK_PERCENTILE = 15.0  # 回退时取 z 的该百分位以下的点


def grid_low_points(points, cell=PRIOR_CELL, quantile=PRIOR_QUANTILE):
    """XY 分块，每块取 z 的 quantile 分位点，返回索引"""
    keys = np.floor(points[:, :2] / cell).astype(np.int64)
    key = keys[:, 0] * 100003 + keys[:, 1]
    order = np.lexsort((points[:, 2], key))
    ks = key[order]
    _, starts, counts = np.unique(ks, return_index=True, return_counts=True)
    idx = []
    for s, c in zip(starts, counts):
        grp = order[s:s + c]                 # 该块已按 z 升序
        idx.append(grp[min(int(quantile * c), c - 1)])
    return np.array(idx, dtype=np.int64)


def _fit_plane(sub, fit_threshold, random_state):
    """在给定点集上拟合平面 z = a*x + b*y + c"""
    model = RANSACRegressor(
        estimator=LinearRegression(),
        residual_threshold=fit_threshold,
        min_samples=3,
        max_trials=1000,
        random_state=random_state,
    )
    model.fit(sub[:, :2], sub[:, 2])
    return model.estimator_.coef_.copy(), float(model.estimator_.intercept_)


def fit_ground_plane(points, cell=PRIOR_CELL, quantile=PRIOR_QUANTILE,
                     fit_threshold=PRIOR_FIT_THRESHOLD, random_state=RANDOM_STATE):
    """
    用低点拟合地面平面 z = a*x + b*y + c
    返回 (coef(2,), intercept)
    """
    z = points[:, 2]
    seeds = grid_low_points(points, cell, quantile)
    if len(seeds) < 3:
        seeds = np.arange(len(points))

    coef, intercept = _fit_plane(points[seeds], fit_threshold, random_state)

    # —— 合理性校验 ——
    centroid = points[:, :2].mean(axis=0)
    zp = float(coef @ centroid + intercept)
    zref = float(np.percentile(z, 25))
    tilt = float(np.degrees(np.arctan(np.hypot(coef[0], coef[1]))))

    if abs(zp - zref) > MAX_HEIGHT_DEV or tilt > MAX_TILT_DEG:
        low = z <= np.percentile(z, FALLBACK_PERCENTILE)
        sub = points[low]
        if len(sub) >= 3:
            coef, intercept = _fit_plane(sub, fit_threshold, random_state)

    return coef, intercept


def plane_height(points, coef, intercept):
    """各点在给定平面上的高度"""
    return points[:, :2] @ coef + intercept
