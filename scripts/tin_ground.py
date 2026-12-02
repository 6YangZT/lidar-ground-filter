# -*- coding: utf-8 -*-
"""
渐进式 TIN（三角网）地面滤波 —— 算法 B

原理（Axelsson 简化版）：
    1. XY 平面按网格划分，每格取 z 的指定分位点作为地面种子点
    2. 对种子点建 Delaunay 三角网，得到初始地面模型
    3. 对每个未分类点：找它落在哪个三角形内，
       计算到该三角形平面的垂直距离 d 与三角形法向的倾角 θ
    4. d < 距离阈值 且 θ < 角度阈值 → 判为地面，加入地面集
    5. 重建三角网，重复 3-4，直到没有新点加入或达到迭代上限

    与 RANSAC 的区别：地面模型是"分片三角面"而不是单一平面，
    因此能贴合坡道、门槛、轻微起伏。

低点先验（默认开启）：
    走廊场景雷达朝上，上方结构点占 81%，TIN 的"每格最低点"种子会取到
    上方结构的底沿，三角网跨越上下两层，判断失效（实测地面只剩 11%）。
    开启后先用分块低点估计地面平面（low_prior.py），只保留该平面
    以上 margin（默认 0.8 m）以内的点做 TIN，再把结果映射回全点。

依赖：scipy.spatial.Delaunay

单独运行：
    python tin_ground.py
    python tin_ground.py --no-low-prior
    python tin_ground.py --save
"""
import argparse
import os
import sys
import time

import numpy as np
import open3d as o3d
from scipy.spatial import Delaunay

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from low_prior import fit_ground_plane, plane_height  # noqa: E402

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")

# 默认参数
CELL_SIZE = 1.5          # 种子点网格边长 m
DIST_THRESHOLD = 0.25    # 点到三角面垂直距离阈值 m
ANGLE_THRESHOLD = 35.0   # 三角面法向与竖直方向夹角阈值（度）
SEED_QUANTILE = 0.10     # 种子取每格 z 的该分位；0=最低点（标准做法）
MAX_ITER = 15            # 最大迭代轮数
USE_LOW_PRIOR = True     # 低点先验开关
PRIOR_MARGIN = None      # None=按残差自适应；也可给固定值（如 0.8）
MARGIN_PERCENTILE = 45.0 # 自适应：取相对平面高度的该百分位作为余量
MARGIN_MIN = 0.3
MARGIN_MAX = 0.8
PRIOR_CELL = 3.0         # 低点先验分块边长 m
PRIOR_QUANTILE = 0.05    # 每块取 z 的该分位点


def _grid_seeds(points, cell_size, quantile=0.0):
    """
    XY 网格选种子点，返回索引。

    quantile=0   取每格 z 最低点（Axelsson 原始做法，要求点云已充分去噪）
    quantile>0   取每格 z 的该分位点，用于绕开穿地噪点
    """
    keys = np.floor(points[:, :2] / cell_size).astype(np.int64)
    key = keys[:, 0] * 100003 + keys[:, 1]
    order = np.lexsort((points[:, 2], key))
    ks = key[order]
    _, starts, counts = np.unique(ks, return_index=True, return_counts=True)
    out = []
    for s, c in zip(starts, counts):
        grp = order[s:s + c]           # 该格已按 z 升序
        out.append(grp[min(int(quantile * c), c - 1)])
    return np.array(out, dtype=np.int64)


def _unique_xy_lowest(points, decimals=4):
    """按 XY 去重，每个 XY 位置只保留 z 最低的点，返回索引"""
    order = np.argsort(points[:, 2], kind="stable")
    sp = points[order]
    xy = np.round(sp[:, :2], decimals)
    _, first = np.unique(xy, axis=0, return_index=True)
    return order[first]


def _tin_core(points, cell_size, dist_threshold, angle_threshold,
              seed_quantile, max_iter):
    """纯 TIN 迭代，返回 (mask, 种子数, 迭代轮数)"""
    n = len(points)
    mask = np.zeros(n, dtype=bool)
    if n < 3:
        return mask, 0, 0

    seed_idx = _grid_seeds(points, cell_size, seed_quantile)
    mask[seed_idx] = True
    n_seed = int(mask.sum())

    iters = 0
    for it in range(max_iter):
        iters = it + 1

        gidx = np.where(mask)[0]
        if len(gidx) < 3:
            break

        # 同一 XY 只留最低点，避免 Delaunay 重复点报错
        keep = _unique_xy_lowest(points[gidx])
        gidx_u = gidx[keep]
        g = points[gidx_u]
        if len(g) < 3:
            break

        try:
            tri = Delaunay(g[:, :2])
        except Exception:
            break

        cand_idx = np.where(~mask)[0]
        if len(cand_idx) == 0:
            break

        cand = points[cand_idx]
        simp = tri.find_simplex(cand[:, :2])
        inside = simp >= 0
        if not inside.any():
            break

        s = tri.simplices[simp[inside]]
        v0, v1, v2 = g[s[:, 0]], g[s[:, 1]], g[s[:, 2]]

        nv = np.cross(v1 - v0, v2 - v0)
        nl = np.linalg.norm(nv, axis=1, keepdims=True)
        nl[nl == 0] = 1e-12
        nv = nv / nl

        p = cand[inside]
        d = np.abs(np.einsum("ij,ij->i", p - v0, nv))
        cos_t = np.abs(nv[:, 2])
        ang = np.degrees(np.arccos(np.clip(cos_t, 0.0, 1.0)))

        ok = (d < dist_threshold) & (ang < angle_threshold)
        new_idx = cand_idx[inside][ok]
        if len(new_idx) == 0:
            break

        mask[new_idx] = True

    return mask, n_seed, iters


def tin_ground(points, cell_size=CELL_SIZE, dist_threshold=DIST_THRESHOLD,
               angle_threshold=ANGLE_THRESHOLD, seed_quantile=SEED_QUANTILE,
               max_iter=MAX_ITER, low_prior=USE_LOW_PRIOR,
               prior_margin=PRIOR_MARGIN, prior_cell=PRIOR_CELL,
               prior_quantile=PRIOR_QUANTILE):
    """
    参数:
        points: (N, 3) float ndarray
        low_prior: True=先用低点估计地面平面并过滤上方结构
    返回:
        ground_mask: (N,) bool
        info: dict
    """
    n = len(points)
    mask = np.zeros(n, dtype=bool)
    n_seed = 0
    iters = 0
    n_cand = n
    margin = None

    if n >= 3:
        if low_prior:
            coef, intercept = fit_ground_plane(
                points, cell=prior_cell, quantile=prior_quantile
            )
            pz = plane_height(points, coef, intercept)
            h = points[:, 2] - pz
            # 余量自适应：某些帧平面偏低时，固定 0.8 m 会让候选点占 100%，
            # 过滤失效、三角网过度扩张（实测 frame_0120 地面占比 70%）。
            if prior_margin is None:
                margin = float(np.clip(np.percentile(h, MARGIN_PERCENTILE),
                                       MARGIN_MIN, MARGIN_MAX))
            else:
                margin = float(prior_margin)
            keep = h < margin
            n_cand = int(keep.sum())
            if n_cand >= 3:
                sub_mask, n_seed, iters = _tin_core(
                    points[keep], cell_size, dist_threshold,
                    angle_threshold, seed_quantile, max_iter
                )
                mask[keep] = sub_mask
        else:
            mask, n_seed, iters = _tin_core(
                points, cell_size, dist_threshold,
                angle_threshold, seed_quantile, max_iter
            )

    info = {
        "n_ground": int(mask.sum()),
        "n_nonground": int((~mask).sum()),
        "ratio": float(mask.mean()) if n else 0.0,
        "n_seed": n_seed,
        "iters": iters,
        "cell_size": float(cell_size),
        "seed_quantile": float(seed_quantile),
        "dist_threshold": float(dist_threshold),
        "angle_threshold": float(angle_threshold),
        "low_prior": bool(low_prior),
        "prior_margin": float(margin) if (low_prior and margin is not None) else None,
        "n_candidate": n_cand,
    }
    return mask, info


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
    ap = argparse.ArgumentParser(description="渐进式 TIN 地面滤波")
    ap.add_argument("--pcd", default=os.path.join(DATA_DIR, "clean", "frame_0000_clean.pcd"))
    ap.add_argument("--cell", type=float, default=CELL_SIZE)
    ap.add_argument("--seed-q", type=float, default=SEED_QUANTILE,
                    help="种子取每格 z 的分位，0=最低点")
    ap.add_argument("--dist", type=float, default=DIST_THRESHOLD)
    ap.add_argument("--angle", type=float, default=ANGLE_THRESHOLD)
    ap.add_argument("--no-low-prior", action="store_true",
                    help="关闭低点先验，直接在全部点上建 TIN")
    ap.add_argument("--margin", type=float, default=PRIOR_MARGIN,
                    help="低点先验过滤余量 m；不传=按残差自适应")
    ap.add_argument("--save", action="store_true")
    args = ap.parse_args()

    pts = _load_points(args.pcd)
    t0 = time.perf_counter()
    mask, info = tin_ground(
        pts, cell_size=args.cell, dist_threshold=args.dist,
        angle_threshold=args.angle, seed_quantile=args.seed_q,
        low_prior=not args.no_low_prior, prior_margin=args.margin,
    )
    ms = (time.perf_counter() - t0) * 1000

    print(f"输入       : {args.pcd}")
    print(f"总点数     : {len(pts):,}")
    if info["low_prior"]:
        print(f"低点先验   : 开启  (余量 {info['prior_margin']} m，候选 {info['n_candidate']:,} 点)")
    else:
        print("低点先验   : 关闭  (直接全点建 TIN)")
    print(f"参数       : 网格 {info['cell_size']} m | 种子分位 {info['seed_quantile']} | "
          f"距离 {info['dist_threshold']} m | 角度 {info['angle_threshold']}°")
    print(f"种子点     : {info['n_seed']:,}")
    print(f"迭代轮数   : {info['iters']}")
    print(f"地面点     : {info['n_ground']:,}  ({info['ratio']*100:.1f}%)")
    print(f"非地面点   : {info['n_nonground']:,}  ({(1-info['ratio'])*100:.1f}%)")
    print(f"耗时       : {ms:.1f} ms")

    if args.save:
        stem = os.path.splitext(os.path.basename(args.pcd))[0]
        gp, np_ = _save_split(pts, mask, os.path.join(DATA_DIR, "result", "tin"), stem)
        print(f"已保存     : {gp}")
        print(f"             {np_}")


if __name__ == "__main__":
    main()
