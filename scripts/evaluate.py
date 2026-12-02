# -*- coding: utf-8 -*-
"""
单帧评估：RANSAC vs 渐进 TIN

输出：
    1. 终端指标表（地面点数、占比、耗时、两算法差异）
    2. 六宫格对比图（上排 XY 俯视 / 下排 XZ 侧视）
    3. 可选：保存两算法的地面、非地面 PCD

说明：
    实测数据没有真值标签，因此不计算准确率 / 召回率 / IoU 精度指标。
    这里的"一致率"是两个算法互相比较的 Jaccard 系数，只反映算法间
    一致性，不代表谁更正确。

用法：
    python evaluate.py
    python evaluate.py --pcd data\\clean\\frame_0012_clean.pcd --save
"""
import argparse
import os
import sys
import time

import numpy as np
import open3d as o3d
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ransac_ground import ransac_ground          # noqa: E402
from tin_ground import tin_ground                # noqa: E402

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")

C_GROUND = "#1f77b4"
C_NONGROUND = "#d62728"


def load_points(path):
    pcd = o3d.io.read_point_cloud(path)
    pts = np.asarray(pcd.points, dtype=np.float64)
    if pts.size == 0:
        raise SystemExit(f"点云为空或读取失败: {path}")
    return pts


def save_split(pts, mask, out_dir, stem, tag):
    """保存地面/非地面 PCD，返回两个路径"""
    os.makedirs(out_dir, exist_ok=True)
    paths = []
    for name, sel in (("ground", mask), ("nonground", ~mask)):
        pc = o3d.geometry.PointCloud()
        pc.points = o3d.utility.Vector3dVector(pts[sel])
        p = os.path.join(out_dir, f"{stem}_{tag}_{name}.pcd")
        o3d.io.write_point_cloud(p, pc, write_ascii=False)
        paths.append(p)
    return paths


def split_diff(m_r, m_t):
    """返回 (都地面, 都非地面, 仅RANSAC, 仅TIN, 一致率)"""
    both_g = int((m_r & m_t).sum())
    both_ng = int((~m_r & ~m_t).sum())
    only_r = int((m_r & ~m_t).sum())
    only_t = int((~m_r & m_t).sum())
    union_g = both_g + only_r + only_t
    jaccard = both_g / union_g if union_g else 0.0
    return both_g, both_ng, only_r, only_t, jaccard


def plot_compare(pts, m_r, m_t, info_r, info_t, out_path):
    """
    生成六宫格对比图：
        上排 XY 俯视：原始 / RANSAC / TIN
        下排 XZ 侧视：原始 / RANSAC / TIN
    返回一致率
    """
    n = len(pts)
    both_g, both_ng, only_r, only_t, jaccard = split_diff(m_r, m_t)

    xl, yl, zl = pts[:, 0], pts[:, 1], pts[:, 2]
    xlim = (float(xl.min()) - 1, float(xl.max()) + 1)
    ylim = (float(yl.min()) - 1, float(yl.max()) + 1)
    zlim = (float(zl.min()) - 0.3, float(zl.max()) + 0.3)

    fig, axes = plt.subplots(2, 3, figsize=(18, 9.5))

    # —— 行 1：XY 俯视 ——
    ax = axes[0, 0]
    sc = ax.scatter(xl, yl, c=zl, cmap="viridis", s=2, linewidths=0, vmin=-1.5, vmax=1.5)
    ax.set_title(f"原始点云 XY  N={n:,}", fontsize=11)
    ax.set_ylabel("Y (m)")
    plt.colorbar(sc, ax=ax, label="Z (m)", fraction=0.046)

    # —— 行 2：XZ 侧视 ——
    ax = axes[1, 0]
    ax.scatter(xl, zl, c=zl, cmap="viridis", s=2, linewidths=0, vmin=-1.5, vmax=1.5)
    ax.set_title("原始点云 XZ（侧视）", fontsize=11)
    ax.set_ylabel("Z (m)")

    for col, mask, name, cnt, ratio in (
        (1, m_r, "RANSAC", info_r["n_ground"], info_r["ratio"]),
        (2, m_t, "渐进 TIN", info_t["n_ground"], info_t["ratio"]),
    ):
        ax = axes[0, col]
        ax.scatter(xl[~mask], yl[~mask], c=C_NONGROUND, s=1.2, linewidths=0,
                   label="非地面", zorder=2)
        ax.scatter(xl[mask], yl[mask], c=C_GROUND, s=3, linewidths=0,
                   label="地面", zorder=3)
        ax.set_title(f"{name}  地面 {cnt:,} ({ratio*100:.1f}%)", fontsize=11)
        ax.legend(markerscale=6, loc="upper right", fontsize=9)

        ax = axes[1, col]
        ax.scatter(xl[~mask], zl[~mask], c=C_NONGROUND, s=1.2, linewidths=0,
                   label="非地面", zorder=2)
        ax.scatter(xl[mask], zl[mask], c=C_GROUND, s=3, linewidths=0,
                   label="地面", zorder=3)
        ax.set_title(f"{name} XZ（侧视）", fontsize=11)
        ax.legend(markerscale=6, loc="upper right", fontsize=9)

    for ax in axes[0]:
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.set_xlabel("X (m)")
        ax.grid(alpha=0.3)
    for ax in axes[1]:
        ax.set_xlim(xlim)
        ax.set_ylim(zlim)
        ax.set_xlabel("X (m)")
        ax.grid(alpha=0.3)

    plt.suptitle(
        f"地面滤波对比：RANSAC vs 渐进 TIN    "
        f"一致率 {jaccard*100:.1f}%  |  仅RANSAC {only_r:,}  仅TIN {only_t:,}",
        fontsize=13,
    )
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, dpi=110, bbox_inches="tight")
    plt.close(fig)
    return jaccard


def main():
    ap = argparse.ArgumentParser(description="RANSAC vs 渐进 TIN 单帧对比")
    ap.add_argument("--pcd", default=os.path.join(DATA_DIR, "clean", "frame_0000_clean.pcd"))
    ap.add_argument("--threshold", type=float, default=0.20, help="RANSAC 残差阈值 m")
    ap.add_argument("--cell", type=float, default=1.5, help="TIN 种子网格 m")
    ap.add_argument("--seed-q", type=float, default=0.10, help="TIN 种子 z 分位")
    ap.add_argument("--dist", type=float, default=0.25, help="TIN 距离阈值 m")
    ap.add_argument("--angle", type=float, default=35.0, help="TIN 角度阈值 度")
    ap.add_argument("--margin", type=float, default=None, help="低点先验过滤余量 m；默认自适应")
    ap.add_argument("--no-low-prior", action="store_true", help="关闭低点先验（标准算法）")
    ap.add_argument("--save", action="store_true", help="保存分割结果 PCD")
    ap.add_argument("--no-plot", action="store_true", help="不出图")
    args = ap.parse_args()

    pts = load_points(args.pcd)
    n = len(pts)
    stem = os.path.splitext(os.path.basename(args.pcd))[0]

    t0 = time.perf_counter()
    m_r, info_r = ransac_ground(pts, residual_threshold=args.threshold,
                                low_prior=not args.no_low_prior)
    t_r = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    m_t, info_t = tin_ground(pts, cell_size=args.cell,
                             dist_threshold=args.dist, angle_threshold=args.angle,
                             seed_quantile=args.seed_q,
                             low_prior=not args.no_low_prior,
                             prior_margin=args.margin)
    t_t = (time.perf_counter() - t0) * 1000

    both_g, both_ng, only_r, only_t, jaccard = split_diff(m_r, m_t)

    print(f"输入        : {args.pcd}")
    print(f"总点数      : {n:,}\n")
    print(f"{'指标':<14}{'RANSAC':>16}{'渐进 TIN':>16}")
    print("-" * 46)
    print(f"{'地面点数':<14}{info_r['n_ground']:>16,}{info_t['n_ground']:>16,}")
    print(f"{'非地面点数':<12}{info_r['n_nonground']:>16,}{info_t['n_nonground']:>16,}")
    print(f"{'地面占比':<13}{info_r['ratio']*100:>15.1f}%{info_t['ratio']*100:>15.1f}%")
    print(f"{'耗时 (ms)':<13}{t_r:>16.1f}{t_t:>16.1f}")
    print("-" * 46)
    print(f"低点先验    : {'开启' if info_r['low_prior'] else '关闭'}（锁定真实地面，避免被上方大平面带偏）")
    print(f"RANSAC 平面  : z = {info_r['plane'][0]:+.5f}x {info_r['plane'][1]:+.5f}y "
          f"{info_r['plane'][2]:+.5f}   倾角 {info_r['tilt_deg']:.2f}°")
    print(f"TIN 种子/迭代: {info_t['n_seed']:,} 点 / {info_t['iters']} 轮\n")
    print("两算法差异（点数）:")
    print(f"  都判地面   : {both_g:>8,}")
    print(f"  都判非地面 : {both_ng:>8,}")
    print(f"  仅 RANSAC  : {only_r:>8,}")
    print(f"  仅 TIN     : {only_t:>8,}")
    print(f"  地面集一致率: {jaccard*100:.1f}%   (Jaccard，仅表示一致性)")

    if args.save:
        out = os.path.join(DATA_DIR, "result", "eval", stem)
        save_split(pts, m_r, out, stem, "ransac")
        save_split(pts, m_t, out, stem, "tin")
        print(f"\n已保存分割结果: {out}")

    if args.no_plot:
        return

    out_png = os.path.join(DATA_DIR, "preview", f"eval_{stem}.png")
    plot_compare(pts, m_r, m_t, info_r, info_t, out_png)
    print(f"对比图已保存: {out_png}")


if __name__ == "__main__":
    main()
