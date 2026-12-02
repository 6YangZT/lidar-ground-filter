# -*- coding: utf-8 -*-
"""
批量跑完所有帧：RANSAC + 渐进 TIN，汇总成 CSV 与图表

输出：
    data/output/per_frame_metrics.csv   逐帧指标
    data/preview/batch_summary.png      三张汇总图

用法：
    python batch_run.py                     # 跑全部 clean/*.pcd
    python batch_run.py --limit 20          # 只跑前 20 帧（先验证流程）
    python batch_run.py --no-plot
"""
import argparse
import csv
import glob
import os
import sys
import time

import numpy as np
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
CLEAN_DIR = os.path.join(DATA_DIR, "clean")
OUT_DIR = os.path.join(DATA_DIR, "output")


def main():
    ap = argparse.ArgumentParser(description="批量双算法对比")
    ap.add_argument("--clean-dir", default=CLEAN_DIR)
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 帧，0=全部")
    ap.add_argument("--threshold", type=float, default=0.20)
    ap.add_argument("--cell", type=float, default=1.5)
    ap.add_argument("--seed-q", type=float, default=0.10)
    ap.add_argument("--dist", type=float, default=0.25)
    ap.add_argument("--angle", type=float, default=35.0)
    ap.add_argument("--margin", type=float, default=None)
    ap.add_argument("--no-low-prior", action="store_true")
    ap.add_argument("--no-plot", action="store_true")
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.clean_dir, "*.pcd")))
    if args.limit > 0:
        files = files[: args.limit]
    if not files:
        raise SystemExit(f"没有找到 PCD：{args.clean_dir}（先跑 preprocess.py --all --save）")

    import open3d as o3d

    os.makedirs(OUT_DIR, exist_ok=True)
    rows = []
    t_start = time.perf_counter()

    for i, f in enumerate(files):
        pts = np.asarray(o3d.io.read_point_cloud(f).points, dtype=np.float64)
        if pts.size == 0:
            continue

        t0 = time.perf_counter()
        m_r, _ = ransac_ground(pts, residual_threshold=args.threshold,
                               low_prior=not args.no_low_prior)
        t_r = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        m_t, _ = tin_ground(pts, cell_size=args.cell,
                            dist_threshold=args.dist, angle_threshold=args.angle,
                            seed_quantile=args.seed_q,
                            low_prior=not args.no_low_prior,
                            prior_margin=args.margin)
        t_t = (time.perf_counter() - t0) * 1000

        both = int((m_r & m_t).sum())
        only_r = int((m_r & ~m_t).sum())
        only_t = int((~m_r & m_t).sum())
        union_g = both + only_r + only_t

        rows.append({
            "frame": os.path.basename(f).replace("_clean.pcd", ""),
            "n_points": len(pts),
            "ransac_ground": int(m_r.sum()),
            "ransac_ratio": round(float(m_r.mean()), 4),
            "ransac_ms": round(t_r, 1),
            "tin_ground": int(m_t.sum()),
            "tin_ratio": round(float(m_t.mean()), 4),
            "tin_ms": round(t_t, 1),
            "both_ground": both,
            "only_ransac": only_r,
            "only_tin": only_t,
            "jaccard": round(both / union_g, 4) if union_g else 0.0,
        })

        if (i + 1) % 20 == 0 or i + 1 == len(files):
            print(f"  {i+1}/{len(files)}  最近一帧 RANSAC {t_r:.0f}ms / TIN {t_t:.0f}ms", flush=True)

    if not rows:
        raise SystemExit("没有成功处理任何帧")

    csv_path = os.path.join(OUT_DIR, "per_frame_metrics.csv")
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    r_ratio = np.array([r["ransac_ratio"] for r in rows])
    t_ratio = np.array([r["tin_ratio"] for r in rows])
    r_ms = np.array([r["ransac_ms"] for r in rows])
    t_ms = np.array([r["tin_ms"] for r in rows])
    jac = np.array([r["jaccard"] for r in rows])

    print(f"\n完成 {len(rows)} 帧，总耗时 {time.perf_counter()-t_start:.1f}s")
    print(f"CSV: {csv_path}\n")
    print(f"{'指标':<16}{'RANSAC':>12}{'渐进 TIN':>12}")
    print("-" * 42)
    print(f"{'地面占比 均值':<14}{r_ratio.mean()*100:>11.1f}%{t_ratio.mean()*100:>11.1f}%")
    print(f"{'地面占比 标准差':<12}{r_ratio.std()*100:>11.1f}%{t_ratio.std()*100:>11.1f}%")
    print(f"{'地面占比 范围':<12}{r_ratio.min()*100:>7.1f}~{r_ratio.max()*100:.1f}%{t_ratio.min()*100:>8.1f}~{t_ratio.max()*100:.1f}%")
    print(f"{'耗时 均值 (ms)':<12}{r_ms.mean():>12.1f}{t_ms.mean():>12.1f}")
    print(f"{'耗时 最大 (ms)':<12}{r_ms.max():>12.1f}{t_ms.max():>12.1f}")
    print(f"{'一致率 均值':<14}{jac.mean()*100:>11.1f}%")

    if args.no_plot:
        return

    idx = np.arange(len(rows))
    fig, axes = plt.subplots(3, 1, figsize=(13, 10), sharex=True)

    axes[0].plot(idx, r_ratio * 100, label="RANSAC", color="#1f77b4", lw=1.2)
    axes[0].plot(idx, t_ratio * 100, label="渐进 TIN", color="#d62728", lw=1.2)
    axes[0].set_ylabel("地面占比 (%)")
    axes[0].set_title("逐帧地面点占比", fontsize=12)
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(idx, r_ms, label="RANSAC", color="#1f77b4", lw=1.2)
    axes[1].plot(idx, t_ms, label="渐进 TIN", color="#d62728", lw=1.2)
    axes[1].set_ylabel("耗时 (ms)")
    axes[1].set_title("逐帧算法耗时", fontsize=12)
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    axes[2].plot(idx, [r["only_ransac"] for r in rows], label="仅 RANSAC 判地面", color="#ff7f0e", lw=1.2)
    axes[2].plot(idx, [r["only_tin"] for r in rows], label="仅 TIN 判地面", color="#9467bd", lw=1.2)
    axes[2].set_ylabel("点数")
    axes[2].set_xlabel("帧序号")
    axes[2].set_title("逐帧分割差异", fontsize=12)
    axes[2].legend()
    axes[2].grid(alpha=0.3)

    plt.tight_layout()
    png = os.path.join(DATA_DIR, "preview", "batch_summary.png")
    plt.savefig(png, dpi=110, bbox_inches="tight")
    print(f"汇总图: {png}")


if __name__ == "__main__":
    main()
