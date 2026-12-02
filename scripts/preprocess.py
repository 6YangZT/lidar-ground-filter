# -*- coding: utf-8 -*-
"""
预处理：空间裁剪 → 半径滤波去飞点 → 体素降采样

用法：
    python preprocess.py                    # 处理 frame_0000
    python preprocess.py --frame 12         # 指定帧
    python preprocess.py --all              # 全部帧
    python preprocess.py --frame 0 --save   # 保存 clean PCD

说明：
    输出 PCD 仅保留 x/y/z（Open3D 不解析 intensity 字段）。
    若后续算法需要反射强度特征，需改用自定义 PCD 读写。
"""
import argparse
import glob
import os
import time

import numpy as np
import open3d as o3d

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
PCD_DIR = os.path.join(DATA_DIR, "pcd")
CLEAN_DIR = os.path.join(DATA_DIR, "clean")

# 走廊场景裁剪范围（依据实测包围盒 x[-19.3,53.2] y[-3.8,1.2] z[-4.4,3.5]）
CROP_MIN = (-20.0, -4.0, -1.5)
CROP_MAX = (55.0, 2.0, 3.5)

VOXEL_SIZE = 0.05       # 体素边长 m（走廊细节与点数折中）
RADIUS = 0.5            # 半径滤波半径 m
MIN_PTS = 3             # 半径内最少邻居数，少于则判为孤立飞点


def preprocess(pcd_path, save=False):
    t0 = time.perf_counter()

    pcd = o3d.io.read_point_cloud(pcd_path)
    n_raw = len(pcd.points)
    if n_raw == 0:
        return None

    # 1) 空间裁剪
    bbox = o3d.geometry.AxisAlignedBoundingBox(CROP_MIN, CROP_MAX)
    pcd_crop = pcd.crop(bbox)
    n_crop = len(pcd_crop.points)

    # 2) 半径滤波去孤立飞点
    #    不用 statistical：雷达近密远疏，统计法在本数据上会稳定删掉近处约 46% 的有效点
    pcd_in, _ = pcd_crop.remove_radius_outlier(nb_points=MIN_PTS, radius=RADIUS)
    n_denoise = len(pcd_in.points)

    # 3) 体素降采样
    pcd_down = pcd_in.voxel_down_sample(VOXEL_SIZE)
    n_down = len(pcd_down.points)

    ms = (time.perf_counter() - t0) * 1000

    out_path = None
    if save:
        os.makedirs(CLEAN_DIR, exist_ok=True)
        name = os.path.basename(pcd_path).replace(".pcd", "_clean.pcd")
        out_path = os.path.join(CLEAN_DIR, name)
        o3d.io.write_point_cloud(out_path, pcd_down, write_ascii=False)

    return {
        "raw": n_raw, "crop": n_crop, "denoise": n_denoise, "down": n_down,
        "ms": ms, "pcd": pcd_down, "out": out_path,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frame", type=int, default=0)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--save", action="store_true")
    args = ap.parse_args()

    if args.all:
        files = sorted(glob.glob(os.path.join(PCD_DIR, "*.pcd")))
        rows = []
        t0 = time.perf_counter()
        for i, f in enumerate(files):
            r = preprocess(f, save=args.save)
            if r:
                rows.append((os.path.basename(f), r["raw"], r["crop"], r["denoise"], r["down"], r["ms"]))
            if (i + 1) % 50 == 0:
                print(f"  {i+1}/{len(files)}", flush=True)
        arr = np.array([r[4] for r in rows])
        print(f"\n批量完成 {len(rows)} 帧，总耗时 {time.perf_counter()-t0:.1f}s")
        print(f"降采样后点数 均值 {arr.mean():.0f}  最小 {arr.min()}  最大 {arr.max()}")
        return

    path = os.path.join(PCD_DIR, f"frame_{args.frame:04d}.pcd")
    print(f"输入: {path}\n")
    r = preprocess(path, save=args.save)
    if not r:
        print("读取失败或点云为空")
        return

    print("步骤                  点数        保留率")
    print("-" * 42)
    print(f"① 原始点云          {r['raw']:>8,}     100.0%")
    print(f"② 空间裁剪后        {r['crop']:>8,}     {r['crop']/r['raw']*100:5.1f}%")
    print(f"③ 去离群点后        {r['denoise']:>8,}     {r['denoise']/r['raw']*100:5.1f}%")
    print(f"④ 体素降采样后      {r['down']:>8,}     {r['down']/r['raw']*100:5.1f}%")
    print("-" * 42)
    print(f"耗时 {r['ms']:.1f} ms")
    if r["out"]:
        print(f"已保存: {r['out']}")


if __name__ == "__main__":
    main()
