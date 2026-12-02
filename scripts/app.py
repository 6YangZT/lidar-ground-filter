# -*- coding: utf-8 -*-
"""
Gradio 前端：激光雷达地面滤波算法对比

对应方案书「前端四层」：
    ① 视图层  原始 / RANSAC / TIN 对比（以 2D 静态图呈现）
    ② 控制层  上传或选择 PCD、参数调节、运行、结果保存
    ③ 指标层  地面/非地面点数、占比、耗时、两算法一致率
    ④ 日志层  加载、算法、异常信息

说明：
    Gradio 网页无法嵌入 Open3D 的 3D 窗口，所以本界面只做
    2D 预览 + 文本指标 + PCD 下载。真实 3D 查看用 Open3D 独立窗口：
        python -c "import open3d as o3d; o3d.visualization.draw_geometries([o3d.io.read_point_cloud(r'路径')])"

运行：
    python app.py
    浏览器打开 http://127.0.0.1:7860
"""
import os
import sys
import time
import traceback

import gradio as gr
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ransac_ground import ransac_ground          # noqa: E402
from tin_ground import tin_ground                # noqa: E402
from evaluate import load_points, plot_compare, save_split, split_diff  # noqa: E402
from preprocess import preprocess as run_preprocess                    # noqa: E402

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
CLEAN_DIR = os.path.join(DATA_DIR, "clean")
OUT_ROOT = os.path.join(DATA_DIR, "result", "app")


def list_frames():
    if not os.path.isdir(CLEAN_DIR):
        return []
    return sorted(f for f in os.listdir(CLEAN_DIR) if f.lower().endswith(".pcd"))


def run_filter(upload_path, frame_name, threshold, cell, dist, angle, use_prior,
               auto_prep, progress=gr.Progress()):
    logs = []

    def log(msg):
        logs.append(f"[{time.strftime('%H:%M:%S')}] {msg}")

    empty_table = []
    try:
        # —— ② 控制层：确定输入 ——
        if upload_path:
            path = upload_path
            log(f"读取上传文件：{os.path.basename(path)}")
        elif frame_name:
            path = os.path.join(CLEAN_DIR, frame_name)
            log(f"读取数据集帧：{frame_name}")
        else:
            return empty_table, None, None, "未选择输入：请上传 PCD 或从下拉框选一帧", "⚠️ 等待输入"

        progress(0.05, desc="读取点云")
        if auto_prep:
            pr = run_preprocess(path, save=False)
            if not pr:
                raise ValueError("预处理失败：点云为空或读取异常")
            pts = np.asarray(pr["pcd"].points, dtype=np.float64)
            log(f"自动预处理：原始 {pr['raw']:,} → 裁剪 {pr['crop']:,} → "
                f"去飞点 {pr['denoise']:,} → 降采样 {pr['down']:,}")
        else:
            pts = load_points(path)
        n = len(pts)
        log(f"点数 {n:,}　X[{pts[:,0].min():.1f},{pts[:,0].max():.1f}] "
            f"Y[{pts[:,1].min():.1f},{pts[:,1].max():.1f}] "
            f"Z[{pts[:,2].min():.1f},{pts[:,2].max():.1f}]")

        stem = os.path.splitext(os.path.basename(path))[0]

        progress(0.25, desc="RANSAC 全局平面拟合")
        t0 = time.perf_counter()
        m_r, info_r = ransac_ground(pts, residual_threshold=threshold, low_prior=use_prior)
        t_r = (time.perf_counter() - t0) * 1000
        log(f"RANSAC：地面 {info_r['n_ground']:,} ({info_r['ratio']*100:.1f}%)　"
            f"{t_r:.1f} ms　倾角 {info_r['tilt_deg']:.2f}°")

        progress(0.55, desc="渐进式 TIN")
        t0 = time.perf_counter()
        m_t, info_t = tin_ground(pts, cell_size=cell, dist_threshold=dist,
                                 angle_threshold=angle, low_prior=use_prior)
        t_t = (time.perf_counter() - t0) * 1000
        log(f"TIN：地面 {info_t['n_ground']:,} ({info_t['ratio']*100:.1f}%)　"
            f"{t_t:.1f} ms　种子 {info_t['n_seed']}　{info_t['iters']} 轮")

        both_g, both_ng, only_r, only_t, jac = split_diff(m_r, m_t)
        log(f"一致率 {jac*100:.1f}%　都地面 {both_g:,}　仅RANSAC {only_r:,}　仅TIN {only_t:,}")

        # —— ③ 指标层 ——
        rows = [
            ["地面点数", f"{info_r['n_ground']:,}", f"{info_t['n_ground']:,}"],
            ["非地面点数", f"{info_r['n_nonground']:,}", f"{info_t['n_nonground']:,}"],
            ["地面占比", f"{info_r['ratio']*100:.1f}%", f"{info_t['ratio']*100:.1f}%"],
            ["耗时 (ms)", f"{t_r:.1f}", f"{t_t:.1f}"],
            ["都判地面", f"{both_g:,}", f"{both_g:,}"],
            ["仅本方判地面", f"{only_r:,}", f"{only_t:,}"],
            ["两算法一致率", f"{jac*100:.1f}%", f"{jac*100:.1f}%"],
        ]

        # —— ① 视图层 ——
        progress(0.85, desc="生成对比图")
        out_dir = os.path.join(OUT_ROOT, stem)
        os.makedirs(out_dir, exist_ok=True)
        png = os.path.join(out_dir, f"{stem}_compare.png")
        plot_compare(pts, m_r, m_t, info_r, info_t, png)
        log(f"对比图：{png}")

        files = []
        files += save_split(pts, m_r, out_dir, stem, "ransac")
        files += save_split(pts, m_t, out_dir, stem, "tin")
        log(f"结果 PCD：{len(files)} 个 → {out_dir}")

        progress(1.0, desc="完成")
        status = f"✅ **{os.path.basename(path)}**　点数 {n:,}　一致率 {jac*100:.1f}%"
        return rows, png, files, "\n".join(logs), status

    except Exception as e:
        log(f"❌ 异常：{e}")
        logs.append(traceback.format_exc())
        return empty_table, None, None, "\n".join(logs), f"❌ 失败：{e}"


def build_ui():
    frames = list_frames()

    with gr.Blocks(title="激光雷达地面滤波算法对比") as demo:
        gr.Markdown(
            "# 激光雷达地面滤波算法对比\n"
            "**RANSAC 全局平面** vs **渐进式 TIN**　｜　"
            "上传 PCD 或选择数据集帧 → 双算法分割 → 指标与对比图"
        )

        with gr.Row():
            with gr.Column(scale=1, min_width=330):
                gr.Markdown("### ① 控制层")
                upload = gr.File(label="上传 PCD", file_types=[".pcd"], type="filepath")
                frame = gr.Dropdown(
                    label="或选择数据集帧",
                    choices=frames,
                    value=(frames[0] if frames else None),
                    interactive=True,
                )
                auto_prep = gr.Checkbox(
                    value=False,
                    label="上传原始 PCD 时自动预处理",
                    info="选 clean 帧不用勾；上传 data\\pcd 下的原始帧时勾上",
                )
                with gr.Accordion("算法参数", open=False):
                    threshold = gr.Slider(0.05, 0.50, value=0.20, step=0.01,
                                          label="RANSAC 残差阈值 (m)")
                    cell = gr.Slider(0.5, 3.0, value=1.5, step=0.1,
                                     label="TIN 种子网格 (m)")
                    dist = gr.Slider(0.05, 0.50, value=0.25, step=0.01,
                                     label="TIN 距离阈值 (m)")
                    angle = gr.Slider(10, 60, value=35, step=1,
                                      label="TIN 角度阈值 (°)")
                    prior = gr.Checkbox(value=True, label="启用低点先验（推荐）")
                run_btn = gr.Button("开始分割", variant="primary", size="lg")
                gr.Markdown(
                    "> 网页端不做 3D 渲染，只出 2D 对比图与指标。\n"
                    "> 3D 查看请用 Open3D 独立窗口打开下载的 PCD。"
                )

            with gr.Column(scale=2):
                gr.Markdown("### ③ 指标层")
                status = gr.Markdown("等待运行…")
                table = gr.Dataframe(
                    headers=["指标", "RANSAC", "渐进 TIN"],
                    value=[],
                    interactive=False,
                    wrap=True,
                )

        with gr.Row():
            with gr.Column():
                gr.Markdown("### ② 视图层")
                image = gr.Image(
                    label="对比图：上排 XY 俯视 / 下排 XZ 侧视（点击图片可全屏查看）",
                    type="filepath",
                    height=600,
                )

        with gr.Row():
            with gr.Column():
                gr.Markdown("### 结果下载")
                files = gr.File(
                    label="分割结果 PCD（地面 / 非地面）",
                    file_count="multiple",
                    interactive=False,
                )
            with gr.Column():
                gr.Markdown("### ④ 日志层")
                logs = gr.Textbox(label="运行日志", lines=12, interactive=False)

        run_btn.click(
            fn=run_filter,
            inputs=[upload, frame, threshold, cell, dist, angle, prior, auto_prep],
            outputs=[table, image, files, logs, status],
        )

    return demo


if __name__ == "__main__":
    build_ui().launch(
        server_name="127.0.0.1",
        server_port=7860,
        inbrowser=True,
        show_error=True,
    )
