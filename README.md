# 激光雷达点云地面滤波：RANSAC vs 渐进 TIN

在室内走廊场景下实现并对比两种地面分割算法，重点解决**"上方结构占多数时，地面平面被天花板抢走"**这一实际问题。

![算法对比](docs/images/comparison.png)

> 上排为 XY 俯视、下排为 XZ 侧视。蓝色为判定的地面点，红色为非地面点。左列为原始点云，中间为 RANSAC，右列为渐进 TIN。

---

## 问题背景

这是一段室内走廊的激光雷达数据，雷达朝向**略微向上**，导致每帧点云里：

- `z >= 0` 的天花板与上部墙面点约占 **81%**
- 真实地面（`z < 0`）只剩约 **19%**

直接套用教科书算法会稳定失效：

| 算法 | 无先验时的表现 |
|---|---|
| 标准 RANSAC 全域拟合 | 被点数更多的上方平面吸走，把**天花板**判成地面（地面占比 48%，但判的是上方） |
| 标准渐进 TIN | "每格取最低点"的种子落到上方结构底沿，三角网跨越上下两层，真实地面只剩 **11%** |

这不是参数没调好，而是两种算法的前提假设在此场景下都不成立——它们都默认"最低的大片平面就是地面"。

## 解决方案：低点先验

`low_prior.py` 提供了一个与具体算法解耦的地面参考面估计：

1. XY 平面按 **3 m** 网格分块（格子要够大，1.5 m 时每格最低点仍是局部结构下沿，估出的平面会跑到上方）
2. 每块取 `z` 的 **5% 分位点**作为该块候选地面点
3. 用 RANSAC 在这些低点上拟合平面 `z = ax + by + c`
4. **合理性校验**：平面在质心处的高度与 `z` 的 25% 分位相差不超过 1.5 m，倾角不超过 45°；任一不满足则回退到"全局 `z` 低分位点"重新拟合

第 4 步是必需的。低点只有十几个时，RANSAC 可能抽到近似共线的 3 个点，平面病态、外推发散——实测某一帧拟合出 `z@x=0 = -10.85`，而该帧真实最低点只有 `-1.44`。

两个算法共用这个参考面，再各自分类，因此先验逻辑只需维护一份。

## 两个算法

### A. RANSAC 全局平面拟合（`ransac_ground.py`）

用低点先验估计出平面后，计算所有点到该平面的垂直距离，小于残差阈值（默认 **0.20 m**）判为地面。

模型是**单一平面**，因此无法贴合坡道、门槛、轻微起伏——这是它与 TIN 差距的来源。

### B. 渐进式三角网 TIN（`tin_ground.py`）

Axelsson 算法的简化实现：

1. XY 按 **1.5 m** 网格分块，每格取 `z` 的 **10% 分位点**作为地面种子
2. 对种子建 Delaunay 三角网，得到初始地面模型
3. 对每个未分类点，找到所在三角形，计算到三角面的垂直距离 `d` 与三角面法向倾角 `θ`
4. `d < 0.25 m` 且 `θ < 35°` → 判为地面，加入地面集
5. 重建三角网，重复 3–4，直到无新点加入或达到 15 轮上限

地面模型是**分片三角面**而非单一平面，因此能贴合起伏地形。

低点先验在这里的作用是**收紧候选集**：只保留参考面上方 `margin` 以内的点参与 TIN，把上方结构整体排除。`margin` 默认按残差自适应（取 45% 分位，限制在 0.3–0.8 m），因为固定值在某些帧会让候选点占 100%，过滤失效。

## 实测结果

464 帧走廊数据的逐帧统计（`batch_run.py` 产出）：

| 指标 | RANSAC | 渐进 TIN |
|---|---|---|
| 平均地面点数 | 1,097 | 1,064 |
| 平均地面占比 | 20.0% | 20.0% |
| 平均耗时 | **15.8 ms** | 96.6 ms |
| 耗时区间 | 6.3 – 55.6 ms | 42.4 – 255.2 ms |
| 平均每帧点数 | 5,376 | 5,376 |

**TIN 比 RANSAC 慢约 6 倍**，符合预期：每轮迭代都要重建 Delaunay 三角网并做逐点落在判定。

![批量统计](docs/images/batch_summary.png)

一个值得注意的现象：两者地面**占比完全相同（都是 20.0%）**，但地面点集的 **Jaccard 一致率平均只有 42%**（区间 14%–61%）。

这说明"占比相同"不等于"判的是同一批点"。单平面模型倾向于把贴着地面的薄层整片收进来，TIN 则沿起伏分片延伸——两者在走廊两侧墙根、门槛等位置产生系统性分歧。

需要明确的是：**这批数据没有人工标注真值**，所以这里只报告算法间的一致性，不能等同于准确率。谁更"对"，需要标注数据才能回答。

## 快速开始

```bash
git clone git@github.com:6YangZT/lidar-ground-filter.git
cd lidar-ground-filter
pip install -r requirements.txt
```

数据目录 `data/` 未纳入版本库（体积大且可重新生成），需要自行准备 PCD 放到 `data/pcd/`，或从 ROS bag 转换：

```bash
python scripts/bag_to_pcd.py --help
```

走一遍完整流程：

```bash
# 1. 预处理：裁剪 + 去飞点 + 体素降采样
python scripts/preprocess.py --frame 0 --save

# 2. 单帧对比：终端指标表 + 六宫格对比图
python scripts/evaluate.py

# 3. 批量跑完全部帧，输出 CSV 与汇总图
python scripts/batch_run.py
```

Windows 下可用 `run.bat` 包装，它会调用配置好的 conda 环境：

```bat
run.bat scripts\evaluate.py
run.bat scripts\batch_run.py --limit 20
```

## 目录结构

```
L-project/
├── run.bat                    # Windows 启动包装（指定 conda 解释器）
├── requirements.txt
├── docs/images/               # README 用图
├── scripts/
│   ├── preprocess.py          # 裁剪 → 半径滤波 → 体素降采样
│   ├── low_prior.py           # 低点先验：地面参考面估计 + 校验
│   ├── ransac_ground.py       # 算法 A：RANSAC 全局平面
│   ├── tin_ground.py          # 算法 B：渐进 TIN
│   ├── evaluate.py            # 单帧对比、指标表、六宫格图
│   ├── batch_run.py           # 批量运行与汇总统计
│   ├── bag_to_pcd.py          # ROS bag → PCD
│   └── app.py                 # Gradio 前端（上传 PCD、调参、出图）
└── data/                      # 不入库：pcd/ raw/ clean/ output/ preview/ result/
```

## 预处理参数

`preprocess.py` 中的取值针对本段走廊的实测包围盒（`x[-19.3, 53.2] y[-3.8, 1.2] z[-4.4, 3.5]`）设定：

| 参数 | 值 | 说明 |
|---|---|---|
| 裁剪范围 | `x[-20,55] y[-4,2] z[-1.5,3.5]` | 去掉场景外的远处噪点 |
| 半径滤波 | `r=0.5 m, k=3` | 少于 3 个邻居判为孤立飞点 |
| 体素边长 | `0.05 m` | 走廊细节与点数的折中 |

改用统计滤波（`remove_statistical_outlier`）在本数据上会稳定删掉近处约 46% 的有效点——雷达近密远疏，统计法会把密集区误判为异常。

## 各脚本独立用法

```bash
# 预处理
python scripts/preprocess.py --frame 12 --save
python scripts/preprocess.py --all

# RANSAC（关闭低点先验可复现"天花板被当成地面"的现象）
python scripts/ransac_ground.py --pcd data/clean/frame_0000_clean.pcd --no-low-prior --save

# TIN
python scripts/tin_ground.py --cell 1.5 --dist 0.25 --angle 35 --save

# 单帧对比（可调阈值、网格、种子分位）
python scripts/evaluate.py --threshold 0.20 --cell 1.5 --dist 0.25 --angle 35

# Gradio 前端
python scripts/app.py     # 浏览器打开 http://127.0.0.1:7860
```

## 已知局限

- **无真值标注**：只做了算法间一致性分析，缺少 IoU / 召回率等绝对精度指标
- **单场景标定**：所有阈值针对这段走廊调过，换到室外、斜坡或不同安装角度需要重新标定；尤其是 `CROP_MIN/MAX` 和低点先验的网格尺寸
- **固定参数**：`margin` 已做成自适应，但 RANSAC 残差阈值和 TIN 角度阈值仍是全局常数
- **强度信息未使用**：`preprocess.py` 输出的 PCD 只保留 `x/y/z`（Open3D 不解析 `intensity`），若要用反射强度特征需自定义 PCD 读写
- **3D 可视化**：Gradio 网页无法嵌入 Open3D 窗口，`app.py` 只做 2D 预览 + 指标 + PCD 下载；真 3D 查看需另开 Open3D 窗口

## 环境

- Python 3.14（conda 环境 `lidar_project`）
- 见 `requirements.txt`，核心依赖：`open3d` `numpy` `scipy` `scikit-learn` `matplotlib`

## 参考

- Axelsson, P. (2000). *DEM generation from laser scanner data using adaptive TIN models*. IAPRS.
- 低点先验的分块-分位思路，来自对本场景点云高度分布的实测分析（结构点 81% / 地面 19%）
