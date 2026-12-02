# -*- coding: utf-8 -*-
"""
bag -> PCD + timestamps.csv
Livox Mid-360S / ROS2 Humble bag (sensor_msgs/PointCloud2)

用法:
    python bag_to_pcd.py [bag_dir] [out_dir]

默认:
    bag  <项目根>/data/raw/mid360_1126_1719
    out  <项目根>/data
输出:
    <out>/pcd/frame_0000.pcd ...   每帧一个二进制 PCD (x y z intensity)
    <out>/timestamps.csv           逐帧时间戳与点数索引
"""
import csv
import os
import sys
import time

import numpy as np
from rosbags.rosbag2 import Reader
from rosbags.typesys import Stores, get_typestore

TOPIC = "/livox/lidar"

# PointCloud2 字段布局 (Mid-360S via livox_ros_driver2)
DTYPE = np.dtype({
    "names": ["x", "y", "z", "intensity", "tag", "line", "timestamp"],
    "formats": ["<f4", "<f4", "<f4", "<f4", "u1", "u1", "<f8"],
    "offsets": [0, 4, 8, 12, 16, 17, 18],
    "itemsize": 26,
})


def write_pcd_binary(path, xyzi):
    n = xyzi.shape[0]
    header = (
        "# .PCD v0.7 - Point Cloud Data file format\n"
        "VERSION 0.7\n"
        "FIELDS x y z intensity\n"
        "SIZE 4 4 4 4\n"
        "TYPE F F F F\n"
        "COUNT 1 1 1 1\n"
        f"WIDTH {n}\n"
        "HEIGHT 1\n"
        "VIEWPOINT 0 0 0 1 0 0 0\n"
        f"POINTS {n}\n"
        "DATA binary\n"
    )
    with open(path, "wb") as f:
        f.write(header.encode("ascii"))
        f.write(np.ascontiguousarray(xyzi, dtype=np.float32).tobytes())


def main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    bag_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(root, "data", "raw", "mid360_1126_1719")
    out_dir = sys.argv[2] if len(sys.argv) > 2 else os.path.join(root, "data")
    pcd_dir = os.path.join(out_dir, "pcd")
    os.makedirs(pcd_dir, exist_ok=True)

    typestore = get_typestore(Stores.ROS2_HUMBLE)
    rows = []
    t0 = time.time()
    total_points = 0
    first_ts_reported = False

    with Reader(bag_dir) as reader:
        conns = [c for c in reader.connections if c.topic == TOPIC]
        if not conns:
            raise SystemExit(f"话题 {TOPIC} 未找到")
        expected = sum(c.msgcount for c in conns)

        for idx, (conn, bag_ns, raw) in enumerate(reader.messages(connections=conns)):
            msg = typestore.deserialize_cdr(raw, conn.msgtype)
            arr = np.frombuffer(np.asarray(msg.data, dtype=np.uint8), dtype=DTYPE)
            xyzi = np.stack([arr["x"], arr["y"], arr["z"], arr["intensity"]], axis=1)

            name = f"frame_{idx:04d}.pcd"
            write_pcd_binary(os.path.join(pcd_dir, name), xyzi)

            ts = arr["timestamp"]
            ts_min, ts_max = float(ts.min()), float(ts.max()) if ts.size else (0.0, 0.0)
            if not first_ts_reported:
                print(f"[首帧] 点数={xyzi.shape[0]}  x范围=[{xyzi[:,0].min():.2f},{xyzi[:,0].max():.2f}] "
                      f"y范围=[{xyzi[:,1].min():.2f},{xyzi[:,1].max():.2f}] "
                      f"z范围=[{xyzi[:,2].min():.2f},{xyzi[:,2].max():.2f}] "
                      f"intensity=[{xyzi[:,3].min():.1f},{xyzi[:,3].max():.1f}] "
                      f"point_ts=[{ts_min:.6f},{ts_max:.6f}]", flush=True)
                first_ts_reported = True

            rows.append({
                "frame_idx": idx,
                "pcd_file": name,
                "bag_time_ns": bag_ns,
                "header_stamp_ns": int(msg.header.stamp.sec) * 1_000_000_000 + int(msg.header.stamp.nanosec),
                "num_points": int(xyzi.shape[0]),
                "point_ts_min": f"{ts_min:.6f}",
                "point_ts_max": f"{ts_max:.6f}",
            })
            total_points += int(xyzi.shape[0])

            if (idx + 1) % 50 == 0 or idx + 1 == expected:
                print(f"  进度 {idx+1}/{expected} 帧  累计 {total_points:,} 点  {time.time()-t0:.1f}s", flush=True)

    csv_path = os.path.join(out_dir, "timestamps.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    dur = (rows[-1]["bag_time_ns"] - rows[0]["bag_time_ns"]) / 1e9 if len(rows) > 1 else 0
    print(f"\n完成: {len(rows)} 帧, {total_points:,} 点, 耗时 {dur:.2f}s, 平均 {len(rows)/dur if dur else 0:.1f} Hz")
    print(f"PCD : {pcd_dir}")
    print(f"CSV : {csv_path}")


if __name__ == "__main__":
    main()
