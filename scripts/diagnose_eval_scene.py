#!/usr/bin/env python3
"""Which pose convention / frame alignment puts ScanNet++ iPhone depth on the mesh?

    python scripts/diagnose_eval_scene.py <scannetpp>/data/25aa952aa3

Back-projects LiDAR depth of ~12 frames at its native 256x192 resolution under
each candidate (pose source x axis convention x depth-index mapping) and prints
the median distance to the GT mesh. The right candidate is a few cm; wrong ones
are tens of cm. Read-only; writes nothing.
"""
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "lab1"), str(ROOT)]
from dataset import read_ply_mesh  # noqa: E402
from prepare_eval_scene import DEPTH_H, DEPTH_W, read_depth  # noqa: E402
from rob498.io3d import sample_mesh  # noqa: E402

GL = np.diag([1.0, -1.0, -1.0, 1.0])


def num(p):
    return int(re.findall(r"\d+", Path(p).stem)[-1])


scene = Path(sys.argv[1])
ip = scene / "iphone"
tf = json.loads((ip / "nerfstudio" / "transforms.json").read_text())
fr = tf["frames"]
print("transforms keys:", sorted(k for k in tf if k != "frames"))
print("frame keys:", sorted(fr[0]), "| first/last file_path:", fr[0]["file_path"], fr[-1]["file_path"])
print(f"w,h = {tf['w']},{tf['h']}  fl = {tf['fl_x']:.1f},{tf['fl_y']:.1f}  c = {tf['cx']:.1f},{tf['cy']:.1f}")
cap = cv2.VideoCapture(str(ip / "rgb.mkv"))
n_video = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
depth = read_depth(ip / "depth.bin")
idx = np.array([num(f["file_path"]) for f in fr])
print(f"video frames {n_video}, depth frames {len(depth)}, frame numbers {idx.min()}..{idx.max()} "
      f"(step {np.median(np.diff(np.sort(idx))):.0f})")

v, f = read_ply_mesh(scene / "scans" / "mesh_aligned_0.05.ply")
gt = cKDTree(sample_mesh(v, f, n_points=300_000, seed=0))
C = np.array([np.asarray(x["transform_matrix"])[:3, 3] for x in fr])
print("mesh bbox", np.round(v.min(0), 2), np.round(v.max(0), 2))
print("camera centres bbox", np.round(C.min(0), 2), np.round(C.max(0), 2))

poses = {"nerfstudio": {num(x["file_path"]): np.asarray(x["transform_matrix"]) for x in fr}}
imu = ip / "pose_intrinsic_imu.json"
if imu.exists():
    d = json.loads(imu.read_text())
    k0 = next(iter(d))
    print("pose_intrinsic_imu keys per frame:", sorted(d[k0]) if isinstance(d[k0], dict) else type(d[k0]))
    for key in ("aligned_pose", "pose"):
        if isinstance(d[k0], dict) and key in d[k0]:
            poses[f"imu:{key}"] = {num(k): np.asarray(e[key]) for k, e in d.items()}

K = np.array([[tf["fl_x"], 0, tf["cx"]], [0, tf["fl_y"], tf["cy"]], [0, 0, 1.0]])
K[:2] *= DEPTH_W / tf["w"]                          # intrinsics at the LiDAR resolution
u, w_ = np.meshgrid(np.arange(DEPTH_W) + 0.5, np.arange(DEPTH_H) + 0.5)
rays = np.linalg.inv(K) @ np.stack([u.ravel(), w_.ravel(), np.ones(u.size)])
sample = sorted(idx)[:: max(1, len(idx) // 12)]
maps = {"depth[n]": lambda n: n,
        "depth[n*len/video]": lambda n: int(round(n * len(depth) / max(n_video, 1)))}

print(f"\nmedian distance to mesh over {len(sample)} frames (cm):")
for pname, P in poses.items():
    for conv, M in (("as-is (OpenCV)", np.eye(4)), ("GL->CV", GL)):
        for mname, m in maps.items():
            ds = []
            for n in sample:
                j = m(n)
                if n not in P or not 0 <= j < len(depth):
                    continue
                z = depth[j].ravel()
                ok = (z > 0.1) & (z < 6)
                pc = rays[:, ok] * z[ok]
                T = P[n] @ M
                ds.append(gt.query((T[:3, :3] @ pc).T + T[:3, 3])[0])
            if ds:
                print(f"  {pname:18s} {conv:15s} {mname:20s} {np.median(np.concatenate(ds)) * 100:7.1f}")
