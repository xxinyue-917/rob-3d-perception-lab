#!/usr/bin/env python3
"""Build lab1's eval_scene/ from one ScanNet++ scene's iPhone capture.

    python scripts/prepare_eval_scene.py <scannetpp>/data/25aa952aa3 <out>/eval_scene

Per Piazza @46: the evaluation scene uses the iPhone frames with their LiDAR
depth (the DSLR has no sensor depth) and is held out of Part B training.

  images/  RGB frames decoded from iphone/rgb.mkv, downscaled by --downscale
  depth/   uint16 mm from iphone/depth.bin (256x192 LiDAR), nearest-upsampled
           to the RGB size so depth is pixel-aligned with RGB
  cameras.json  poses = `aligned_pose` from iphone/pose_intrinsic_imu.json
           (camera-to-world, OpenCV axes, mesh frame; the nerfstudio
           transforms.json poses are recentred and miss the mesh by ~1 m).
           Intrinsics from transforms.json. Every --test-every-th frame is
           held out (the iPhone capture has no official NVS split)
  mesh.ply  scans/mesh_aligned_0.05.ply (laser scan, same world frame)

Ends with a self-check: depth back-projected with the written poses must land
on the GT mesh. Not graded; dataset tooling only. Needs `pip install lz4` for
scenes whose depth.bin is per-frame lz4 (e.g. 25aa952aa3).
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import zlib
from pathlib import Path

import cv2
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "lab1"), str(Path(__file__).resolve().parents[1])]
from dataset import load_eval_scene  # noqa: E402

DEPTH_H, DEPTH_W = 192, 256  # ScanNet++ iPhone LiDAR resolution


def read_depth(path: Path) -> np.ndarray:
    """(N, 192, 256) float32 metres. ScanNet++ ships two encodings."""
    raw = path.read_bytes()
    try:  # one raw-deflate stream of float32 metres
        d = np.frombuffer(zlib.decompress(raw, wbits=-zlib.MAX_WBITS), np.float32)
        return d.reshape(-1, DEPTH_H, DEPTH_W)
    except (zlib.error, ValueError):
        pass
    # Per frame: uint32 size, then an lz4 block (uint16 mm) or, failing that, a raw-
    # deflate block (float32 m) -- lz4 FIRST, as the ScanNet++ toolbox does: raw
    # deflate is lenient enough to "decode" lz4 bytes into garbage.
    import lz4.block

    n_px, frames, pos = DEPTH_H * DEPTH_W, [], 0
    while pos < len(raw):
        size = int.from_bytes(raw[pos:pos + 4], "little")
        block, pos = raw[pos + 4:pos + 4 + size], pos + 4 + size
        try:
            out = lz4.block.decompress(block, uncompressed_size=n_px * 2)
            if len(out) != n_px * 2:
                raise ValueError("short lz4 frame")
            frames.append(np.frombuffer(out, np.uint16).astype(np.float32) / 1000.0)
            continue
        except (lz4.block.LZ4BlockError, ValueError):
            pass
        out = zlib.decompress(block, wbits=-zlib.MAX_WBITS)
        if len(out) != n_px * 4:
            raise ValueError(f"depth frame {len(frames)}: {len(out)} bytes, expected {n_px * 4}")
        frames.append(np.frombuffer(out, np.float32))
    return np.stack(frames).reshape(-1, DEPTH_H, DEPTH_W)


def frame_index(file_path: str) -> int:
    digits = re.findall(r"\d+", Path(file_path).stem)
    if not digits:
        raise ValueError(f"cannot read a frame number from {file_path!r}")
    return int(digits[-1])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scene", type=Path, help="ScanNet++ scene dir (contains iphone/ and scans/)")
    ap.add_argument("out", type=Path, help="output eval_scene/ directory")
    ap.add_argument("--downscale", type=int, default=2, help="RGB downscale (1920x1440 -> 960x720)")
    ap.add_argument("--max-frames", type=int, default=400, help="uniformly subsample to at most this many")
    ap.add_argument("--test-every", type=int, default=8, help="hold out every n-th kept frame")
    args = ap.parse_args()

    ip = args.scene / "iphone"
    tf = json.loads((ip / "nerfstudio" / "transforms.json").read_text())
    frames = [f for f in tf["frames"] + tf.get("test_frames", []) if not f.get("is_bad", False)]
    frames.sort(key=lambda f: frame_index(f["file_path"]))
    keep = np.unique(np.linspace(0, len(frames) - 1, min(args.max_frames, len(frames))).astype(int))
    frames = [frames[i] for i in keep]
    wanted = {frame_index(f["file_path"]): f for f in frames}
    print(f"{len(tf['frames'])} posed frames in transforms.json; keeping {len(frames)}")

    depth = read_depth(ip / "depth.bin")
    print(f"depth.bin: {len(depth)} frames, median {np.median(depth[depth > 0]):.2f} m")
    if max(wanted) >= len(depth):
        raise SystemExit(f"frame {max(wanted)} has no depth ({len(depth)} depth frames)")

    for sub in ("images", "depth"):
        (args.out / sub).mkdir(parents=True, exist_ok=True)
    W, H = tf["w"] // args.downscale, tf["h"] // args.downscale
    cap, idx, written = cv2.VideoCapture(str(ip / "rgb.mkv")), 0, 0
    while written < len(wanted):
        ok, bgr = cap.read()
        if not ok:
            raise SystemExit(f"rgb.mkv ended at frame {idx}; wrote {written}/{len(wanted)}")
        if idx in wanted:
            name = f"frame_{idx:06d}"
            cv2.imwrite(str(args.out / "images" / f"{name}.jpg"),
                        cv2.resize(bgr, (W, H), interpolation=cv2.INTER_AREA),
                        [cv2.IMWRITE_JPEG_QUALITY, 95])
            d = cv2.resize(depth[idx], (W, H), interpolation=cv2.INTER_NEAREST)
            cv2.imwrite(str(args.out / "depth" / f"{name}.png"),
                        np.clip(d * 1000.0, 0, 65535).astype(np.uint16))
            written += 1
        idx += 1

    # Poses: aligned_pose from pose_intrinsic_imu.json -- camera-to-world, OpenCV axes,
    # in the laser-scan (mesh) frame. The nerfstudio transforms are recentred and do
    # not sit on the mesh (see scripts/diagnose_eval_scene.py).
    imu = {frame_index(k): v for k, v in json.loads((ip / "pose_intrinsic_imu.json").read_text()).items()}
    names = [f"frame_{i:06d}" for i in sorted(wanted)]
    missing = [n for n in names if frame_index(n) not in imu]
    if missing:
        raise SystemExit(f"no aligned_pose for {missing[:5]} ...")
    test = names[args.test_every // 2::args.test_every]
    s = 1.0 / args.downscale
    cams = {"K": [[tf["fl_x"] * s, 0.0, tf["cx"] * s], [0.0, tf["fl_y"] * s, tf["cy"] * s], [0.0, 0.0, 1.0]],
            "width": W, "height": H, "depth_scale": 1000.0, "source": str(args.scene),
            "pose_source": "iphone/pose_intrinsic_imu.json aligned_pose (OpenCV, mesh frame)",
            "frames": [{"name": n, "T_wc": np.asarray(imu[frame_index(n)]["aligned_pose"]).tolist()}
                       for n in names],
            "train": [n for n in names if n not in set(test)], "test": test}
    (args.out / "cameras.json").write_text(json.dumps(cams, indent=1))
    shutil.copy(args.scene / "scans" / "mesh_aligned_0.05.ply", args.out / "mesh.ply")
    print(f"wrote {args.out}: {len(cams['train'])} train / {len(cams['test'])} test views, {W}x{H}")

    # Self-check: sensor depth placed by the written poses should sit on the GT mesh.
    from scipy.spatial import cKDTree
    scene = load_eval_scene(args.out.parent)
    pts, _ = scene.fused_points(scene.train[::max(1, len(scene.train) // 15)], stride=4, voxel=0.02)
    dist, _ = cKDTree(scene.gt_points()).query(pts)
    med = float(np.median(dist))
    print(f"self-check: {len(pts)} sensor points, median distance to GT mesh {med * 100:.1f} cm")
    if med > 0.10:
        print("WARNING: sensor geometry does not sit on the mesh -- pose convention or depth "
              "decoding is wrong; do not use this eval_scene")
        return 1
    print("OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
