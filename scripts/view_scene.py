#!/usr/bin/env python3
"""View a Part B segmentation scene in an Open3D window.

    python scripts/view_scene.py 00777c41d4                    # RGB
    python scripts/view_scene.py 00777c41d4 --color label      # ground-truth labels
    python scripts/view_scene.py 00777c41d4 --color both       # RGB and labels side by side
    python scripts/view_scene.py 00777c41d4 --pred pred.npy    # labels vs. your predictions
    python scripts/view_scene.py --list                        # scene names in the split

A scene is a name (looked up in <data>/segmentation/<split>/) or a path to a
.npz/.pth file. Ignored points (label < 0) are drawn grey. The most frequent
classes in the scene are printed with the colour they are drawn in.

A development aid only; nothing here is graded or used by run_lab1.py.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lab1.dataset import load_class_names, load_seg_scene  # noqa: E402

IGNORE_RGB = np.array([0.5, 0.5, 0.5])


def label_colors(labels: np.ndarray, num_classes: int) -> np.ndarray:
    """Deterministic colour per class id, so a class looks the same in every view."""
    rng = np.random.default_rng(0)
    n = max(num_classes, int(labels.max()) + 1)
    table = rng.uniform(0.15, 1.0, size=(n, 3))
    out = np.tile(IGNORE_RGB, (len(labels), 1))
    valid = labels >= 0
    out[valid] = table[labels[valid]]
    return out


def make_cloud(coord: np.ndarray, rgb: np.ndarray, shift: float = 0.0):
    import open3d as o3d

    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(coord.astype(np.float64)))
    pcd.colors = o3d.utility.Vector3dVector(rgb.astype(np.float64))
    if shift:
        pcd.translate((shift, 0.0, 0.0))
    return pcd


def print_classes(labels: np.ndarray, names: list[str], colors: np.ndarray, top: int) -> None:
    ids, counts = np.unique(labels, return_counts=True)
    order = np.argsort(-counts)
    total = counts.sum()
    print(f"{len(ids[ids >= 0])} classes present; top {top} by point count:")
    for i in order[:top]:
        k = ids[i]
        name = "(ignore)" if k < 0 else (names[k] if k < len(names) else f"id {k}")
        rgb = IGNORE_RGB if k < 0 else colors[np.flatnonzero(labels == k)[0]]
        print(f"  {k:6d}  {counts[i] / total:6.1%}  rgb={tuple(np.round(rgb, 2))}  {name}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scene", nargs="?", help="scene name or path to .npz/.pth")
    ap.add_argument("--data", type=Path, default=Path("data/lab1"))
    ap.add_argument("--split", choices=["train", "val"], default="train")
    ap.add_argument("--color", choices=["rgb", "label", "both"], default="rgb")
    ap.add_argument("--pred", type=Path, help="(N,) .npy of predicted labels to compare")
    ap.add_argument("--voxel", type=float, default=0.0,
                    help="downsample to one point per voxel (metres) for speed")
    ap.add_argument("--top", type=int, default=15, help="classes to list")
    ap.add_argument("--list", action="store_true", help="list scene names and exit")
    args = ap.parse_args()

    split_dir = args.data / "segmentation" / args.split
    if args.list:
        for f in sorted([*split_dir.glob("*.npz"), *split_dir.glob("*.pth")]):
            print(f.stem)
        return 0
    if not args.scene:
        ap.error("give a scene name or path (or --list)")

    path = Path(args.scene)
    if not path.exists():
        matches = sorted(split_dir.glob(f"{args.scene}.*"))
        if not matches:
            ap.error(f"no scene {args.scene!r} in {split_dir}")
        path = matches[0]
    scene = load_seg_scene(path)
    coord, rgb, labels = scene.coord, scene.color / 255.0, scene.segment

    pred = None
    if args.pred is not None:
        pred = np.load(args.pred).astype(np.int64).reshape(-1)
        if len(pred) != len(scene):
            ap.error(f"--pred has {len(pred)} labels, scene has {len(scene)} points")

    if args.voxel > 0:
        keys = np.floor(coord / args.voxel).astype(np.int64)
        _, keep = np.unique(keys, axis=0, return_index=True)
        coord, rgb, labels = coord[keep], rgb[keep], labels[keep]
        pred = pred[keep] if pred is not None else None

    extent = coord.max(0) - coord.min(0)
    print(f"{scene.name}: {len(coord):,} points, extent {np.round(extent, 2)} m")

    names = load_class_names(args.data)
    gt_rgb = label_colors(labels, len(names))
    print_classes(labels, names, gt_rgb, args.top)

    shift = float(extent[0]) * 1.1
    if pred is not None:
        geoms = [make_cloud(coord, gt_rgb), make_cloud(coord, label_colors(pred, len(names)), shift)]
        title = "left: ground truth | right: prediction"
    elif args.color == "both":
        geoms = [make_cloud(coord, rgb), make_cloud(coord, gt_rgb, shift)]
        title = "left: RGB | right: labels"
    else:
        geoms = [make_cloud(coord, gt_rgb if args.color == "label" else rgb)]
        title = f"{scene.name} ({args.color})"

    import open3d as o3d

    o3d.visualization.draw_geometries(geoms, window_name=title)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
