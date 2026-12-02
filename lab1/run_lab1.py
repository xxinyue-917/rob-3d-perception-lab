#!/usr/bin/env python3
"""Lab 1 driver.

    python lab1/run_lab1.py --data data/lab1 --out results/ --part all

`--data` is the directory fetch_data.py unpacked; lab1/dataset.py documents its
layout and loads it.

Produces results/tables.md containing the representation-comparison table that
the handout calls "the centre of the report", plus manifest.json.

Part E needs B, C, and D to have run -- it compares them. Run the earlier parts
first and cache their outputs to --out.
"""
from __future__ import annotations

import argparse
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rob498 import report                          # noqa: E402
from rob498.config import RunManifest              # noqa: E402

PARTS = ["b", "c", "d", "e"]
B_EPOCHS = 50
B_VOXEL_SIZES = (0.02, 0.05, 0.10)
C_ITERATIONS = 30_000
D_VIEW_COUNTS = (8, 16, 32, 64, 128, 200, 350)  # D1 sweep; 350 = every training view
D_MAIN_VIEWS = 128                               # the run D2/D3 and Part E use


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--part", choices=[*PARTS, "all"], default="all")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--num-workers", type=int, default=16,
                    help="Part B preprocessing workers (default: %(default)s).")
    ap.add_argument("--trace-scenes", action="store_true",
                    help="Part B: print the scene and augmentation seed before preprocessing.")
    ap.add_argument("--b-classes-file", type=Path, default=None,
                    help="Part B class list, one name per line (e.g. ScanNet++ "
                         "metadata/semantic_benchmark/top100.txt).")
    ap.add_argument("--eval-scene-id", default=None,
                    help="Scene used for Parts C-E; held out of Part B training.")
    ap.add_argument("--recon-threshold", type=float, default=0.05,
                    help="One threshold for C3 and D3, so the splat and "
                         "feed-forward numbers are comparable.")
    ap.add_argument("--robot-radius", type=float, default=0.15,
                    help="Part E: radius (m) of the spherical "
                         "robot, the same for every representation and the GT.")
    args = ap.parse_args()
    if args.num_workers < 0:
        ap.error("--num-workers must be nonnegative")

    if not args.data.exists():
        print(f"error: {args.data} does not exist. Run fetch_data.py. Note the "
              f"ScanNet++ subset needs you to have accepted the dataset terms, "
              f"which takes time to approve.", file=sys.stderr)
        return 2

    args.out.mkdir(parents=True, exist_ok=True)
    manifest = RunManifest(run_name="lab1", seed=args.seed)
    manifest.add_param("recon_threshold_m", args.recon_threshold)
    manifest.add_param("robot_radius_m", args.robot_radius)

    table = report.lab1_summary_table()
    parts = PARTS if args.part == "all" else [args.part]
    completed, failed = [], []
    had_exception = False

    for part in parts:
        print(f"\n=== Part {part.upper()} " + "=" * 50)
        try:
            _run_part(part, args, manifest, table)
            completed.append(part)
        except NotImplementedError as e:
            print(f"  not implemented: {e}")
            failed.append(part)
        except Exception:
            had_exception = True
            print("  FAILED with an exception:")
            traceback.print_exc()
            failed.append(part)

    manifest.save(args.out)
    table.conditions = manifest.conditions_line()
    report.write_report_bundle(args.out, [table])
    print("\n" + "=" * 62)
    print(f"completed: {completed or 'none'}   outstanding: {failed or 'none'}")
    print("\nReminder: three pipelines and a PSNR table is the failure mode this "
          "lab is built around. Part E is 40 points and it asks a different "
          "question than Parts B-D do.")
    return int(had_exception)


def _run_part(part, args, manifest, table) -> None:
    if part == "b":
        _run_part_b(args, manifest, table)
        return
    if part == "c":
        _run_part_c(args, manifest, table)
        return
    if part == "d":
        _run_part_d(args, manifest, table)
        return
    if part == "e":
        import downstream  # noqa: F401
        raise NotImplementedError(
            "Part E: implement SegmentationOccupancy, SplatOccupancy, "
            "FeedForwardOccupancy and the TSDFOccupancy baseline, "
            "label_ground_truth_occupancy on sample_task_configurations, then evaluate_representations -- "
            "which holds the query procedure fixed, as E2 requires. Finish with "
            "find_ranking_flip and explain the mechanism.")


def _run_part_d(args, manifest, table) -> None:
    import csv

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import torch

    import feedforward as ff
    from dataset import load_eval_scene

    out = args.out / "part_d"
    out.mkdir(parents=True, exist_ok=True)
    scene = load_eval_scene(args.data)
    names = scene.train                                  # same views the 3DGS fit saw
    paths, gt = scene.image_paths(names), scene.gt_points()
    for key, v in [("d_eval_scene", args.eval_scene_id or scene.root.name),
                   ("d_model", "VGGT-1B (facebook/VGGT-1B), bf16, images only"),
                   ("d_points", "depth map unprojected with predicted cameras, top 50% confidence"),
                   ("d_view_counts", D_VIEW_COUNTS), ("d_main_views", D_MAIN_VIEWS)]:
        manifest.add_param(key, v)

    # D1 sweep: wall-clock and peak memory vs number of views (OOM is a result too);
    # every run that fits is also aligned (D2) and scored (D3).
    rows, main = [], None
    for n in D_VIEW_COUNTS:
        try:
            r = ff.run_vggt(paths, n_views=n, view_ids=names, seed=args.seed)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            rows.append({"n_views": n, "status": "out of memory"})
            print(f"  D1 {n} views: out of GPU memory", flush=True)
            continue
        al = ff.align_to_ground_truth(r.poses, scene.poses(r.view_ids))
        g = ff.evaluate_geometry(r, gt, args.recon_threshold, sim3=al["sim3"])
        rows.append({"n_views": r.n_views, "status": "ok", "wall_clock_s": r.wall_clock_s,
                     "peak_gpu_mb": r.peak_gpu_mb, "n_points": len(r.points),
                     **{k: v for k, v in al.items() if k != "sim3"}, **g.summary()})
        print(f"  D1 {r.n_views} views: {r.wall_clock_s:.1f} s, {r.peak_gpu_mb:.0f} MB | "
              f"ATE {al['ate_rmse_m']:.3f} m, scale {al['scale_factor']:.3f}, "
              f"F {g.f_score:.3f}", flush=True)
        if n == D_MAIN_VIEWS:
            main = (r, al, g)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with open(out / "d1_scaling.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    ok = [x for x in rows if x["status"] == "ok"]
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for a, key, lab in ((ax[0], "wall_clock_s", "forward pass (s)"),
                        (ax[1], "peak_gpu_mb", "peak GPU memory (MB)")):
        a.plot([x["n_views"] for x in ok], [x[key] for x in ok], "o-")
        a.set(xlabel="input views", ylabel=lab, xscale="log", yscale="log")
    for n in [x["n_views"] for x in rows if x["status"] != "ok"]:
        ax[1].axvline(n, ls=":", c="r", label=f"OOM at {n}")
    ax[1].legend() if len(ok) < len(rows) else None
    fig.tight_layout()
    fig.savefig(out / "d1_scaling.png", dpi=150)
    plt.close(fig)
    if main is None:
        raise RuntimeError(f"the {D_MAIN_VIEWS}-view run did not fit in GPU memory")

    # D2 / D3 on the main run; world-frame points are what Part E queries.
    r, al, g = main
    world = ff.apply_sim3(al["sim3"], r.points)
    np.savez(out / "vggt_points_world.npz", points=world, confidence=r.confidence,
             dist_to_gt=g.dist_pred_to_gt, sim3=al["sim3"], view_ids=np.array(r.view_ids))
    for k, v in {**{f"d2_{k}": v for k, v in al.items() if k != "sim3"},
                 **{f"d3_{k}": v for k, v in g.summary().items()}}.items():
        manifest.add_result(k, v)
    worst = g.dist_pred_to_gt >= np.quantile(g.dist_pred_to_gt, 0.9)
    sub = np.random.default_rng(0).permutation(len(world))[:200_000]
    fig, ax = plt.subplots(1, 2, figsize=(13, 6))
    for a, (i, j, lab) in zip(ax, ((0, 1, "top-down (x, y)"), (0, 2, "side (x, z)"))):
        a.scatter(gt[:, i], gt[:, j], s=0.2, c="lightgray")
        sc = a.scatter(world[sub, i], world[sub, j], s=0.2, c=g.dist_pred_to_gt[sub],
                       cmap="magma", vmax=2 * args.recon_threshold)
        a.set(aspect="equal", title=lab)
    fig.colorbar(sc, ax=ax, label="distance to GT (m)")
    fig.suptitle(f"VGGT, {r.n_views} views, Sim(3)-aligned; worst decile >= "
                 f"{g.dist_pred_to_gt[worst].min():.3f} m")
    fig.savefig(out / "d3_error_map.png", dpi=150)
    plt.close(fig)
    try:  # error-coloured cloud to inspect the worst decile in 3D (open3d viewer / MeshLab)
        import open3d as o3d
        pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(world[sub].astype(np.float64)))
        e = np.clip(g.dist_pred_to_gt[sub] / (2 * args.recon_threshold), 0, 1)
        pc.colors = o3d.utility.Vector3dVector(plt.get_cmap("magma")(e)[:, :3])
        o3d.io.write_point_cloud(str(out / "d3_error_cloud.ply"), pc)
    except ImportError:
        pass
    print(f"  D2: ATE {al['ate_rmse_m']:.3f} m, rot {al['mean_rotation_error_deg']:.2f} deg, "
          f"scale {al['scale_factor']:.3f} | D3: acc {g.accuracy_mean:.3f} m, "
          f"comp {g.completeness_mean:.3f} m, F {g.f_score:.3f}")
    table.rows[2][1:4] = [round(g.f_score, 3), round(r.memory_mb(), 1),
                          round(r.wall_clock_s, 1)]  # fidelity = F-score at --recon-threshold


def _run_part_c(args, manifest, table) -> None:
    import csv

    import gsplat
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    import splatting as sp
    from dataset import load_eval_scene

    out = args.out / "part_c"
    out.mkdir(parents=True, exist_ok=True)
    scene = load_eval_scene(args.data)
    manifest.add_param("c_eval_scene", args.eval_scene_id or scene.root.name)
    manifest.add_param("c_views", f"{len(scene.train)} train / {len(scene.test)} held-out")
    manifest.add_param("c_rasterizer", f"gsplat {gsplat.__version__}")
    manifest.add_param("c_iterations", C_ITERATIONS)

    # C1: fit on the training views only, score on the held-out ones.
    pts, cols = scene.fused_points(scene.train)
    model = sp.fit_splats(scene.images(scene.train), scene.poses(scene.train), scene.K,
                          C_ITERATIONS, init_points=pts, init_colors=cols, seed=args.seed)
    np.savez(out / "splats.npz", means=model.means, scales=model.scales,
             rotations=model.rotations, opacities=model.opacities, sh_coeffs=model.sh_coeffs)
    test_imgs, test_poses = scene.images(scene.test), scene.poses(scene.test)
    c1 = sp.evaluate_views(model, test_imgs, test_poses, scene.K)
    with open(out / "c1_views.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["view", "psnr", "ssim", "lpips"])
        w.writerows(zip(scene.test, c1["psnr"], c1["ssim"], c1["lpips"]))
    summary = {**model.summary(), **{k: c1[f"{k}_mean"] for k in ("psnr", "ssim", "lpips")}}
    for k, v in summary.items():
        manifest.add_result(f"c1_{k}", v)
    print("  C1: " + ", ".join(f"{k} {v:.4g}" for k, v in summary.items()))

    # C2/C3: same fit, three extraction rules -- PSNR barely moves, geometry does.
    gt = scene.gt_points()
    rows, variants = [], {"all gaussians": dict(opacity_threshold=0.0, max_scale_m=np.inf,
                                                needle_ratio=np.inf),
                          "floaters removed": dict(needle_ratio=np.inf),
                          "floaters + needles removed": {}}
    for name, kw in variants.items():
        surf, info = sp.extract_surface(model, **kw)
        r = sp.evaluate_geometry(surf, gt, args.recon_threshold)
        p = sp.evaluate_views(sp.subset(model, info["keep_mask"]), test_imgs, test_poses,
                              scene.K)["psnr_mean"]
        rows.append({"variant": name, "kept": info["kept"], "removed_floaters":
                     info["removed_floaters"], "removed_needles": info["removed_needles"],
                     "psnr": p, **r.summary()})
        print(f"  C3 {name}: PSNR {p:.2f}, acc {r.accuracy_mean:.3f} m, "
              f"comp {r.completeness_mean:.3f} m, F {r.f_score:.3f}")
    with open(out / "c3_variants.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # C2 figure: top-down view of the extracted surface over the GT, coloured by error.
    sub = np.random.default_rng(0).permutation(len(surf))[:100_000]
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.scatter(gt[:, 0], gt[:, 1], s=0.2, c="lightgray", label="GT mesh samples")
    sc = ax.scatter(surf[sub, 0], surf[sub, 1], s=0.2, c=r.dist_pred_to_gt[sub], cmap="viridis",
                    vmax=2 * args.recon_threshold)
    fig.colorbar(sc, label="distance to GT (m)")
    ax.set(aspect="equal", xlabel="x (m)", ylabel="y (m)", title="3DGS surface vs GT (top-down)")
    fig.savefig(out / "surface_vs_gt.png", dpi=150)
    plt.close(fig)

    table.rows[1][1:4] = [round(summary["psnr"], 2), round(model.memory_mb(), 1),
                          round(model.fit_time_s, 1)]  # fidelity = held-out PSNR (dB)


def _run_part_b(args, manifest, table) -> None:
    import json

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import torch

    import segmentation as seg

    out = args.out / "part_b"
    out.mkdir(parents=True, exist_ok=True)
    names, lut = seg.load_class_subset(args.data, classes_file=args.b_classes_file)
    used = out / "classes_used.txt"
    if used.exists() and used.read_text().split("\n") != names:  # stale checkpoints would be reused
        raise RuntimeError(f"{out} holds a run with a different class list; use a fresh --out")
    used.write_text("\n".join(names))
    for key, v in [("b_epochs", B_EPOCHS), ("b_voxel_sizes_m", B_VOXEL_SIZES),
                   ("b_features", "xyz only"), ("b_from_pretrained", False),
                   ("b_fidelity", "val mIoU, point-level"), ("b_num_classes", len(names)),
                   ("b_classes", str(args.b_classes_file) if args.b_classes_file
                    else "100 most frequent in train"),
                   ("b_excluded_scenes", [args.eval_scene_id] if args.eval_scene_id else []),
                   ("b_optim", "AdamW lr 1e-3 wd 1e-4, OneCycle, batch 2, crop 400k voxels"),
                   ("b_aug", "z-rotation, scale 0.9-1.1, x-flip")]:
        manifest.add_param(key, v)

    loader_options = dict(num_workers=args.num_workers, trace_scenes=args.trace_scenes,
                          failure_dir=out / "voxel_failures",
                          exclude=[args.eval_scene_id] if args.eval_scene_id else [])
    manifest.add_param("b_num_workers", args.num_workers)
    val_loader = seg.make_loader(args.data, "val", lut, **loader_options)
    models = {}
    for vs in B_VOXEL_SIZES:  # B2 needs one model trained per voxel size
        tag = f"{vs * 100:g}cm"
        ckpt = out / f"model_{tag}.pt"
        new = lambda: seg.build_model(num_classes=len(names), in_channels=seg.FEATURE_DIM).cuda()
        if ckpt.exists():
            model = new()  # reuse a finished run; delete the file to retrain
            model.load_state_dict(torch.load(ckpt)["state_dict"])
            log = json.loads((out / f"log_{tag}.json").read_text())
        else:
            resume = out / f"resume_{tag}.pt"
            train_loader = seg.make_loader(args.data, "train", lut, True, **loader_options)
            model, log = seg.train(new(), train_loader, val_loader, B_EPOCHS,
                                   voxel_size=vs, ckpt=resume)
            (out / f"log_{tag}.json").write_text(json.dumps(log))
            torch.save({"state_dict": model.state_dict(), "voxel_size": vs, "classes": names},
                       ckpt)
            resume.unlink(missing_ok=True)
        models[vs] = model
        ep = np.arange(1, len(log["loss"]) + 1)
        np.savetxt(out / f"log_{tag}.csv", np.c_[ep, log["loss"], log["train_miou"],
                   log["val_miou"]], fmt="%g", delimiter=",",
                   header="epoch,loss,train_miou,val_miou", comments="")
        manifest.add_result(f"b_best_epoch_{tag}", log["best_epoch"])
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
        a1.plot(ep, log["loss"]), a1.set(xlabel="epoch", ylabel="train loss")
        a2.plot(ep, log["train_miou"], label="train (voxel, augmented)")
        a2.plot(ep, log["val_miou"], label="val (point)")
        a2.axvline(log["best_epoch"], ls=":", c="gray")
        a2.set(xlabel="epoch", ylabel="mIoU"), a2.legend()
        fig.suptitle(tag)
        fig.savefig(out / f"curve_{tag}.png")
        plt.close(fig)

    # B1: per-class IoU of the 5 cm model.
    main = 0.05 if 0.05 in models else B_VOXEL_SIZES[0]
    for vs, mdl in models.items():  # keep only the evaluated model on the GPU (peak memory)
        mdl.to("cuda" if vs == main else "cpu")
    res = seg.evaluate(models[main], val_loader, main)
    m = res.metrics(len(names))
    np.savetxt(out / "per_class_iou.csv", np.c_[names, m["per_class_iou"]], fmt="%s",
               delimiter=",", header="class,iou", comments="")
    print(f"  B1: mIoU {m['miou']:.4f}, {res.inference_latency_ms:.1f} ms, "
          f"{res.peak_memory_mb:.0f} MB")
    manifest.add_result("b1_miou", m["miou"])
    table.rows[0][1] = round(m["miou"], 4)  # fidelity; the other columns come from Part E

    # B2: mIoU/latency vs voxel size, classes sorted by IoU drop (finest -> coarsest).
    for mdl in models.values():
        mdl.cuda()
    recs = seg.voxel_size_ablation(models, val_loader, B_VOXEL_SIZES)
    np.savetxt(out / "ablation.csv", [[r["voxel_size_m"], r["miou"], r["latency_ms"]]
               for r in recs], fmt="%g", delimiter=",", header="voxel_size_m,miou,latency_ms",
               comments="")
    for r in recs:
        manifest.add_result(f"b2_miou_{r['voxel_size_m'] * 100:g}cm", r["miou"])
    ious = np.stack([r["per_class_iou"] for r in recs], 1)
    drop = ious[:, 0] - ious[:, -1]
    order = np.argsort(-np.nan_to_num(drop, nan=-1))
    cols = ",".join(f"iou_{v * 100:g}cm" for v in B_VOXEL_SIZES)
    np.savetxt(out / "ablation_drop.csv", np.c_[np.array(names)[order], ious[order], drop[order]],
               fmt="%s", delimiter=",", header=f"class,{cols},drop", comments="")
    fig, ax = plt.subplots()
    ax.plot(B_VOXEL_SIZES, [r["miou"] for r in recs], "o-")
    ax.set(xlabel="voxel size (m)", ylabel="mIoU")
    ax.twinx().plot(B_VOXEL_SIZES, [r["latency_ms"] for r in recs], "s--", c="C1")
    fig.savefig(out / "ablation.png")
    for r in recs:
        print(f"  B2 {r['voxel_size_m']} m: mIoU {r['miou']:.4f}, {r['latency_ms']:.1f} ms")


if __name__ == "__main__":
    raise SystemExit(main())
