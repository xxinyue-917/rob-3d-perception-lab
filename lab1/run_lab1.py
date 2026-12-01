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
        import splatting  # noqa: F401
        raise NotImplementedError(
            "Part C: fit_splats on held-out views, extract_surface, "
            "evaluate_geometry at --recon-threshold.")
    if part == "d":
        import feedforward  # noqa: F401
        raise NotImplementedError(
            "Part D: run_vggt with NO poses and NO intrinsics, "
            "align_to_ground_truth, evaluate_geometry with its sim3.")
    if part == "e":
        import downstream  # noqa: F401
        raise NotImplementedError(
            "Part E: implement SegmentationOccupancy, SplatOccupancy, "
            "FeedForwardOccupancy and the TSDFOccupancy baseline, "
            "label_ground_truth_occupancy on sample_task_configurations, then evaluate_representations -- "
            "which holds the query procedure fixed, as E2 requires. Finish with "
            "find_ranking_flip and explain the mechanism.")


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
    names, lut = seg.load_class_subset(args.data)
    (out / "classes_used.txt").write_text("\n".join(names))
    for key, v in [("b_epochs", B_EPOCHS), ("b_voxel_sizes_m", B_VOXEL_SIZES),
                   ("b_features", "xyz only"), ("b_from_pretrained", False),
                   ("b_fidelity", "val mIoU, point-level"), ("b_num_classes", len(names)),
                   ("b_classes", "official top100.txt" if (args.data / "segmentation" /
                    "top100.txt").exists() else "100 most frequent in train"),
                   ("b_optim", "AdamW lr 1e-3 wd 1e-4, OneCycle, batch 2, crop 400k voxels"),
                   ("b_aug", "z-rotation, scale 0.9-1.1, x-flip")]:
        manifest.add_param(key, v)

    loader_options = dict(num_workers=args.num_workers, trace_scenes=args.trace_scenes,
                          failure_dir=out / "voxel_failures")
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
