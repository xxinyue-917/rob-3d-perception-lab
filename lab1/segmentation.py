"""Lab 1 Part B -- Learned segmentation.  [25 pts]

B1 permits starting from released weights, and says: if you do, SAY SO and
report both fine-tuned and zero-shot numbers. Do that. A fine-tuned number
presented as if trained from scratch is the kind of thing that unravels in
office hours.
"""
from __future__ import annotations

import copy
import hashlib
import os
import sys
import tempfile
import time
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np
import spconv.pytorch as spconv
import torch
import torch.nn as nn

from dataset import load_class_names, load_seg_scene
from rob498.metrics import confusion_matrix, iou_from_confusion


@dataclass
class SegmentationResult:
    """Predictions plus everything the summary table needs."""

    pred_labels: np.ndarray            # (N,) per-point predicted class
    gt_labels: np.ndarray              # (N,) per-point ground truth, -1 = ignore
    inference_latency_ms: float
    peak_memory_mb: float
    voxel_size_m: float
    from_pretrained: bool = False      # B1: you must report this

    def metrics(self, num_classes: int) -> dict:
        """PROVIDED. mIoU and per-class IoU via the shared metrics module."""
        from rob498.metrics import confusion_matrix, iou_from_confusion

        cm = confusion_matrix(self.pred_labels, self.gt_labels, num_classes)
        return iou_from_confusion(cm)

    def subset_miou(self, class_ids: list[int], num_classes: int) -> float:
        """PROVIDED. mIoU restricted to the classes your Part E task needs. [B3]

        B3 asks whether mIoU was a good proxy for what you actually needed. Run
        this with your task's classes and compare against the full mIoU. If they
        diverge -- and they usually do, because mIoU is dominated by large easy
        classes like floor and wall -- that divergence IS the answer to B3.
        """
        iou = self.metrics(num_classes)["per_class_iou"]
        sel = iou[class_ids]
        return float(np.nanmean(sel))


def voxelize(points: np.ndarray, voxel_size: float):
    """PROVIDED. Quantize points to a voxel grid.

    Returns (coords (M, 3) int32, inverse (N,) int) where `inverse` maps each
    original point to its voxel, so you can push per-voxel predictions back to
    per-point labels for evaluation.

    Evaluate at POINT level, not voxel level. Voxel-level mIoU at 10 cm looks
    much better than it is, and B2's whole finding -- which classes degrade
    fastest as resolution coarsens -- disappears if you evaluate in the same
    coarsened space you predicted in.
    """
    pts = np.asarray(points, dtype=float)
    coords = np.floor(pts / voxel_size).astype(np.int32)
    uniq, inverse = np.unique(coords, axis=0, return_inverse=True)
    # numpy 2.0.0 returned `inverse` as (N, 1) when `axis` is given; flatten so
    # the documented (N,) shape holds on every numpy version.
    return uniq, inverse.reshape(-1)


# --------------------------------------------------------------------------- #
# YOU WRITE THESE
# --------------------------------------------------------------------------- #
def _conv_bn_relu(conv):
    return spconv.SparseSequential(conv, nn.BatchNorm1d(conv.out_channels), nn.ReLU(inplace=True))


class _ResBlock(spconv.SparseModule):
    """Two submanifold 3x3x3 convs + residual."""

    def __init__(self, cin: int, cout: int, key: str):
        super().__init__()
        self.conv1 = spconv.SubMConv3d(cin, cout, 3, padding=1, bias=False, indice_key=key)
        self.bn1 = nn.BatchNorm1d(cout)
        self.conv2 = spconv.SubMConv3d(cout, cout, 3, padding=1, bias=False, indice_key=key)
        self.bn2 = nn.BatchNorm1d(cout)
        self.proj = nn.Identity() if cin == cout else nn.Linear(cin, cout, bias=False)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        identity = self.proj(x.features)
        out = self.conv1(x)
        out = out.replace_feature(self.relu(self.bn1(out.features)))
        out = self.conv2(out)
        return out.replace_feature(self.relu(self.bn2(out.features) + identity))


class SparseUNet(nn.Module):
    """MinkUNet-style U-Net. forward(feats (M, C), coords (M, 4) [b, x, y, z]) -> (M, num_classes)."""

    def __init__(self, in_channels: int, num_classes: int,
                 enc_channels=(32, 64, 128, 256, 256), dec_channels=(256, 128, 64, 64),
                 blocks_per_stage: int = 2):
        super().__init__()
        c = enc_channels
        self.stem = spconv.SparseSequential(
            _conv_bn_relu(spconv.SubMConv3d(in_channels, c[0], 3, padding=1, bias=False,
                                            indice_key="subm0")),
            _ResBlock(c[0], c[0], "subm0"),
        )

        # Encoder: each stage halves the grid.
        self.down = nn.ModuleList()
        for i in range(1, 5):
            layers = [_conv_bn_relu(spconv.SparseConv3d(c[i - 1], c[i], 2, stride=2, bias=False,
                                                        indice_key=f"down{i}"))]
            layers += [_ResBlock(c[i], c[i], f"subm{i}") for _ in range(blocks_per_stage)]
            self.down.append(spconv.SparseSequential(*layers))

        # Decoder: inverse conv with the same key restores the voxels of down{i}.
        self.up, self.fuse = nn.ModuleList(), nn.ModuleList()
        cin = c[4]
        for j, i in enumerate(range(4, 0, -1)):
            cout = dec_channels[j]
            self.up.append(_conv_bn_relu(spconv.SparseInverseConv3d(cin, cout, 2, bias=False,
                                                                    indice_key=f"down{i}")))
            self.fuse.append(_ResBlock(cout + c[i - 1], cout, f"subm{i - 1}"))
            cin = cout

        self.head = nn.Linear(cin, num_classes)

    def forward(self, feats: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
        coords = coords.int()
        xyz = coords[:, 1:] - coords[:, 1:].min(dim=0).values  # spconv needs coords >= 0
        coords = torch.cat([coords[:, :1], xyz], dim=1).contiguous()
        shape = (xyz.max(dim=0).values + 1).clamp(min=16).tolist()  # >= 2^4 for 4 downsamples
        x = spconv.SparseConvTensor(feats, coords, shape, int(coords[:, 0].max()) + 1)

        x = self.stem(x)
        skips = [x]
        for stage in self.down:
            x = stage(x)
            skips.append(x)
        skips.pop()  # deepest level has no skip
        for up, fuse in zip(self.up, self.fuse):
            x = up(x)
            skip = skips.pop()
            x = fuse(x.replace_feature(torch.cat([x.features, skip.features], dim=1)))
        return self.head(x.features)


def build_model(architecture: str = "minkowski", num_classes: int = 20, **kwargs):
    """Build a sparse-conv net (MinkowskiNet) or point transformer (PTv3). [B1]"""
    if architecture == "minkowski":
        return SparseUNet(kwargs.pop("in_channels", 3), num_classes, **kwargs)
    raise ValueError(f"unsupported architecture: {architecture}")


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
FEATURE_DIM = 3  # voxel centre xyz: xy centred, z above the floor (no colour)


def load_class_subset(data_root, num_classes=100, classes_file=None):
    """(names, lut): `classes_file` (e.g. ScanNet++'s official
    metadata/semantic_benchmark/top100.txt), else segmentation/top100.txt if
    present, else the most frequent training classes.
    lut maps raw label -> [0, num_classes), -1 = ignore."""
    seg_dir = Path(data_root) / "segmentation"
    raw = load_class_names(data_root)
    listed = Path(classes_file) if classes_file else seg_dir / "top100.txt"
    if listed.exists():
        names = [n.strip() for n in listed.read_text().splitlines() if n.strip()]
    else:
        counts = np.zeros(len(raw), np.int64)
        for f in sorted((seg_dir / "train").glob("*.npz")):
            lab = np.load(f)["segment"]
            counts += np.bincount(lab[lab >= 0], minlength=len(raw))
        names = [raw[i] for i in np.argsort(-counts, kind="stable")[:num_classes]]
    missing = set(names) - set(raw)
    if missing:
        raise ValueError(f"classes not in classes.txt: {sorted(missing)}")
    lut = np.full(len(raw), -1, np.int64)
    lut[[raw.index(n) for n in names]] = np.arange(len(names))
    return names, lut


class SceneMappingError(ValueError):
    description = "Invalid scene label lookup"

    def __init__(self, stage, detail, **arrays):
        super().__init__(f"{self.description} ({stage}): {detail}")
        self.stage = stage
        self.arrays = arrays

    def save(self, directory, path, seed, voxel_size):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=directory, prefix=f"{path.stem}-{os.getpid()}-",
                                         suffix=".npz", delete=False) as stream:
            np.savez(stream, stage=self.stage, detail=str(self), scene=str(path),
                     augmentation_seed=seed if seed is not None else -1,
                     voxel_size=voxel_size, numpy_version=np.__version__, **self.arrays)
            return stream.name


class VoxelMappingError(SceneMappingError):
    description = "Invalid point-to-voxel mapping"


def _map_scene_labels(raw, lut, *, operands=None):
    """Map raw labels and optionally expose the operands used by this invocation."""
    if operands is None:
        operands = {}
    operands.update(loaded_labels=raw, lookup_table=lut, lut_size=len(lut))
    decoded = operands.get("decoded_labels")
    if decoded is not None and decoded.dtype.kind in "iu" and not np.array_equal(decoded, raw):
        raise SceneMappingError("label_conversion", "decoded and converted labels differ", **operands)
    raw_max = int(raw.max(initial=-1))
    operands["observed_max_before_clip"] = raw_max
    if raw_max >= len(lut):
        raise SceneMappingError("loaded_label_range", f"maximum {raw_max}, table size {len(lut)}",
                                observed_max=raw_max, **operands)
    indices = raw.clip(0)
    operands["lookup_indices"] = indices
    if indices.min(initial=0) < 0 or indices.max(initial=-1) >= len(lut):
        raise SceneMappingError("clipped_index_range", f"table size {len(lut)}", **operands)
    try:
        mapped = lut[indices]
    except IndexError as error:
        raise SceneMappingError("label_indexing", str(error), **operands) from error
    return np.where(raw >= 0, mapped, -1)


def _voxelize_fast(points, voxel_size):
    """Group points by packed integer voxel keys and map each point to its voxel."""
    c = np.floor(np.asarray(points, float) / voxel_size).astype(np.int64)
    lo = c.min(0)
    c -= lo  # 21 bits per axis: fine up to ~40 km at 2 cm
    keys = (c[:, 0] << 42) | (c[:, 1] << 21) | c[:, 2]
    # Sort key values directly to avoid the failing indirect sort in the worker.
    uk = np.unique(keys)
    inverse = np.searchsorted(uk, keys)
    # Preserve the actual operands of a failed lookup; a later replay can be correct.
    stage = None
    lower, upper = inverse.min(initial=0), inverse.max(initial=-1)
    if inverse.shape != keys.shape:
        stage = "shape"
    elif np.any(uk[1:] <= uk[:-1]):
        stage = "unique_key_order"
    elif lower < 0 or upper >= len(uk):
        stage = "range"
    elif not np.array_equal(uk[inverse], keys):
        stage = "roundtrip"
    if stage is not None:
        raise VoxelMappingError(stage, f"indices {inverse.shape} in [{lower}, {upper}], "
                                f"points {keys.shape}, voxels {len(uk)}",
                                xyz=points, local_grid=c, origin=lo, point_keys=keys,
                                unique_keys=uk, inverse=inverse)
    uniq = np.stack([uk >> 42, (uk >> 21) & 0x1FFFFF, uk & 0x1FFFFF], 1) + lo
    return uniq.astype(np.int32), inverse.reshape(-1)


def prepare_scene(coord, labels, voxel_size, num_classes, rng=None, max_voxels=None):
    """Points -> (voxel coords, feats, majority voxel labels, inverse). rng => augment."""
    xyz = coord.astype(np.float64)
    if rng is not None:  # random z-rotation, scale, flip
        t = rng.uniform(0, 2 * np.pi)
        rot = np.array([[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0], [0, 0, 1]])
        xyz = xyz @ rot.T * rng.uniform(0.9, 1.1) * [rng.choice([-1, 1]), 1, 1]
    coords, inverse = _voxelize_fast(xyz, voxel_size)

    nvox = len(coords)
    if (inverse.shape != (len(coord),) or inverse.min(initial=0) < 0
            or inverse.max(initial=-1) >= nvox):
        raise VoxelMappingError("after_lookup", f"indices {inverse.shape}, "
                                f"points {len(coord)}, voxels {nvox}",
                                xyz=xyz, coords=coords, inverse=inverse)
    if labels.shape != inverse.shape or (labels.size and labels.max() >= num_classes):
        raise ValueError(f"Invalid point labels for {num_classes} classes")
    ok = labels >= 0
    keys, counts = np.unique(inverse[ok] * num_classes + labels[ok], return_counts=True)
    vox, classes = np.divmod(keys, num_classes)
    if vox.min(initial=0) < 0 or vox.max(initial=-1) >= nvox:
        raise VoxelMappingError("class_votes", f"invalid vote index among {nvox} voxels",
                                xyz=xyz, coords=coords, inverse=inverse, labels=labels,
                                vote_keys=keys, vote_voxels=vox, num_classes=num_classes)
    max_votes = np.zeros(nvox, dtype=counts.dtype)
    np.maximum.at(max_votes, vox, counts)
    winners = counts == max_votes[vox]
    vlab = np.full(nvox, num_classes, dtype=np.int64)
    np.minimum.at(vlab, vox[winners], classes[winners])  # lowest class wins ties
    vlab[vlab == num_classes] = -1

    feats = (coords + 0.5) * voxel_size  # normalise over the whole scene, before any crop
    feats[:, :2] -= feats[:, :2].mean(axis=0)
    feats[:, 2] -= feats[:, 2].min()

    if max_voxels and len(coords) > max_voxels:  # crop around a random voxel
        centre = coords[rng.integers(len(coords))]
        keep = np.argsort(np.abs(coords - centre).max(axis=1))[:max_voxels]
        coords, feats, vlab, inverse = coords[keep], feats[keep], vlab[keep], None
    return coords, feats.astype(np.float32), vlab, inverse


class SceneDataset(torch.utils.data.Dataset):
    """One split; preprocessing runs in DataLoader workers. train/evaluate set voxel_size."""

    def __init__(self, data_root, split, lut, train=False, max_scenes=None, trace_scenes=False,
                 failure_dir=None, exclude=()):
        files = sorted((Path(data_root) / "segmentation" / split).glob("*.npz"))
        self.files = [f for f in files if f.stem not in set(exclude)][:max_scenes]  # held-out eval scene
        self.lut, self.train, self.voxel_size = lut, train, 0.05
        self.trace_scenes = trace_scenes
        self.failure_dir = failure_dir

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        path = self.files[i]
        seed = torch.randint(2**31, (1,)).item() if self.train else None
        context = f"scene={path}, voxel_size={self.voxel_size}, augmentation_seed={seed}, pid={os.getpid()}"
        if self.trace_scenes:
            print(context, file=sys.stderr, flush=True)
        try:
            scene = load_seg_scene(path)
            labels = _map_scene_labels(scene.segment, self.lut)
            rng = np.random.default_rng(seed) if self.train else None
            coords, feats, vlab, inverse = prepare_scene(
                scene.coord, labels, self.voxel_size, self.lut.max() + 1, rng,
                max_voxels=400_000 if self.train else None)
        except Exception as error:
            capture = ""
            if isinstance(error, SceneMappingError) and self.failure_dir is not None:
                try:
                    capture = f"; capture={error.save(self.failure_dir, path, seed, self.voxel_size)}"
                except OSError as save_error:
                    capture = f"; capture failed: {save_error}"
            raise RuntimeError(f"Preprocessing failed ({context}): {error}{capture}") from error
        return dict(coords=coords, feats=feats, labels=vlab, inverse=inverse,
                    point_labels=labels.astype(np.int16), name=self.files[i].stem,
                    augmentation_seed=seed)


def _raise_invalid_labels(batch, num_classes, stage, failure_dir):
    labels = batch["labels"].numpy()
    scenes = batch["scenes"]
    names = [s["name"] for s in scenes]
    invalid = labels[(labels < -1) | (labels >= num_classes)]
    observed = hashlib.sha256(labels).hexdigest()
    message = (f"Label integrity failure in {stage} batch {names}: "
               f"out-of-range values={np.unique(invalid)[:10].tolist()}, "
               f"worker_sha256={batch.get('worker_label_sha256')}, observed_sha256={observed}")
    if failure_dir is not None:
        try:
            directory = Path(failure_dir)
            directory.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=directory, prefix=f"labels-{stage}-{os.getpid()}-",
                                             suffix=".npz", delete=False) as stream:
                np.savez(stream, stage=stage, scenes=names, num_classes=num_classes,
                         seeds=[s["augmentation_seed"] if s.get("augmentation_seed") is not None
                                else -1 for s in scenes],
                         lengths=[len(s["labels"]) for s in scenes],
                         batch_labels=labels, scene_labels=np.concatenate([s["labels"] for s in scenes]),
                         worker_sha256=batch.get("worker_label_sha256", ""),
                         observed_sha256=observed)
                message += f"; capture={stream.name}"
        except OSError as error:
            message += f"; capture failed: {error}"
    raise ValueError(message)


def _check_received_labels(batch, num_classes, failure_dir):
    labels = batch["labels"]
    sender_hash = batch.get("worker_label_sha256")
    if ((labels < -1) | (labels >= num_classes)).any() or (
            sender_hash is not None and hashlib.sha256(labels.numpy()).hexdigest() != sender_hash):
        _raise_invalid_labels(batch, num_classes, "parent", failure_dir)


def collate(samples, *, num_classes=None, failure_dir=None):
    coords = [np.c_[np.full(len(s["coords"]), b, np.int32), s["coords"]]
              for b, s in enumerate(samples)]
    labels = np.concatenate([s["labels"] for s in samples])
    batch = dict(coords=torch.from_numpy(np.concatenate(coords)),
                 feats=torch.from_numpy(np.concatenate([s["feats"] for s in samples])),
                 labels=torch.from_numpy(labels), scenes=samples)
    if failure_dir is not None and num_classes is not None:
        batch["worker_label_sha256"] = hashlib.sha256(labels).hexdigest()
        if labels.size and (labels.min() < -1 or labels.max() >= num_classes):
            _raise_invalid_labels(batch, num_classes, "worker", failure_dir)
    return batch


def make_loader(data_root, split, lut, train=False, max_scenes=None, num_workers=16, trace_scenes=False,
                failure_dir=None, exclude=()):
    return torch.utils.data.DataLoader(
        SceneDataset(data_root, split, lut, train, max_scenes, trace_scenes, failure_dir, exclude),
        batch_size=2 if train else 1, shuffle=train, num_workers=num_workers,
        collate_fn=partial(collate, num_classes=int(lut.max()) + 1, failure_dir=failure_dir),
        multiprocessing_context="spawn" if num_workers else None)


@torch.no_grad()
def predict(model, coord, voxel_size):
    """(N, 3) points -> (N,) classes, e.g. for Part E's sensor cloud."""
    model.eval()
    dev = next(model.parameters()).device
    coords, feats, _, inverse = prepare_scene(coord, np.full(len(coord), -1), voxel_size, 1)
    c = np.c_[np.zeros(len(coords), np.int32), coords]
    return model(torch.from_numpy(feats).to(dev), torch.from_numpy(c).to(dev)).argmax(1).cpu().numpy()[inverse]


def _save_resume_checkpoint(state, path):
    path = Path(path)
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=path.name + ".") as staging:
        tmp = Path(staging) / path.name
        with tmp.open("wb") as stream:
            torch.save(state, stream)
            stream.flush()
            os.fsync(stream.fileno())
        tmp.replace(path)


def train(model, train_loader, val_loader, epochs: int = 50, **kwargs):
    """Train and return the fitted model plus a training log.  [B1, 12 pts]

    Log per-epoch train and val mIoU and keep the curve for your report. If val
    mIoU peaks at epoch 12 and decays after, report the peak and say you
    early-stopped -- do not quietly report the last epoch.

    kwargs: voxel_size (0.05), lr (1e-3), ckpt (path; saved every epoch and resumed from).
    Returns (model with best-val weights, log).
    """
    vs, lr, ckpt = kwargs.get("voxel_size", 0.05), kwargs.get("lr", 1e-3), kwargs.get("ckpt")
    dev, k = next(model.parameters()).device, model.head.out_features
    train_loader.dataset.voxel_size = vs
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=epochs * len(train_loader))
    loss_fn = nn.CrossEntropyLoss(ignore_index=-1)
    log = dict(loss=[], train_miou=[], val_miou=[], best_epoch=0, best_val_miou=-1.0)
    best, start = copy.deepcopy(model.state_dict()), 1
    if ckpt and Path(ckpt).exists():  # resume after a crash
        c = torch.load(ckpt, weights_only=False)
        model.load_state_dict(c["model"]), opt.load_state_dict(c["opt"])
        sched.load_state_dict(c["sched"])
        log, best, start = c["log"], c["best"], c["epoch"] + 1

    for epoch in range(start, epochs + 1):
        t0 = time.perf_counter()
        model.train()
        cm, losses = 0, []
        for b in train_loader:
            _check_received_labels(b, k, getattr(train_loader.dataset, "failure_dir", None))
            labels = b["labels"].to(dev)
            if not (labels >= 0).any():  # all-ignore crop: loss would be NaN
                continue
            try:
                logits = model(b["feats"].to(dev), b["coords"].to(dev))
            except ValueError as e:  # a tiny crop leaves 1 voxel at the deepest level: BN can't train
                if "more than 1 value per channel" not in str(e):
                    raise
                print(f"  skipping batch {[s.get('name') for s in b['scenes']]}: "
                      f"{len(labels)} voxels too few for 4 downsamplings", flush=True)
                continue
            loss = loss_fn(logits, labels)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            losses.append(loss.item())
            cm = cm + confusion_matrix(logits.argmax(1).cpu().numpy(), labels.cpu().numpy(), k)
        # train mIoU: voxel-level on augmented crops; val mIoU: point-level
        val = evaluate(model, val_loader, vs).metrics(k)["miou"]
        log["loss"].append(float(np.nanmean(losses)))
        log["train_miou"].append(iou_from_confusion(cm)["miou"])
        log["val_miou"].append(val)
        if val > log["best_val_miou"]:
            log["best_epoch"], log["best_val_miou"] = epoch, val
            best = copy.deepcopy(model.state_dict())
        print(f"  [{vs * 100:g} cm] epoch {epoch}: loss {log['loss'][-1]:.3f}  train "
              f"{log['train_miou'][-1]:.3f}  val {val:.3f}  ({time.perf_counter() - t0:.0f} s)",
              flush=True)
        if ckpt:
            _save_resume_checkpoint(dict(model=model.state_dict(), opt=opt.state_dict(),
                                         sched=sched.state_dict(), log=log, best=best, epoch=epoch), ckpt)
    model.load_state_dict(best)
    return model, log


def evaluate(model, loader, voxel_size: float) -> SegmentationResult:
    """Run inference and package a SegmentationResult.  [B1]

    Measure latency and peak GPU memory here rather than estimating them later:
    ``torch.cuda.max_memory_allocated`` after ``reset_peak_memory_stats``, and
    ``torch.cuda.synchronize()`` before you stop the clock. Without the
    synchronize you are timing kernel launches, not kernels, and the number will
    be absurdly good.
    """
    loader.dataset.voxel_size = voxel_size
    model.eval()
    dev = next(model.parameters()).device
    preds, gts, times = [], [], []
    torch.cuda.reset_peak_memory_stats(dev)
    with torch.no_grad():
        for i, b in enumerate(loader):  # batch size 1
            feats, coords = b["feats"].to(dev), b["coords"].to(dev)
            if i == 0:
                model(feats, coords)  # warm-up: first spconv call does one-off setup
            torch.cuda.synchronize(dev)
            t0 = time.perf_counter()
            logits = model(feats, coords)
            torch.cuda.synchronize(dev)
            times.append((time.perf_counter() - t0) * 1000)
            s = b["scenes"][0]
            preds.append(logits.argmax(1).cpu().numpy().astype(np.int16)[s["inverse"]])
            gts.append(s["point_labels"])
    return SegmentationResult(np.concatenate(preds), np.concatenate(gts), float(np.mean(times)),
                              torch.cuda.max_memory_allocated(dev) / 2**20, voxel_size)


def voxel_size_ablation(models, loader, voxel_sizes=(0.02, 0.05, 0.10)) -> list:
    """Ablate voxel size; plot mIoU and latency against it.  [B2, 7 pts]

    `models` maps each voxel size to a model TRAINED at that voxel size. Running
    one model at voxel sizes it was not trained at measures train/test mismatch
    -- its kernels' receptive field in metres changes with the voxel -- rather
    than what the resolution costs, so train once per size. Returns one record
    per voxel size: mIoU, per-class IoU, and latency.

    B2 asks which classes degrade fastest as resolution coarsens and what they
    have in common. Sort per-class IoU by the drop from 2 cm to 10 cm and look
    at the top of that list before you write the explanation -- the answer is a
    property of the objects, and it will be obvious once you see them together.
    """
    records = []
    for vs in voxel_sizes:
        res = evaluate(models[vs], loader, vs)
        m = res.metrics(models[vs].head.out_features)
        records.append(dict(voxel_size_m=vs, miou=m["miou"], per_class_iou=m["per_class_iou"],
                            latency_ms=res.inference_latency_ms))
    return records
