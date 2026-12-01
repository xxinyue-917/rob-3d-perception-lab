"""Lab 1 Part C -- Per-scene optimization (3D Gaussian Splatting).  [20 pts]

You are not asked to write a rasterizer. Use an existing 3DGS implementation and
record its version and commit -- C1's numbers are not reproducible without it.

C3 is the part that carries the lab's argument: report accuracy and completeness
against ground truth AT THE LAB'S FIXED THRESHOLD (``--recon-threshold``, the same
one D3 uses for the feed-forward reconstruction) so the numbers are comparable, then comment on the relationship between your PSNR and your
geometric accuracy. "They are not the same ordering, and the gap is the
finding."
"""
from __future__ import annotations

import time
from dataclasses import dataclass, replace

import numpy as np

SH_C0 = 0.28209479177387814  # degree-0 spherical-harmonic constant


@dataclass
class SplatModel:
    """A fitted 3DGS model, in the course conventions.

    Attributes:
        means: (N, 3) Gaussian centres, world frame, metres.
        scales: (N, 3) per-axis standard deviations in METRES (linear, > 0).
        rotations: (N, 4) unit quaternions ``(qx, qy, qz, qw)``, scalar LAST,
            mapping the Gaussian's local axes into the world frame.
        opacities: (N,) in [0, 1] (after the sigmoid).
        sh_coeffs: (N, K, 3) spherical-harmonic colour coefficients.

    Rasterizers store something else: gsplat and the reference 3DGS code keep
    LOG scales, LOGIT opacities, and SCALAR-FIRST ``(w, x, y, z)`` quaternions.
    Convert when you build this object -- ``exp``, ``sigmoid``, and a roll of
    the quaternion -- because every provided function, including
    :func:`filter_floaters`, reads these fields in the units above.
    :meth:`validate` catches the common slip of passing raw log-scales.
    """

    means: np.ndarray
    scales: np.ndarray
    rotations: np.ndarray
    opacities: np.ndarray
    sh_coeffs: np.ndarray
    fit_time_s: float = float("nan")
    peak_gpu_mb: float = float("nan")

    @property
    def n_gaussians(self) -> int:
        return len(self.means)

    def validate(self) -> None:
        """PROVIDED. Raise if a field is not in the units documented above."""
        n = len(self.means)
        shapes = {"means": (self.means, (n, 3)), "scales": (self.scales, (n, 3)),
                  "rotations": (self.rotations, (n, 4)), "opacities": (self.opacities, (n,))}
        for name, (a, want) in shapes.items():
            if np.shape(a) != want:
                raise ValueError(f"SplatModel.{name} has shape {np.shape(a)}, expected {want}")
        if np.shape(self.sh_coeffs)[:1] != (n,) or np.ndim(self.sh_coeffs) != 3:
            raise ValueError(f"SplatModel.sh_coeffs has shape {np.shape(self.sh_coeffs)}, "
                             f"expected ({n}, K, 3)")
        if n and np.min(self.scales) <= 0:
            raise ValueError("SplatModel.scales must be linear standard deviations in metres "
                             "(> 0). Negative values mean log-scales were passed: apply exp().")
        if n and (np.min(self.opacities) < 0 or np.max(self.opacities) > 1):
            raise ValueError("SplatModel.opacities must be in [0, 1]. Values outside mean "
                             "logits were passed: apply a sigmoid.")
        if n and not np.allclose(np.linalg.norm(self.rotations, axis=1), 1.0, atol=1e-3):
            raise ValueError("SplatModel.rotations must be unit quaternions (qx, qy, qz, qw).")

    def memory_mb(self) -> float:
        """PROVIDED. Resident bytes of the fitted parameters held here.

        This counts the arrays a downstream consumer must keep -- means, scales,
        rotations, opacities, SH coefficients -- at their stored dtype, which is
        the representation's cost at query time (Part E). It deliberately
        excludes training-time state (Adam moments, gradient accumulators,
        densification counters), which can be several times larger: report that
        as ``peak_gpu_mb`` from the fit, and say which number the memory column
        of your summary table holds.
        """
        return sum(np.asarray(a).nbytes for a in
                   (self.means, self.scales, self.rotations,
                    self.opacities, self.sh_coeffs)) / 1024 ** 2

    def summary(self) -> dict[str, float]:
        return {"n_gaussians": self.n_gaussians, "memory_mb": self.memory_mb(),
                "fit_time_s": self.fit_time_s, "peak_gpu_mb": self.peak_gpu_mb}


def psnr(pred: np.ndarray, gt: np.ndarray, max_val: float = 1.0) -> float:
    """PROVIDED. PSNR in dB between two images in [0, max_val]."""
    pred = np.asarray(pred, dtype=float)
    gt = np.asarray(gt, dtype=float)
    if pred.shape != gt.shape:
        raise ValueError(f"shape mismatch: {pred.shape} vs {gt.shape}")
    mse = float(np.mean((pred - gt) ** 2))
    return float("inf") if mse == 0 else float(10 * np.log10(max_val ** 2 / mse))


def filter_floaters(
    model: SplatModel, opacity_threshold: float = 0.1,
    max_scale_m: float = 0.5, k_neighbors: int = 8, max_neighbor_dist_m: float = 0.3
) -> np.ndarray:
    """PROVIDED. A defensible floater filter, returning a keep mask.

    Removes Gaussians that are (a) nearly transparent, (b) implausibly large, or
    (c) isolated from any neighbour. Provided so that everyone starts from the
    same baseline -- but C2 requires you to DOCUMENT THE PROCEDURE PRECISELY, so
    if you tune these thresholds, report the values you used and what changed.

    A splat fit always produces floaters. They barely affect PSNR, because they
    are nearly invisible from the training views, and they wreck geometric
    accuracy and collision checking. That asymmetry is the mechanism behind the
    ranking flip Part E3 asks you to find -- so do not silently tune them away
    and then report that no flip exists.
    """
    from scipy.spatial import cKDTree

    model.validate()          # linear scales and [0, 1] opacities, or this is meaningless
    keep = model.opacities > opacity_threshold
    keep &= np.max(model.scales, axis=1) < max_scale_m
    if keep.sum() > k_neighbors:
        pts = model.means[keep]
        d, _ = cKDTree(pts).query(pts, k=min(k_neighbors + 1, len(pts)))
        isolated = d[:, 1:].mean(axis=1) > max_neighbor_dist_m
        idx = np.where(keep)[0]
        keep[idx[isolated]] = False
    return keep


# --------------------------------------------------------------------------- #
# YOU WRITE THESE
# --------------------------------------------------------------------------- #
def fit_splats(images, poses, intrinsics, n_iterations: int = 30_000, **kwargs) -> SplatModel:
    """Fit 3DGS to the evaluation scene.  [C1, 8 pts]

    `images` (V, H, W, 3) in [0, 1], `poses` (V, 4, 4) camera-to-world with
    OpenCV axes (``dataset.EvalScene`` provides both), `intrinsics` (3, 3). Pass the
    TRAINING views only. gsplat's ``rasterization`` wants world-to-camera
    ``viewmats``: invert the poses with ``rob498.se3.inverse``.

    C1 wants PSNR, SSIM, and LPIPS on the HELD-OUT views, the final Gaussian
    count, wall-clock fit time, and peak GPU memory. Held-out means held out --
    if the fit ever saw those views, every number in your report is optimistic
    and the comparison against the other two representations is void.

    kwargs: init_points (N, 3) and init_colors (N, 3) uint8 -- the sensor cloud of
    the training views (``scene.fused_points``); without them a random cloud in
    the camera bounds is used. sh_degree (3), seed (0), log_every (1000).
    Hyper-parameters follow gsplat's examples/simple_trainer.py defaults.
    """
    import torch
    import torch.nn.functional as F
    from gsplat import rasterization
    from gsplat.strategy import DefaultStrategy
    from scipy.spatial import cKDTree

    from rob498.se3 import inverse

    dev = torch.device("cuda")
    sh_degree, log_every = kwargs.get("sh_degree", 3), kwargs.get("log_every", 1000)
    torch.manual_seed(kwargs.get("seed", 0))
    rng = np.random.default_rng(kwargs.get("seed", 0))
    V, H, W, _ = np.shape(images)
    gts = torch.as_tensor(np.asarray(images, np.float32))                 # stays on CPU
    viewmats = torch.as_tensor(np.stack([inverse(T) for T in poses]), dtype=torch.float32, device=dev)
    Ks = torch.as_tensor(intrinsics, dtype=torch.float32, device=dev)[None]
    centres = np.asarray(poses)[:, :3, 3]
    scene_scale = 1.1 * float(np.linalg.norm(centres - centres.mean(0), axis=1).max())

    pts = kwargs.get("init_points")
    if pts is None:  # random init inside the camera bounds
        lo, hi = centres.min(0) - scene_scale, centres.max(0) + scene_scale
        pts, cols = rng.uniform(lo, hi, (100_000, 3)), rng.integers(0, 256, (100_000, 3))
    else:
        cols = kwargs.get("init_colors", np.full((len(pts), 3), 128))
    pts, rgb = np.asarray(pts, np.float32), np.asarray(cols, np.float32) / 255.0
    d, _ = cKDTree(pts).query(pts, k=4)                                    # 3 nearest neighbours
    log_s = np.log(np.clip(d[:, 1:].mean(1), 1e-4, None))
    n = len(pts)

    t = lambda a: torch.nn.Parameter(torch.as_tensor(a, dtype=torch.float32, device=dev))
    params = torch.nn.ParameterDict({
        "means": t(pts),
        "scales": t(np.repeat(log_s[:, None], 3, 1)),                      # log metres
        "quats": t(rng.normal(size=(n, 4))),                               # (w, x, y, z)
        "opacities": t(np.full(n, np.log(0.1 / 0.9))),                     # logit(0.1)
        "sh0": t(((rgb - 0.5) / SH_C0)[:, None]),
        "shN": t(np.zeros((n, (sh_degree + 1) ** 2 - 1, 3))),
    })
    lrs = {"means": 1.6e-4 * scene_scale, "scales": 5e-3, "quats": 1e-3,
           "opacities": 5e-2, "sh0": 2.5e-3, "shN": 2.5e-3 / 20}
    opts = {k: torch.optim.Adam([params[k]], lr=lr, eps=1e-15) for k, lr in lrs.items()}
    # means lr decays exponentially to 1% of its start, as in the reference trainer
    mean_sched = torch.optim.lr_scheduler.ExponentialLR(opts["means"], 0.01 ** (1 / n_iterations))
    strategy = DefaultStrategy()
    strategy.check_sanity(params, opts)
    state = strategy.initialize_state(scene_scale=scene_scale)

    torch.cuda.reset_peak_memory_stats(dev)
    t0 = time.perf_counter()
    for step in range(n_iterations):
        i = int(rng.integers(V))
        gt = gts[i].to(dev, non_blocking=True)[None]
        render, _, info = rasterization(
            params["means"], params["quats"], torch.exp(params["scales"]),
            torch.sigmoid(params["opacities"]), torch.cat([params["sh0"], params["shN"]], 1),
            viewmats[i:i + 1], Ks, W, H, sh_degree=min(step // 1000, sh_degree), packed=False)
        loss = 0.8 * F.l1_loss(render, gt) + 0.2 * (1 - _ssim(render, gt))
        strategy.step_pre_backward(params, opts, state, step, info)
        loss.backward()
        for o in opts.values():
            o.step()
            o.zero_grad(set_to_none=True)
        mean_sched.step()
        strategy.step_post_backward(params, opts, state, step, info, packed=False)
        if log_every and (step % log_every == 0 or step == n_iterations - 1):
            print(f"  [3dgs] step {step}: loss {loss.item():.4f}, "
                  f"{len(params['means'])} gaussians", flush=True)
    torch.cuda.synchronize(dev)
    fit_time = time.perf_counter() - t0

    g = {k: v.detach().cpu().numpy() for k, v in params.items()}
    q = g["quats"] / np.linalg.norm(g["quats"], axis=1, keepdims=True)
    model = SplatModel(means=g["means"], scales=np.exp(g["scales"]),
                       rotations=q[:, [1, 2, 3, 0]],                       # wxyz -> xyzw
                       opacities=1 / (1 + np.exp(-g["opacities"])),
                       sh_coeffs=np.concatenate([g["sh0"], g["shN"]], 1),
                       fit_time_s=fit_time,
                       peak_gpu_mb=torch.cuda.max_memory_allocated(dev) / 2**20)
    model.validate()
    return model


def _ssim(x, y, window: int = 11, sigma: float = 1.5):
    """Differentiable SSIM of (B, H, W, C) images in [0, 1] (Gaussian window)."""
    import torch
    import torch.nn.functional as F

    x, y = x.permute(0, 3, 1, 2), y.permute(0, 3, 1, 2)
    c = x.shape[1]
    g = torch.exp(-(torch.arange(window, device=x.device) - window // 2) ** 2 / (2 * sigma ** 2))
    g = (g / g.sum())[None] * (g / g.sum())[:, None]
    w = g.expand(c, 1, window, window).contiguous()
    blur = lambda z: F.conv2d(z, w, padding=window // 2, groups=c)
    mx, my = blur(x), blur(y)
    vx, vy, cov = blur(x * x) - mx ** 2, blur(y * y) - my ** 2, blur(x * y) - mx * my
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    s = ((2 * mx * my + c1) * (2 * cov + c2)) / ((mx ** 2 + my ** 2 + c1) * (vx + vy + c2))
    return s.mean()


def render(model: SplatModel, T_wc: np.ndarray, K: np.ndarray, width: int, height: int):
    """(H, W, 3) image in [0, 1] of `model` seen from camera-to-world pose `T_wc`."""
    import torch
    from gsplat import rasterization

    from rob498.se3 import inverse

    dev = torch.device("cuda")
    f = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32, device=dev)
    sh = f(model.sh_coeffs)
    with torch.no_grad():
        img, _, _ = rasterization(
            f(model.means), f(model.rotations[:, [3, 0, 1, 2]]), f(model.scales),
            f(model.opacities), sh, f(inverse(T_wc))[None], f(K)[None], width, height,
            sh_degree=int(round(np.sqrt(sh.shape[1]))) - 1)
    return img[0].clamp(0, 1).cpu().numpy()


def evaluate_views(model: SplatModel, images, poses, K) -> dict:
    """PSNR / SSIM / LPIPS of `model` on held-out views; per-view lists and means."""
    import lpips
    import torch
    from skimage.metrics import structural_similarity

    net = lpips.LPIPS(net="alex", verbose=False).cuda()
    to_t = lambda a: torch.as_tensor(a, dtype=torch.float32).permute(2, 0, 1)[None].cuda() * 2 - 1
    out = {"psnr": [], "ssim": [], "lpips": []}
    for gt, T in zip(images, poses):
        pred = render(model, T, K, gt.shape[1], gt.shape[0])
        out["psnr"].append(psnr(pred, gt))
        out["ssim"].append(float(structural_similarity(pred, gt, channel_axis=2, data_range=1.0)))
        with torch.no_grad():
            out["lpips"].append(float(net(to_t(pred), to_t(gt))))
    out.update({f"{k}_mean": float(np.mean(v)) for k, v in list(out.items())})
    return out


def subset(model: SplatModel, keep: np.ndarray) -> SplatModel:
    """The Gaussians selected by boolean mask `keep` (fit stats carried over)."""
    return replace(model, means=model.means[keep], scales=model.scales[keep],
                   rotations=model.rotations[keep], opacities=model.opacities[keep],
                   sh_coeffs=model.sh_coeffs[keep])


def extract_surface(model: SplatModel, method: str = "opacity_threshold", **kwargs):
    """Extract a surface or occupancy estimate from the splats.  [C2, 6 pts]

    Returns (vertices, faces) or a point set -- state which and why.

    C2 requires the procedure documented precisely: the opacity threshold, how
    you treat ANISOTROPIC Gaussians, and how you handle floaters. The
    anisotropic question is the substantive one: a Gaussian that is long and
    thin is a legitimate surface element viewed edge-on, or an artefact
    stretched along a viewing ray, and distinguishing them is the whole problem.
    Whatever rule you adopt, state it as a predicate on the scales and show what
    it removes.

    Returns a POINT SET, (points (M, 3), info). A point set is what C3's metric
    and Part E consume, and it avoids a meshing step whose own parameters would
    confound the comparison. Procedure (each stage's count is in `info`):
      1. floaters: the provided ``filter_floaters`` (opacity > opacity_threshold,
         max scale < max_scale_m, not isolated from its k nearest neighbours);
      2. anisotropy: with sorted scales s1 >= s2 >= s3, drop NEEDLES, i.e.
         s1 / s2 > needle_ratio. A flat disc (s1 ~ s2 >> s3) is a surface element
         and is kept; only one long axis marks a Gaussian stretched along a ray;
      3. points: each kept Gaussian contributes its centre plus
         `samples_per_gaussian` points drawn on its disc (its two largest axes,
         within one standard deviation), so large flat splats cover their area.
    kwargs: opacity_threshold (0.1), max_scale_m (0.5), needle_ratio (4.0),
    samples_per_gaussian (4), seed (0).
    """
    if method != "opacity_threshold":
        raise ValueError(f"unknown method {method!r}")
    ratio, k = kwargs.get("needle_ratio", 4.0), kwargs.get("samples_per_gaussian", 4)
    keep_float = filter_floaters(model, opacity_threshold=kwargs.get("opacity_threshold", 0.1),
                                 max_scale_m=kwargs.get("max_scale_m", 0.5))
    s = np.sort(model.scales, axis=1)[:, ::-1]
    needle = s[:, 0] / s[:, 1] > ratio
    keep = keep_float & ~needle
    info = {"n_gaussians": model.n_gaussians, "removed_floaters": int((~keep_float).sum()),
            "removed_needles": int((keep_float & needle).sum()), "kept": int(keep.sum()),
            "keep_mask": keep, "needle_ratio": ratio}

    m = subset(model, keep)
    pts = [m.means]
    if k and len(m.means):
        x, y, z, w = m.rotations.T                                        # rotation matrices
        R = np.stack([np.stack([1 - 2 * (y*y + z*z), 2 * (x*y - z*w), 2 * (x*z + y*w)], -1),
                      np.stack([2 * (x*y + z*w), 1 - 2 * (x*x + z*z), 2 * (y*z - x*w)], -1),
                      np.stack([2 * (x*z - y*w), 2 * (y*z + x*w), 1 - 2 * (x*x + y*y)], -1)], 1)
        order = np.argsort(-m.scales, axis=1)[:, :2]                      # two largest axes
        axes = np.take_along_axis(R, order[:, None, :], 2)                # (M, 3, 2)
        sig = np.take_along_axis(m.scales, order, 1)                      # (M, 2)
        uv = np.random.default_rng(kwargs.get("seed", 0)).uniform(-1, 1, (len(m.means), k, 2))
        pts.append((m.means[:, None] + np.einsum("mij,mkj->mki", axes, uv * sig[:, None])).reshape(-1, 3))
    return np.concatenate(pts), info


def evaluate_geometry(surface_points: np.ndarray, gt_mesh_points: np.ndarray,
                      threshold: float = 0.05):
    """Accuracy and completeness against ground truth.  [C3, 6 pts]

    Call ``rob498.metrics.accuracy_completeness`` with the lab's fixed threshold
    (``--recon-threshold``), the same one D3 uses -- the point of holding it
    fixed is that the splat and feed-forward numbers become comparable -- and
    return its ``ReconResult``.

    Then answer the actual question: how does your PSNR ordering relate to your
    geometric accuracy ordering? If the model with the best PSNR does not have
    the best accuracy, say why. The mechanism is usually that view synthesis is
    rewarded for reproducing appearance from the training viewpoints and is
    indifferent to where the geometry actually sits along the ray.
    """
    from rob498.metrics import accuracy_completeness

    return accuracy_completeness(surface_points, gt_mesh_points, threshold)
