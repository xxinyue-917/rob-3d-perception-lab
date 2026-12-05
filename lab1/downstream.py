"""Lab 1 Part E -- The downstream task.  [40 pts]

THE TRAP IN THIS LAB, restated: three pipelines and a table of PSNR values,
concluding that the highest number wins, fails this part -- 40 of the lab's 100
points. The question is not which representation reconstructs best. It is which
one a robot can use.

The query harness below is PROVIDED and you should not modify it. E2 requires
the query procedure held fixed across representations so the comparison is about
the representation and not your query code. If each representation gets its own
bespoke query implementation, the comparison measures your three implementations
and the finding is worthless. What you implement is one `occupancy_query`
per representation behind a common interface.

The three representations are the ones Parts B-D built -- the segmented sensor
point cloud (B), the splats (C), and the feed-forward reconstruction (D) -- plus
a TSDF fused from the same depth, as the baseline every row is read against.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


class OccupancyQuery(ABC):
    """One representation's answer to "is the point x occupied?".

    This interface is the whole lab in miniature. "Is the point x occupied?" has
    a different procedure and a different asymptotic cost for each of the three
    representations, and for a splat model the answer is not even well defined
    -- a Gaussian has support everywhere, so any occupancy answer depends on a
    threshold you chose. Implement one subclass per representation, and state in
    your report what each is really thresholding and what it costs per query.

    ROBOT RADIUS. Every subclass takes ``robot_radius_m``. With r > 0,
    ``is_occupied(x)`` asks whether a sphere of radius r centred at x touches
    the scene -- the configuration-space obstacle of a spherical robot, which is
    what collision checking needs. With r = 0 it is point occupancy. Use the SAME
    r for every representation and for :func:`label_ground_truth_occupancy`.
    """

    name: str = "unnamed"

    @abstractmethod
    def is_occupied(self, points: np.ndarray) -> np.ndarray:
        """(N, 3) points -> (N,) boolean occupancy."""

    @abstractmethod
    def memory_mb(self) -> float:
        """Resident size of the representation, in MB. Measure, do not estimate."""

    def describe(self) -> str:
        """One sentence on what is being thresholded. Quote it in E2 and E4."""
        return f"{self.name}: no description provided"


@dataclass
class QueryTiming:
    """Latency of a batch of queries, for the summary table's latency column."""

    total_s: float
    n_queries: int

    @property
    def per_query_ms(self) -> float:
        return 1000.0 * self.total_s / max(self.n_queries, 1)


def time_queries(q: OccupancyQuery, points: np.ndarray, repeats: int = 3) -> QueryTiming:
    """PROVIDED. Time a batch of occupancy queries, best of `repeats`.

    Best-of rather than mean, to reduce the effect of an unlucky GC pause or a
    competing job on the cluster. Say `repeats` in your report.
    """
    import time

    best = float("inf")
    for _ in range(repeats):
        t0 = time.perf_counter()
        q.is_occupied(points)
        best = min(best, time.perf_counter() - t0)
    return QueryTiming(total_s=best, n_queries=len(points))


def sample_configurations(
    bounds_min: np.ndarray, bounds_max: np.ndarray, n: int = 2000, seed: int = 0
) -> np.ndarray:
    """PROVIDED. Uniformly sample (n, 3) positions in an axis-aligned box.

    Provided so that every student queries the SAME distribution of points given
    the same seed, which makes your false-negative rates comparable to a
    classmate's. Report the seed.
    """
    rng = np.random.default_rng(seed)
    lo = np.asarray(bounds_min, dtype=float)
    hi = np.asarray(bounds_max, dtype=float)
    return rng.uniform(lo, hi, size=(n, 3))


def _raycasting_scene(vertices, faces):
    import open3d as o3d

    tm = o3d.t.geometry.TriangleMesh()
    tm.vertex.positions = o3d.core.Tensor(np.asarray(vertices, np.float32))
    tm.triangle.indices = o3d.core.Tensor(np.asarray(faces, np.int32))
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(tm)
    return scene


def observed_mask(points, poses, K, width, height, gt_mesh_vertices, gt_mesh_faces,
                  robot_radius_m: float = 0.0) -> np.ndarray:
    """PROVIDED. (N,) True where some camera saw the point.  [E1]

    A point counts as observed when it projects into at least one of the given
    camera views and lies no further from that camera than the ground-truth
    surface at that pixel, plus ``robot_radius_m``. Everything else -- behind a
    wall, inside a cabinet, outside every view -- is unobserved. No
    representation built from these images can know anything about unobserved
    space, so scoring it would measure luck, not the representation.
    """
    import open3d as o3d

    from rob498.se3 import inverse

    scene = _raycasting_scene(gt_mesh_vertices, gt_mesh_faces)
    pts = np.asarray(points, float)
    seen = np.zeros(len(pts), bool)
    u, v = np.meshgrid(np.arange(width, dtype=float), np.arange(height, dtype=float))
    dirs_c = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], -1).reshape(-1, 3)
    for T in poses:
        dirs = dirs_c @ T[:3, :3].T
        rays = np.hstack([np.broadcast_to(T[:3, 3], dirs.shape), dirs]).astype(np.float32)
        depth = scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy().reshape(height, width)
        pc = pts @ inverse(T)[:3, :3].T + inverse(T)[:3, 3]
        z = pc[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            px = np.round(K[0, 0] * pc[:, 0] / z + K[0, 2]).astype(int)
            py = np.round(K[1, 1] * pc[:, 1] / z + K[1, 2]).astype(int)
        ok = (z > 0) & (px >= 0) & (px < width) & (py >= 0) & (py < height)
        dd = np.full(len(pts), -np.inf)
        dd[ok] = depth[py[ok], px[ok]]
        seen |= ok & (z <= dd + robot_radius_m)
    return seen


def sample_task_configurations(scene, n: int = 2000, seed: int = 0, robot_radius_m: float = 0.15,
                               cameras: list[str] | None = None, oversample: int = 10) -> np.ndarray:
    """PROVIDED. The (n, 3) configurations Part E is evaluated on.  [E1]

    Draws candidates with :func:`sample_configurations` in ``scene.bounds()``
    and keeps the first ``n`` that :func:`observed_mask` accepts, so everyone
    with the same seed and radius gets the same points. ``scene`` is a
    :class:`dataset.EvalScene`. Pass these points to
    :func:`label_ground_truth_occupancy` and :func:`evaluate_representations`,
    and report the seed and radius.
    """
    v, f = scene.gt_mesh()
    lo, hi = scene.bounds()
    cams = scene.names if cameras is None else cameras
    for factor in (oversample, oversample * 5):
        cand = sample_configurations(lo, hi, n=n * factor, seed=seed)
        keep = observed_mask(cand, scene.poses(cams), scene.K, scene.width, scene.height, v, f,
                             robot_radius_m)
        if keep.sum() >= n:
            return cand[keep][:n]
    raise RuntimeError(f"only {int(keep.sum())} of {n * factor} samples are in observed space")


def evaluate_representations(
    queries: list[OccupancyQuery],
    test_points: np.ndarray,
    gt_occupied: np.ndarray,
) -> dict[str, dict]:
    """PROVIDED. Run the identical evaluation across every representation.

    This is the fixed procedure E2 requires. Returns a dict keyed by
    representation name, each holding the binary rates from
    ``rob498.metrics.binary_rates`` plus latency and memory.

    Read the false-NEGATIVE rate first. For collision checking a false negative
    is a collision and a false positive is a detour, and E1 asks you to say what
    each costs. They are not symmetric and a single accuracy number hides it.
    """
    from rob498.metrics import binary_rates

    gt = np.asarray(gt_occupied).astype(bool)
    if len(gt) != len(test_points):
        raise ValueError(f"{len(gt)} labels for {len(test_points)} points")

    out: dict[str, dict] = {}
    for q in queries:
        pred = np.asarray(q.is_occupied(test_points)).astype(bool)
        if pred.shape != gt.shape:
            raise ValueError(
                f"{q.name}.is_occupied returned {pred.shape}, expected {gt.shape}")
        rates = binary_rates(pred, gt)
        timing = time_queries(q, test_points)
        out[q.name] = {
            **rates,
            "query_latency_ms": timing.per_query_ms,
            "memory_mb": q.memory_mb(),
            "description": q.describe(),
        }
    return out


def find_ranking_flip(
    fidelity: dict[str, float], task: dict[str, float], higher_is_better_task: bool = True
) -> list[tuple[str, str]]:
    """PROVIDED. Find pairs whose fidelity and task rankings disagree.  [E3]

    Args:
        fidelity: representation name -> fidelity score (higher is better).
        task: representation name -> task metric.

    Returns:
        Pairs (a, b) where a beats b on fidelity but loses on the task. A tie on
        either metric is not a flip.

    This finds the flip mechanically; it does not explain it, and E3 is graded
    on the explanation. If the list comes back empty, that is a reportable
    result -- E3 gives full credit for a well-supported negative -- but check
    first that your fidelity metric is the one that should rank things (PSNR
    ranks rendering, not geometry) before concluding no flip exists.
    """
    flips = []
    for a in fidelity:
        for b in fidelity:
            if a == b or a not in task or b not in task:
                continue
            better_fid = fidelity[a] > fidelity[b]
            worse_task = task[a] < task[b] if higher_is_better_task else task[a] > task[b]
            if better_fid and worse_task:
                flips.append((a, b))
    return flips


# --------------------------------------------------------------------------- #
# YOU WRITE THESE -- one subclass per representation
# --------------------------------------------------------------------------- #
class TSDFOccupancy(OccupancyQuery):
    """Occupancy from a TSDF baseline.  [E2]

    Fuse the TSDF from the dataset's training-view depth and poses with Open3D's
    ``open3d.pipelines.integration.UniformTSDFVolume``. That is permitted: the
    TSDF is the baseline here, not the thing assessed. The occupancy query on it
    is yours. ``extract_volume_tsdf()`` returns the dense grid -- (res**3, 2)
    rows of (tsdf, weight), x-major, tsdf normalised by ``sdf_trunc`` -- and
    trilinear interpolation of it at the query point, compared against the
    robot radius, is O(1) per query: the honest advantage of a grid, and worth
    saying out loud. (``ScalableTSDFVolume`` is the right class for extracting
    a mesh, but it does not expose its voxels for querying.)

    Three conventions bite here. ``integrate`` takes the WORLD-TO-CAMERA
    extrinsic, the inverse of the ``T_wc`` the dataset gives you. Voxels with
    weight 0 were never observed, and their tsdf of 0 is not "on the surface" --
    decide whether unobserved space is occupied, and say so. And the truncation
    distance must exceed the robot radius, or every query beyond it reads as free.
    """

    name = "tsdf"

    def __init__(self, depths, poses, intrinsics, voxel_size_m: float = 0.04,
                 robot_radius_m: float = 0.0, **kwargs):
        """`depths` (V, H, W) metres, `poses` (V, 4, 4) camera-to-world."""
        import open3d as o3d

        integ = o3d.pipelines.integration
        self.r, self.voxel, max_depth = robot_radius_m, voxel_size_m, kwargs.get("max_depth", 8.0)
        self.trunc = kwargs.get("sdf_trunc", max(3 * voxel_size_m, robot_radius_m + 2 * voxel_size_m))
        K, poses = np.asarray(intrinsics, float), np.asarray(poses, float)
        H, W = np.shape(depths[0])
        # Cube bounds: camera centres plus every 8th back-projected depth pixel.
        v, u = np.mgrid[0:H:8, 0:W:8]
        pts = [poses[:, :3, 3]]
        for d, T in zip(depths, poses):
            z = np.asarray(d)[::8, ::8]
            ok = (z > 0) & (z <= max_depth)
            p = np.c_[(u[ok] - K[0, 2]) / K[0, 0] * z[ok], (v[ok] - K[1, 2]) / K[1, 1] * z[ok], z[ok]]
            pts.append(p @ T[:3, :3].T + T[:3, 3])
        pts = np.concatenate(pts)
        self.origin = pts.min(0) - self.trunc
        self.res = int(np.ceil((pts.max(0) + self.trunc - self.origin).max() / voxel_size_m))
        vol = integ.UniformTSDFVolume(self.res * voxel_size_m, self.res, self.trunc,
                                      integ.TSDFVolumeColorType.NoColor, self.origin)
        cam = o3d.camera.PinholeCameraIntrinsic(W, H, K[0, 0], K[1, 1], K[0, 2], K[1, 2])
        color = o3d.geometry.Image(np.zeros((H, W, 3), np.uint8))
        for d, T in zip(depths, poses):   # integrate() takes world-to-camera
            rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
                color, o3d.geometry.Image(np.ascontiguousarray(d, np.float32)), depth_scale=1.0,
                depth_trunc=max_depth, convert_rgb_to_intensity=False)
            vol.integrate(rgbd, cam, np.linalg.inv(T))
        from scipy.ndimage import distance_transform_edt

        g = np.asarray(vol.extract_volume_tsdf()).reshape(self.res, self.res, self.res, 2)
        # Signed distance in metres; never-observed voxels (weight 0) count as occupied.
        sdf = np.where(g[..., 1] > 0, g[..., 0] * self.trunc, -self.trunc)
        # The TSDF stores PROJECTIVE distance (along the viewing ray), which overstates the
        # clearance to surfaces seen at grazing angles (e.g. the floor). Bound it by the
        # Euclidean distance to the nearest occupied voxel (an ESDF, as in Voxblox).
        occ = sdf <= 0
        esdf = distance_transform_edt(~occ, sampling=voxel_size_m) - 0.5 * voxel_size_m
        self.sdf = np.where(occ, sdf, np.minimum(sdf, esdf)).astype(np.float32)
        self.surface_points = np.asarray(vol.extract_triangle_mesh().vertices)  # fidelity only

    def is_occupied(self, points: np.ndarray) -> np.ndarray:
        f = (np.asarray(points, float) - self.origin) / self.voxel - 0.5   # voxel-centre coords
        i0 = np.floor(f).astype(int)
        t = f - i0
        inside = ((i0 >= 0) & (i0 < self.res - 1)).all(1)
        i0 = np.clip(i0, 0, self.res - 2)
        d = np.zeros(len(f))
        for c in np.ndindex(2, 2, 2):     # trilinear interpolation: O(1) per query
            w = np.prod(np.where(c, t, 1 - t), axis=1)
            d += w * self.sdf[i0[:, 0] + c[0], i0[:, 1] + c[1], i0[:, 2] + c[2]]
        return ~inside | (d <= self.r)    # outside the grid = unobserved = occupied

    def memory_mb(self) -> float:
        return self.sdf.nbytes / 2**20

    def describe(self) -> str:
        return (f"tsdf: trilinear min(projective TSDF, ESDF) <= r (voxel {self.voxel} m, trunc "
                f"{self.trunc:.2f} m); unobserved voxels are occupied")


class SplatOccupancy(OccupancyQuery):
    """Occupancy from your 3DGS model.  [E2 -- and the crux of E3]

    State precisely what quantity you are thresholding, and why the answer is
    not well defined. A Gaussian has support everywhere, so any occupancy answer
    depends on a threshold you chose;
    accumulated opacity along a ray, density at the point, and distance to the
    nearest Gaussian centre scaled by its covariance are all defensible and they
    disagree. Pick one, define it in an equation, and note what the others would
    have given.

    The robot radius has a clean form here: a sphere of radius r swept against a
    Gaussian with covariance Sigma behaves, to second order, like a Gaussian with
    covariance ``Sigma + r**2 I``.
    """

    name = "3dgs"

    def __init__(self, model, robot_radius_m: float = 0.0, **kwargs):
        """`model` is a :class:`splatting.SplatModel`, floaters handled your way.

        Occupied iff  max_i  alpha_i exp(-1/2 (x-mu_i)^T (Sigma_i + r^2 I)^-1 (x-mu_i)) >= tau
        (kwarg `threshold`, default 0.5). Max, not sum: a sum of thousands of
        overlapping Gaussians grows with splat density, not with geometry.
        Gaussians with alpha < tau can never reach tau, so the opacity cut is
        the floater filter. Gaussian i can only reach tau within the Euclidean
        radius  sqrt(2 ln(alpha_i / tau)) * sqrt(s_max,i^2 + r^2),  which makes
        a KD-tree lookup exact (Gaussians are bucketed by that radius).
        """
        from scipy.spatial import cKDTree
        from scipy.spatial.transform import Rotation

        self.r, self.tau = robot_radius_m, kwargs.get("threshold", 0.5)
        keep = np.asarray(model.opacities) >= self.tau
        s2 = np.asarray(model.scales, float)[keep] ** 2 + robot_radius_m ** 2
        self.alpha = np.asarray(model.opacities, np.float32)[keep]
        self.mu = np.asarray(model.means, np.float32)[keep]
        self.R = Rotation.from_quat(np.asarray(model.rotations)[keep]).as_matrix().astype(np.float32)
        self.inv_var = (1.0 / s2).astype(np.float32)
        reach = np.sqrt(2 * np.log(self.alpha / self.tau)) * np.sqrt(s2.max(1))
        self.levels, lo = [], 0.0
        for hi in (0.2, 0.3, 0.5, 1.0, 2.0, 4.0, np.inf):
            idx = np.flatnonzero((reach > lo) & (reach <= hi) if lo else reach <= hi)
            if len(idx):
                self.levels.append((hi, idx, cKDTree(self.mu[idx]) if np.isfinite(hi) else None))
            lo = hi

    def is_occupied(self, points: np.ndarray) -> np.ndarray:
        x = np.asarray(points, np.float32)
        score = np.zeros(len(x), np.float32)
        for radius, idx, tree in self.levels:
            if tree is None:                     # a handful of huge Gaussians: brute force
                q, g = np.repeat(np.arange(len(x)), len(idx)), np.tile(idx, len(x))
            else:
                nb = tree.query_ball_point(x, radius)
                q = np.repeat(np.arange(len(x)), [len(n) for n in nb])
                g = idx[np.concatenate(nb).astype(int)] if len(q) else q
            for s in range(0, len(q), 2_000_000):
                qq, gg = q[s:s + 2_000_000], g[s:s + 2_000_000]
                local = np.einsum("ni,nij->nj", x[qq] - self.mu[gg], self.R[gg])  # R^T (x - mu)
                d2 = (local ** 2 * self.inv_var[gg]).sum(1)
                np.maximum.at(score, qq, self.alpha[gg] * np.exp(-0.5 * d2))
        return score >= self.tau

    def memory_mb(self) -> float:
        arrays = [self.alpha, self.mu, self.R, self.inv_var]
        for _, idx, tree in self.levels:
            arrays += [idx] + ([tree.data, tree.indices] if tree is not None else [])
        return sum(a.nbytes for a in arrays) / 2**20

    def describe(self) -> str:
        return (f"3dgs: max_i alpha_i * N(x; mu_i, Sigma_i + r^2 I) (unnormalised) >= {self.tau}; "
                f"{len(self.mu)} Gaussians with alpha >= {self.tau}")


class FeedForwardOccupancy(OccupancyQuery):
    """Occupancy from the VGGT reconstruction.  [E2]

    Remember D2's scale factor. If you aligned with Sim(3) to report ATE, the
    raw geometry is NOT in metres, and a collision check in the wrong units will
    look like a catastrophic failure of the representation when it is actually a
    units bug in your query. Fix the scale, then evaluate, and say in the report
    that you did -- a robot that needs metric distances cannot apply a scale it
    learns from ground truth it does not have, which is itself the finding.
    """

    name = "vggt"

    def __init__(self, result, sim3, robot_radius_m: float = 0.0, **kwargs):
        """`result` is a :class:`feedforward.FeedForwardResult`; `sim3` is
        ``align_to_ground_truth(...)["sim3"]``, which puts it in metres."""
        from feedforward import apply_sim3

        self._cloud = _Cloud(apply_sim3(sim3, result.points), robot_radius_m)

    def is_occupied(self, points: np.ndarray) -> np.ndarray:
        return self._cloud.within_r(points)

    def memory_mb(self) -> float:
        return self._cloud.nbytes() / 2**20

    def describe(self) -> str:
        return (f"vggt: nearest Sim(3)-aligned point (scale from GT alignment) within "
                f"r = {self._cloud.r} m")


class _Cloud:
    """Shared point-cloud query: occupied iff the nearest point is within r (KD-tree, O(log N))."""

    def __init__(self, points, r):
        from scipy.spatial import cKDTree

        self.r, self.tree = r, cKDTree(np.asarray(points, float).reshape(-1, 3))

    def within_r(self, points):
        if self.tree.n == 0:
            return np.zeros(len(points), bool)
        d, _ = self.tree.query(np.asarray(points, float), distance_upper_bound=self.r + 1e-9)
        return np.isfinite(d)

    def nbytes(self):
        return self.tree.data.nbytes + self.tree.indices.nbytes


class SegmentationOccupancy(OccupancyQuery):
    """Occupancy from the Part B representation: the segmented sensor cloud.  [E2]

    The sensor's own points (back-projected training-view depth,
    ``dataset.EvalScene.fused_points``), labelled by your Part B model. Which
    predicted classes count as obstacles is part of your E1 definition: for a
    robot that drives on the floor the floor is not an obstacle, and this is
    the row where B3's "did mIoU measure what the task needed?" gets answered
    with a number.
    """

    name = "segmentation"

    def __init__(self, points, labels, obstacle_classes, robot_radius_m: float = 0.0,
                 **kwargs):
        """`points` (N, 3) world frame, metres; `labels` (N,) predicted classes."""
        labels = np.asarray(labels)
        obstacle = np.isin(labels, list(obstacle_classes))
        self.n_obstacle, self.n_points = int(obstacle.sum()), len(labels)
        self._cloud = _Cloud(np.asarray(points)[obstacle], robot_radius_m)
        self._labels = labels[obstacle].astype(np.int16)

    def is_occupied(self, points: np.ndarray) -> np.ndarray:
        return self._cloud.within_r(points)

    def memory_mb(self) -> float:
        return (self._cloud.nbytes() + self._labels.nbytes) / 2**20

    def describe(self) -> str:
        return (f"{self.name}: nearest sensor point predicted as an obstacle class within "
                f"r = {self._cloud.r} m ({self.n_obstacle}/{self.n_points} points)")


def label_ground_truth_occupancy(
    points: np.ndarray, gt_mesh_vertices: np.ndarray, gt_mesh_faces: np.ndarray,
    robot_radius_m: float = 0.0,
) -> np.ndarray:
    """Label sampled configurations against the ground-truth mesh.  [E1, 8 pts]

    Returns (N,) boolean, True = in collision.

    E1 asks you to define your metric formally BEFORE running anything, and this
    function is where the definition lives. Decisions to state explicitly: is a
    point inside the mesh in collision, or within `robot_radius_m` of the
    surface? What happens for a query outside the scanned volume -- collision,
    free, or excluded? Those choices move the numbers more than the choice of
    representation does, which is exactly why they belong in the report.

    A scanned room mesh is not watertight, so an inside/outside test on it
    (ray parity, or the sign of Open3D's ``compute_signed_distance``) is not
    reliable: a closed room makes all of its free space read as "inside".
    Unsigned distance to the surface, compared against ``robot_radius_m``, is
    always well defined; restricting the sampled configurations to observed
    space keeps the interiors of furniture out of the count, and
    :func:`sample_task_configurations` already does that for you.

    Definition used: in collision iff the unsigned distance from x to the GT
    mesh is <= r (the sphere touches any surface, floor included). Points
    outside observed space are excluded upstream, not labelled.
    """
    import open3d as o3d

    scene = _raycasting_scene(gt_mesh_vertices, gt_mesh_faces)
    d = scene.compute_distance(o3d.core.Tensor(np.asarray(points, np.float32))).numpy()
    return d <= robot_radius_m
