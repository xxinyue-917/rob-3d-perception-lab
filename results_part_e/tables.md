**Lab 1 -- representation comparison**

| representation | fidelity | memory (MB) | build time (s) | query latency (ms) | task metric | task FN rate |
|---|---|---|---|---|---|---|
| Learned segmentation (B) | 0.904 | 55.7 | 1.4 | 0.0186 | 0.2305 | 0.027 |
| 3D Gaussian Splatting (C) | 0.837 | 146.2 | 2034.3 | 1.1987 | 0.305 | 0 |
| Feed-forward / VGGT (D) | 0.535 | 61 | 27.9 | 0.0122 | 0.701 | 0.08 |
| TSDF baseline (E2) | 0.878 | 4.2 | 3.4 | 0.0005 | 0.2245 | 0.033 |

_Conditions: seed=0, recon_threshold_m=0.05, robot_radius_m=0.15, e_n_configs=2000, e_cameras=training views, e_gt=unsigned distance to GT mesh <= r, e_fn_cost=10.0, e_traversable=('floor',), e_timing=best of 3, CPU, NVIDIA A40_

fidelity = F-score at 0.05 m vs GT mesh; task metric = (10 FN + FP) / N over 2000 configurations, r = 0.15 m, lower is better; latency per query, CPU, best of 3.
