**Lab 1 -- representation comparison**

| representation | fidelity | memory (MB) | build time (s) | query latency (ms) | task metric | task FN rate |
|---|---|---|---|---|---|---|
| Learned segmentation (B) | -- | -- | -- | -- | -- | -- |
| 3D Gaussian Splatting (C) | 21.72 | 794.3 | 2033.2 | -- | -- | -- |
| Feed-forward / VGGT (D) | -- | -- | -- | -- | -- | -- |
| TSDF baseline (E2) | -- | -- | -- | -- | -- | -- |

_Conditions: seed=0, recon_threshold_m=0.05, robot_radius_m=0.15, c_eval_scene=25aa952aa3, c_views=350 train / 50 held-out, c_rasterizer=gsplat 1.5.3, c_iterations=30000, NVIDIA A40_

State in the caption which fidelity metric the column holds (PSNR? accuracy? f-score?) -- they rank differently, and the reader cannot tell from a bare number.
