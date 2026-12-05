**Lab 1 -- representation comparison**

| representation | fidelity | memory (MB) | build time (s) | query latency (ms) | task metric | task FN rate |
|---|---|---|---|---|---|---|
| Learned segmentation (B) | -- | -- | -- | -- | -- | -- |
| 3D Gaussian Splatting (C) | -- | -- | -- | -- | -- | -- |
| Feed-forward / VGGT (D) | 0.535 | 30.5 | 26.9 | -- | -- | -- |
| TSDF baseline (E2) | -- | -- | -- | -- | -- | -- |

_Conditions: seed=0, recon_threshold_m=0.05, robot_radius_m=0.15, d_eval_scene=25aa952aa3, d_model=VGGT-1B (facebook/VGGT-1B), bf16, images only, d_points=depth map unprojected with predicted cameras, top 50% confidence, d_view_counts=(8, 16, 32, 64, 128, 200, 350), d_main_views=128, NVIDIA A40_

State in the caption which fidelity metric the column holds (PSNR? accuracy? f-score?) -- they rank differently, and the reader cannot tell from a bare number.
