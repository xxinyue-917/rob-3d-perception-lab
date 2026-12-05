**Lab 1 -- representation comparison**

| representation | fidelity | memory (MB) | build time (s) | query latency (ms) | task metric | task FN rate |
|---|---|---|---|---|---|---|
| Learned segmentation (B) | 0.2673 | -- | -- | -- | -- | -- |
| 3D Gaussian Splatting (C) | -- | -- | -- | -- | -- | -- |
| Feed-forward / VGGT (D) | -- | -- | -- | -- | -- | -- |
| TSDF baseline (E2) | -- | -- | -- | -- | -- | -- |

_Conditions: seed=0, recon_threshold_m=0.05, robot_radius_m=0.15, b_epochs=50, b_voxel_sizes_m=(0.02, 0.05, 0.1), b_features=xyz only, b_from_pretrained=False, b_fidelity=val mIoU, point-level, b_num_classes=100, b_classes=/scratch/rob498_rob598s002f26_class_root/rob498_rob598s002f26_class/shared_data/scannet_plus_plus/metadata/semantic_benchmark/top100.txt, b_excluded_scenes=['25aa952aa3'], b_optim=AdamW lr 1e-3 wd 1e-4, OneCycle, batch 2, crop 400k voxels, b_aug=z-rotation, scale 0.9-1.1, x-flip, b_num_workers=16, NVIDIA A40_

State in the caption which fidelity metric the column holds (PSNR? accuracy? f-score?) -- they rank differently, and the reader cannot tell from a bare number.
