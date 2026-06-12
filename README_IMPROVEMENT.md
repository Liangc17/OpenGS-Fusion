# OpenGS-Fusion Improvements

This branch (`improvement`) contains modifications to the OpenGS-Fusion SLAM system.

## Improvements Overview

### 1. Multi-View Batch Training (report Section V-A)
- Configurable `--train_iters N` for N iterations per keyframe event
- Random camera resampling each inner iteration (batch size `--batch_size B`, default 4)
- Multi-view loss aggregation (mean L1 + D-SSIM across batch)

### 2. Gaussian Densification & Pruning (report Section V-B)
- 3DGS-style densification every 100 iterations (gradient-based split/clone)
- Pruning every 200 iterations (low opacity + large extent removal)
- Proper optimizer state handling for added Gaussians

### 3. Bug Fixes
- Fixed `per_frame_iteration` being overridden by `super().__init__()` (Mapper ignored `--train_iters`)
- Fixed camera resampling to avoid overfitting on single frame
- Added diagnostic loss printing (`[DIAG]` prefix)

## Commands

### Baseline (original code path)
```
python opengs_fusion.py --dataset_path <path> --config <config> --output_path <out> --no_batch_train --no_densify --save_results
```

### Improved (batch training + densification)
```
python opengs_fusion.py --dataset_path <path> --config <config> --output_path <out> --save_results --train_iters 200
```

### Ablation variants
```
# Batch only (no densify)
python opengs_fusion.py ... --no_densify --save_results --train_iters 200

# Densify only (no batch)
python opengs_fusion.py ... --no_batch_train --save_results --train_iters 200
```

## Environment
- Python 3.9, CUDA 12.4, PyTorch 2.x
- Dependencies: see original repo's requirements
- Submodules: pygicp, vdbfusion, simple-knn, diff-gaussian-rasterization

## Experiment Logs
All experiment outputs are in `/hy-tmp/output/`:
- `Replica/office0/abl_{A,B,C,D}_final/` - Replica ablation runs
- `TUM/tum_fr1_desk/abl_{A,B,C,D}_final/` - TUM ablation runs
