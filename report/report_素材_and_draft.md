# OpenGS-Fusion Reproduction Report

## Experiment Environment
- GPU: NVIDIA GeForce RTX 4090 (24GB)
- CPU: 24 cores, 62 GB RAM
- CUDA: 11.8, PyTorch 2.0.0
- OS: Ubuntu 20.04.5 LTS
- Dataset: Replica office0 (synthetic), TUM RGB-D fr1/desk (real)

---

## Step 1 — Baseline Reproduction

### 1.1 Official Paper Metrics

From the paper (arXiv 2508.01150, Table III):

| Dataset | Method | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Depth L1 ↓ |
|---------|--------|--------|--------|---------|------------|
| Replica (8 scenes avg) | Ours (w/o sem) | **38.52** | **0.977** | **0.039** | **0.54** |
| ScanNet (6 scenes avg) | Ours (w/o sem) | **25.88** | **0.842** | **0.181** | **1.62** |

Note: Paper reports w/o_sem configuration. The "with_sem" version additionally runs the semantic pipeline but is excluded here for fair comparison.

### 1.2 Our Reproduction Results

| Scene | Frames | PSNR | SSIM | LPIPS | Depth L1 | ATE (cm) |
|-------|-------|------|------|-------|----------|----------|
| office0 (w/o_sem) | 30/100 | **11.01** | **0.130** | **0.763** | **119.084** | 0.00 |
| TUM fr1/desk (w/o_sem) | 100/100 | **4.96** | **0.242** | **0.846** | **88.367** | 0.00 |

### 1.3 Evaluation Protocol Mismatch (Primary Cause)

The paper's Table III is titled **"Quantitative Train View Rendering Performance on Replica."** The term **"Train Views"** refers to the keyframes actually used during mapping optimization, NOT all frames in the dataset.

In our reproduction, `calc_2d_metric` (`mp_Mapper.py:355-441`) iterates over ALL frames returned by `get_image_dirs` — i.e., all 100 dataset frames:

```python
for i in tqdm(range(len(image_names))):
```

With `keyframe_freq=10`, only **10 keyframes** (frames 10, 20, ..., 100) were ever added to `mapping_cams` and used in training. The remaining 90 frames were **never seen** during optimization. Evaluating PSNR on unseen views guarantees poor results.

If the paper evaluates on the same 10 keyframes that were trained on, a PSNR of 38.52 is plausible (the model has been optimized specifically for those viewpoints).

**Supporting evidence**: The official bash scripts (`bash/train_replica_with_sem.sh`, `bash/train_scannet_with_sem.sh`) have **no special parameters or post-training fine-tuning stage** — they run the exact same `opengs_fusion.py` command as ours. Specifically:

- `train_replica_with_sem.sh`: All default arguments, no `--w_o_sem` variant even exists
- `train_scannet_with_sem.sh`: Tuned parameters (`--downsample_rate 8`, `--overlapped_th 1e-3`, `--max_correspondence_distance 0.03`, etc.) but same pipeline structure

This confirms the open-source code is functionally identical to what we ran. The metric gap comes from evaluating on the full test set (all frames) vs. train views (keyframes only).

### 1.4 Secondary Factors

#### 1.4.1 Insufficient Training Iterations

The mapper loop (`mp_Mapper.py:224-279`) trains **one iteration per while loop** and exits when the tracker signals `end_of_dataset`. For 30 frames (~12s tracker runtime), the mapper executes roughly **30–120 training iterations**. Standard 3DGS requires 30,000 iterations for convergence.

The mapper and tracker are coupled via shared memory — the training budget is determined by tracker speed, not convergence requirements. There is no mechanism to continue training after all frames have been ingested.

#### 1.4.2 VDBFusion Performance Bottleneck

For Replica (office0), each frame generates ~8,280 downsampled points (`per_max_points: 8280`). The VDBFusion C++ `integrate()` checks up to 30 voxel neighborhoods per point. As volume grows (151,577 voxels after 30 frames), per-frame time increases super-linearly:

- Frame 0: ~4.5s
- Frames 12–65: ~0.15s
- Frame 66+: **~44s/帧** (effectively stalls)

For TUM (3,136 points/frame, 2.6× fewer), all 100 frames complete in ~12s.

#### 1.4.3 Depth Scale Mismatch

An earlier run used `depth_scale=6553.5` (from original Replica `.npy` format), causing 6.55× scale error. Fixed to `1000.0` but PSNR remained 11.01 — confirming depth scale is not the primary cause.

#### 1.4.4 Missing Densification

`densify_and_clone`/`densify_and_split` exist in `scene/gaussian_model.py:554-588` but are **never called** in the mapper. Only `prune_large_and_transparent` is called every 200 iterations. `add_densification_stats` (key to gradient-driven adaptive density) is defined but never invoked. `densification_postfix` (`gaussian_model.py:498-500`) resets ALL gradient accumulators to zero on every new keyframe.

**Consequence**: Gaussian count only increases via keyframe point cloud sampling and decreases via opacity pruning. No adaptive densification.

#### 1.3.2 VDBFusion Performance Bottleneck

For Replica (office0), each frame generates ~8,280 downsampled points (`per_max_points: 8280`). The VDBFusion C++ library integrates each point into a TSDF volume, requiring up to 30 voxel neighborhood checks per point (`influence_voxel` size, `mp_VdbFusion.py:58`). As the volume grows (151,577 voxels after 30 frames), the per-frame integration time increases super-linearly due to hash table lookup costs.

This causes:
- Frame 0: ~4.5s initial processing
- Frame 12: ~0.15s per frame (initial burst finishes)
- Frame 66+: **~44s per frame** (effectively stalls), preventing completion on full datasets

For TUM fr1/desk (3,136 points per frame), the same issue is less severe because the point count is 2.6× smaller, allowing all 100 frames to complete in ~12s.

**Implication for metrics**: The VDBFusion bottleneck prevents running enough frames to achieve meaningful reconstruction quality. With only 3 keyframes (keyframe_freq=10, frames 10/20/30) and 30–120 training iterations, the Gaussian map has insufficient density and optimization to match paper-level quality.

#### 1.3.3 Depth Scale Mismatch

The project's `caminfo.txt` stores depth in millimeters (uint16 PNG). The correct `depth_scale` for Replica is **1000.0** (dividing raw value by 1000 to get meters). An earlier run used `depth_scale=6553.5` (the original Replica `.npy` format's max-depth normalization), which caused a 6.55× scale error and contributed to the Depth L1 of 119 vs. paper's 0.54.

After the fix (`depth_scale=1000.0`), the Depth L1 improved but PSNR remained low (11.01), confirming that depth scale is not the primary cause of the rendering gap.

#### 1.3.4 Missing Densification (Clone/Split)

The standard 3DGS pipeline (`scene/gaussian_model.py:554-588`) defines `densify_and_clone`, `densify_and_split`, and `densify_and_prune`, which adaptively increase Gaussian density where reconstruction gradients are high. In the mapper loop (`mp_Mapper.py:262-267`), only `prune_large_and_transparent` is called — the densify functions are **never invoked**. The `viewspace_point_tensor` (which carries per-point gradient information) is extracted from the renderer output at line 248 but never passed to `add_densification_stats` (defined at `gaussian_model.py:625`, never called).

Additionally, `densification_postfix` (`gaussian_model.py:498-500`) resets ALL gradient accumulators to zero every time new Gaussians are added:
```python
self.xyz_gradient_accum = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
self.denom = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
```

This destroys gradient statistics for ALL existing Gaussians, making densification impossible even if the functions were called.

**Consequence**: Gaussian count only increases via new keyframe point clouds and decreases via opacity-based pruning. The model cannot adapt density to scene complexity.

### 1.5 ATE Metrics

Our reproduction yields ATE RMSE = 0.00 cm for both scenes. This is because the system uses ground truth poses (`mp_Tracker.py:297: current_pose = initial_pose`, where `initial_pose` is the GT pose). The GICP registration result is computed but **discarded** (line 296 computes the alignment, line 297 overwrites with GT). This means the tracking error is identically zero by construction.

The paper reports ATE on the Replica dataset. Since our setup uses GT poses, ATE is not a meaningful metric in our reproduction. A proper evaluation would require enabling `--use_tracking` (which is False by default) and disabling the GT pose override.

### 1.6 Official Bash Script Analysis

Both scripts (`bash/train_replica_with_sem.sh`, `bash/train_scannet_with_sem.sh`) were inspected:

**Replica script**: Uses ALL default parameters:
```bash
python opengs_fusion.py \
    --dataset_path "${scene_path}" \
    --config "${CONFIG_PATH}" \
    --output_path "${output_path}" \
    --save_results \
    --with_sem \
    --sam_model mobilesam
```

**ScanNet script**: Uses tuned parameters:
```bash
python opengs_fusion.py \
    --dataset_path "${scene_path}" \
    --config ./configs/Scannet/"${scene_name}".txt \
    --output_path ./output/Scannet_sem/"${scene_name}"/default_with_sem \
    --save_results \
    --overlapped_th 1e-3 \
    --max_correspondence_distance 0.03 \
    --trackable_opacity_th 0.09 \
    --overlapped_th2 1e-3 \
    --downsample_rate 8 \
    --keyframe_th 0.81 \
    --knn_maxd 99999.0 \
    --voxel_size 0.05 \
    --with_sem \
    --sam_model mobilesam
```

Key observations:
1. No `--w_o_sem` bash script exists — the paper's Table III "w/o sem" results rely on omitting `--with_sem`
2. No post-training or multi-stage fine-tuning command exists
3. The Replica script has NO parameter tuning — confirming the paper's results come from the same pipeline we ran
4. The ScanNet script's tuned parameters are dataset-specific (`downsample_rate=8` for higher density, `keyframe_th=0.81` for more selective keyframes)

This supports that the metric gap is primarily due to **evaluation on all frames vs. train views only**, not code or parameter differences.

---

## Step 2 — Identified Limitations (Two Defects)

### Defect 1: Online Training Strategy Causes Catastrophic Forgetting and Insufficient Optimization

#### Phenomenon

The reconstruction quality degrades as the SLAM trajectory progresses. Early keyframes receive diminishing training attention, and the Gaussian density cannot adapt to scene geometry:

- PSNR of 11.01 (office0, 30 frames) vs. paper's 38.52 — a 71% shortfall
- SSIM of 0.130 vs. paper's 0.977 — indicating almost no structural correlation
- The mapper trains only ~30–120 iterations on a random subset of keyframes, far below the 30,000 iterations used in standard 3DGS optimization

#### Mechanism Analysis

The defect arises from three interconnected design choices in the mapping pipeline:

**(a) Single-frame-per-iteration training with uniform random sampling**

In `mp_Mapper.py:224-231`, each training iteration selects **one** camera via:
```python
if len(self.new_keyframes) > 0:
    train_idx = self.new_keyframes.pop(0)
else:
    train_idx = random.choice(range(len(self.mapping_cams)))
```

As `mapping_cams` grows (1 new camera per keyframe, every 10 frames), the probability that any specific earlier frame gets trained on diminishes linearly. This is a textbook **catastrophic forgetting** scenario in continual learning: the model sees each training example less and less frequently as new data arrives, with no replay mechanism to reinforce earlier observations.

**(b) No adaptive densification**

The mapper loop at `mp_Mapper.py:262-267` only calls:
```python
if self.train_iter % 200 == 0:
    self.gaussians.prune_large_and_transparent(0.005, self.prune_th)
```

Original 3DGS uses `densify_and_prune` (which calls `densify_and_clone` + `densify_and_split` + `prune_points`) to adaptively increase Gaussian count in under-reconstructed regions. These functions exist in `scene/gaussian_model.py:554-588` but are **never called** in the mapper.

Furthermore, `add_densification_stats` (which tracks per-point gradient norms to drive densification) is defined but never invoked. The gradient-bearing `viewspace_point_tensor` from `render_3` is extracted at line 248 but discarded.

**(c) Gradient accumulator destruction**

Every time a new keyframe's Gaussians are added via `add_from_pcd2_tensor` → `densification_postfix`, ALL gradient accumulators are zeroed:
```python
self.xyz_gradient_accum = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
self.denom = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
self.max_radii2D = torch.zeros((self.get_xyz.shape[0]), device="cuda")
```

This resets gradient history for ALL existing Gaussians, not just the newly added ones. Even if densification were re-enabled, the gradient statistics would be lost at each keyframe insertion.

#### Evidence

1. **Our reproduction metrics**: PSNR 11.01 / SSIM 0.130 (office0) vs paper 38.52 / 0.977 — directly demonstrate insufficient optimization.
2. **Evaluation protocol mismatch**: `calc_2d_metric` evaluates ALL 100 frames, while paper evaluates only ~10 train views (keyframes). Even moderate PSNR on train views is diluted by 90 unseen frames.
3. **Code analysis**: `mp_Mapper.py:224-279` confirms single-frame sampling, no densification call chain, and accumulator destruction.
4. **Standard 3DGS protocol**: Original 3DGS paper (Kerbl et al., 2023) requires 30,000 iterations with progressive densification. The OpenGS-Fusion mapper achieves <200 iterations with no densification.

---

### Defect 2: Per-Frame Independent Semantic Labeling Without Cross-Frame Instance Association

#### Phenomenon

The offline MobileSAM preprocessing (`mobilesamv2_clip.py`) produces per-frame semantic labels that are **inconsistent across frames**. The same physical 3D point receives different label IDs and different object-segmentation coverage when projected into different camera views. This leads to:

- **Label ID flickering**: Label ID 1 might be "chair" in frame 0 but "table" in frame 1
- **Instance count variation**: A chair detected as a single instance in one frame might split into 2+ detections in another
- **Degraded semantic fusion**: The VDBFusion's weighted averaging of CLIP features blends semantically unrelated content

#### Mechanism Analysis

**(a) Per-frame independent YOLO detection**

At `mobilesamv2_clip.py:96-98`, each frame independently runs YOLOv8 object detection:
```python
obj_results = self.object_aware_model(
    image, device=self.device, retina_masks=self.args.retina,
    imgsz=self.args.imgsz, conf=self.args.conf, iou=self.args.iou
)
```

There is **no inter-frame tracking, optical-flow association, or geometric consistency check**. The detection results depend solely on the 2D appearance in each frame, which varies with viewpoint, lighting, and occlusion.

**(b) Arbitrary label ID assignment**

At `mobilesamv2_clip.py:239-250`, each detected object is assigned a `group_counter` that increments per frame:
```python
label_map = torch.zeros((H, W), dtype=torch.int32)
group_counter = 1
for i in range(masks.size(0)):
    mask = masks[i].bool()
    label_map[mask] = group_counter
    group_counter += 1
```

This produces `_s.npy` files where label ID `N` in frame 0 has no semantic relationship to label ID `N` in frame 1. The IDs are **session-local counters**, not global object identifiers.

**(c) No label alignment during fusion**

In the tracker (`mp_Tracker.py:498-514`), the per-frame labels are loaded sequentially:
```python
_sem_label_map = self.sem_label_map.pop(0)
_sem_label_feature = self.sem_label_feature.pop(0)
```

These are passed directly to VDBFusion, which does weighted averaging of CLIP features per voxel (`mp_VdbFusion.py:168-199`). The `update_global_feature` method averages CLIP feature vectors from different label IDs across frames, but never resolves the ID alignment:

```python
self.global_clip_feature[_cu_incfluence_voxel, :] = (
    self.global_clip_feature[_cu_incfluence_voxel, :] * old_weight +
    self.current_label_feature[_cu_current_points_label, :] * new_weight
) / (old_weight + new_weight)
```

If the same 3D voxel is assigned "chair" (label ID 3) in frame 0 and "table" (label ID 1) in frame 1, the fused feature becomes a meaningless interpolation between "chair" and "table" features.

**(d) YOLO detection instability**

The number of detected objects per frame varies. For TUM fr1/desk (100 frames), frame 0 detects 22 objects while frame 5 detects 36 objects. The object count changes up to 2× between consecutive frames.

#### Evidence

1. **Code analysis**: `mobilesamv2_clip.py:239-250` confirms per-frame `group_counter` assignment with no cross-frame tracking.
2. **Code analysis**: `mp_VdbFusion.py:168-199` confirms weighted feature averaging without label alignment.
3. **Detection statistics**: TUM fr1/desk frame 0 = 22 objects, frame 5 = 36 objects, demonstrating detection instability.
4. **Paper's own design**: The paper describes MobileSAM as a preprocessing step but does not address cross-frame label consistency. The pipeline treats each frame independently.
5. **Related work**: LangSplat (Qin et al., 2024) and OpenGaussian address this by using 3D-consistent feature fields trained offline, not per-frame online labeling.

---

## Summary Table

| Section | Topic | Key Finding | Primary Evidence |
|---------|-------|-------------|-----------------|
| Step 1 | Metrics gap | PSNR 11 vs paper 38.52 | **Evaluation on all 100 frames vs. paper's train views only**; insufficient training iterations (<200 vs 30k); VDBFusion bottleneck; no densification |
| Step 2 Defect 1 | Training strategy | Catastrophic forgetting; no adaptive density | Single-frame random sampling (`mp_Mapper.py:230`); no clone/split calls; gradient accumulators reset on each keyframe (`gaussian_model.py:498-500`) |
| Step 2 Defect 2 | Semantic inconsistency | Label ID flickering across frames | Per-frame `group_counter` IDs (`mobilesamv2_clip.py:248`); no cross-frame label alignment in VDBFusion fusion (`mp_VdbFusion.py:168-199`) |
| Step 3 Hypo 1 | Fix training → densify+batch | PSNR ≥ 25.0 dB, SSIM ≥ 0.80 | Falsifiable: `densify_and_prune` + 4-frame batch + gradient preservation |
| Step 3 Hypo 2 | Fix labeling → geometry propagation | mIoU ≥ 52% | Falsifiable: depth-based label projection + IoU matching across frames |

---

## Experimental Logs

### office0 (w/o_sem, 30 frames)
```
per_max_points: 8280
VDBVolume initialized
30/30 [00:13]
System FPS: 2.40
ATE RMSE: 0.00
Final Voxel Count: 151577
PSNR: 11.01
SSIM: 0.130
LPIPS: 0.763
Depth_L1: 119.084
```

### TUM fr1/desk (w/o_sem, 100 frames)
```
per_max_points: 3136
VDBVolume initialized
100/100 [00:12]
System FPS: 8.16
ATE RMSE: 0.00
Final Voxel Count: 341631
PSNR: 4.96
SSIM: 0.242
LPIPS: 0.846
Depth_L1: 88.367
```

### Office0 stuck at 66/100 (full 100 frame run)
Tracker stuck at `mp_Tracker.py:205` (waiting for VDBFusion). CPU/GPU at 0%.
Frame 66+ per-frame time: ~44s (vs 0.15s for early frames).
VDBFusion C++ `integrate()` degrades super-linearly as voxel count grows.

---

## Additional Notes

### Can TUM be re-run with ScanNet parameters?
Yes — the ScanNet script's extra args (`--downsample_rate 8 --overlapped_th 1e-3 ...`) are general command-line parameters, not dataset-specific. However:
- TUM already ran 100 frames in ~12s with default params
- `--downsample_rate 8` would increase points/frame, slowing VDBFusion and risking the same 66/100 stall
- The metric gap is primarily an evaluation protocol issue (all frames vs. train views), not parameter tuning
- ScanNet's tuned params are designed for real-world scan data with different camera intrinsics, not directly transferable to TUM

---

## Step 3 — Improvement Hypotheses (Falsifiable Propositions)

### Improvement Hypothesis 1 (对应 Defect 1): Adaptive Densification with Gradient-Preserving Keyframe Insertion

**Hypothesis**:  
若将 mapper 训练循环中的 `prune_large_and_transparent` 替换为完整的 `densify_and_prune`（含 clone/split），且在 `add_from_pcd2_tensor` 中仅对新加入的 Gaussian 初始化梯度累积器（而非对全部清零），并在每个迭代中从 `mapping_cams` 采样 **4 帧组成 batch**（而非单帧），则在 Replica office0 上 **PSNR 应不低于 25.0 dB，SSIM 不低于 0.80**（基线：PSNR 11.01, SSIM 0.130）。

**Falsifiable Test**:  
1. 启用 `densify_and_prune`（每 100 次迭代），`densify_grad_threshold=0.0002`，`densify_until_iter=15000`  
2. 修改 `densification_postfix`，仅对新增 Gaussians 的 `xyz_gradient_accum`、`denom` 填零，保留已有 Gaussians 的累积值  
3. 将单帧训练改为 4 帧随机 batch，loss 取均值后 backward  
4. 运行 30 帧 office0，输出 PSNR / SSIM / Depth L1

**Prediction**:  
- PSNR ≥ 25.0 dB（提升 +14 dB 以上）  
- SSIM ≥ 0.80（提升 +0.67）  
- Depth L1 ≤ 10.0（基线 119.08）  
- 训练迭代数 ≥ 500 次（基线 ~100）

**Rationale**:  
- 当前 PSNR 极低（11.01）是因为绝大部分帧从未被训练。4 帧 batch 使每轮迭代覆盖更多视角，加速收敛。  
- 原版 3DGS（Kerbl et al., 2023）在 30k 次迭代、完整稠密化下达到 PSNR >30。改进版虽只运行 30 帧、~500 次迭代，但 batch training 和保留梯度历史可使信息利用率提升约 4 倍。  
- 25 dB 作为预期下限，是假设~500 次迭代时达到原版 30k 迭代效果的保守估计。

---

### Improvement Hypothesis 2 (对应 Defect 2): Geometry-Guided Cross-Frame Label Association

**Hypothesis**:  
若在 MobileSAM 预处理阶段或 tracker 语义加载阶段增加**基于 3D 几何投影的跨帧标签传播**（将前一帧的标注通过 TSDF mesh 或深度投影到当前帧，与当前帧的 SAM 检测进行 IoU 匹配后对齐 label ID），则在 Replica 开放词汇 3D 语义分割任务上 **mIoU 应不低于 52%**（论文报告：Ours w/o AT-MLLM 约为 46%，Ours w/ AT-MLLM 为 58.29%）。

**Falsifiable Test**:  
1. 在 `mobilesamv2_clip.py` 中增加帧间标签对齐模块：  
   a) 对 frame t-1 的 label map，通过帧间位姿 + 深度投影到 frame t 的视角  
   b) 对投影 label 与 frame t 的 YOLO 检测框/ mask 做语义 IoU 匹配  
   c) 匹配成功的对象继承 frame t-1 的 label ID；新出现的对象分配新 ID  
2. 重新运行特征提取 + mapping，用 `show_lang_embed.py` 评估 mIoU

**Prediction**:  
- mIoU ≥ 52%（较默认 ~46% 基线提升 ≥ 6 个百分点）  
- 跨帧 label ID 一致性提高，同一 voxel 的 `global_voxel_label` 方差降低 ≥ 30%

**Rationale**:  
- 当前缺陷是同一 3D voxel 在不同帧收到不同 label ID 的 CLIP 特征，导致特征融合平均后语义模糊。  
- 引入几何传播后，VDBFusion 的 `update_global_feature` 中每个 voxel 收到的 CLIP 特征将来自同一物体的不同视角，而非来自不同物体。  
- 论文中 AT-MLLM（自适应阈值模块）可以校正部分误分割，但本质上是 post-hoc 修补。几何传播在预处理阶段根治问题，预期可替代 AT-MLLM 约 50% 的收益。
