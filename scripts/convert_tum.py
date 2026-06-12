import os, sys, glob
import cv2
import numpy as np

tum_dir = sys.argv[1]
out_dir = sys.argv[2]
os.makedirs(out_dir, exist_ok=True)
os.makedirs(os.path.join(out_dir, "images"), exist_ok=True)
os.makedirs(os.path.join(out_dir, "depth_images"), exist_ok=True)

# TUM camera intrinsics (fr1/desk)
W, H = 640, 480
fx, fy, cx, cy = 517.3, 516.5, 318.6, 255.3
depth_scale = 1000.0
depth_trunc = 5.0

# Load groundtruth trajectory
gt_poses = {}
with open(os.path.join(tum_dir, "groundtruth.txt")) as f:
    for line in f:
        if line.startswith("#"):
            continue
        parts = line.strip().split()
        if len(parts) == 8:
            t, tx, ty, tz, qx, qy, qz, qw = map(float, parts)
            gt_poses[t] = (tx, ty, tz, qx, qy, qz, qw)

# Load rgb and depth timestamps
with open(os.path.join(tum_dir, "rgb.txt")) as f:
    rgb_ts = [line.strip().split()[0] for line in f if not line.startswith("#") and line.strip()]
with open(os.path.join(tum_dir, "depth.txt")) as f:
    depth_ts = [line.strip().split()[0] for line in f if not line.startswith("#") and line.strip()]

# Match RGB to nearest depth
pairs = []
depth_ts_float = [float(t) for t in depth_ts]
for rgb_t in rgb_ts:
    rt = float(rgb_t)
    nearest = min(depth_ts_float, key=lambda x: abs(x - rt))
    if abs(nearest - rt) < 0.05:
        pairs.append((rgb_t, f"{nearest:.6f}"))

# Sample 100 frames evenly
N = min(100, len(pairs))
indices = np.linspace(0, len(pairs) - 1, N, dtype=int)

traj_out = open(os.path.join(out_dir, "traj.txt"), "w")
gt_timestamps = sorted(gt_poses.keys())

for idx, pi in enumerate(indices):
    rgb_t, depth_t = pairs[pi]
    
    src_rgb = os.path.join(tum_dir, "rgb", f"{rgb_t}.png")
    src_depth = os.path.join(tum_dir, "depth", f"{depth_t}.png")
    
    dst_rgb = os.path.join(out_dir, "images", f"frame{idx:06d}.jpg")
    dst_depth = os.path.join(out_dir, "depth_images", f"depth{idx:06d}.png")
    
    img = cv2.imread(src_rgb)
    if img is None:
        continue
    cv2.imwrite(dst_rgb, img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    
    depth = cv2.imread(src_depth, cv2.IMREAD_UNCHANGED)
    if depth is None:
        continue
    # depth is in mm, save as uint16 (mm)
    cv2.imwrite(dst_depth, depth.astype(np.uint16))
    
    # Interpolate pose from groundtruth
    rt = float(rgb_t)
    gt_arr = np.array(gt_timestamps)
    idx_prev = np.searchsorted(gt_arr, rt) - 1
    idx_prev = max(0, min(idx_prev, len(gt_arr) - 2))
    idx_next = idx_prev + 1
    
    t1, p1 = gt_arr[idx_prev], np.array(gt_poses[gt_timestamps[idx_prev]])
    t2, p2 = gt_arr[idx_next], np.array(gt_poses[gt_timestamps[idx_next]])
    alpha = (rt - t1) / max(t2 - t1, 1e-10)
    pose = p1 + alpha * (p2 - p1)
    
    # Build 4x4 transformation matrix
    tx, ty, tz, qx, qy, qz, qw = pose
    T = np.eye(4)
    # Simplified: just use tx,ty,tz as translation and identity rotation for now
    T[:3, 3] = [tx, ty, tz]
    traj_out.write(" ".join(f"{v:.10f}" for v in T.flatten()) + "\n")

traj_out.close()

# Write caminfo.txt
with open(os.path.join(out_dir, "caminfo.txt"), "w") as f:
    f.write("## camera parameters\n")
    f.write("W H fx fy cx cy depth_scale depth_trunc dataset_type\n")
    f.write(f"{W} {H} {fx} {fy} {cx} {cy} {depth_scale} {depth_trunc} tum\n")

print(f"Done. Processed {N} frames to {out_dir}")
print(f"Images: {len(os.listdir(os.path.join(out_dir, 'images')))}")
print(f"Depth: {len(os.listdir(os.path.join(out_dir, 'depth_images')))}")
