#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Find train files most similar to test set distribution using geometry (no labels needed).

Features per file (computed from XYZ):
  - AABB extents (dx, dy, dz)
  - Covariance eigenvalue ratios (w1/sum, w2/sum, w3/sum)
  - Radial histogram (10 bins, normalized)
  - Height (Z) histogram (10 bins, normalized)
  - Point density (N / volume) and XY density (N / (dx*dy))

Distance: L2 distance after standardizing by test-set feature mean/std.

Usage:
    # 1) 按几何分布，从 train 中挑出与 test 最相似的若干文件（按点数比例累计）
    python lidarnet/find_similar_train.py --train-dir ... --test-dir ... --top-ratio 0.1 [--max-points 1000000]

    # 2) 基于几何分布，在一个目录上做 K 折交叉验证（每折约 1/K 点数作为验证集），与全局几何均值/方差匹配
    python lidarnet/find_similar_train.py --train-dir ... --kfold 5 --out-dir lidarnet/splits

Outputs a file list lidarnet/splits/similar_train.txt containing the most similar train files.
Works recursively over subdirectories and supports both .ply and .npy files.
"""
import argparse
from pathlib import Path
import numpy as np
import open3d as o3d
from typing import List


def read_points(path: Path, max_points: int = 1_000_000) -> np.ndarray:
    """Read XYZ points from .ply (via Open3D) or .npy (first 3 columns).
    Optionally subsample to at most max_points to bound memory/time.
    Returns float32 array of shape (N, 3)."""
    ext = path.suffix.lower()
    pts = None
    if ext == '.ply':
        pcd = o3d.io.read_point_cloud(str(path))
        pts = np.asarray(pcd.points, dtype=np.float32)
    elif ext == '.npy':
        arr = np.load(str(path))
        if arr.ndim == 2 and arr.shape[1] >= 3:
            pts = arr[:, :3].astype(np.float32)
    else:
        return None
    if pts is None or pts.size == 0:
        return None
    N = pts.shape[0]
    if max_points and N > max_points:
        idx = np.random.default_rng(0).choice(N, size=max_points, replace=False)
        pts = pts[idx]
    return pts


from typing import Tuple


def geom_features(points: np.ndarray, bins: int = 10) -> Tuple[np.ndarray, int]:
    """Compute geometry features from Nx3 points. Returns (feat_vector, N)."""
    N = points.shape[0]
    if N == 0:
        return np.zeros(3 + 3 + bins + bins + 2, dtype=np.float32), 0
    # AABB extents
    mins = points.min(axis=0)
    maxs = points.max(axis=0)
    extents = np.maximum(maxs - mins, 1e-6)

    # Covariance eigenvalue ratios
    centered = points - points.mean(axis=0, keepdims=True)
    cov = np.cov(centered.T)
    w, _ = np.linalg.eigh(cov)
    w = np.sort(np.maximum(w, 1e-12))  # ascending
    w = w[::-1]  # descending
    wsum = float(w.sum()) if np.isfinite(w).all() and w.sum() > 0 else 1.0
    eig_ratio = (w / wsum).astype(np.float32)

    # Radial histogram (normalize by 95th percentile radius for robustness)
    r = np.linalg.norm(centered, axis=1)
    r95 = np.percentile(r, 95) if np.any(np.isfinite(r)) else 1.0
    r_norm = np.clip(r / (r95 if r95 > 1e-12 else 1.0), 0.0, 1.0)
    rhist, _ = np.histogram(r_norm, bins=bins, range=(0.0, 1.0), density=False)
    rhist = rhist.astype(np.float32)
    rhist = rhist / max(rhist.sum(), 1.0)

    # Height histogram along Z (normalize by robust range)
    zc = centered[:, 2]
    zmin, zmax = np.percentile(zc, [2, 98]) if zc.size else (0.0, 1.0)
    zscale = (zmax - zmin) if (zmax - zmin) > 1e-6 else 1.0
    z_norm = np.clip((zc - zmin) / zscale, 0.0, 1.0)
    zhist, _ = np.histogram(z_norm, bins=bins, range=(0.0, 1.0), density=False)
    zhist = zhist.astype(np.float32)
    zhist = zhist / max(zhist.sum(), 1.0)

    # Densities
    volume = float(extents[0] * extents[1] * extents[2])
    area_xy = float(extents[0] * extents[1])
    density_3d = float(N) / max(volume, 1e-6)
    density_xy = float(N) / max(area_xy, 1e-6)

    feat = np.concatenate([
        extents.astype(np.float32),
        eig_ratio.astype(np.float32),
        rhist.astype(np.float32),
        zhist.astype(np.float32),
        np.array([density_3d, density_xy], dtype=np.float32),
    ], axis=0)
    return feat, N


def collect_files(root: Path) -> list[Path]:
    files = []
    files += list(root.rglob('*.ply'))
    # de-duplicate
    files = sorted({p.resolve() for p in files})
    return files


def build_kfold_geometry(files: List[Path], kfold: int = 5, bins: int = 10, max_points: int = 1_000_000,
                         size_tolerance: float = 0.02, alpha: float = 0.05):
    """
    使用几何特征对文件做 K 折划分：
    - 计算每个文件的几何特征 feat 和点数 n
    - 以全体文件的 feat 均值/方差为基准做标准化 z
    - 贪心分配：按 |z|*n 从大到小依次放入使 (折内z的点数加权均值) 逼近 0 的折，
      同时用 size_tolerance 控制每折点数接近 total/K，并加上规模惩罚项 alpha
    返回：List[(train_paths, val_paths)]，长度为 kfold
    """
    # 1) 预计算所有文件的几何特征
    feats = []
    sizes = []
    paths = []
    for p in files:
        pts = read_points(p, max_points=max_points)
        if pts is None:
            continue
        f, n = geom_features(pts, bins=bins)
        feats.append(f)
        sizes.append(int(n))
        paths.append(str(p))
    if not feats:
        raise RuntimeError('No valid files for k-fold geometry split.')
    feats = np.stack(feats, axis=0)
    sizes = np.asarray(sizes, dtype=np.int64)

    # 2) 标准化得到 z 特征
    mu = feats.mean(axis=0)
    sigma = feats.std(axis=0)
    sigma[sigma < 1e-6] = 1.0
    z = (feats - mu) / sigma

    # 3) 排序：优先处理“难以匹配”的大样本（|z|*n 大）
    priority = np.linalg.norm(z, axis=1) * (sizes.astype(np.float64) + 1.0)
    order = np.argsort(-priority)

    # 4) 折内统计
    total_points = int(sizes.sum())
    target_points = total_points / float(kfold)
    max_points_fold = target_points * (1.0 + size_tolerance)
    dim = z.shape[1]
    fold_sumZ = [np.zeros((dim,), dtype=np.float64) for _ in range(kfold)]  # 点数加权 z 之和
    fold_points = [0.0 for _ in range(kfold)]
    fold_files = [[] for _ in range(kfold)]

    for i in order:
        zi = z[i]
        ni = float(sizes[i])
        best_j = None
        best_cost = None
        # 候选折：优先选择尚未超过上限的折
        candidates = list(range(kfold))
        under = [j for j in candidates if (fold_points[j] + ni) <= max_points_fold]
        eval_list = under if under else candidates
        for j in eval_list:
            new_points = fold_points[j] + ni
            # 点数加权 z 均值
            new_mean = (fold_sumZ[j] + zi * ni) / max(new_points, 1e-6)
            # 与 0 的 L2 距离（目标是全局标准化后均值为 0）
            match_cost = float(np.linalg.norm(new_mean, ord=2))
            size_pen = abs(new_points - target_points) / max(target_points, 1.0)
            cost = match_cost + alpha * size_pen
            if best_cost is None or cost < best_cost:
                best_cost = cost
                best_j = j
        j = int(best_j)
        fold_sumZ[j] += zi * ni
        fold_points[j] += ni
        fold_files[j].append(paths[i])

    # 5) 生成 (train, val) 列表
    all_set = set(sum(fold_files, []))
    folds = []
    for j in range(kfold):
        val_paths = sorted(fold_files[j])
        train_paths = sorted(list(all_set - set(val_paths)))
        folds.append((train_paths, val_paths))
    return folds


def save_kfold_splits(folds, out_base: Path):
    out_base.mkdir(parents=True, exist_ok=True)
    for i, (train_paths, val_paths) in enumerate(folds):
        fold_dir = out_base / f"fold_{i}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        with (fold_dir / 'train.txt').open('w') as f:
            for p in train_paths:
                f.write(p + '\n')
        with (fold_dir / 'val.txt').open('w') as f:
            for p in val_paths:
                f.write(p + '\n')


def main():
    parser = argparse.ArgumentParser(description='Geometry-based splits and (optional) similarity-to-test selection.')
    parser.add_argument('--train-dir', type=str, required=True)
    parser.add_argument('--test-dir', type=str, default=None, help='Optional: only needed for similarity selection mode')
    parser.add_argument('--top-ratio', type=float, default=0.1, help='Fraction of train points to select')
    parser.add_argument('--out-file', type=str, default='lidarnet/splits/similar_train.txt')
    parser.add_argument('--kfold', type=int, default=0, help='If >=2, build K-fold geometry-based splits on train-dir only')
    parser.add_argument('--out-dir', type=str, default='lidarnet/splits', help='Output base dir for kfold splits')
    parser.add_argument('--bins', type=int, default=10)
    parser.add_argument('--max-points', type=int, default=1_000_000, help='Max points per file to subsample for feature computation')
    args = parser.parse_args()

    train_files = collect_files(Path(args.train_dir))

    # 如果指定了 kfold，则在 train-dir 上完成 K 折几何划分
    if args.kfold and args.kfold >= 2:
        folds = build_kfold_geometry(train_files, kfold=int(args.kfold), bins=args.bins, max_points=args.max_points)
        out_base = Path(args.out_dir) / f"kfold_{int(args.kfold)}"
        save_kfold_splits(folds, out_base)
        print(f"Wrote geometry-based K-fold splits to: {out_base}")
        return

    # 否则执行“与 test 最相似”选择（如不需要此模式，可忽略 --test-dir）
    if not args.test_dir:
        raise SystemExit('No --kfold provided and --test-dir is None. To generate 5-fold splits run: --kfold 5')
    test_files = collect_files(Path(args.test_dir))
    print(f"Found {len(train_files)} train files, {len(test_files)} test files.")
    if not test_files:
        raise FileNotFoundError('No test files found (supported: .ply, .npy)')

    # Test-set feature stats
    test_feats = []
    test_points = 0
    for p in test_files:
        pts = read_points(p, max_points=args.max_points)
        if pts is None:
            continue
        feat, n = geom_features(pts, bins=args.bins)
        test_feats.append(feat)
        test_points += n
    if not test_feats:
        raise RuntimeError('Failed to compute features for any test file.')
    test_feats = np.stack(test_feats, axis=0)
    test_mu = test_feats.mean(axis=0)
    test_sigma = test_feats.std(axis=0)
    test_sigma[test_sigma < 1e-6] = 1.0

    # Train-set distances
    stats = []  # (path, distance, n_points)
    total_train_points = 0
    for p in train_files:
        pts = read_points(p, max_points=args.max_points)
        if pts is None:
            continue
        feat, n = geom_features(pts, bins=args.bins)
        z = (feat - test_mu) / test_sigma
        d = float(np.linalg.norm(z, ord=2))
        stats.append((str(p), d, int(n)))
        total_train_points += int(n)

    if not stats:
        raise RuntimeError('Failed to compute features for any train file.')
    stats.sort(key=lambda x: x[1])  # smaller distance is more similar

    # Select until reaching top_ratio of total train points
    target_points = int(total_train_points * float(args.top_ratio))
    selected = []
    selected_points = 0
    for path, dist, n in stats:
        if selected_points >= target_points:
            break
        selected.append(path)
        selected_points += n

    print(f"Selected {len(selected)} files, {selected_points} pts (target {target_points}), from {len(stats)} candidates.")

    out_path = Path(args.out_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open('w') as f:
        for s in selected:
            f.write(s + '\n')
    print(f"Wrote similar train file list to: {out_path}")


if __name__ == '__main__':
    main()
