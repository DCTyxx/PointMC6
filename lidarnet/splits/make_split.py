#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Class-aware validation split builder for LiDARNet PLY dataset.

- Scans one or more folders containing *.ply
- Reads semantic labels ('sem') via plyfile (memory-mapped) to build per-file histograms
- Single-split mode (default):
    1) Greedily covers all semantic classes present across the dataset
    2) Fills up to a target ratio of total points by minimizing KL divergence to the global class distribution
    -> Writes lidarnet/splits/{train.txt,val.txt}
- K-fold mode (--kfold K >= 2):
    - Assigns files to K folds to balance class distributions and total size via greedy optimization
    -> Writes lidarnet/splits/kfold_{K}/fold_{i}/{train.txt,val.txt}

Note: PLY files are large; this processes files one-by-one and only keeps histograms in memory.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Dict, List, Tuple
from plyfile import PlyData
import numpy as np


def read_sem_hist(path: Path) -> Tuple[np.ndarray, int, int]:
    """Read semantic labels from a PLY file and return histogram counts, max_class_id, and total points.

    Returns (hist_dict_array_like, max_class_id, total_points)
    We first compute unique counts; caller can align into common vector size later.
    """
    ply = PlyData.read(str(path), mmap=True)
    vertex = ply['vertex']
    names = vertex.data.dtype.names or ()
    if 'sem' not in names:
        raise ValueError(f"File has no 'sem' property: {path}")
    sem = np.asarray(vertex['sem'])  # dtype likely uint16; fine for unique
    total = int(sem.shape[0])
    uniq, cnts = np.unique(sem, return_counts=True)
    max_id = int(uniq.max()) if uniq.size else -1
    # Return compact representation as (values, counts) stacked for later expansion
    hist = np.vstack((uniq.astype(np.int64), cnts.astype(np.int64)))  # shape (2, K)
    return hist, max_id, total


def expand_hist(compact_hist: np.ndarray, size: int) -> np.ndarray:
    """Expand compact (2,K) array to a length-`size` vector of counts."""
    vec = np.zeros(size, dtype=np.int64)
    if compact_hist.size == 0:
        return vec
    labels = compact_hist[0].astype(np.int64)
    counts = compact_hist[1].astype(np.int64)
    vec[labels] = counts
    return vec


def kl_divergence(p: np.ndarray, q: np.ndarray, eps: float = 1e-12) -> float:
    """KL(P||Q) for discrete distributions; both arrays will be normalized inside."""
    p = p.astype(np.float64)
    q = q.astype(np.float64)
    p = p / max(p.sum(), eps)
    q = q / max(q.sum(), eps)
    mask = (p > 0)
    return float(np.sum(p[mask] * (np.log(p[mask] + eps) - np.log(q[mask] + eps))))


def compute_file_stats(paths: List[Path]):
    """Compute per-file compact histograms, aligned vectors, and global stats.

    Returns:
      per_file: List of tuples (path, compact_hist, max_id, total_points)
      aligned:  List of tuples (path, vec_counts, total_points)
      global_counts: np.ndarray of total class counts
      num_classes: int
      total_points: int
    """
    per_file = []  # (path, compact_hist, max_id, total_points)
    global_max = -1
    total_points = 0
    for p in paths:
        hist, mx, n = read_sem_hist(p)
        per_file.append((p, hist, mx, n))
        global_max = max(global_max, mx)
        total_points += n
    num_classes = global_max + 1 if global_max >= 0 else 0

    aligned = []  # (path, vec_counts, total_points)
    for p, compact_hist, _mx, n in per_file:
        vec = expand_hist(compact_hist, num_classes)
        aligned.append((p, vec, n))

    global_counts = np.sum([vec for _p, vec, _n in aligned], axis=0) if aligned else np.zeros((num_classes,), dtype=np.int64)
    return per_file, aligned, global_counts, num_classes, total_points


def build_split(paths: List[Path], val_ratio: float = 0.1, seed: int = 0) -> Tuple[List[Path], List[Path]]:
    """Build validation split from training files.

    Strategy:
    - Compute per-file semantic histograms
    - Greedy set-cover to include all classes into validation at least once
    - Then, iteratively add files minimizing KL divergence of val vs global until target ratio is met
    """
    rng = np.random.default_rng(seed)

    # 1) Per-file histograms and dataset stats
    per_file, aligned, global_counts, num_classes, total_points = compute_file_stats(paths)
    class_sets = [set(np.nonzero(vec)[0].tolist()) for _p, vec, _n in aligned]

    # 2) Greedy cover all classes
    remaining_classes = set(np.nonzero(global_counts)[0].tolist())
    val_indices = set()
    while remaining_classes:
        # pick file covering most remaining classes; tie-breaker: fewer points
        best_idx = None
        best_gain = -1
        best_size = None
        for i, (_p, _vec, n) in enumerate(aligned):
            if i in val_indices:
                continue
            gain = len(class_sets[i] & remaining_classes)
            if gain > best_gain or (gain == best_gain and (best_size is None or n < best_size)):
                best_idx = i
                best_gain = gain
                best_size = n
        if best_idx is None or best_gain <= 0:
            # No progress; break to avoid infinite loop
            break
        val_indices.add(best_idx)
        remaining_classes -= class_sets[best_idx]

    # 3) Fill to target ratio minimizing KL divergence
    target_points = int(total_points * float(val_ratio))
    def current_val_counts():
        if not val_indices:
            return np.zeros_like(global_counts)
        return np.sum([aligned[i][1] for i in val_indices], axis=0)

    while sum(aligned[i][2] for i in val_indices) < target_points:
        cur_counts = current_val_counts()
        best_idx = None
        best_score = None
        for i, (_p, vec, _n) in enumerate(aligned):
            if i in val_indices:
                continue
            new_counts = cur_counts + vec
            score = kl_divergence(new_counts, global_counts)
            if best_score is None or score < best_score:
                best_score = score
                best_idx = i
        if best_idx is None:
            break
        val_indices.add(best_idx)

    val_paths = [aligned[i][0] for i in sorted(val_indices)]
    train_paths = [p for p in paths if p not in val_paths]
    return train_paths, val_paths


def build_kfold(paths: List[Path], kfold: int = 5, seed: int = 0) -> List[Tuple[List[Path], List[Path]]]:
    """Build K disjoint folds with class/size balancing.

    Strategy:
    - Compute per-file class count vectors and global distribution
    - Sort files by rarity-aware score to place rare-class-rich files first
    - Greedily assign each file to the fold minimizing KL divergence to target (global/K) with a size penalty
    - Return list of (train_paths, val_paths) for each fold
    """
    assert kfold >= 2, "kfold must be >= 2"
    rng = np.random.default_rng(seed)

    _per_file, aligned, global_counts, num_classes, total_points = compute_file_stats(paths)
    if len(aligned) < kfold:
        raise ValueError(f"Not enough files ({len(aligned)}) for {kfold}-fold CV.")

    # Rarity weights to prioritize files containing rare classes
    rarity = 1.0 / (global_counts.astype(np.float64) + 1.0)
    def rarity_score(vec: np.ndarray) -> float:
        return float(np.dot(vec.astype(np.float64), rarity))

    # Order files by rarity score then by size desc
    order = list(range(len(aligned)))
    order.sort(key=lambda i: (rarity_score(aligned[i][1]), aligned[i][2]), reverse=True)

    # Initialize fold stats
    target_counts = (global_counts.astype(np.float64) / float(kfold))
    target_points = total_points / float(kfold)
    alpha = 0.1  # size penalty weight

    fold_counts = [np.zeros_like(global_counts, dtype=np.float64) for _ in range(kfold)]
    fold_points = [0.0 for _ in range(kfold)]
    fold_files: List[List[Path]] = [[] for _ in range(kfold)]

    for idx in order:
        p, vec, n = aligned[idx]
        # choose best fold by minimal cost
        best_j = None
        best_cost = None
        for j in range(kfold):
            new_counts = fold_counts[j] + vec.astype(np.float64)
            cost = kl_divergence(new_counts, target_counts) + alpha * abs((fold_points[j] + n) - target_points) / max(target_points, 1.0)
            if best_cost is None or cost < best_cost:
                best_cost = cost
                best_j = j
        j = int(best_j)
        fold_counts[j] += vec.astype(np.float64)
        fold_points[j] += float(n)
        fold_files[j].append(p)

    # Build (train, val) pairs per fold
    folds: List[Tuple[List[Path], List[Path]]] = []
    all_paths = set(paths)
    for j in range(kfold):
        val_paths = sorted(fold_files[j])
        train_paths = sorted(list(all_paths - set(val_paths)))
        folds.append((train_paths, val_paths))
    return folds


def save_split(train_paths: List[Path], val_paths: List[Path], out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / 'train.txt').open('w') as f:
        for p in train_paths:
            f.write(str(p) + '\n')
    with (out_dir / 'val.txt').open('w') as f:
        for p in val_paths:
            f.write(str(p) + '\n')


def save_kfold_splits(folds: List[Tuple[List[Path], List[Path]]], out_base: Path):
    out_base.mkdir(parents=True, exist_ok=True)
    for i, (train_paths, val_paths) in enumerate(folds):
        fold_dir = out_base / f"fold_{i}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        with (fold_dir / 'train.txt').open('w') as f:
            for p in train_paths:
                f.write(str(p) + '\n')
        with (fold_dir / 'val.txt').open('w') as f:
            for p in val_paths:
                f.write(str(p) + '\n')


def summarize(train: List[Path], val: List[Path]):
    print(f"Train files: {len(train)} | Val files: {len(val)}")


def summarize_kfold(folds: List[Tuple[List[Path], List[Path]]]):
    for i, (train, val) in enumerate(folds):
        print(f"Fold {i}: Train={len(train)} | Val={len(val)}")


def gather_paths(input_dirs: List[str]) -> List[Path]:
    paths: List[Path] = []
    for d in input_dirs:
        for p in Path(d).glob('*.ply'):
            paths.append(p.resolve())
    paths = sorted(paths)
    if not paths:
        raise FileNotFoundError(f"No PLY files found under: {input_dirs}")
    return paths


def main():
    parser = argparse.ArgumentParser(description='Build validation split from training PLYs (class-aware).')
    parser.add_argument('--data-dirs', nargs='+', default=[
        '/mnt/data/0/xxyu/data/lidarnet/train/learning_room',
        '/mnt/data/0/xxyu/data/lidarnet/train/living_room',
        '/mnt/data/0/xxyu/data/lidarnet/train/working_room',
    ], help='One or more directories containing .ply files')
    parser.add_argument('--val-ratio', type=float, default=0.1, help='Target fraction of points assigned to validation')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--out-dir', type=str, default=str(Path(__file__).parent / 'splits'))
    parser.add_argument('--kfold', type=int, default=5, help='If >=2, generate K-fold splits instead of single split')
    args = parser.parse_args()

    paths = gather_paths(args.data_dirs)
    print(f"Found {len(paths)} PLY files.")
    out_dir = Path(args.out_dir)
    print(f"Output directory: {out_dir}")
    if args.kfold and args.kfold >= 2:
        folds = build_kfold(paths, kfold=args.kfold, seed=args.seed)
        k_dir = out_dir / f"kfold_{args.kfold}"
        save_kfold_splits(folds, k_dir)
        summarize_kfold(folds)
        print(f"Wrote K-fold splits to: {k_dir}")
    else:
        train_paths, val_paths = build_split(paths, val_ratio=args.val_ratio, seed=args.seed)
        save_split(train_paths, val_paths, out_dir)
        summarize(train_paths, val_paths)
        print(f"Wrote splits to: {args.out_dir}")


if __name__ == '__main__':
    main()
