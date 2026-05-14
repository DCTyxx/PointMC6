"""Preprocess raw ScanNetV2 scenes into PointMC tuple files with instances.

Output files are saved as torch tuples:
    (xyz, color, normal, instance, label)
where label follows ScanNet20 order used by scannet_v2.dataset.ScanNetV2:
    otherfurniture, wall, floor, cabinet, bed, chair, sofa, table, door,
    window, bookshelf, picture, counter, desk, curtain, refrigerator,
    shower curtain, toilet, sink, bathtub
"""
import __init__
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from pathlib import Path
from scannetv2_200.dataset_check.dataset_sets import TRAIN_SCENES, VAL_SCENES

import numpy as np
import pandas as pd
import plyfile
import torch

CLOUD_FILE_SUFFIX = "_vh_clean_2"
SEGMENTS_FILE_SUFFIX = ".0.010000.segs.json"
AGGREGATION_FILE_SUFFIX = ".aggregation.json"
IGNORE_INDEX = -1

# This order matches ScanNetV2.classes in scannet_v2/dataset.py and dataset2.py.
CLASS_IDS20 = [39, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 16, 24, 28, 33, 34, 36]


def read_plymesh(filepath):
    with open(filepath, "rb") as f:
        plydata = plyfile.PlyData.read(f)
    vertices = np.asarray(plydata["vertex"].data)
    vertex_array = np.column_stack([vertices[name] for name in vertices.dtype.names])
    faces = np.stack(plydata["face"].data["vertex_indices"], axis=0)
    return vertex_array, faces


def face_normal(vertex, face):
    v01 = vertex[face[:, 1]] - vertex[face[:, 0]]
    v02 = vertex[face[:, 2]] - vertex[face[:, 0]]
    vec = np.cross(v01, v02)
    length = np.sqrt(np.sum(vec ** 2, axis=1, keepdims=True)) + 1.0e-8
    nf = vec / length
    area = length * 0.5
    return nf, area


def vertex_normal(vertex, face):
    nf, area = face_normal(vertex, face)
    nf = nf * area
    nv = np.zeros_like(vertex)
    for i in range(face.shape[0]):
        nv[face[i]] += nf[i]
    length = np.sqrt(np.sum(nv ** 2, axis=1, keepdims=True)) + 1.0e-8
    return nv / length


def point_indices_from_group(seg_indices, group, labels_pd):
    group_segments = np.asarray(group["segments"])
    label = group["label"]
    label_id20 = labels_pd[labels_pd["raw_category"] == label]["nyu40id"]
    label_id20 = int(label_id20.iloc[0]) if len(label_id20) > 0 else 0
    label_id20 = CLASS_IDS20.index(label_id20) if label_id20 in CLASS_IDS20 else IGNORE_INDEX
    point_idx = np.where(np.isin(seg_indices, group_segments))[0]
    return point_idx, label_id20


def load_split_file(path):
    if path is None or str(path).strip() == "":
        return set()
    with open(path, "r", encoding="utf-8") as f:
        return set(line.strip() for line in f if line.strip())


def process_scene(scene_path, output_root, labels_pd, train_scenes, val_scenes, parse_normals=True, shift_min=True):
    scene_path = Path(scene_path)
    scene_id = scene_path.name
    if scene_id in train_scenes:
        split_name = "train"
    elif scene_id in val_scenes:
        split_name = "val"
    else:
        split_name = "test"

    mesh_path = scene_path / f"{scene_id}{CLOUD_FILE_SUFFIX}.ply"
    segments_path = scene_path / f"{scene_id}{CLOUD_FILE_SUFFIX}{SEGMENTS_FILE_SUFFIX}"
    aggregation_path = scene_path / f"{scene_id}{AGGREGATION_FILE_SUFFIX}"
    if not mesh_path.is_file():
        print(f"skip missing mesh: {mesh_path}")
        return

    vertices, faces = read_plymesh(mesh_path)
    xyz = vertices[:, :3].astype(np.float32)
    if shift_min:
        xyz = xyz - xyz.min(axis=0, keepdims=True)
    color = vertices[:, 3:6].astype(np.uint8)
    normal = vertex_normal(xyz, faces).astype(np.float32) if parse_normals else np.zeros_like(xyz, dtype=np.float32)

    label = np.ones((xyz.shape[0],), dtype=np.int64) * IGNORE_INDEX
    instance = np.ones((xyz.shape[0],), dtype=np.int64) * IGNORE_INDEX

    if split_name != "test" and segments_path.is_file() and aggregation_path.is_file():
        with open(segments_path, "r", encoding="utf-8") as f:
            seg_indices = np.asarray(json.load(f)["segIndices"])
        with open(aggregation_path, "r", encoding="utf-8") as f:
            seg_groups = json.load(f)["segGroups"]
        for group in seg_groups:
            point_idx, label_id = point_indices_from_group(seg_indices, group, labels_pd)
            label[point_idx] = label_id
            instance[point_idx] = int(group["id"])

    output_dir = Path(output_root) / split_name
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{scene_id}.pt"
    torch.save((xyz, color, normal, instance, label), output_path)
    print(f"finished {scene_id} -> {output_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_root", default="/mnt/data/0/xxyu/data_origin/scannet_v2")
    parser.add_argument("--output_root", default="/mnt/data/a/xxyu/pointchr_data/scannetv2")
    parser.add_argument("--label_map", default="/mnt/data/0/xxyu/data_origin/scannet_v2/scannetv2-labels.combined.tsv")
    parser.add_argument("--train_split", default=None, help="Path to scannetv2_train.txt.")
    parser.add_argument("--val_split", default=None, help="Path to scannetv2_val.txt.")
    parser.add_argument("--num_workers", default=8, type=int)
    parser.add_argument("--parse_normals", action="store_true", default=True)
    parser.add_argument("--no_shift_min", action="store_true", help="Do not shift xyz by xyz.min(0).")
    args = parser.parse_args()

    labels_pd = pd.read_csv(args.label_map, sep="\t", header=0)
    train_scenes = load_split_file(args.train_split) if args.train_split else set(TRAIN_SCENES)
    val_scenes = load_split_file(args.val_split) if args.val_split else set(VAL_SCENES)
    scene_paths = []
    for folder in ["scans", "scans_test"]:
        root = Path(args.dataset_root) / folder
        if root.is_dir():
            scene_paths.extend(sorted(p for p in root.iterdir() if p.is_dir() and p.name.startswith("scene")))

    for split in ["train", "val", "test"]:
        (Path(args.output_root) / split).mkdir(parents=True, exist_ok=True)

    with ProcessPoolExecutor(max_workers=args.num_workers) as pool:
        list(pool.map(
            process_scene,
            scene_paths,
            repeat(args.output_root),
            repeat(labels_pd),
            repeat(train_scenes),
            repeat(val_scenes),
            repeat(args.parse_normals),
            repeat(not args.no_shift_min),
        ))


if __name__ == "__main__":
    main()
