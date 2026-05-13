"""
Preprocess ScanNetV2/ScanNet200 scenes into PointMC-style .pt files.

This keeps the aggregation/segs/label-map based ScanNet200 labeling logic, but
writes one file per scene:
    torch.save((xyz, color, normal, instance, label), scene.pt)

label is the contiguous ScanNet200 id in [0, 199], with ignore_index=-1.
instance is the aggregation instance id, with ignored/unlabeled points set to -1.
"""

import __init__

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from pathlib import Path

import numpy as np
import pandas as pd
import plyfile
import torch

from scannet_v2_200.dataset.dataset_sets import TRAIN_SCENES, VAL_SCENES
from scannet_v2_200.dataset.scannet200_constants import VALID_CLASS_IDS_200

CLOUD_FILE_PFIX = "_vh_clean_2"
SEGMENTS_FILE_PFIX = ".0.010000.segs.json"
AGGREGATIONS_FILE_PFIX = ".aggregation.json"
IGNORE_LABEL = -1
IGNORE_INSTANCE = -1


def read_plymesh(filepath):
    with open(filepath, "rb") as f:
        plydata = plyfile.PlyData.read(f)
    if not plydata.elements:
        raise ValueError(f"Empty ply file: {filepath}")
    vertices = pd.DataFrame(plydata["vertex"].data).values
    faces = np.stack(plydata["face"].data["vertex_indices"], axis=0)
    return vertices, faces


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


def label_ids_from_group(group, labels_pd):
    raw_label = group["label"]
    label_id200 = labels_pd[labels_pd["raw_category"] == raw_label]["id"]
    label_id200 = int(label_id200.iloc[0]) if len(label_id200) > 0 else 0

    if label_id200 in VALID_CLASS_IDS_200:
        return VALID_CLASS_IDS_200.index(label_id200)
    return IGNORE_LABEL


def point_indices_from_group(seg_indices, group):
    group_segments = np.asarray(group["segments"])
    return np.where(np.isin(seg_indices, group_segments))[0]


def get_split(scene_id):
    if scene_id in TRAIN_SCENES:
        return "train"
    if scene_id in VAL_SCENES:
        return "val"
    return "test"


def handle_process(scene_path, output_root, labels_pd, parse_normals=True):
    scene_path = Path(scene_path)
    output_root = Path(output_root)
    scene_id = scene_path.name
    split = get_split(scene_id)
    out_dir = output_root / split
    out_file = out_dir / f"{scene_id}.pt"

    mesh_path = scene_path / f"{scene_id}{CLOUD_FILE_PFIX}.ply"
    segments_file = scene_path / f"{scene_id}{CLOUD_FILE_PFIX}{SEGMENTS_FILE_PFIX}"
    aggregations_file = scene_path / f"{scene_id}{AGGREGATIONS_FILE_PFIX}"

    print(f"Processing: {scene_id} in {split}")
    vertices, faces = read_plymesh(mesh_path)
    xyz = vertices[:, :3].astype(np.float32)
    xyz = xyz - xyz.min(axis=0, keepdims=True)
    color = vertices[:, 3:6].astype(np.uint8)
    normal = vertex_normal(xyz, faces).astype(np.float32) if parse_normals else np.zeros_like(xyz, dtype=np.float32)

    label = np.ones((vertices.shape[0],), dtype=np.int64) * IGNORE_LABEL
    instance = np.ones((vertices.shape[0],), dtype=np.int64) * IGNORE_INSTANCE

    if split != "test":
        with open(segments_file, "r", encoding="utf-8") as f:
            segments = json.load(f)
        seg_indices = np.asarray(segments["segIndices"])

        with open(aggregations_file, "r", encoding="utf-8") as f:
            aggregation = json.load(f)
        seg_groups = aggregation["segGroups"]

        for group in seg_groups:
            point_idx = point_indices_from_group(seg_indices, group)
            label_id200 = label_ids_from_group(group, labels_pd)
            label[point_idx] = label_id200
            instance[point_idx] = int(group["id"])

    if np.any(np.isnan(xyz)) or not np.all(np.isfinite(xyz)):
        raise ValueError(f"Find NaN/Inf coordinates in scene: {scene_id}")

    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        (
            torch.from_numpy(xyz).float(),
            torch.from_numpy(color),
            torch.from_numpy(normal).float(),
            torch.from_numpy(instance).long(),
            torch.from_numpy(label).long(),
        ),
        out_file,
    )
    print(f"finished {scene_id}")


def main():
    parser = argparse.ArgumentParser("Preprocess ScanNet200 into .pt files")
    parser.add_argument("--dataset_root", default="/mnt/data/0/xxyu/data_origin/scannet_v2")
    parser.add_argument("--output_root", default="/mnt/data/a/xxyu/pointchr_data/scannetv2_200")
    parser.add_argument("--label_map", default="/mnt/data/0/xxyu/data_origin/scannet_v2/scannetv2-labels.combined.tsv")
    parser.add_argument("--parse_normals", action="store_true", default=True)
    parser.add_argument("--no_parse_normals", dest="parse_normals", action="store_false")
    parser.add_argument("--num_workers", type=int, default=os.cpu_count())
    args = parser.parse_args()

    dataset_root = Path(args.dataset_root)
    output_root = Path(args.output_root)
    label_map = Path(args.label_map) if args.label_map is not None else dataset_root / "scannetv2-labels.combined.tsv"
    if not label_map.exists():
        raise FileNotFoundError(f"Label map not found: {label_map}")

    labels_pd = pd.read_csv(label_map, sep="\t", header=0)
    scene_paths = sorted((dataset_root / "scans").glob("scene*"))
    if (dataset_root / "scans_test").exists():
        scene_paths += sorted((dataset_root / "scans_test").glob("scene*"))
    scene_paths = [p for p in scene_paths if p.is_dir()]
    if len(scene_paths) == 0:
        raise RuntimeError(f"No scene folders found under {dataset_root}/scans")

    for split in ("train", "val", "test"):
        (output_root / split).mkdir(parents=True, exist_ok=True)

    print(f"Processing {len(scene_paths)} scenes...")
    with ProcessPoolExecutor(max_workers=args.num_workers) as pool:
        list(
            pool.map(
                handle_process,
                scene_paths,
                repeat(output_root),
                repeat(labels_pd),
                repeat(args.parse_normals),
            )
        )


if __name__ == "__main__":
    main()
