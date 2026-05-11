import argparse
from pathlib import Path

import h5py
import numpy as np


CLASS_NAMES = [
    "bag",
    "bin",
    "box",
    "cabinet",
    "chair",
    "desk",
    "display",
    "door",
    "shelf",
    "table",
    "bed",
    "pillow",
    "sink",
    "sofa",
    "toilet",
]


def split_path(dataset_dir: Path, split: str, data_name: str) -> Path:
    if data_name == "PB_T50_RS":
        return dataset_dir / "main_split" / f"{split}_objectdataset_augmentedrot_scale75.h5"
    if data_name == "OBJ_ONLY":
        return dataset_dir / "main_split_nobg" / f"{split}_objectdataset.h5"
    if data_name == "OBJ_BG":
        return dataset_dir / "main_split" / f"{split}_objectdataset.h5"
    raise ValueError(f"Unknown data_name: {data_name}")


def load_labels(path: Path) -> np.ndarray:
    with h5py.File(path, "r") as f:
        labels = np.asarray(f["label"][:]).reshape(-1).astype(np.int64)
    return labels


def summarize(labels: np.ndarray, num_classes: int) -> dict:
    counts = np.bincount(labels, minlength=num_classes)
    total = int(counts.sum())
    nonzero = counts[counts > 0]
    return {
        "counts": counts,
        "total": total,
        "min": int(nonzero.min()) if nonzero.size else 0,
        "max": int(nonzero.max()) if nonzero.size else 0,
        "imbalance": float(nonzero.max() / nonzero.min()) if nonzero.size and nonzero.min() > 0 else float("inf"),
    }


def print_summary(name: str, labels: np.ndarray, num_classes: int) -> None:
    stats = summarize(labels, num_classes)
    counts = stats["counts"]
    total = stats["total"]

    print(f"\n{name}")
    print("-" * len(name))
    print(f"total={total} min={stats['min']} max={stats['max']} max/min={stats['imbalance']:.2f}")
    print(f"{'id':>2}  {'class':<12} {'count':>8} {'percent':>8}")

    order = np.argsort(-counts)
    for class_id in order:
        class_name = CLASS_NAMES[class_id] if class_id < len(CLASS_NAMES) else f"class_{class_id}"
        percent = counts[class_id] / total * 100 if total > 0 else 0.0
        print(f"{class_id:>2}  {class_name:<12} {int(counts[class_id]):>8} {percent:>7.2f}%")


def main() -> None:
    parser = argparse.ArgumentParser("Check ScanObjectNN class distribution")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("/mnt/data/1/xxyu/pointcloud/ScanObjectNN/h5_files"),
        help="Path to ScanObjectNN h5_files directory.",
    )
    parser.add_argument(
        "--data_name",
        type=str,
        default="PB_T50_RS",
        choices=["PB_T50_RS", "OBJ_ONLY", "OBJ_BG"],
        help="ScanObjectNN split variant.",
    )
    parser.add_argument("--num_classes", type=int, default=15)
    args = parser.parse_args()

    train_labels = load_labels(split_path(args.dataset, "training", args.data_name))
    test_labels = load_labels(split_path(args.dataset, "test", args.data_name))

    print(f"dataset={args.dataset}")
    print(f"data_name={args.data_name}")

    print_summary("training", train_labels, args.num_classes)
    print_summary("test", test_labels, args.num_classes)
    print_summary("all", np.concatenate([train_labels, test_labels]), args.num_classes)


if __name__ == "__main__":
    main()
