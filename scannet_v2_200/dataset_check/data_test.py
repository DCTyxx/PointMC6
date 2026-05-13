# 主要用于加载预训练模型并进行微调，参考s3dis模型

import __init__

import argparse
import numpy as np

from torch.utils.data import DataLoader
from scannet_v2_200.configs import model_configs
from scannet_v2_200.dataset import ScanNetV2_200, scannetv2_200_collate_fn
from utils.config import EasyConfig


def main(cfg):

    train_loader = DataLoader(
        ScanNetV2_200(
            base_dir=cfg.dataset,
            loop=cfg.train_loop,
            train=True,
            warmup=False,
            voxel_max=cfg.model_cfg.train_cfg.voxel_max,
            k=cfg.model_cfg.train_cfg.k,
            grid_size=cfg.model_cfg.train_cfg.grid_size,
            alpha=cfg.model_cfg.train_cfg.alpha,
            batch_size=cfg.batch_size,
            cam_opts=cfg.model_cfg.train_cfg.cam_opts
        ),
        batch_size=cfg.batch_size,
        collate_fn=scannetv2_200_collate_fn,
        shuffle=True,
        pin_memory=True,
        persistent_workers=True,
        drop_last=True,
        num_workers=cfg.num_workers,
    )
    val_loader = DataLoader(
        ScanNetV2_200(
            base_dir=cfg.dataset,
            loop=cfg.val_loop,
            train=False,
            warmup=False,
            voxel_max=cfg.model_cfg.train_cfg.voxel_max,
            k=cfg.model_cfg.train_cfg.k,
            grid_size=cfg.model_cfg.train_cfg.grid_size,
            alpha=cfg.model_cfg.train_cfg.alpha,
            batch_size=1,
            cam_opts=cfg.model_cfg.train_cfg.cam_opts
        ),
        batch_size=1,
        collate_fn=scannetv2_200_collate_fn,
        pin_memory=True,
        persistent_workers=True,
        num_workers=cfg.num_workers,
    )

    lab_list = []

    for data in train_loader:
        y = data.y
        # 取出标签中唯一的label
        unique_labels = np.unique(y)
        print(unique_labels)
        lab_list.extend(unique_labels.tolist())

    print("验证集包含的类别标签：", sorted(set(lab_list)))
    print("总类别数量：", len(set(lab_list)))




if __name__ == '__main__':

    # import multiprocessing as mp
    # mp.set_start_method('spawn', force=True)

    parser = argparse.ArgumentParser('s3dis training')
    # for prepare
    parser.add_argument('--model_size', type=str, required=False, default='l2',
                        choices=['l2'])

    # for dataset
    parser.add_argument('--dataset', type=str, required=False, default='/home/xxyu/project/PointMC6/data/scannetv2_200')
    parser.add_argument('--train_loop', type=int, required=False, default=1,
        help="训练时每个数据的重复次数"
    )
    parser.add_argument('--val_loop', type=int, required=False, default=1)
    parser.add_argument('--batch_size', type=int, required=False, default=1)
    parser.add_argument('--num_workers', type=int, required=False, default=24)

    # for validate
    parser.add_argument('--val_freq', type=int, required=False, default=1)

    args, opts = parser.parse_known_args()
    cfg = EasyConfig()
    cfg.load_args(args)

    model_cfg = model_configs[cfg.model_size]
    cfg.model_cfg = model_cfg

    # scannetv2
    cfg.num_classes = 200
    cfg.ignore_index = 200

    main(cfg)