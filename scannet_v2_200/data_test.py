# 主要用于加载预训练模型并进行微调，参考s3dis模型

import __init__

import argparse
import torch.nn.functional as F
import torch
import os
import numpy as np

from torch.utils.data import DataLoader
from scannet_v2_200.configs import model_configs
from scannet_v2_200.dataset import ScanNetV2, scannetv2_collate_fn
from utils.config import EasyConfig


def main(cfg):

    train_loader = DataLoader(
        ScanNetV2(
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
        collate_fn=scannetv2_collate_fn,
        shuffle=True,
        pin_memory=True,
        persistent_workers=True,
        drop_last=True,
        num_workers=cfg.num_workers,
    )
    val_loader = DataLoader(
        ScanNetV2(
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
        collate_fn=scannetv2_collate_fn,
        pin_memory=True,
        persistent_workers=True,
        num_workers=cfg.num_workers,
    )

    lab_list = []

    for data in val_loader:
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
    parser.add_argument('--exp', type=str, required=False, default='scannetv2')
    parser.add_argument('--mode', type=str, required=False, default='pretrain_finetune', choices=['train', 'finetune', 'resume', 'pretrain_finetune'])
    parser.add_argument('--ckpt', type=str, required=False, default='/lustre/yuxinxing/projects/PointMC3/exp/DINO-scannet-001-scannetv2_dl-5-scannetv2/checkpoint.pth')
    parser.add_argument('--seed', type=int, required=False, default=8237)
    parser.add_argument('--model_size', type=str, required=False, default='l',
                        choices=['l'])

    # for dataset
    parser.add_argument('--dataset', type=str, required=False, default='/mnt/data/1/xxyu/pointcloud/scannet')
    parser.add_argument('--train_loop', type=int, required=False, default=6,
        help="训练时每个数据的重复次数"
    )
    parser.add_argument('--val_loop', type=int, required=False, default=1)
    parser.add_argument('--batch_size', type=int, required=False, default=8)
    parser.add_argument('--num_workers', type=int, required=False, default=24)

    # for train
    parser.add_argument('--epochs', type=int, required=False, default=150)
    parser.add_argument("--warmup_epochs", type=int, required=False, default=10)
    parser.add_argument("--lr", type=float, required=False, default=1e-3)
    parser.add_argument("--lr_mul", type=float, required=False, default=1.)
    parser.add_argument("--lr_decay", type=float, required=False, default=1.)
    parser.add_argument("--decay", type=float, required=False, default=0.05)
    parser.add_argument("--ls", type=float, required=False, default=0.2)
    parser.add_argument("--no_amp", action='store_true')

    # for validate
    parser.add_argument('--val_freq', type=int, required=False, default=1)

    # for model
    parser.add_argument("--use_cp", action='store_true')

    parser.add_argument("--add_info", type=str, required=False, default='')
    parser.add_argument("--device", type=int, required=False, default=0)
    parser.add_argument("--alpha", type=float, required=False, default=1)

    # distillation options
    parser.add_argument("--distill_w", type=float, required=False, default=1.0, help="per-layer distill weight")
    parser.add_argument("--ema_teacher", action="store_true")
    parser.add_argument("--ema_decay", type=float, required=False, default=0.999)


    args, opts = parser.parse_known_args()
    cfg = EasyConfig()
    cfg.load_args(args)

    model_cfg = model_configs[cfg.model_size]
    cfg.model_cfg = model_cfg
    cfg.model_cfg.backbone_cfg.use_cp = cfg.use_cp
    if cfg.use_cp:
        cfg.model_cfg.backbone_cfg.bn_momentum = 1 - (1 - cfg.model_cfg.bn_momentum) ** 0.5

    if cfg.mode == 'finetune':
        assert cfg.ckpt != ''
    cfg.use_amp = not cfg.no_amp

    # scannetv2
    cfg.num_classes = 20
    cfg.ignore_index = -1

    main(cfg)