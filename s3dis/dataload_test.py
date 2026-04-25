import __init__

import argparse
import logging

import numpy as np
import torch
from torch.utils.data import DataLoader
from s3dis.configs import model_configs
from s3dis.dataset_base import S3DIS, s3dis_test_collate_fn
from utils.config import EasyConfig
from utils.misc import set_random_seed


@torch.no_grad()
def main(cfg):
    torch.cuda.set_device(cfg.device)
    set_random_seed(cfg.seed)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.enabled = True

    logging.info(f'Config:\n{cfg.__str__()}')

    test_ds = S3DIS(
        dataset_dir=cfg.dataset,
        area=cfg.test_area,
        loop=cfg.test_loop,
        train=False,
        warmup=False,
        voxel_max=cfg.model_cfg.train_cfg.voxel_max,
        k=cfg.model_cfg.train_cfg.k,
        grid_size=cfg.model_cfg.train_cfg.grid_size,
        alpha=cfg.model_cfg.train_cfg.alpha,
        batch_size=1,
        cam_opts=cfg.model_cfg.train_cfg.cam_opts,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=1,
        collate_fn=s3dis_test_collate_fn,
        pin_memory=True,
        persistent_workers=True,
        num_workers=cfg.num_workers,
        shuffle=False,
    )

    for idx, (cam_points, full_nn, full_lbl) in enumerate(test_loader):
        cam_points.to_cuda(non_blocking=True)
        full_nn = full_nn.cuda(non_blocking=True)

        target = cam_points.y
        print(f'cam_points.y: {cam_points.y.shape}, full_lbl: {full_lbl.shape}')




if __name__ == '__main__':
    parser = argparse.ArgumentParser('s3dis testing')
    # for prepare
    parser.add_argument('--exp', type=str, required=False, default='s3dis')
    parser.add_argument('--ckpt', type=str, required=False, default='/home/xxyu/project/PointMC5-PointCHR/exp/s3dis-001-l-5-without_dist_add_curvature_the_best/best_small.ckpt')
    parser.add_argument('--seed', type=int, required=False, default=0)
    parser.add_argument('--model_size', type=str, required=False, default='l',
                        choices=['s', 'l', 'c'])

    # for dataset
    parser.add_argument('--dataset', type=str, required=False, default='/mnt/data/0/xxyu/data/s3dis')
    parser.add_argument('--test_loop', type=int, required=False, default=1)
    parser.add_argument('--test_area', type=str, required=False, default='5')
    parser.add_argument('--batch_size', type=int, required=False, default=1)
    parser.add_argument('--num_workers', type=int, required=False, default=16)

    # for test
    parser.add_argument("--metric_freq", type=int, required=False, default=1)

    # for vis
    parser.add_argument("--vis", action='store_true')

    # for model
    parser.add_argument("--use_cp", action='store_true')
    parser.add_argument("--alpha", type=float, required=False, default=1)
    parser.add_argument("--device", type=int, required=False, default=3)

    args, opts = parser.parse_known_args()
    cfg = EasyConfig()
    cfg.load_args(args)

    model_cfg = model_configs[cfg.model_size]
    cfg.model_cfg = model_cfg
    cfg.model_cfg.backbone_cfg.use_cp = cfg.use_cp
    if cfg.use_cp:
        cfg.model_cfg.backbone_cfg.bn_momentum = 1 - (1 - cfg.model_cfg.bn_momentum) ** 0.5

    cfg.num_classes = 13
    cfg.ignore_index = -100

    main(cfg)
