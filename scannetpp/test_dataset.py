import __init__

import argparse
import time

import numpy as np
from torch.utils.data import DataLoader
from scannetpp.configs import model_configs
from scannetpp.dataset import ScannetppDataset, scannetpp_collate_fn
from utils.config import EasyConfig


def main(cfg):

    train_loader = DataLoader(
        ScannetppDataset(
            dataset_dir=cfg.dataset,
            split='train',
            loop=cfg.train_loop,
            warmup=True,
            voxel_max=cfg.model_cfg.train_cfg.voxel_max,
            k=cfg.model_cfg.train_cfg.k,
            grid_size=cfg.model_cfg.train_cfg.grid_size,
            alpha=cfg.model_cfg.train_cfg.alpha,
            batch_size=cfg.batch_size,
            cam_opts=cfg.model_cfg.train_cfg.cam_opts,
        ),
        batch_size=cfg.batch_size,
        collate_fn=scannetpp_collate_fn,
        shuffle=True,
        pin_memory=True,
        persistent_workers=True,
        drop_last=True,
        num_workers=cfg.num_workers,
    )
    val_loader = DataLoader(
        ScannetppDataset(
            dataset_dir=cfg.dataset,
            split='val',
            loop=cfg.train_loop,
            warmup=True,
            voxel_max=cfg.model_cfg.train_cfg.voxel_max,
            k=cfg.model_cfg.train_cfg.k,
            grid_size=cfg.model_cfg.train_cfg.grid_size,
            alpha=cfg.model_cfg.train_cfg.alpha,
            batch_size=cfg.batch_size,
            cam_opts=cfg.model_cfg.train_cfg.cam_opts,
        ),
        batch_size=1,
        collate_fn=scannetpp_collate_fn,
        pin_memory=True,
        persistent_workers=True,
        num_workers=cfg.num_workers,
    )

    print(len(train_loader))


    # 我想记录整个数据加载的时间
    s_tart = time.time()
    for data in train_loader:
        print(data.p.shape)
    e_nd = time.time()

    print(f"Data loading time: {e_nd - s_tart:.4f} seconds")

    # 获得数据的个数
    cfg.train_num = len(train_loader.dataset)

    # 计算每秒处理多少点云
    points_per_second = cfg.train_num / (e_nd - s_tart)
    print(f"Points per second: {points_per_second:.2f} points/second")

    


if __name__ == '__main__':

    # import multiprocessing as mp
    # mp.set_start_method('spawn', force=True)

    parser = argparse.ArgumentParser('scannetpp training')
    # for prepare
    parser.add_argument('--exp', type=str, required=False, default='scannetpp')
    parser.add_argument('--mode', type=str, required=False, default='train', choices=['train', 'finetune', 'resume'])
    parser.add_argument('--ckpt', type=str, required=False, default='')
    parser.add_argument('--seed', type=int, required=False, default=np.random.randint(1, 10000))
    parser.add_argument('--model_size', type=str, required=False, default='l',
                        choices=['s', 'l', 'c'])

    # for dataset
    parser.add_argument('--dataset', type=str, required=False, default='/mnt/data/0/xxyu/data/scannetpp')
    parser.add_argument('--train_loop', type=int, required=False, default=300)
    parser.add_argument('--val_loop', type=int, required=False, default=1)
    parser.add_argument('--batch_size', type=int, required=False, default=8)
    parser.add_argument('--num_workers', type=int, required=False, default=16)

    # for train
    parser.add_argument('--epochs', type=int, required=False, default=150)
    parser.add_argument("--warmup_epochs", type=int, required=False, default=10)
    parser.add_argument("--lr", type=float, required=False, default=1e-3)
    parser.add_argument("--lr_decay", type=float, required=False, default=1.)
    parser.add_argument("--decay", type=float, required=False, default=0.05)
    parser.add_argument("--ls", type=float, required=False, default=0.2)
    parser.add_argument("--no_amp", action='store_true')

    # for validate
    parser.add_argument('--val_freq', type=int, required=False, default=1)

    # for model
    parser.add_argument("--use_cp", action='store_true')

    parser.add_argument("--add_info", type=str, required=False, default='')
    parser.add_argument("--device", type=int, required=False, default=3)
    parser.add_argument("--alpha", type=float, required=False, default=1)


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

    # s3dis
    cfg.num_classes = 13
    cfg.ignore_index = -100

    main(cfg)
