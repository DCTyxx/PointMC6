# 用来写GRPO fintune的训练代码

import __init__

import argparse
import logging
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from glob import glob
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from timm.scheduler.cosine_lr import CosineLRScheduler

from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from backbone.model import PointMC, SegSemHead_GRPO
from backbone.Fintune_model_RM import GRPOModel
from scannet_v2_GRPO.configs import model_configs
from scannet_v2_GRPO.dataset import ScanNetV2, scannetv2_collate_fn
from utils.config import EasyConfig
from utils.logger import setup_logger_dist, format_dict, format_list
from utils.metrics import Timer, AverageMeter, Metric2
from utils.misc import set_random_seed, load_state, save_state
from utils.tools import backup_project


def prepare_exp(cfg):
    exp_root = 'GRPO_exp'
    exp_id = len(glob(f'{exp_root}/{cfg.exp}-*'))
    if cfg.mode == 'resume':
        exp_id -= 1
    cfg.exp_name = f'{cfg.exp}-{exp_id:03d}-{cfg.model_size}-{cfg.add_info}'
    cfg.exp_dir = f'{exp_root}/{cfg.exp_name}'
    cfg.log_path = f'{cfg.exp_dir}/train.log'
    cfg.best_small_ckpt_path = f'{cfg.exp_dir}/best_small.ckpt'
    cfg.best_ckpt_path = f'{cfg.exp_dir}/best.ckpt'
    cfg.last_ckpt_path = f'{cfg.exp_dir}/last.ckpt'

    os.makedirs(cfg.exp_dir, exist_ok=True)
    setup_logger_dist(cfg.log_path, 0, name=cfg.exp_name)
    backup_project(cfg.exp_dir, folders_to_save=['backbone', 'scannet_v2_GRPO'])



def train(cfg, model, train_loader, optimizer, scheduler, scaler, epoch, scheduler_steps):
    model.train()
    # model.eval()
    if hasattr(model, "old_model"):
        model.old_model.eval()

    pbar = tqdm(enumerate(train_loader), total=len(train_loader), desc='Train')

    m = Metric2(cfg.num_classes)
    loss_meter = AverageMeter()
    diff_meter = AverageMeter()
    skipped_steps = 0

    for idx, cam_points in pbar:
        scheduler.step(scheduler_steps)
        scheduler_steps += 1

        cam_points.to_cuda(non_blocking=True)
        target = cam_points.y

        optimizer.zero_grad(set_to_none=True)

        with autocast(enabled=cfg.use_amp):
            loss, pred = model.compute_loss(
                cam_points,
                target,
                ignore_index=cfg.ignore_index,
            )
        
        if not torch.isfinite(loss):
            skipped_steps += 1
            optimizer.zero_grad(set_to_none=True)
            continue

        if cfg.use_amp:
            scaler.scale(loss).backward()

            if getattr(cfg, "grad_clip", 0) > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)

            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()

            if getattr(cfg, "grad_clip", 0) > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)

            optimizer.step()


        m.update(pred.detach(), target)
        loss_meter.update(loss.detach())

        pbar.set_description(
            f"Train Epoch [{epoch}/{cfg.epochs}] "
            f"Loss {loss_meter.avg:.4f} "
            f"mACC {m.calc_macc():.4f}"
        )

    if skipped_steps > 0:
        logging.warning(f"Train skipped {skipped_steps} non-finite steps at epoch {epoch}")

    acc, macc, miou, iou = m.calc()
    return loss_meter.avg, diff_meter.avg, miou, macc, iou, acc, scheduler_steps

def validate(cfg, model, val_loader, epoch):
    model.eval()
    pbar = tqdm(enumerate(val_loader), total=val_loader.__len__(), desc='Val')
    m = Metric2(cfg.num_classes)
    loss_meter = AverageMeter()
    for idx, cam_points in pbar:
        cam_points.to_cuda(non_blocking=True)
        target = cam_points.y

        if len(target.shape)==2:
            target = target.squeeze()
        mask = target != cfg.ignore_index
        with autocast():
            pred = model(cam_points)
            loss = F.cross_entropy(pred, target, label_smoothing=cfg.ls, ignore_index=cfg.ignore_index)
        m.update(pred[mask], target[mask])
        loss_meter.update(loss)
        pbar.set_description(f"Val Epoch [{epoch}/{cfg.epochs}] "
                             + f"Loss {loss_meter.avg:.4f} "
                             + f"mACC {m.calc_macc():.4f}")
    acc, macc, miou, iou = m.calc()
    return loss_meter.avg, miou, macc, iou, acc


def main(cfg):
    torch.cuda.set_device(cfg.device)
    set_random_seed(cfg.seed)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.enabled = True

    logging.info(f'Config:\n{cfg.__str__()}')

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
            cam_opts=cfg.model_cfg.train_cfg.cam_opts,
            train_transform=getattr(cfg.model_cfg.train_cfg, 'train_transform', None),
            train_geom_transform=getattr(cfg.model_cfg.train_cfg, 'train_geom_transform', None),
            train_color_transform=getattr(cfg.model_cfg.train_cfg, 'train_color_transform', None),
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

    backbone = PointMC(
        **cfg.model_cfg.backbone_cfg,
        batch_size=cfg.batch_size,
        alpha=cfg.alpha,
    ).to('cuda')

    base_model = SegSemHead_GRPO(
        backbone=backbone,
        num_classes=cfg.model_cfg.num_classes,
        bn_momentum=cfg.model_cfg.bn_momentum,
        ce=cfg.ce,
    ).to("cuda")

    if cfg.ckpt == "":
        raise ValueError("Checkpoint path is empty.")

    model_dict = load_state(base_model, cfg.ckpt)
    best_epoch = model_dict["best_epoch"]
    best_miou = model_dict["best_miou"]

    model = GRPOModel(base_model, cfg).to("cuda")

    # model_dict = load_state(model, cfg.ckpt)
    # best_epoch = model_dict["best_epoch"]
    # best_miou = model_dict["best_miou"]


    if hasattr(model, "sync_old_model"):
        model.sync_old_model()

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=cfg.lr,
        weight_decay=cfg.decay,
    )
    scaler = GradScaler(enabled=cfg.use_amp)

     # 加载模型完毕

    start_epoch = 1
    logging.info(f"Finetune model from {cfg.ckpt}, best_miou={best_miou:.4f}, best_epoch={best_epoch}, start_epoch={start_epoch}")

    steps_per_epoch = len(train_loader)
    scheduler_steps = steps_per_epoch * (start_epoch - 1)
    scheduler = CosineLRScheduler(optimizer,
                                  t_initial=cfg.epochs * steps_per_epoch,
                                  lr_min=cfg.lr / 100,
                                  cycle_decay=cfg.lr_decay)

    # scheduler = None

    val_miou, val_macc, val_ious, val_accs = 0., 0., [], []
    macc_when_best = 0.
    writer = SummaryWriter(log_dir=cfg.exp_dir)
    timer = Timer(dec=1)
    timer_meter = AverageMeter()


    for epoch in range(start_epoch, cfg.epochs + 1):
        timer.record(f'E{epoch}_start')

        if hasattr(model, "sync_old_model"):
            model.sync_old_model()

        train_loss, train_diff, train_miou, train_macc, train_ious, train_accs, scheduler_steps = train(
            cfg, model, train_loader, optimizer, scheduler, scaler, epoch, scheduler_steps,
        )

        lr = optimizer.param_groups[0]['lr']
        time_cost = timer.record(f'E{epoch}_end')
        timer_meter.update(time_cost)
        logging.info(
            f'@E{epoch} train:    '
            + f'miou_gt={train_miou:.4f} miou_union={train_miou.miou_union:.4f} macc={train_macc:.4f} oa={train_accs:.4f} loss={train_loss:.4f} '
            + f'diff={train_diff:.4f} lr={lr:.6f}')

        is_best = False
        if epoch % cfg.val_freq == 0 or epoch >= cfg.epochs:

            with torch.no_grad():
                val_loss, val_miou, val_macc, val_ious, val_accs = validate(
                    cfg, model, val_loader, epoch,
                )
            
            logging.info(f'@E{epoch} val:      '
                         + f'miou_gt={val_miou:.4f} miou_union={val_miou.miou_union:.4f} macc={val_macc:.4f} oa={val_accs:.4f} loss={val_loss:.4f}')
            if val_miou > best_miou:
                logging.info(f'@E{epoch} new best: miou_gt {best_miou:.4f} => {val_miou:.4f} miou_union={val_miou.miou_union:.4f}')
                is_best = True
                best_miou = val_miou
                macc_when_best = val_macc
            else:
                logging.info(f'@E{epoch} cur best: miou_gt {best_miou:.4f}')
        if is_best:
            train_info = {
                'miou': train_miou,
                'miou_gt': train_miou,
                'miou_union': getattr(train_miou, 'miou_union', train_miou),
                'macc': train_macc,
                'oa': train_accs,
                'loss': train_loss,
                'diff': train_diff,
                'lr': f"{lr:.6f}",
                'time_cost': f"{time_cost:.2f}s",
                'time_cost_avg': f"{timer_meter.avg:.2f}s",
            }
            val_info = {
                'miou': val_miou,
                'miou_gt': val_miou,
                'miou_union': getattr(val_miou, 'miou_union', val_miou),
                'macc': val_macc,
                'oa': val_accs,
                'loss': val_loss,
            }
            logging.info(f'@E{epoch} summary:'
                         + f'\ntrain: \n{format_dict(train_info)}'
                         + f'\nval: \n{format_dict(val_info)}'
                         + f'\nious: \n{format_list(ScanNetV2.get_classes(), val_ious)}')
            best_epoch = epoch
            save_state(cfg.best_small_ckpt_path, model=model)
            save_state(cfg.best_ckpt_path, model=model, optimizer=optimizer, scaler=scaler,
                       best_epoch=best_epoch, last_epoch=epoch, best_miou=best_miou)
        save_state(cfg.last_ckpt_path, model=model, optimizer=optimizer, scaler=scaler,
                   best_epoch=best_epoch, last_epoch=epoch, best_miou=best_miou)
        if writer is not None and (epoch % cfg.val_freq == 0 or epoch >= cfg.epochs):
            writer.add_scalar('best_miou', best_miou, epoch)
            writer.add_scalar('best_miou_union', getattr(best_miou, 'miou_union', best_miou), epoch)
            writer.add_scalar('val_miou', val_miou, epoch)
            writer.add_scalar('val_miou_union', getattr(val_miou, 'miou_union', val_miou), epoch)
            writer.add_scalar('macc_when_best', macc_when_best, epoch)
            writer.add_scalar('val_macc', val_macc, epoch)
            writer.add_scalar('val_loss', val_loss, epoch)
            writer.add_scalar('train_loss', train_loss, epoch)
            writer.add_scalar('train_diff', train_diff, epoch)
            writer.add_scalar('train_miou', train_miou, epoch)
            writer.add_scalar('train_miou_union', getattr(train_miou, 'miou_union', train_miou), epoch)
            writer.add_scalar('train_macc', train_macc, epoch)
            writer.add_scalar('lr', lr, epoch)
            writer.add_scalar('time_cost_avg', timer_meter.avg, epoch)
            writer.add_scalar('time_cost', time_cost, epoch)



if __name__ == '__main__':

    # import multiprocessing as mp
    # mp.set_start_method('spawn', force=True)

    parser = argparse.ArgumentParser('scannetv2 training')
    # for prepare
    parser.add_argument('--exp', type=str, required=False, default='scannetv2')
    parser.add_argument('--mode', type=str, required=False, default='finetune', choices=['train', 'finetune', 'resume', 'load_test'])
    parser.add_argument('--ckpt', type=str, required=False, default='exp/scannetv2-000-l-pointmc-GRPO-ckpt/best_7535.ckpt')
    # TODO 这个seed应该与保存模型的seed相同
    parser.add_argument('--seed', type=int, required=False, default=np.random.randint(1, 10000))
    parser.add_argument('--model_size', type=str, required=False, default='l',
                        choices=['l'])

    # for dataset
    parser.add_argument('--dataset', type=str, required=False, default='data/scannetv2')
    parser.add_argument('--train_loop', type=int, required=False, default=10)
    parser.add_argument('--val_loop', type=int, required=False, default=1)
    parser.add_argument('--batch_size', type=int, required=False, default=4)
    parser.add_argument('--num_workers', type=int, required=False, default=16)

    # for train
    parser.add_argument('--epochs', type=int, required=False, default=150)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--lr_decay", type=float, required=False, default=1.)
    parser.add_argument("--decay", type=float, required=False, default=0.001)
    parser.add_argument("--ls", type=float, required=False, default=0.0)
    parser.add_argument("--no_amp", action='store_true')

    # for validate
    parser.add_argument('--val_freq', type=int, required=False, default=1)

    # for model
    parser.add_argument("--use_cp", action='store_true')
    parser.add_argument("--add_info", type=str, required=False, default='')
    parser.add_argument("--device", type=int, required=False, default=4)
    parser.add_argument("--alpha", type=float, required=False, default=1)
    parser.add_argument("--epsilon", type=float, default=0.2)
    parser.add_argument("--grpo_weight", type=float, default=0.05)
    parser.add_argument("--expert_tau", type=float, default=1.0)
    parser.add_argument("--expert_iou_weight", type=float, default=0.5)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--lovasz_weight", type=float, required=False, default=0.5)
    parser.add_argument("--ce", action='store_true')

    # dynamic reward re-weighting (confusion + low-margin correct)
    parser.add_argument("--use_dynamic_reward_weight", action="store_true")
    parser.add_argument("--reward_weight_decay", type=float, default=0.4)
    parser.add_argument("--reward_margin_threshold", type=float, default=0.05)
    parser.add_argument("--reward_uncertain_weight", type=float, default=1.0)
    parser.add_argument("--reward_weight_alpha", type=float, default=1.0)
    parser.add_argument("--reward_weight_min", type=float, default=0.5)
    parser.add_argument("--reward_weight_max", type=float, default=2.0)
    parser.add_argument("--confusion_gamma", type=float, default=0.0)
    parser.add_argument("--weight_clustering", action="store_true")

    parser.add_argument("--reward_mode", type=str, default="r3", choices=["base", "r3"])

    parser.add_argument("--grpo_hard_lambda", type=float, default=0.5)
    parser.add_argument("--grpo_hard_gamma", type=float, default=1.0)
    parser.add_argument("--grpo_wrong_lambda", type=float, default=1.0)
    parser.add_argument("--grpo_margin_lambda", type=float, default=0.5)
    parser.add_argument("--grpo_margin_threshold", type=float, default=0.2)


    args, opts = parser.parse_known_args()
    cfg = EasyConfig()
    cfg.load_args(args)

    model_cfg = model_configs[cfg.model_size]
    cfg.model_cfg = model_cfg
    cfg.model_cfg.backbone_cfg.use_cp = cfg.use_cp
    if cfg.use_cp:
        cfg.model_cfg.backbone_cfg.bn_momentum = 1 - (1 - cfg.model_cfg.bn_momentum) ** 0.5

    if cfg.mode in ['finetune', 'load_test']:
        assert cfg.ckpt != ''
    cfg.use_amp = not cfg.no_amp

    # s3dis
    cfg.num_classes = 20
    cfg.ignore_index = 20

    if cfg.mode != 'load_test':
        prepare_exp(cfg)
    main(cfg)
