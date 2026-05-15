# 用来写GRPO fintune的训练代码

import __init__

import argparse
import logging
import os

import numpy as np
import torch
import torch.nn.functional as F

from glob import glob
from torch.cuda.amp import GradScaler, autocast
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from timm.scheduler.cosine_lr import CosineLRScheduler

from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from backbone.model import PointMC
from backbone.Fintune_model import GRPOModel
from backbone.Fintune_task_head import SegSemHead_cur
from backbone.camera import merge_cam_points
from s3dis_GRPO.configs import model_configs
from s3dis_GRPO.GRPO_dataset import S3DIS, s3dis_collate_fn, s3dis_test_collate_fn
from utils.config import EasyConfig
from utils.logger import setup_logger_dist, format_dict, format_list
from utils.metrics import Timer, AverageMeter, Metric2
from utils.misc import set_random_seed, resume_state, cal_model_params, load_state, save_state
from utils.tools import backup_project


def _safe_mean_diff(diff, ref_tensor):
    if not torch.is_tensor(diff):
        return torch.zeros([], device=ref_tensor.device, dtype=ref_tensor.dtype)

    diff = diff.mean()
    if not torch.isfinite(diff):
        return torch.zeros([], device=ref_tensor.device, dtype=ref_tensor.dtype)
    return diff


def _sanitize_logits(logits):
    return torch.nan_to_num(logits, nan=0.0, posinf=1e4, neginf=-1e4)


def prepare_exp(cfg):
    exp_root = 'GRPO_exp'
    exp_id = len(glob(f'{exp_root}/{cfg.exp}-*'))
    if cfg.mode == 'resume':
        exp_id -= 1
    cfg.exp_name = f'{cfg.exp}-{exp_id:03d}-{cfg.model_size}-{cfg.val_area}-{cfg.add_info}'
    cfg.exp_dir = f'{exp_root}/{cfg.exp_name}'
    cfg.log_path = f'{cfg.exp_dir}/train.log'
    cfg.best_small_ckpt_path = f'{cfg.exp_dir}/best_small.ckpt'
    cfg.best_ckpt_path = f'{cfg.exp_dir}/best.ckpt'
    cfg.last_ckpt_path = f'{cfg.exp_dir}/last.ckpt'

    os.makedirs(cfg.exp_dir, exist_ok=True)
    setup_logger_dist(cfg.log_path, 0, name=cfg.exp_name)
    backup_project(cfg.exp_dir, folders_to_save=['backbone', 's3dis'])



def train(cfg, model, train_loader, optimizer, scheduler, scaler, epoch, scheduler_steps):
    model.train()

    if hasattr(model, "old_enc"):
        model.old_enc.eval()
    if hasattr(model, "old_head"):
        model.old_head.eval()

    pbar = tqdm(enumerate(train_loader), total=len(train_loader), desc='Train')

    m = Metric2(cfg.num_classes)
    loss_meter = AverageMeter()
    diff_meter = AverageMeter()
    skipped_steps = 0
    steps_per_epoch = len(train_loader)

    for idx, cam_points in pbar:
        lam = scheduler_steps / (epoch * steps_per_epoch)
        lam = 3e-3 ** lam * 0.25

        scheduler.step(scheduler_steps)
        scheduler_steps += 1

        cam_points.to_cuda(non_blocking=True)
        target = cam_points.y

        optimizer.zero_grad(set_to_none=True)

        with autocast(enabled=cfg.use_amp):
            if cfg.task_name == "segment":
                task_loss = model.seg_compute_loss(cam_points)
            elif cfg.task_name == "classify":
                task_loss = model.cls_compute_loss(cam_points)
            else:
                raise NotImplementedError(f"Unsupported task_name: {cfg.task_name}")

            task_loss = task_loss.mean()

            pred, diff = model(cam_points)
            pred = _sanitize_logits(pred)
            diff = _safe_mean_diff(diff, task_loss)

            loss = task_loss #+ diff * lam

        if not torch.isfinite(task_loss) or not torch.isfinite(loss):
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
        loss_meter.update(task_loss.detach())
        diff_meter.update(diff.detach())

        pbar.set_description(
            f"Train Epoch [{epoch}/{cfg.epochs}] "
            f"Loss {loss_meter.avg:.4f} "
            f"Diff {diff_meter.avg:.4f} "
            f"mIoU_gt {m.calc_miou():.4f} mIoU_union {m.calc_miou_union():.4f} "
                             + f"mACC {m.calc_macc():.4f}"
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

    # 累加预测的变量
    cum = 0
    cnt = 0
    current_full_lbl = None

    for idx, (cam_points, full_nn, full_lbl) in pbar:
        cam_points.to_cuda(non_blocking=True)
        full_nn = full_nn.cuda(non_blocking=True)

        target = cam_points.y
        with autocast(enabled=cfg.use_amp):
            pred, diff = model(cam_points)
            pred = _sanitize_logits(pred)
            loss = F.cross_entropy(
                pred,
                target,
                label_smoothing=cfg.ls,
                ignore_index=cfg.ignore_index,
            )

        if not torch.isfinite(loss):
            continue
        # 将预测映射回原始点云并累加
        cum = cum + pred[full_nn]
        cnt += 1
        current_full_lbl = full_lbl

        # 每 loop 次完成一个完整场景的评估
        if cnt % cfg.val_loop == 0:
            current_full_lbl = current_full_lbl.cuda(non_blocking=True)
            m.update(cum, current_full_lbl)
            cum = 0
            cnt = 0
            current_full_lbl = None


        loss_meter.update(loss)
        pbar.set_description(f"Val Epoch [{epoch}/{cfg.epochs}] "
                             + f"Loss {loss_meter.avg:.4f} "
                             + f"mIoU_gt {m.calc_miou():.4f} mIoU_union {m.calc_miou_union():.4f} "
                             + f"mACC {m.calc_macc():.4f}")
        

    acc, macc, miou, iou = m.calc()
    return loss_meter.avg, miou, macc, iou, acc


def main(cfg):
    torch.cuda.set_device(cfg.device)
    set_random_seed(cfg.seed)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.enabled = True

    logging.info(f'Config:\n{cfg.__str__()}')


    # 获取训练数据集和验证数据集
    train_loader = DataLoader(
        S3DIS(
            dataset_dir=cfg.dataset,
            area=f'!{cfg.val_area}',
            loop=cfg.train_loop,
            train=True,
            warmup=False,
            voxel_max=cfg.model_cfg.train_cfg.voxel_max,
            k=cfg.model_cfg.train_cfg.k,
            grid_size=cfg.model_cfg.train_cfg.grid_size,
            alpha=cfg.model_cfg.train_cfg.alpha,
            batch_size=cfg.batch_size,
            cam_opts=cfg.model_cfg.train_cfg.cam_opts,
            device=cfg.device,
            train_transform=getattr(cfg.model_cfg.train_cfg, 'train_transform', None),
            train_color_transform=getattr(cfg.model_cfg.train_cfg, 'train_color_transform', None),
        ),
        batch_size=cfg.batch_size,
        collate_fn=s3dis_collate_fn,
        shuffle=True,
        pin_memory=True,
        persistent_workers=True,
        drop_last=True,
        num_workers=cfg.num_workers,
    )
    val_loader = DataLoader(
        S3DIS(
            dataset_dir=cfg.dataset,
            area=cfg.val_area,
            loop=cfg.val_loop,
            train=False,
            warmup=False,
            voxel_max=cfg.model_cfg.train_cfg.voxel_max,
            k=cfg.model_cfg.train_cfg.k,
            grid_size=cfg.model_cfg.train_cfg.grid_size,
            alpha=cfg.model_cfg.train_cfg.alpha,
            batch_size=1,
            cam_opts=cfg.model_cfg.train_cfg.cam_opts,
            train_transform=getattr(cfg.model_cfg.train_cfg, 'train_transform', None),
            train_color_transform=getattr(cfg.model_cfg.train_cfg, 'train_color_transform', None),
        ),
        batch_size=1,
        collate_fn=s3dis_test_collate_fn,
        pin_memory=True,
        persistent_workers=True,
        num_workers=cfg.num_workers,
        shuffle=False,
    )


    # backbone 和 model
    backbone = PointMC(
        **cfg.model_cfg.backbone_cfg,
        alpha=cfg.alpha,
    ).to('cuda')

    head = SegSemHead_cur(
        backbone=backbone,
        num_classes=cfg.model_cfg.num_classes,
        bn_momentum=cfg.model_cfg.bn_momentum,
    ).to('cuda')

    # 加载模型
    model = GRPOModel(backbone, head, cfg).to('cuda')
    
    model_size, trainable_model_size = cal_model_params(model)
    logging.info('Number of params: %.4f M' % (model_size / 1e6))
    logging.info('Number of trainable params: %.4f M' % (trainable_model_size / 1e6))

    if hasattr(model, "sync_old_model"):
        model.sync_old_model()

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=cfg.lr,
        weight_decay=cfg.decay,
    )

    scaler = GradScaler(enabled=cfg.use_amp)
    start_epoch = 1
    best_epoch = 0
    best_miou = 0

    steps_per_epoch = len(train_loader)
    scheduler_steps = steps_per_epoch * (start_epoch - 1)
    scheduler = CosineLRScheduler(optimizer,
                                  t_initial=cfg.epochs * steps_per_epoch,
                                  lr_min=cfg.lr / 10000,
                                  cycle_decay=cfg.lr_decay,
                                  warmup_t=cfg.warmup_epochs * steps_per_epoch,
                                  warmup_lr_init=cfg.lr / 20)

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
                         + f'\nious: \n{format_list(S3DIS.get_classes(), val_ious)}')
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

    parser = argparse.ArgumentParser('s3dis training')
    # for prepare
    parser.add_argument('--exp', type=str, required=False, default='s3dis')
    parser.add_argument('--mode', type=str, required=False, default='finetune', choices=['train', 'finetune', 'resume', 'load_test'])
    parser.add_argument('--ckpt', type=str, required=False, default='/home/xxyu/project/PointMC6/exp/s3dis-007-l-5-mic_wo_curv/best.ckpt')
    # TODO 这个seed应该与保存模型的seed相同
    parser.add_argument('--seed', type=int, required=False, default=np.random.randint(1, 10000))
    parser.add_argument('--model_size', type=str, required=False, default='l',
                        choices=['l'])

    # for dataset
    parser.add_argument('--dataset', type=str, required=False, default='data/s3dis')
    parser.add_argument('--train_loop', type=int, required=False, default=30)
    parser.add_argument('--val_loop', type=int, required=False, default=1)
    parser.add_argument('--val_area', type=str, required=False, default='5')
    parser.add_argument('--batch_size', type=int, required=False, default=3)
    parser.add_argument('--num_workers', type=int, required=False, default=16)

    # for train
    parser.add_argument('--epochs', type=int, required=False, default=150)
    parser.add_argument("--warmup_epochs", type=int, required=False, default=10)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--lr_decay", type=float, required=False, default=1.)
    parser.add_argument("--decay", type=float, required=False, default=0.05)
    parser.add_argument("--ls", type=float, required=False, default=0.1)
    parser.add_argument("--no_amp", action='store_true')

    # for validate
    parser.add_argument('--val_freq', type=int, required=False, default=1)

    # for model
    parser.add_argument("--use_cp", action='store_true')
    parser.add_argument("--add_info", type=str, required=False, default='')
    parser.add_argument("--device", type=int, required=False, default=4)
    parser.add_argument("--alpha", type=float, required=False, default=1)
    parser.add_argument("--task_name", type=str, required=False, default='segment', choices=['segment', 'classify', 'part_segment'])
    parser.add_argument("--moe_num_experts", type=int, default=1)
    parser.add_argument("--moe_noise_std", type=float, required=False, default=1e-3)
    gate_group = parser.add_mutually_exclusive_group()
    gate_group.add_argument("--moe_gate_learnable", dest='moe_gate_learnable', action='store_true')
    gate_group.add_argument("--no_moe_gate_learnable", dest='moe_gate_learnable', action='store_false')
    parser.set_defaults(moe_gate_learnable=True)
    parser.add_argument("--epsilon", type=float, default=0.2)
    parser.add_argument("--grpo_weight", type=float, default=0.05)
    parser.add_argument("--expert_tau", type=float, default=1.0)
    parser.add_argument("--expert_iou_weight", type=float, default=0.5)
    parser.add_argument("--grad_clip", type=float, default=1.0)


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
    cfg.num_classes = 13
    cfg.ignore_index = -100

    if cfg.mode != 'load_test':
        prepare_exp(cfg)
    main(cfg)
