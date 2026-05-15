# 用来写 GRPO finetune 的分类训练代码
import __init__

import argparse
import logging
import os
from glob import glob

import numpy as np
import torch
import torch.nn.functional as F
from timm.scheduler.cosine_lr import CosineLRScheduler
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from backbone.model import PointMC, ClsHead_GRPO
from backbone.Fintune_model_RM_classical import GRPOModel
from scanobjectnn_GRPO.configs import model_configs
from scanobjectnn_GRPO.dataset import ScanObjectNN, scanobjectnn_collate_fn
from utils.config import EasyConfig
from utils.logger import setup_logger_dist, format_dict
from utils.metrics import Timer, Metric2, AverageMeter
from utils.misc import set_random_seed, load_state, save_state, cal_model_params
from utils.tools import backup_project


SCANOBJECTNN_TRAIN_COUNTS = "298,794,406,1344,1585,592,678,892,1084,922,564,405,469,1058,325"


def prepare_exp(cfg):
    exp_root = 'GRPO_exp'
    exp_id = len(glob(f'{exp_root}/{cfg.exp}-*'))
    if cfg.mode == 'resume':
        exp_id -= 1

    cfg.exp_name = (
        f'{cfg.exp}-{exp_id:03d}-{cfg.model_size}-{cfg.alpha}-'
        f'{cfg.biase_fn}-{cfg.device}-{cfg.add_info}'
    )
    cfg.exp_dir = f'{exp_root}/{cfg.exp_name}'
    cfg.log_path = f'{cfg.exp_dir}/train.log'
    cfg.best_small_ckpt_path = f'{cfg.exp_dir}/best_small.ckpt'
    cfg.best_ckpt_path = f'{cfg.exp_dir}/best.ckpt'
    cfg.last_ckpt_path = f'{cfg.exp_dir}/last.ckpt'

    os.makedirs(cfg.exp_dir, exist_ok=True)
    setup_logger_dist(cfg.log_path, 0, name=cfg.exp_name)
    backup_project(cfg.exp_dir, folders_to_save=['backbone', 'scanobjectnn_GRPO'])


# -----------------------------------------------------------------------------
# Old-policy model utilities.
# EMA is a training strategy, so it is kept in this trainer rather than inside
# the GRPO wrapper.
# -----------------------------------------------------------------------------

def freeze_old_model(wrapper_model):
    if not hasattr(wrapper_model, "old_model"):
        return
    wrapper_model.old_model.eval()
    for p in wrapper_model.old_model.parameters():
        p.requires_grad_(False)


@torch.no_grad()
def update_old_model_ema(wrapper_model, momentum=0.99, buffer_update="copy"):
    """EMA update for GRPO old policy.

    wrapper_model is expected to contain:
        wrapper_model.model     : current trainable policy
        wrapper_model.old_model : frozen old policy
    """
    if not hasattr(wrapper_model, "old_model") or not hasattr(wrapper_model, "model"):
        return

    old_model = wrapper_model.old_model
    cur_model = wrapper_model.model
    old_model.eval()

    for old_param, param in zip(old_model.parameters(), cur_model.parameters()):
        old_param.data.mul_(momentum).add_(param.data, alpha=1.0 - momentum)

    for old_buffer, buffer in zip(old_model.buffers(), cur_model.buffers()):
        if old_buffer.dtype.is_floating_point and buffer.dtype.is_floating_point:
            if buffer_update == "ema":
                old_buffer.data.mul_(momentum).add_(buffer.data, alpha=1.0 - momentum)
            elif buffer_update == "copy":
                old_buffer.data.copy_(buffer.data)
            elif buffer_update == "none":
                pass
            else:
                raise ValueError(f"Unknown old_model_buffer_update: {buffer_update}")
        else:
            old_buffer.data.copy_(buffer.data)


@torch.no_grad()
def update_old_model_epoch(wrapper_model):
    if hasattr(wrapper_model, "sync_old_model"):
        wrapper_model.sync_old_model()
    freeze_old_model(wrapper_model)


def maybe_update_old_model_after_step(cfg, model):
    method = getattr(cfg, "old_model_update", "ema")
    if method == "ema":
        update_old_model_ema(
            model,
            momentum=getattr(cfg, "old_model_ema_momentum", 0.99),
            buffer_update=getattr(cfg, "old_model_buffer_update", "copy"),
        )
    elif method in ["epoch", "none"]:
        return
    else:
        raise ValueError(f"Unsupported old_model_update: {method}")


def train(cfg, model, train_loader, optimizer, scheduler, scaler, epoch, scheduler_steps):
    model.train()
    if hasattr(model, "old_model"):
        model.old_model.eval()

    pbar = tqdm(enumerate(train_loader), total=len(train_loader), desc='Train')
    m = Metric2(cfg.num_classes)
    loss_meter = AverageMeter()
    diff_meter = AverageMeter()
    skipped_steps = 0

    for idx, cam_points in pbar:
        if scheduler is not None:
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
                label_smoothing=cfg.ls,
            )

        if not torch.isfinite(loss):
            skipped_steps += 1
            optimizer.zero_grad(set_to_none=True)
            continue

        if cfg.use_amp:
            scaler.scale(loss).backward()

            if getattr(cfg, "grad_clip", 0.0) > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad],
                    cfg.grad_clip,
                )

            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()

            if getattr(cfg, "grad_clip", 0.0) > 0:
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad],
                    cfg.grad_clip,
                )

            optimizer.step()

        # EMA old policy should be updated after the final parameter update.
        # maybe_update_old_model_after_step(cfg, model)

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


@torch.no_grad()
def validate(cfg, model, val_loader, epoch):
    model.eval()
    pbar = tqdm(enumerate(val_loader), total=len(val_loader), desc='Val')
    m = Metric2(cfg.num_classes)
    loss_meter = AverageMeter()

    for idx, cam_points in pbar:
        cam_points.to_cuda(non_blocking=True)
        target = cam_points.y

        with autocast(enabled=cfg.use_amp):
            pred = model(cam_points)
            loss = F.cross_entropy(
                pred,
                target,
                label_smoothing=cfg.ls,
                ignore_index=cfg.ignore_index,
            )

        m.update(pred, target)
        loss_meter.update(loss.detach())
        pbar.set_description(
            f"Val Epoch [{epoch}/{cfg.epochs}] "
            f"Loss {loss_meter.avg:.4f} "
            f"mACC {m.calc_macc():.4f}"
        )

    acc, macc, miou, iou = m.calc()
    return loss_meter.avg, miou, macc, iou, acc


def build_loaders(cfg):
    persistent_workers = cfg.num_workers > 0

    train_loader = DataLoader(
        ScanObjectNN(
            dataset_dir=cfg.dataset,
            train=True,
            warmup=False,
            num_points=cfg.model_cfg.train_cfg.num_points,
            k=cfg.model_cfg.train_cfg.k,
            n_samples=cfg.model_cfg.train_cfg.n_samples,
            alpha=cfg.model_cfg.train_cfg.alpha,
            batch_size=cfg.batch_size,
            cam_opts=cfg.model_cfg.train_cfg.cam_opts,
            train_transform=getattr(cfg.model_cfg.train_cfg, 'train_transform', None),
        ),
        batch_size=cfg.batch_size,
        collate_fn=scanobjectnn_collate_fn,
        shuffle=True,
        pin_memory=True,
        persistent_workers=persistent_workers,
        drop_last=True,
        num_workers=cfg.num_workers,
    )

    val_loader = DataLoader(
        ScanObjectNN(
            dataset_dir=cfg.dataset,
            train=False,
            warmup=False,
            num_points=cfg.model_cfg.train_cfg.num_points,
            k=cfg.model_cfg.train_cfg.k,
            n_samples=cfg.model_cfg.train_cfg.n_samples,
            alpha=cfg.model_cfg.train_cfg.alpha,
            batch_size=cfg.batch_size,
            cam_opts=cfg.model_cfg.train_cfg.cam_opts,
            train_transform=getattr(cfg.model_cfg.train_cfg, 'train_transform', None),
        ),
        batch_size=cfg.batch_size,
        collate_fn=scanobjectnn_collate_fn,
        shuffle=False,
        pin_memory=True,
        persistent_workers=persistent_workers,
        drop_last=True,
        num_workers=cfg.num_workers,
    )

    return train_loader, val_loader


def main(cfg):
    torch.cuda.set_device(cfg.device)
    set_random_seed(cfg.seed)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.enabled = True

    logging.info(f'Config:\n{cfg.__str__()}')

    train_loader, val_loader = build_loaders(cfg)

    backbone = PointMC(
        **cfg.model_cfg.backbone_cfg,
        task_type='cls',
        batch_size=cfg.batch_size,
        alpha=cfg.alpha,
        biase_fn=cfg.biase_fn,
    ).to('cuda')

    base_model = ClsHead_GRPO(
        backbone=backbone,
        num_classes=cfg.model_cfg.num_classes,
        bn_momentum=cfg.model_cfg.bn_momentum,
        cls_type=cfg.cls_type,
        ce=cfg.ce,
    ).to('cuda')

    if cfg.ckpt == "":
        raise ValueError("Checkpoint path is empty.")

    model_dict = load_state(base_model, cfg.ckpt)
    best_epoch = model_dict.get("best_epoch", 0)
    best_accs = model_dict.get("best_accs", 0.0)
    best_macc = model_dict.get("best_macc", 0.0)

    model = GRPOModel(base_model, cfg).to("cuda")
    freeze_old_model(model)

    model_size, trainable_model_size = cal_model_params(model)
    logging.info('Number of params: %.4f M' % (model_size / 1e6))
    logging.info('Number of trainable params: %.4f M' % (trainable_model_size / 1e6))

    # Initial old-policy synchronization. After this, EMA is preferred.
    if hasattr(model, "sync_old_model"):
        model.sync_old_model()
    freeze_old_model(model)

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=cfg.lr,
        weight_decay=cfg.decay,
    )
    scaler = GradScaler(enabled=cfg.use_amp)

    start_epoch = 1
    logging.info(
        f"Finetune model from {cfg.ckpt}, best_accs={best_accs:.4f}, "
        f"best_macc={best_macc:.4f}, best_epoch={best_epoch}, start_epoch={start_epoch}"
    )

    steps_per_epoch = len(train_loader)
    scheduler_steps = steps_per_epoch * (start_epoch - 1)
    scheduler = CosineLRScheduler(
        optimizer,
        t_initial=cfg.epochs * steps_per_epoch,
        lr_min=cfg.lr / 100,
        cycle_decay=cfg.lr_decay,
    )

    val_macc, val_accs = 0.0, 0.0
    macc_when_best = 0.0
    acc_when_best = 0.0
    writer = SummaryWriter(log_dir=cfg.exp_dir)
    timer = Timer(dec=1)
    timer_meter = AverageMeter()

    for epoch in range(start_epoch, cfg.epochs + 1):
        timer.record(f'E{epoch}_start')

        # Baseline old policy update mode, kept for ablation.
        # For EMA mode, do not hard-sync at the beginning of every epoch.
        if getattr(cfg, "old_model_update", "ema") == "epoch":
            update_old_model_epoch(model)

        train_loss, train_diff, _, train_macc, _, train_accs, scheduler_steps = train(
            cfg, model, train_loader, optimizer, scheduler, scaler, epoch, scheduler_steps,
        )

        lr = optimizer.param_groups[0]['lr']
        time_cost = timer.record(f'E{epoch}_end')
        timer_meter.update(time_cost)
        logging.info(
            f'@E{epoch} train:    '
            + f'macc={train_macc:.4f} oa={train_accs:.4f} loss={train_loss:.4f} '
            + f'diff={train_diff:.4f} lr={lr:.6f}'
        )

        is_best = False
        val_loss = 0.0
        if epoch % cfg.val_freq == 0 or epoch >= cfg.epochs:
            val_loss, _, val_macc, _, val_accs = validate(cfg, model, val_loader, epoch)

            logging.info(
                f'@E{epoch} val:      '
                + f'macc={val_macc:.4f} oa={val_accs:.4f} loss={val_loss:.4f}'
            )

            if cfg.best_metric == "macc":
                cur_metric = val_macc
                best_metric = best_macc
                metric_name = "macc"
            else:
                cur_metric = val_accs
                best_metric = best_accs
                metric_name = "oa"

            if cur_metric > best_metric:
                logging.info(f'@E{epoch} new best: {metric_name} {best_metric:.4f} => {cur_metric:.4f}')
                is_best = True
                best_accs = val_accs
                best_macc = val_macc
                macc_when_best = val_macc
                acc_when_best = val_accs
            else:
                logging.info(
                    f'@E{epoch} cur best: oa={best_accs:.4f}, macc={best_macc:.4f}'
                )

        if is_best:
            train_info = {
                'macc': train_macc,
                'oa': train_accs,
                'loss': train_loss,
                'diff': train_diff,
                'lr': f"{lr:.6f}",
                'time_cost': f"{time_cost:.2f}s",
                'time_cost_avg': f"{timer_meter.avg:.2f}s",
            }
            val_info = {
                'macc': val_macc,
                'oa': val_accs,
                'loss': val_loss,
            }
            logging.info(
                f'@E{epoch} summary:'
                + f'\ntrain: \n{format_dict(train_info)}'
                + f'\nval: \n{format_dict(val_info)}'
            )
            best_epoch = epoch
            save_state(cfg.best_small_ckpt_path, model=model)
            save_state(
                cfg.best_ckpt_path,
                model=model,
                optimizer=optimizer,
                scaler=scaler,
                best_epoch=best_epoch,
                last_epoch=epoch,
                best_accs=best_accs,
                best_macc=best_macc,
            )

        save_state(
            cfg.last_ckpt_path,
            model=model,
            optimizer=optimizer,
            scaler=scaler,
            best_epoch=best_epoch,
            last_epoch=epoch,
            best_accs=best_accs,
            best_macc=best_macc,
        )

        if writer is not None and (epoch % cfg.val_freq == 0 or epoch >= cfg.epochs):
            writer.add_scalar('best_accs', best_accs, epoch)
            writer.add_scalar('best_macc', best_macc, epoch)
            writer.add_scalar('val_accs', val_accs, epoch)
            writer.add_scalar('val_macc', val_macc, epoch)
            writer.add_scalar('macc_when_best', macc_when_best, epoch)
            writer.add_scalar('acc_when_best', acc_when_best, epoch)
            writer.add_scalar('val_loss', val_loss, epoch)
            writer.add_scalar('train_loss', train_loss, epoch)
            writer.add_scalar('train_diff', train_diff, epoch)
            writer.add_scalar('train_accs', train_accs, epoch)
            writer.add_scalar('train_macc', train_macc, epoch)
            writer.add_scalar('lr', lr, epoch)
            writer.add_scalar('time_cost_avg', timer_meter.avg, epoch)
            writer.add_scalar('time_cost', time_cost, epoch)

    if writer is not None:
        writer.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser('scanobjectnn training')

    # for prepare
    parser.add_argument('--exp', type=str, required=False, default='scanobjectnn')
    parser.add_argument('--mode', type=str, required=False, default='finetune', choices=['train', 'finetune', 'resume'])
    parser.add_argument('--ckpt', type=str, required=False, default='/home/xxyu/project/PointMC6/exp/scanobjectnn-018-l-0.05-origin-5-GRPO_ckpt/best_8990.ckpt')
    parser.add_argument('--seed', type=int, required=False, default=np.random.randint(1, 10000))
    parser.add_argument('--model_size', type=str, required=False, default='l', choices=['l'])

    # for dataset
    parser.add_argument('--dataset', type=str, required=False, default='/mnt/data/1/xxyu/pointcloud/ScanObjectNN/h5_files')
    parser.add_argument('--batch_size', type=int, required=False, default=32)
    parser.add_argument('--num_workers', type=int, required=False, default=16)

    # for train
    parser.add_argument('--epochs', type=int, required=False, default=400)
    parser.add_argument('--warmup_epochs', type=int, required=False, default=30)
    parser.add_argument('--lr', type=float, required=False, default=5e-4)
    parser.add_argument('--lr_decay', type=float, required=False, default=1.0)
    parser.add_argument('--decay', type=float, required=False, default=0.05)
    parser.add_argument('--ls', type=float, required=False, default=0.2)
    parser.add_argument('--no_amp', action='store_true')
    parser.add_argument('--grad_clip', type=float, default=1.0)

    # for validate
    parser.add_argument('--val_freq', type=int, required=False, default=1)
    parser.add_argument('--best_metric', type=str, default='oa', choices=['oa', 'macc'])

    # for model
    parser.add_argument('--use_cp', action='store_true')
    parser.add_argument('--add_info', type=str, required=True, default='test')
    parser.add_argument('--device', type=int, required=False, default=0)
    parser.add_argument('--alpha', type=float, required=False, default=0.05)
    parser.add_argument('--biase_fn', type=str, required=False, default='origin')
    parser.add_argument('--cls_type', type=str, required=False, default='mean_max')
    parser.add_argument('--ce', action='store_true')

    # GRPO old policy update
    parser.add_argument('--old_model_update', type=str, default='epoch', choices=['ema', 'epoch', 'none'])
    parser.add_argument('--old_model_ema_momentum', type=float, default=0.99)
    parser.add_argument('--old_model_buffer_update', type=str, default='copy', choices=['copy', 'ema', 'none'])

    # dynamic reward re-weighting, opt-in
    parser.add_argument('--use_dynamic_reward_weight', action='store_true')
    parser.add_argument('--reward_weight_decay', type=float, default=0.99)
    parser.add_argument('--reward_margin_threshold', type=float, default=0.05)
    parser.add_argument('--reward_uncertain_weight', type=float, default=1.0)
    parser.add_argument('--reward_weight_alpha', type=float, default=0.5)
    parser.add_argument('--reward_weight_min', type=float, default=0.75)
    parser.add_argument('--reward_weight_max', type=float, default=1.5)
    parser.add_argument('--confusion_gamma', type=float, default=0.0)
    parser.add_argument('--weight_clustering', action='store_true')
    parser.add_argument('--reward_correct_bonus', type=float, default=15.0)
    parser.add_argument('--reward_warmup_steps', type=int, default=200)

    # classification GRPO reward
    parser.add_argument('--reward_mode', type=str, default='base', choices=['base', 'r3'])
    parser.add_argument('--grpo_weight', type=float, default=0.01)
    parser.add_argument('--epsilon', type=float, default=0.2)
    parser.add_argument('--grpo_hard_lambda', type=float, default=0.5)
    parser.add_argument('--grpo_hard_gamma', type=float, default=1.0)
    parser.add_argument('--grpo_wrong_lambda', type=float, default=1.0)
    parser.add_argument('--grpo_margin_lambda', type=float, default=0.5)
    parser.add_argument('--grpo_margin_threshold', type=float, default=0.2)
    parser.add_argument('--grpo_expectation', type=str, default='old_prob', choices=['old_prob', 'uniform'])

    # static class-frequency prior, dataset-specific and opt-in
    parser.add_argument('--use_class_prior', action='store_true')
    parser.add_argument('--class_counts', type=str, default=SCANOBJECTNN_TRAIN_COUNTS)
    parser.add_argument('--prior_rho', type=float, default=0.5)
    parser.add_argument('--prior_min_weight', type=float, default=0.75)
    parser.add_argument('--prior_max_weight', type=float, default=1.5)
    parser.add_argument('--no_prior_normalize', action='store_true')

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

    # Make this compatible with the GRPOModel implementation that expects
    # args.prior_normalize.
    cfg.prior_normalize = not cfg.no_prior_normalize

    # ScanObjectNN
    cfg.num_classes = 15
    cfg.ignore_index = -100

    prepare_exp(cfg)
    main(cfg)
