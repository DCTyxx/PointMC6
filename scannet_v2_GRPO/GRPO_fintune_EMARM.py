# 用来写 GRPO finetune 的训练代码
# 修改重点：
# 1) old_model 不再每个 epoch 强制 sync。
# 2) old_model 在训练过程中采用 EMA 更新。
# 3) best_model 只负责保存验证集最优 checkpoint，不参与 old_model 更新。
# 4) old_model 参数显式冻结，避免被 optimizer 更新。

import __init__

import argparse
import logging
import os
from glob import glob

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from timm.scheduler.cosine_lr import CosineLRScheduler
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


# -----------------------------------------------------------------------------
# Experiment preparation
# -----------------------------------------------------------------------------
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


# -----------------------------------------------------------------------------
# old_model utilities
# -----------------------------------------------------------------------------
def freeze_old_model(model: nn.Module) -> None:
    """Freeze model.old_model so it is used only as the old policy / teacher."""
    if not hasattr(model, "old_model") or model.old_model is None:
        return

    model.old_model.eval()
    for param in model.old_model.parameters():
        param.requires_grad_(False)


def find_ema_source_model(model: nn.Module) -> nn.Module:
    """
    Find the online model whose parameters should be used to update old_model.

    GRPOModel is a wrapper around the real segmentation model and usually contains
    something like model.model / model.base_model / model.policy_model and
    model.old_model. Since the exact attribute name depends on your implementation,
    this function tries several common names and then falls back to direct children.
    """
    if not hasattr(model, "old_model") or model.old_model is None:
        raise AttributeError("The model does not contain old_model, so EMA cannot be applied.")

    old_model = model.old_model
    old_keys = set(old_model.state_dict().keys())

    candidate_names = [
        "model",
        "base_model",
        "policy_model",
        "student_model",
        "online_model",
        "net",
        "module",
    ]

    for name in candidate_names:
        candidate = getattr(model, name, None)
        if isinstance(candidate, nn.Module) and candidate is not old_model:
            candidate_keys = set(candidate.state_dict().keys())
            if len(old_keys & candidate_keys) > 0:
                return candidate

    best_child = None
    best_common = 0
    for child_name, child in model.named_children():
        if child_name == "old_model" or child is old_model:
            continue
        child_keys = set(child.state_dict().keys())
        common = len(old_keys & child_keys)
        if common > best_common:
            best_common = common
            best_child = child

    if best_child is not None and best_common > 0:
        return best_child

    raise RuntimeError(
        "Cannot find the online model corresponding to old_model. "
        "Please check the GRPOModel attribute name, e.g., self.model or self.base_model."
    )


@torch.no_grad()
def sync_old_model_once(model: nn.Module) -> None:
    """
    Hard-copy current online model into old_model once.

    This is only used at initialization or when old_model_update == 'epoch'.
    It is not called before every epoch when EMA is used.
    """
    if not hasattr(model, "old_model") or model.old_model is None:
        return

    if hasattr(model, "sync_old_model"):
        model.sync_old_model()
    else:
        source_model = find_ema_source_model(model)
        model.old_model.load_state_dict(source_model.state_dict(), strict=True)

    freeze_old_model(model)


@torch.no_grad()
def update_old_model_ema(
    model: nn.Module,
    momentum: float = 0.99,
    buffer_update: str = "copy",
) -> None:
    """
    EMA update for model.old_model.

    old_param <- momentum * old_param + (1 - momentum) * online_param

    Args:
        model: GRPOModel wrapper that contains old_model and an online model.
        momentum: EMA momentum. 0.99 or 0.995 is usually stable for point clouds.
        buffer_update: how to update non-parameter buffers such as BN statistics.
            - 'copy': directly copy online buffers to old_model.
            - 'ema': EMA update floating-point buffers.
    """
    if not hasattr(model, "old_model") or model.old_model is None:
        return

    if not (0.0 <= momentum < 1.0):
        raise ValueError(f"EMA momentum should be in [0, 1), but got {momentum}.")
    if buffer_update not in ["copy", "ema"]:
        raise ValueError(f"buffer_update should be 'copy' or 'ema', but got {buffer_update}.")

    old_model = model.old_model
    source_model = find_ema_source_model(model)

    old_model.eval()

    old_params = dict(old_model.named_parameters())
    source_params = dict(source_model.named_parameters())

    missing_params = [name for name in old_params.keys() if name not in source_params]
    if len(missing_params) > 0:
        raise RuntimeError(
            "EMA update failed because old_model and online model parameters do not match. "
            f"Example missing parameter: {missing_params[0]}"
        )

    for name, old_param in old_params.items():
        source_param = source_params[name]
        old_param.data.mul_(momentum).add_(source_param.data, alpha=1.0 - momentum)

    old_buffers = dict(old_model.named_buffers())
    source_buffers = dict(source_model.named_buffers())

    for name, old_buffer in old_buffers.items():
        if name not in source_buffers:
            continue
        source_buffer = source_buffers[name]

        if buffer_update == "ema" and torch.is_floating_point(old_buffer):
            old_buffer.data.mul_(momentum).add_(source_buffer.data, alpha=1.0 - momentum)
        else:
            old_buffer.data.copy_(source_buffer.data)

    freeze_old_model(model)


def update_old_policy_after_step(cfg, model: nn.Module) -> None:
    """Update old_model according to cfg.old_model_update after optimizer.step()."""
    update_type = getattr(cfg, "old_model_update", "ema")

    if update_type == "ema":
        update_old_model_ema(
            model,
            momentum=getattr(cfg, "old_model_ema_momentum", 0.99),
            buffer_update=getattr(cfg, "old_model_buffer_update", "copy"),
        )
    elif update_type in ["epoch", "none"]:
        # epoch-copy is handled outside the inner iteration.
        # none means old_model is fixed after initialization.
        return
    else:
        raise ValueError(f"Unknown old_model_update type: {update_type}")


# -----------------------------------------------------------------------------
# Train / validation
# -----------------------------------------------------------------------------
def train(cfg, model, train_loader, optimizer, scheduler, scaler, epoch, scheduler_steps):
    model.train()
    freeze_old_model(model)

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
        if len(target.shape) == 2:
            target = target.squeeze()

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
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad],
                    cfg.grad_clip,
                )

            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()

            if getattr(cfg, "grad_clip", 0) > 0:
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad],
                    cfg.grad_clip,
                )

            optimizer.step()

        # EMA should be applied after the online model has been updated.
        update_old_policy_after_step(cfg, model)

        with torch.no_grad():
            mask = target != cfg.ignore_index
            if mask.any():
                m.update(pred[mask].detach(), target[mask])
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
    freeze_old_model(model)

    pbar = tqdm(enumerate(val_loader), total=len(val_loader), desc='Val')
    m = Metric2(cfg.num_classes)
    loss_meter = AverageMeter()

    for idx, cam_points in pbar:
        cam_points.to_cuda(non_blocking=True)
        target = cam_points.y

        if len(target.shape) == 2:
            target = target.squeeze()

        mask = target != cfg.ignore_index

        with autocast(enabled=cfg.use_amp):
            pred = model(cam_points)
            loss = F.cross_entropy(
                pred,
                target,
                label_smoothing=cfg.ls,
                ignore_index=cfg.ignore_index,
            )

        if mask.any():
            m.update(pred[mask], target[mask])
        loss_meter.update(loss.detach())

        pbar.set_description(
            f"Val Epoch [{epoch}/{cfg.epochs}] "
            f"Loss {loss_meter.avg:.4f} "
            f"mACC {m.calc_macc():.4f}"
        )

    acc, macc, miou, iou = m.calc()
    return loss_meter.avg, miou, macc, iou, acc


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------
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
            cam_opts=cfg.model_cfg.train_cfg.cam_opts,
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
    best_epoch = model_dict.get("best_epoch", 0)
    best_miou = model_dict.get("best_miou", 0.0)

    # GRPO wrapper contains the online model and old_model.
    model = GRPOModel(base_model, cfg).to("cuda")

    # Initialize old_model once from the current online model.
    # After this, old_model is updated by EMA during training.
    sync_old_model_once(model)
    freeze_old_model(model)

    logging.info(
        f"old_model initialized. update={cfg.old_model_update}, "
        f"ema_momentum={cfg.old_model_ema_momentum}, "
        f"buffer_update={cfg.old_model_buffer_update}"
    )

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=cfg.lr,
        weight_decay=cfg.decay,
    )
    scaler = GradScaler(enabled=cfg.use_amp)

    start_epoch = 1
    logging.info(
        f"Finetune model from {cfg.ckpt}, best_miou={best_miou:.4f}, "
        f"best_epoch={best_epoch}, start_epoch={start_epoch}"
    )

    steps_per_epoch = len(train_loader)
    scheduler_steps = steps_per_epoch * (start_epoch - 1)
    scheduler = CosineLRScheduler(
        optimizer,
        t_initial=cfg.epochs * steps_per_epoch,
        lr_min=cfg.lr / 100,
        cycle_decay=cfg.lr_decay,
    )

    val_loss = 0.0
    val_miou, val_macc, val_ious, val_accs = 0.0, 0.0, [], 0.0
    macc_when_best = 0.0
    writer = SummaryWriter(log_dir=cfg.exp_dir)
    timer = Timer(dec=1)
    timer_meter = AverageMeter()

    for epoch in range(start_epoch, cfg.epochs + 1):
        timer.record(f'E{epoch}_start')

        # Baseline option: hard-copy old_model once per epoch.
        # For the recommended EMA strategy, do NOT call sync here.
        if cfg.old_model_update == "epoch" and epoch > start_epoch:
            sync_old_model_once(model)
            logging.info(f"@E{epoch} old_model hard-synced from current model.")

        train_loss, train_diff, train_miou, train_macc, train_ious, train_accs, scheduler_steps = train(
            cfg,
            model,
            train_loader,
            optimizer,
            scheduler,
            scaler,
            epoch,
            scheduler_steps,
        )

        lr = optimizer.param_groups[0]['lr']
        time_cost = timer.record(f'E{epoch}_end')
        timer_meter.update(time_cost)

        logging.info(
            f'@E{epoch} train:    '
            + f'miou_gt={train_miou:.4f} miou_union={train_miou.miou_union:.4f} macc={train_macc:.4f} oa={train_accs:.4f} '
            + f'loss={train_loss:.4f} diff={train_diff:.4f} lr={lr:.6f}'
        )

        is_best = False
        if epoch % cfg.val_freq == 0 or epoch >= cfg.epochs:
            val_loss, val_miou, val_macc, val_ious, val_accs = validate(
                cfg,
                model,
                val_loader,
                epoch,
            )

            logging.info(
                f'@E{epoch} val:      '
                + f'miou_gt={val_miou:.4f} miou_union={val_miou.miou_union:.4f} macc={val_macc:.4f} oa={val_accs:.4f} loss={val_loss:.4f}'
            )

            if val_miou > best_miou:
                logging.info(f'@E{epoch} new best: miou_gt {best_miou:.4f} => {val_miou:.4f} miou_union={val_miou.miou_union:.4f}')
                is_best = True
                best_miou = val_miou
                macc_when_best = val_macc
            else:
                logging.info(f'@E{epoch} cur best: miou_gt {best_miou:.4f}')

        # best_model is only a checkpoint. It is not used to overwrite old_model.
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
            logging.info(
                f'@E{epoch} summary:'
                + f'\ntrain: \n{format_dict(train_info)}'
                + f'\nval: \n{format_dict(val_info)}'
                + f'\nious: \n{format_list(ScanNetV2.get_classes(), val_ious)}'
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
                best_miou=best_miou,
            )

        save_state(
            cfg.last_ckpt_path,
            model=model,
            optimizer=optimizer,
            scaler=scaler,
            best_epoch=best_epoch,
            last_epoch=epoch,
            best_miou=best_miou,
        )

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

    if writer is not None:
        writer.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser('scannetv2 training')

    # for prepare
    parser.add_argument('--exp', type=str, required=False, default='scannetv2')
    parser.add_argument(
        '--mode',
        type=str,
        required=False,
        default='finetune',
        choices=['train', 'finetune', 'resume', 'load_test'],
    )
    parser.add_argument(
        '--ckpt',
        type=str,
        required=False,
        default='exp/scannetv2-000-l-pointmc-GRPO-ckpt/best_7661.ckpt',
    )
    # TODO: 这个 seed 应该与保存模型的 seed 相同
    parser.add_argument('--seed', type=int, required=False, default=np.random.randint(1, 10000))
    parser.add_argument('--model_size', type=str, required=False, default='l', choices=['l'])

    # for dataset
    parser.add_argument('--dataset', type=str, required=False, default='data/scannetv2')
    parser.add_argument('--train_loop', type=int, required=False, default=10)
    parser.add_argument('--val_loop', type=int, required=False, default=1)
    parser.add_argument('--batch_size', type=int, required=False, default=4)
    parser.add_argument('--num_workers', type=int, required=False, default=16)

    # for train
    parser.add_argument('--epochs', type=int, required=False, default=150)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--lr_decay', type=float, required=False, default=1.0)
    parser.add_argument('--decay', type=float, required=False, default=0.001)
    parser.add_argument('--ls', type=float, required=False, default=0.0)
    parser.add_argument('--no_amp', action='store_true')

    # old_model update strategy
    parser.add_argument(
        '--old_model_update',
        type=str,
        default='ema',
        choices=['ema', 'epoch', 'none'],
        help="How to update old_model: 'ema' is recommended; 'epoch' is hard-copy baseline; 'none' fixes old_model.",
    )
    parser.add_argument(
        '--old_model_ema_momentum',
        type=float,
        default=0.99,
        help='EMA momentum for old_model update. Recommended: 0.99 or 0.995.',
    )
    parser.add_argument(
        '--old_model_buffer_update',
        type=str,
        default='copy',
        choices=['copy', 'ema'],
        help="How to update BN/statistical buffers in old_model. 'copy' is usually more stable.",
    )

    # for validate
    parser.add_argument('--val_freq', type=int, required=False, default=1)

    # for model
    parser.add_argument('--use_cp', action='store_true')
    parser.add_argument('--add_info', type=str, required=False, default='')
    parser.add_argument('--device', type=int, required=False, default=4)
    parser.add_argument('--alpha', type=float, required=False, default=1.0)
    parser.add_argument('--epsilon', type=float, default=0.2)
    parser.add_argument('--grpo_weight', type=float, default=1.0)
    parser.add_argument('--expert_tau', type=float, default=1.0)
    parser.add_argument('--expert_iou_weight', type=float, default=0.5)
    parser.add_argument('--grad_clip', type=float, default=1.0)
    parser.add_argument('--lovasz_weight', type=float, required=False, default=0.5)
    parser.add_argument('--ce', action='store_true')

    # dynamic reward re-weighting: confusion + low-margin correct
    parser.add_argument('--use_dynamic_reward_weight', action='store_true')
    parser.add_argument('--reward_weight_decay', type=float, default=0.4)
    parser.add_argument('--reward_margin_threshold', type=float, default=0.05)
    parser.add_argument('--reward_uncertain_weight', type=float, default=1.0)
    parser.add_argument('--reward_weight_alpha', type=float, default=1.0)
    parser.add_argument('--reward_weight_min', type=float, default=0.5)
    parser.add_argument('--reward_weight_max', type=float, default=2.0)
    parser.add_argument('--confusion_gamma', type=float, default=1.0)
    parser.add_argument('--weight_clustering', action='store_true')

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

    # ScanNetV2
    cfg.num_classes = 20
    cfg.ignore_index = 20

    if cfg.mode != 'load_test':
        prepare_exp(cfg)

    main(cfg)
