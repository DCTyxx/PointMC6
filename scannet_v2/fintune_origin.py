# 主要用于加载预训练模型并进行微调，参考s3dis模型

import __init__

import argparse
import logging
import time
import os
import contextlib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from timm.scheduler.cosine_lr import CosineLRScheduler
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from glob import glob

from backbone.campoint.model import SegSemHead, PointMC

from scannet_v2.configs import model_configs
from scannet_v2.dataset import ScanNetV2, scannetv2_collate_fn

from utils.config import EasyConfig
from utils.logger import setup_logger_dist, format_dict
from utils.metrics import Timer, Metric2, AverageMeter
from utils.misc import set_random_seed, save_state, cal_model_params, resume_state, load_state

from backbone.campoint.modules import GPM_Dist, GlobalPerceptionModule 


def prepare_exp(cfg):
    exp_root = 'exp'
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
    setup_logger_dist(cfg.log_path, 0, name=cfg.exp_name) # 仅在主进程中记录日志


@contextlib.contextmanager
def no_grad_eval(module: nn.Module):
    was_train = module.training
    module.eval()
    with torch.no_grad():
        yield
    if was_train:
        module.train()


class StudentLayerTap:
    """抓每一层 GPM_Dist 的 (输入三元组, 输出) —— 输入就是 forward 的 (f, cvf, offset)"""
    def __init__(self, gpm_dist: nn.Module):
        self.inp = None
        self.out = None
        self.h_pre  = gpm_dist.register_forward_pre_hook(self._pre)
        self.h_post = gpm_dist.register_forward_hook(self._post)
    def _pre(self, m, inp):
        # inp: (f, cvf, offset)
        self.inp = tuple(x.detach() for x in inp)
    def _post(self, m, inp, out):
        self.out = (out[0] if isinstance(out, (tuple, list)) else out).detach()
    def pop(self):
        x, y = self.inp, self.out
        self.inp, self.out = None, None
        return x, y
    def remove(self):
        self.h_pre.remove(); self.h_post.remove()

def find_layer_pairs(root: nn.Module):
    """
    遍历网络，找到每个 block 里的 (student=GPM_Dist, teacher=GlobalPerceptionModule_gated_daltanet) 成对模块。
    返回 [(student_module, teacher_module), ...]
    """
    pairs = []
    for module in root.modules():
        if hasattr(module, "global_module_dist") and hasattr(module, "global_module"):
            s = getattr(module, "global_module_dist")
            t = getattr(module, "global_module")
            if isinstance(s, GPM_Dist) and isinstance(t, GlobalPerceptionModule):
                pairs.append((s, t))
    return pairs

@torch.no_grad()
def ema_update_block_(teacher_block, student_block, decay=0.999, strict_shape=True):
    """
    仅对浮点 dtype 的参数/缓冲做 EMA；
    整型/布尔/复杂 dtype 的 buffer 直接 copy（如 BN.num_batches_tracked）。
    """
    # ---- parameters ----
    for p_t, p_s in zip(teacher_block.parameters(), student_block.parameters()):
        if p_t is None or p_s is None:
            continue
        if strict_shape and p_t.shape != p_s.shape:
            # 形状不一致就跳过，避免意外
            continue
        if p_t.data.dtype.is_floating_point:
            p_t.data.mul_(decay).add_(p_s.data.to(p_t.dtype), alpha=1.0 - decay)
        else:
            # 极少见：若出现非浮点参数，直接对齐为 student
            p_t.data.copy_(p_s.data)

    # ---- buffers (e.g., BN running_mean/running_var: float; num_batches_tracked: long) ----
    for b_t, b_s in zip(teacher_block.buffers(), student_block.buffers()):
        if b_t is None or b_s is None:
            continue
        if strict_shape and b_t.shape != b_s.shape:
            continue
        dt = b_t.dtype
        if dt.is_floating_point:
            b_t.mul_(decay).add_(b_s.to(dt), alpha=1.0 - decay)
        else:
            # Long/Bool/Int 等直接复制（或改为“跳过”也行）
            b_t.copy_(b_s)


def warmup(cfg, model: nn.Module, warmup_loader):
    if cfg.mode != 'train':
        logging.warning(f'only warmup when train model: {cfg.mode} != "train"')
        return
    model.train()
    pbar = tqdm(enumerate(warmup_loader), total=warmup_loader.__len__(), desc='Warmup')
    for idx, cam_points in pbar:
        cam_points.to_cuda(non_blocking=True)
        target = cam_points.y
        with autocast(enabled=cfg.use_amp):
            pred, diff = model(cam_points)
            loss = F.cross_entropy(pred, target, ignore_index=cfg.ignore_index) + diff
        loss.backward()


# 训练代码
def train(cfg, model, train_loader, optimizer, scheduler, scaler, epoch, scheduler_steps):
    model.train()
    pbar = tqdm(enumerate(train_loader), total=train_loader.__len__(), desc='Train')
    metric = Metric2(num_classes=20, device='cuda', ignore_index=-1)
    loss_meter = AverageMeter()
    diff_meter = AverageMeter()
    steps_per_epoch = len(train_loader)
    
    # 每个epoch预先找一次所有student-teacher层对
    layer_pairs = find_layer_pairs(model)

    for idx, cam_points in pbar:
        lam = scheduler_steps / (epoch * steps_per_epoch)
        lam = 3e-3 ** lam * 0.25
        scheduler.step(scheduler_steps)
        scheduler_steps += 1
        cam_points.to_cuda(non_blocking=True)
        target = cam_points.y

        if len(target.shape)==2:
            target = target.squeeze()

        # 为所有的student层安装hook
        taps = [StudentLayerTap(s) for (s, _) in layer_pairs]

        with autocast(enabled=cfg.use_amp):
            pred, diff = model(cam_points) # 只前向一次（student 路径）
            # 收集student各层的 (f, cvf, offset) 及 s_out
            student_ios = [tap.pop() for tap in taps]
        
        for tap in taps:
            tap.remove()

        # 过滤：有些层在本次前向未被触发（inp/s_out = None），或者 inp 不是 2/3 元组
        pairs_ios = []
        for (inp, s_out), (s_mod, t_mod) in zip(student_ios, layer_pairs):
            if inp is None or s_out is None:
                continue
            if not isinstance(inp, (tuple, list)) or len(inp) < 2:
                continue
            pairs_ios.append(((inp, s_out), (s_mod, t_mod)))

        distill_losses = []
        for ((inp, s_out), (s_mod, t_mod)) in pairs_ios:
            # 自适应解包：兼容 (f, cvf) 和 (f, cvf, offset)
            if len(inp) >= 2:
                f, cvf = inp[0], inp[1]
            else:
                # 理论上不会到这里，因为上面已过滤；防御性保底
                continue

            # teacher 层 forward 只需要 (f, cvf)，不需要 offset
            with autocast( enabled=cfg.use_amp):
                with no_grad_eval(t_mod):
                    t_out = t_mod(f, cvf).detach()

            distill_losses.append(F.mse_loss(s_out, t_out))

        distill_loss = torch.stack(distill_losses).mean() if distill_losses else torch.tensor(0., device=pred.device)


        # ---- 总损失：原始 CE + diff 正则 + 多层蒸馏 ----
        with autocast( enabled=cfg.use_amp):
            ce = F.cross_entropy(pred, target, label_smoothing=cfg.ls, ignore_index=cfg.ignore_index)
            loss = ce + diff * lam + cfg.distill_w * distill_loss


        optimizer.zero_grad(set_to_none=True)
        if cfg.use_amp:
            scaler.scale(loss + diff * lam).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss = loss + diff * lam
            loss.backward()
            optimizer.step()

        # （可选）EMA teacher：让各层 teacher 缓慢跟随 student
        if cfg.ema_teacher:
            for (s_mod, t_mod) in layer_pairs:
                ema_update_block_(t_mod, s_mod, decay=cfg.ema_decay)


        metric.update(pred, target)
        loss_meter.update(loss)
        diff_meter.update(diff)

        # 计算最终指标
        res = metric.compute()

        acc=res["acc"]
        macc=res["macc"]
        miou=res["miou"]


        pbar.set_description(
            f"Train Epoch [{epoch}/{cfg.epochs}] "
            f"Loss {loss_meter.avg:.4f} Diff {diff_meter.avg:.4f} "
            f"mACC {acc:.4f} "
            f"mIoU_gt {miou:.4f} mIoU_union {miou.miou_union:.4f} "
            f"OA {acc:.4f} "
            f" | Dst {distill_loss.item():.4f}"
        )
    

    res = metric.compute()
    acc=res["acc"]
    macc=res["macc"]
    miou=res["miou"]
        
    return loss_meter.avg, diff_meter.avg, miou, macc, acc, scheduler_steps


def validate(cfg, model, val_loader, epoch):
    model.eval()
    pbar = tqdm(enumerate(val_loader), total=val_loader.__len__(), desc='Val')
    metric = Metric2(num_classes=20, device='cuda', ignore_index=-1)
    loss_meter = AverageMeter()
    for idx, cam_points in pbar:
        cam_points.to_cuda(non_blocking=True)
        target = cam_points.y

        if len(target.shape)==2:
            target = target.squeeze()
            
        with autocast( enabled=cfg.use_amp):
            pred = model(cam_points)
            loss = F.cross_entropy(pred, target, label_smoothing=cfg.ls, ignore_index=cfg.ignore_index)

            
        metric.update(pred, target)
        loss_meter.update(loss)

        # 计算最终指标
        res = metric.compute()

        acc=res["acc"]
        macc=res["macc"]
        miou=res["miou"]


        pbar.set_description(f"Val Epoch [{epoch}/{cfg.epochs}] "
                             + f"Loss {loss_meter.avg:.4f} "
                             + f"mACC {macc:.4f} "
                             + f"mIoU_gt {miou:.4f} mIoU_union {miou.miou_union:.4f} "
                             + f"OA {acc:.4f}")
    res = metric.compute()

    acc=res["acc"]
    macc=res["macc"]
    miou=res["miou"]

    return loss_meter.avg, miou, macc, acc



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
            train_color_transform=getattr(cfg.model_cfg.train_cfg, 'train_color_transform', None)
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
            train_transform=getattr(cfg.model_cfg.train_cfg, 'train_transform', None),
            train_geom_transform=getattr(cfg.model_cfg.train_cfg, 'train_geom_transform', None),
            train_color_transform=getattr(cfg.model_cfg.train_cfg, 'train_color_transform', None)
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
        task_type='segsem',
        alpha=cfg.alpha,
    ).to('cuda')
                
    model = SegSemHead(
        backbone=backbone,
        num_classes=cfg.model_cfg.num_classes,
        bn_momentum=cfg.model_cfg.bn_momentum,
    ).to('cuda')

    if cfg.mode == 'pretrain_finetune':
        state = load_state(model, cfg.ckpt) # 完成backbone权重的加载
        logging.info(f"Pretrain finetune model from {cfg.ckpt}")

        # 默认全量参数微调，如果需要部分参数微调，可以在这里设置
        for name, param in backbone.named_parameters():
            if 'backbone' in name:
                param.requires_grad = False

        # 恢复断点（若存在上一次保存的 checkpoint）
    # 首选使用 cfg.last_ckpt_path（训练脚本会每 epoch 保存该文件），若存在则恢复模型、优化器和 scaler 状态


    model_size, trainable_model_size = cal_model_params(model)
    logging.info('Number of params: %.4f M' % (model_size / 1e6))
    logging.info('Number of trainable params: %.4f M' % (trainable_model_size / 1e6))

    # 优化器
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.decay)
    scaler = GradScaler()
    start_epoch = 1
    best_epoch = 0
    best_miou = 0
    steps_per_epoch = len(train_loader)
    scheduler_steps = steps_per_epoch * (start_epoch - 1)
    
    # scheduler = CosineLRScheduler(optimizer,
    #                               t_initial=cfg.epochs * steps_per_epoch,
    #                               lr_min=cfg.lr / 10000,
    #                               cycle_decay=cfg.lr_decay,
    #                               warmup_t=cfg.warmup_epochs * steps_per_epoch,
    #                               warmup_lr_init=cfg.lr / 20)
    
    scheduler = CosineLRScheduler(optimizer,
                                t_initial=cfg.epochs * steps_per_epoch,
                                lr_min=cfg.lr / 10000,
                                cycle_decay=cfg.lr_decay)

    # 优化器
    # optimizer, scheduler, scaler = build_opti_sche(model, cfg, len(train_loader))

    # start_epoch = 1
    # best_epoch = 0
    # best_miou = 0


    if cfg.mode == 'resume':
        state = resume_state(model, cfg.last_ckpt_path, optimizer=optimizer, scaler=scaler)
        # state may contain last_epoch/best_miou/best_epoch
        last_epoch = state.get('last_epoch', None) if isinstance(state, dict) else None
        if last_epoch is not None:
            start_epoch = int(last_epoch) + 1
            scheduler_steps = steps_per_epoch * (start_epoch - 1)
        best_epoch = state.get('best_epoch', best_epoch) if isinstance(state, dict) else best_epoch
        best_miou = state.get('best_miou', best_miou) if isinstance(state, dict) else best_miou
        logging.info(f'Resumed from epoch {start_epoch-1}, best_miou={best_miou}, best_epoch={best_epoch}')

    steps_per_epoch = len(train_loader)
    scheduler_steps = steps_per_epoch * (start_epoch - 1)


    val_miou, val_macc, val_ious, val_accs = 0., 0., [], []
    macc_when_best = 0.
    writer = SummaryWriter(log_dir=cfg.exp_dir)
    timer = Timer(dec=1)
    timer_meter = AverageMeter()

    # warmup(cfg, model, warmup_loader)
    for epoch in range(start_epoch, cfg.epochs + 1):
        timer.record(f'E{epoch}_start')
        train_loss, train_diff, train_miou, train_macc, train_accs, scheduler_steps = train(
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
                val_loss, val_miou, val_macc, val_accs = validate(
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
                         + f'\nval: \n{format_dict(val_info)}')
            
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
    parser.add_argument('--mode', type=str, required=False, default='pretrain_finetune', choices=['train', 'finetune', 'resume', 'pretrain_finetune'])
    parser.add_argument('--ckpt', type=str, required=False, default='/home/xxyu/project/PointMC4-distillation/exp/pretrain_ckpt/model_ckpt/scannet_v2_best_small.ckpt')
    parser.add_argument('--seed', type=int, required=False, default=np.random.randint(1, 10000))
    parser.add_argument('--model_size', type=str, required=False, default='l2',
                        choices=['l', 'l2'])

    # for dataset
    parser.add_argument('--dataset', type=str, required=False, default='/mnt/data/a/xxyu/scannet/')
    parser.add_argument('--train_loop', type=int, required=False, default=6,
        help="训练时每个数据的重复次数"
    )
    parser.add_argument('--val_loop', type=int, required=False, default=1)
    parser.add_argument('--batch_size', type=int, required=False, default=3)
    parser.add_argument('--num_workers', type=int, required=False, default=16)

    # for train
    parser.add_argument('--epochs', type=int, required=False, default=200)
    parser.add_argument("--warmup_epochs", type=int, required=False, default=10)
    parser.add_argument("--lr", type=float, required=False, default=5e-5)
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
    parser.add_argument("--device", type=int, required=False, default=3)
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

    # s3dis
    cfg.num_classes = 20
    cfg.ignore_index = -1

    prepare_exp(cfg)
    main(cfg)