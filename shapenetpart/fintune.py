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

from backbone.model_info import SegPartHead, PointMC

from shapenetpart.configs import model_configs
from shapenetpart.dataset import ShapeNetPartNormal, shapenetpart_collate_fn, get_ins_mious, \
    ShapeNetPartNormalTest

from utils.config import EasyConfig
from utils.logger import setup_logger_dist, format_dict, format_list
from utils.metrics import Timer, Metric2, AverageMeter
from utils.misc import set_random_seed, save_state, resume_state, cal_model_params, load_state_finetune

from backbone.modules import GPM_Dist, GlobalPerceptionModule 


def build_opti_sche(model, cfg, steps_per_epoch):

    # optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.decay)
    scaler = GradScaler()
    skip_list = ()
    decay = []
    no_decay = []
    finetune_head = []
    print('trainable parameters: ')
    for name, param in model.module.named_parameters():
        if not param.requires_grad:
            continue  # frozen weights
        print(name)
        if 'post_proj' in name or 'head' in name:   
            print("{} * LR: {}", cfg.lr * cfg.lr_mul, name)       
            finetune_head.append(param)
        elif len(param.shape) == 1 or name.endswith(".bias") or 'token' in name or name in skip_list:
            no_decay.append(param)
        else:
            decay.append(param)

    param_groups = [
        {'params': finetune_head, 'lr': cfg.lr * cfg.lr_mul},
        {'params': no_decay, 'weight_decay': 0., 'lr': cfg.lr},
        {'params': decay, 'weight_decay': cfg.decay, 'lr': cfg.lr}
    ]

    logging.info('param_groups: %s', param_groups)

    optimizer = torch.optim.AdamW(param_groups)

    scheduler = CosineLRScheduler(optimizer,
                                  t_initial=cfg.epochs * steps_per_epoch,
                                  lr_min=cfg.lr / 10000,
                                  cycle_decay=cfg.lr_decay,
                                  warmup_t=cfg.warmup_epochs * steps_per_epoch,
                                  warmup_lr_init=cfg.lr / 20)

    return optimizer, scheduler, scaler

def prepare_exp(cfg):
    exp_root = 'exp'
    exp_id = len(glob(f'{exp_root}/DINO-FINETUNE-{cfg.exp}-*'))
    if cfg.mode == 'resume':
        exp_id -= 1
    cfg.exp_name = f'DINO-FINETUNE-{cfg.exp}-{exp_id:03d}-{cfg.model_size}-{cfg.add_info}'
    cfg.exp_dir = f'{exp_root}/{cfg.exp_name}'
    cfg.log_path = f'{cfg.exp_dir}/train.log'
    cfg.best_small_ins_ckpt_path = f'{cfg.exp_dir}/best_small_ins.ckpt'
    cfg.best_small_cls_ckpt_path = f'{cfg.exp_dir}/best_small_cls.ckpt'
    cfg.best_ins_ckpt_path = f'{cfg.exp_dir}/best_ins.ckpt'
    cfg.best_cls_ckpt_path = f'{cfg.exp_dir}/best_cls.ckpt'
    cfg.last_ckpt_path = f'{cfg.exp_dir}/last.ckpt'

    os.makedirs(cfg.exp_dir, exist_ok=True)
    setup_logger_dist(cfg.log_path, 0, name=cfg.exp_name)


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




# 训练代码
def train(cfg, model, train_loader, optimizer, scheduler, scaler, epoch, scheduler_steps):
    model.train()
    pbar = tqdm(enumerate(train_loader), total=train_loader.__len__(), desc='Train')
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
        shape = cam_points.__get_attr__('shape')
        target = cam_points.y
        target = target.flatten()


        # 为所有的student层安装hook
        taps = [StudentLayerTap(s) for (s, _) in layer_pairs]

        with autocast():
            pred, diff = model(cam_points, shape) # 只前向一次（student 路径）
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
            with autocast():
                with no_grad_eval(t_mod):
                    t_out = t_mod(f, cvf).detach()

            distill_losses.append(F.mse_loss(s_out, t_out))

        distill_loss = torch.stack(distill_losses).mean() if distill_losses else torch.tensor(0., device=pred.device)


        # ---- 总损失：原始 CE + diff 正则 + 多层蒸馏 ----
        with autocast():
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


        loss_meter.update(loss)
        diff_meter.update(diff)
        pbar.set_description(f"Train Epoch [{epoch}/{cfg.epochs}] "
                             + f"Loss {loss_meter.avg:.4f} "
                             + f"Diff {diff_meter.avg:.4f}")
        
    return loss_meter.avg, diff_meter.avg, scheduler_steps


def validate(cfg, model, val_loader, epoch, **kwargs):
    
    class2parts = kwargs.get('class2parts', None)
    
    model.eval()
    pbar = tqdm(enumerate(val_loader), total=val_loader.__len__(), desc='Val')
    cls_mious = torch.zeros(cfg.shape_classes, dtype=torch.float32, device="cuda")
    cls_nums = torch.zeros(cfg.shape_classes, dtype=torch.int32, device="cuda")
    ins_miou_list = []
    for idx, cam_points in pbar:
        cam_points.to_cuda(non_blocking=True)
        shape = cam_points.__get_attr__('shape')
        target = cam_points.y
        B, N = cfg.batch_size, target.shape[0] // cfg.batch_size
        with autocast():
            pred = model(cam_points, shape)
            pred = pred.max(dim=1)[1].view(B, N)
            target = target.view(B, N)
            
        ins_mious = get_ins_mious(pred, target, shape, class2parts)
        
        ins_miou_list += ins_mious
        for shape_idx in range(shape.shape[0]):  # sample_idx
            gt_label = int(shape[shape_idx].cpu().numpy())
            # add the iou belongs to this cat
            cls_mious[gt_label] += ins_mious[shape_idx]
            cls_nums[gt_label] += 1

        running_ins_miou = torch.mean(torch.stack(ins_miou_list))
        pbar.set_description(f"Val Epoch [{epoch}/{cfg.epochs}] "
                             + f"ins_mIoU {running_ins_miou:.4f}")
    ins_mious_sum, count = torch.sum(torch.stack(ins_miou_list)), torch.tensor(len(ins_miou_list)).cuda()
    
    for cat_idx in range(16):
        # indicating this cat is included during previous iou appending
        if cls_nums[cat_idx] > 0:
            cls_mious[cat_idx] = cls_mious[cat_idx] / cls_nums[cat_idx]

    ins_miou = ins_mious_sum / count
    cls_miou = torch.mean(cls_mious)
    cls_mious = [round(cm, 2) for cm in cls_mious.tolist()]
    return ins_miou, cls_miou, cls_mious



def main(cfg):

    torch.cuda.set_device(cfg.device)
    set_random_seed(cfg.seed)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.enabled = True

    logging.info(f'Config:\n{cfg.__str__()}')

    train_ds = ShapeNetPartNormal(
        dataset_dir=cfg.dataset,
        train=True,
        voxel_max=cfg.model_cfg.train_cfg.voxel_max,
        k=cfg.model_cfg.train_cfg.k,
        n_samples=cfg.model_cfg.train_cfg.n_samples,
        alpha=cfg.model_cfg.train_cfg.alpha,
        batch_size=cfg.batch_size,
        cam_opts=cfg.model_cfg.train_cfg.cam_opts
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        collate_fn=shapenetpart_collate_fn,
        shuffle=True,
        pin_memory=True,
        persistent_workers=True,
        drop_last=True,
        num_workers=cfg.num_workers,
    )
    val_loader = DataLoader(
        ShapeNetPartNormalTest(
            presample_path=cfg.presample,
            k=cfg.model_cfg.train_cfg.k,
            n_samples=cfg.model_cfg.train_cfg.n_samples,
            alpha=cfg.model_cfg.train_cfg.alpha,
            batch_size=cfg.batch_size,
            cam_opts=cfg.model_cfg.train_cfg.cam_opts
        ),
        batch_size=cfg.batch_size,
        collate_fn=shapenetpart_collate_fn,
        pin_memory=True,
        persistent_workers=True,
        drop_last = True,
        num_workers=cfg.num_workers,
    )

    backbone = PointMC(
        **cfg.model_cfg.backbone_cfg,
        task_type='segpart',
        batch_size=cfg.batch_size,
        alpha=cfg.alpha,
    ).to('cuda')

    logging.info('backbone: %s' % backbone)

    if cfg.mode == 'pretrain_finetune':
        state = load_state_finetune(backbone, cfg.ckpt,skip_mismatch=True) # 完成backbone权重的加载
        logging.info(f"Pretrain finetune model from {cfg.ckpt}")

        # 默认全量参数微调，如果需要部分参数微调，可以在这里设置
        for name, param in backbone.named_parameters():
            if 'backbone' in name:
                param.requires_grad = True

    model = SegPartHead(
        backbone=backbone,
        num_classes=cfg.model_cfg.num_classes,
        shape_classes=cfg.shape_classes,
        bn_momentum=cfg.model_cfg.bn_momentum,
    ).to('cuda')
    
    
    model_size, trainable_model_size = cal_model_params(model)
    logging.info('Number of params: %.4f M' % (model_size / 1e6))
    logging.info('Number of trainable params: %.4f M' % (trainable_model_size / 1e6))

    # 优化器
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.decay)
    scaler = GradScaler()
    start_epoch = 1
    best_epoch = 0
    best_ins_miou = 0
    best_cls_miou = 0
    steps_per_epoch = len(train_loader)
    scheduler_steps = steps_per_epoch * (start_epoch - 1)
    scheduler = CosineLRScheduler(optimizer,
                                  t_initial=cfg.epochs * steps_per_epoch,
                                  lr_min=cfg.lr / 10000,
                                  cycle_decay=cfg.lr_decay,
                                  warmup_t=cfg.warmup_epochs * steps_per_epoch,
                                  warmup_lr_init=cfg.lr / 20)


    steps_per_epoch = len(train_loader)
    scheduler_steps = steps_per_epoch * (start_epoch - 1)


    val_miou, val_macc, val_ious, val_accs = 0., 0., [], []
    macc_when_best = 0.
    writer = SummaryWriter(log_dir=cfg.exp_dir)
    timer = Timer(dec=1)
    timer_meter = AverageMeter()


    for epoch in range(start_epoch, cfg.epochs + 1):
        timer.record(f'E{epoch}_start')
        train_loss, train_diff, scheduler_steps = train(
            cfg, model, train_loader, optimizer, scheduler, scaler, epoch, scheduler_steps,
        )
        lr = optimizer.param_groups[0]['lr']
        time_cost = timer.record(f'E{epoch}_end')
        timer_meter.update(time_cost)
        logging.info(
            f'@E{epoch} train:    '
            + f'loss={train_loss:.4f} diff={train_diff:.4f} lr={lr:.6f}')

        is_best_ins, is_best_cls = False, False
        if epoch % cfg.val_freq == 0 or epoch >= cfg.epochs:
            with torch.no_grad():
                val_ins_miou, val_cls_miou, val_ious = validate(
                    cfg, model, val_loader, epoch, class2parts=train_ds.class2parts
                )
            logging.info(f'@E{epoch} val:      '
                         + f'ins_miou={val_ins_miou:.4f} cls_miou={val_cls_miou:.4f}')
            if val_ins_miou > best_ins_miou:
                logging.info(f'@E{epoch} new best: ins miou {best_ins_miou:.4f} => {val_ins_miou:.4f}')
                is_best_ins = True
                best_ins_miou = val_ins_miou
            if val_cls_miou > best_cls_miou:
                logging.info(f'@E{epoch} new best: cls miou {best_cls_miou:.4f} => {val_cls_miou:.4f}')
                is_best_cls = True
                best_cls_miou = val_cls_miou
            if not is_best_ins or not is_best_cls:
                logging.info(f'@E{epoch} cur best: ins miou {best_ins_miou:.4f}, cls miou {best_cls_miou:.4f}')
        
        if is_best_ins or is_best_cls:
            train_info = {
                'loss': train_loss,
                'diff': train_diff,
                'lr': f"{lr:.6f}",
                'time_cost': f"{time_cost:.2f}s",
                'time_cost_avg': f"{timer_meter.avg:.2f}s",
            }
            val_info = {
                'ins_miou': val_ins_miou,
                'cls_miou': val_cls_miou,
            }
            logging.info(f'@E{epoch} summary:'
                         + f'\ntrain: \n{format_dict(train_info)}'
                         + f'\nval: \n{format_dict(val_info)}'
                         + f'\nious: \n{format_list(ShapeNetPartNormal.get_classes(), val_ious)}')
            
            best_epoch = epoch
            if is_best_ins:
                save_state(cfg.best_small_ins_ckpt_path, model=model)
                save_state(cfg.best_ins_ckpt_path, model=model, optimizer=optimizer, scaler=scaler,
                           best_epoch=best_epoch, last_epoch=epoch, best_ins_miou=best_ins_miou,
                           best_cls_miou=best_cls_miou)
            if is_best_cls:
                save_state(cfg.best_small_cls_ckpt_path, model=model)
                save_state(cfg.best_cls_ckpt_path, model=model, optimizer=optimizer, scaler=scaler,
                           best_epoch=best_epoch, last_epoch=epoch, best_ins_miou=best_ins_miou,
                           best_cls_miou=best_cls_miou)
        save_state(cfg.last_ckpt_path, model=model, optimizer=optimizer, scaler=scaler,
                   best_epoch=best_epoch, last_epoch=epoch, best_ins_miou=best_ins_miou, best_cls_miou=best_cls_miou)
        if writer is not None and (epoch % cfg.val_freq == 0 or epoch >= cfg.epochs):
            writer.add_scalar('best_ins_miou', best_ins_miou, epoch)
            writer.add_scalar('best_cls_miou', best_cls_miou, epoch)
            writer.add_scalar('val_ins_miou', val_ins_miou, epoch)
            writer.add_scalar('val_cls_miou', val_cls_miou, epoch)
            writer.add_scalar('train_loss', train_loss, epoch)
            writer.add_scalar('train_diff', train_diff, epoch)
            writer.add_scalar('lr', lr, epoch)
            writer.add_scalar('time_cost_avg', timer_meter.avg, epoch)
            writer.add_scalar('time_cost', time_cost, epoch)


if __name__ == '__main__':

    # import multiprocessing as mp
    # mp.set_start_method('spawn', force=True)

    parser = argparse.ArgumentParser('shapenetpart training')
    # for prepare
    parser.add_argument('--exp', type=str, required=False, default='shapenetpart')
    parser.add_argument('--mode', type=str, required=False, default='train', choices=['train', 'finetune', 'resume', 'pretrain_finetune'])
    parser.add_argument('--ckpt', type=str, required=False, default='/lustre/yuxinxing/projects/PointMC3/exp/DINO-scannet-006-scannetv2_dll-5-without_norm/checkpoint0025.pth')
    parser.add_argument('--seed', type=int, required=False, default=np.random.randint(1, 10000))
    parser.add_argument('--model_size', type=str, required=False, default='l',
                        choices=['l'])

    # for dataset
    parser.add_argument('--dataset', type=str, required=False, default='/mnt/data/0/xxyu/data/shapenetcore_partanno_segmentation_benchmark_v0_normal')
    parser.add_argument('--presample', type=str, required=False, default='/mnt/data/0/xxyu/data/shapenetcore_partanno_segmentation_benchmark_v0_normal/shapenetpart_presample.pt')
    parser.add_argument('--batch_size', type=int, required=False, default=32)
    parser.add_argument('--num_workers', type=int, required=False, default=16)

    # for train
    parser.add_argument('--epochs', type=int, required=False, default=400)
    parser.add_argument("--warmup_epochs", type=int, required=False, default=30)
    parser.add_argument("--lr", type=float, required=False, default=2e-3)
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
    parser.add_argument("--alpha", type=float, required=False, default=0.05)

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

    # shapenetpart
    cfg.num_classes = 50
    cfg.shape_classes = 16
    cfg.ignore_index = 255

    prepare_exp(cfg)
    main(cfg)