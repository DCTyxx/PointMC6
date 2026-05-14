import __init__

import argparse
import logging
import os
import sys
from glob import glob

import numpy as np
import torch
from torch.cuda.amp import autocast
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from backbone.model import SegSemHead, PointMC
from backbone.camera import merge_cam_points
from s3dis.configs import model_configs
from s3dis.dataset_base import S3DIS, s3dis_collate_fn
from utils.config import EasyConfig
from utils.logger import setup_logger_dist, format_dict, format_list
from utils.metrics import Timer, AverageMeter, Metric2
from utils.misc import set_random_seed, cal_model_flops, load_state, cal_model_params, backup_checkpoint
from utils.visual_utils import write_obj, write_curv

def fast_hist_with_ignore(pred, target, num_classes: int, ignore_index=None):
    """
    基于第一版 fast_hist 的“最小改动”版：
    - 支持 ignore_index（如 255 或 -1）
    - 兼容 batch：pred/target 可为 [B, N] 或 [N]
    - 仅统计有效标签到混淆矩阵

    pred:   LongTensor [...], 预测类别索引（若是 logits，请先 argmax）
    target: LongTensor [...], GT 类别索引
    """
    pred   = pred.reshape(-1).to(torch.long)
    target = target.reshape(-1).to(torch.long)

    # 过滤 ignore
    valid = (target >= 0) & (target < num_classes)
    if ignore_index is not None:
        valid = valid & (target != ignore_index)

    pred_v   = pred[valid]
    target_v = target[valid]

    # bincount 构建混淆矩阵
    hist = torch.bincount(
        num_classes * target_v + pred_v,
        minlength=num_classes * num_classes
    ).reshape(num_classes, num_classes)
    return hist

def compute_miou_from_hist(hist: torch.Tensor, ignore_index=None):
    """
    从混淆矩阵计算：
      - per-class IoU（百分数）
      - mIoU（百分数）
    仍保持“第一版”风格（简洁，不引入额外指标）
    """
    # hist[i, j]: GT=i, Pred=j
    tp    = torch.diag(hist)
    pos   = hist.sum(dim=1)     # GT per class
    pred  = hist.sum(dim=0)     # Pred per class
    union = pos + pred - tp

    iou = tp / union.clamp(min=1)  # 防止除0
    if ignore_index is not None and 0 <= ignore_index < hist.shape[0]:
        iou[ignore_index] = torch.nan

    miou = torch.nanmean(iou)      # 忽略被置为 NaN 的类
    return iou * 100.0, miou.item() * 100.0


def compute_miou(pred, target, num_classes: int, ignore_index=-1):
    """
    一步到位：先累混淆矩阵，再算 per-class IoU & mIoU
    pred/target 可为 [B, N] 或 [N]
    """
    hist = fast_hist_with_ignore(pred, target, num_classes, ignore_index)
    return compute_miou_from_hist(hist, ignore_index)


def prepare_exp(cfg):
    exp_root = 'exp-test'
    exp_id = len(glob(f'{exp_root}/{cfg.exp}-*'))
    cfg.exp_name = f'{cfg.exp}-{exp_id:03d}'
    cfg.exp_dir = f'{exp_root}/{cfg.exp_name}'
    cfg.log_path = f'{cfg.exp_dir}/test.log'
    cfg.vis_root = 'visual'

    os.makedirs(cfg.exp_dir, exist_ok=True)
    os.makedirs(cfg.vis_root, exist_ok=True)
    setup_logger_dist(cfg.log_path, 0, name=cfg.exp_name)
    backup_checkpoint(cfg)
    logfile = open(cfg.log_path, "a", 1)
    sys.stdout = logfile


def cal_flops(cfg, model):
    cfg.model_cfg.train_cfg.voxel_max = 1024
    ds = S3DIS(
        dataset_dir=cfg.dataset,
        area=cfg.test_area,
        loop=1,
        train=True,
        warmup=False,
        voxel_max=cfg.model_cfg.train_cfg.voxel_max,
        k=cfg.model_cfg.train_cfg.k,
        grid_size=cfg.model_cfg.train_cfg.grid_size,
        alpha=cfg.model_cfg.train_cfg.alpha,
        batch_size=1,
        cam_opts=cfg.model_cfg.train_cfg.cam_opts
    )
    cam_points = merge_cam_points([ds[0]])
    cam_points.to_cuda(non_blocking=True)
    flops, macs, params = cal_model_flops(model, inputs=(cam_points,))
    logging.info(f'FLOPs = {flops / 1e9:.4f}G, Macs = {macs / 1e9:.4f}G, Params = {params / 1e6:.4f}')


def save_vis_results(cfg, file_name, xyz, rgb, label, pred, curv_factor):
    rgb = rgb.cpu().numpy().squeeze() / 255.0

    label = label.long()
    gt = label.cpu().numpy().squeeze()
    gt = cfg.cmap[gt, :]

    pred = pred.argmax(1)
    pred = pred.cpu().numpy().squeeze()
    pred = cfg.cmap[pred, :]

    curv_factor = curv_factor.squeeze().cpu().numpy()

    write_obj(xyz, rgb, f'{cfg.vis_root}/rgb-{file_name}.txt')
    write_obj(xyz, gt, f'{cfg.vis_root}/gt-{file_name}.txt')
    write_obj(xyz, pred, f'{cfg.vis_root}/pred-{file_name}.txt')
    write_curv(xyz, curv_factor, f'{cfg.vis_root}/curv_factor-{file_name}.txt')


def save_middle_results(cfg, file_name, label, xyz, feature, whether_feature=False):

    label = label.long()
    label = label.cpu().numpy().squeeze()
    xyz = xyz.cpu().numpy().squeeze()

    feature = feature.feature
    curvature = feature.curvature


    save_path = f'{cfg.middle_feature}/pred-{file_name}.txt'
    N = label.shape[0]
    
    fout = open(save_path, 'w')
    for i in range(N):
        if whether_feature:
            fout.write('label:{}, xyz:{}, norm:{}, feature:{}, curvature:{}\n'.format(label[i],xyz[i],np.linalg.norm(feature[i]),feature[i], curvature[i]))
        else:
            fout.write('label:{}, xyz:{}, norm:{}\n'.format(label[i],xyz[i],np.linalg.norm(feature[i])))

    fout.close()



def warmup(cfg, model, test_loader):
    steps_per_epoch = 10
    pbar = tqdm(enumerate(test_loader), total=steps_per_epoch, desc='Warmup')
    i = 0
    for idx, cam_points in pbar:
        cam_points.to_cuda(non_blocking=True)
        with autocast():
            model(cam_points)
        pbar.set_description(f"Warmup [{idx}/{steps_per_epoch}]")

        i += 1
        if i > steps_per_epoch:
            return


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
        batch_size=cfg.batch_size,
        cam_opts=cfg.model_cfg.train_cfg.cam_opts,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=cfg.batch_size,
        collate_fn=s3dis_collate_fn,
        pin_memory=True,
        persistent_workers=True,
        num_workers=cfg.num_workers,
        shuffle=False,
    )
    cfg.cmap = np.array(test_ds.cmap).astype(np.float32) / 255.

    backbone = PointMC(
        **cfg.model_cfg.backbone_cfg,
        batch_size=cfg.batch_size,
        alpha=cfg.alpha,
        task_type='segsem',
    ).to('cuda')

    model = SegSemHead(
        backbone=backbone,
        num_classes=cfg.model_cfg.num_classes,
        bn_momentum=cfg.model_cfg.bn_momentum,
        save_middle=cfg.save_middle,
    ).to('cuda')

    model_size, trainable_model_size = cal_model_params(model)
    logging.info('Number of params: %.4f M' % (model_size / 1e6))
    logging.info('Number of trainable params: %.4f M' % (trainable_model_size / 1e6))

    model.eval()
    cal_flops(cfg, model)

    if cfg.ckpt == '':
        logging.warning(f'Checkpoint path is empty, quit now...')
        return
    load_state(model, cfg.ckpt)

    writer = SummaryWriter(log_dir=cfg.exp_dir)
    timer = Timer(dec=1)
    timer_meter = AverageMeter()
    metric = Metric2(cfg.num_classes, device='cuda', ignore_index=-1)
    steps_per_epoch = len(test_loader)

    pbar = tqdm(enumerate(test_loader), total=test_loader.__len__(), desc='Testing')

    logging.info(f'Start testing {cfg.exp_name} on area {cfg.test_area}...')

    for idx, cam_points in pbar:
        cam_points.to_cuda(non_blocking=True)
        target = cam_points.y
        xyz = cam_points.p

        timer.record(f'I{idx}')

        if len(target.shape)==2 or len(xyz.shape)==2:
            target = target.squeeze()
            xyz = xyz.squeeze()

        with autocast():
            if cfg.save_middle:
                pred, feature, curv_factor = model(cam_points)
            else:
                pred, curv_factor = model(cam_points)

        time_cost = timer.record(f'I{idx}')
        timer_meter.update(time_cost)
        
        metric.update(pred, target)

        # 计算最终指标
        res = metric.compute()

        acc=res["acc"]
        macc=res["macc"]
        miou=res["miou"]
        # logging.info(f'mIoU_gt: {miou:.4f} mIoU_union: {miou.miou_union:.4f}')


        # pbar.set_description(f"Testing [{idx}/{steps_per_epoch}] "
        #                      + f"mIoU_gt {miou:.4f} mIoU_union {miou.miou_union:.4f}")
        
        if writer is not None and idx % cfg.metric_freq == 0:
            writer.add_scalar('time_cost_avg', timer_meter.avg, idx)
            writer.add_scalar('time_cost', time_cost, idx)

            
        if cfg.vis:
            save_vis_results(
                cfg,
                f's3dis-{idx}',
                cam_points.p,
                cam_points.__get_attr__('rgb'),
                target,
                pred,
                curv_factor
            )

        if cfg.save_middle:
            save_middle_results(
                cfg,
                f's3dis-{idx}',
                target,
                xyz,
                feature,
            )


        if len(target.shape) > 1:
            target = target.max(dim=1)[1]

        pred = pred.max(dim=1)[1].unsqueeze(0)


        res = metric.compute()
        miou = res["miou"]
        logging.info(f'[{idx}/{steps_per_epoch}]'
                     + f'mIoU_gt: {miou:.4f} mIoU_union: {miou.miou_union:.4f}')
    

    logging.info(f'Finish testing {cfg.exp_name} on area {cfg.test_area}.')


    # acc, macc, miou, iou = m.calc()
    res = metric.compute()

    acc=res["acc"]
    macc=res["macc"]
    miou=res["miou"]

    test_info = {
        'miou': miou,
        'miou_gt': miou,
        'miou_union': getattr(miou, 'miou_union', miou),
        'macc': macc,
        'oa': acc,
        'time_cost_avg': f"{timer_meter.avg:.8f}s",
    }
    logging.info(f'Summary:'
                 + f'\ntest: \n{format_dict(test_info)}')
    
    # logging.info(f'Summary:'
    #              + f'\ntest: \n{format_dict(test_info)}'
    #              + f'\nious: \n{format_list(S3DIS.get_classes(), iou)}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser('s3dis testing')
    # for prepare
    parser.add_argument('--exp', type=str, required=False, default='s3dis')
    parser.add_argument('--ckpt', type=str, required=False, default='/home/xxyu/project/PointMC5/exp/s3dis-001-l-5-without_dist_add_curvature_the_best/best_small.ckpt')
    parser.add_argument('--seed', type=int, required=False, default=5478)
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

    # for save_middle
    parser.add_argument("--save_middle", action='store_true')

    # for model
    parser.add_argument("--use_cp", action='store_true')
    parser.add_argument("--alpha", type=float, required=False, default=1)
    parser.add_argument("--device", type=int, required=False, default=4)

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

    prepare_exp(cfg)
    main(cfg)
