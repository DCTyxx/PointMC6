import time
import logging
import torch

from utils.misc import ObjDict


class Timer:
    def __init__(self, dec=1):
        self.dec = dec
        self.rec = ObjDict()
        self.start_time = time.time()

    def start(self):
        self.start_time = time.time()

    def record(self, desc):
        rec_time = time.time()
        self.rec[desc] = rec_time - self.start_time
        self.start_time = rec_time
        return self.rec[desc]*self.dec

    def record_desc(self, desc):
        return f'{desc}: {self.record(desc)}'

    def __str__(self):
        desc = ''
        for k, v in self.rec.items():
            desc += f'{k}: {v*self.dec}\n'
        return desc


class MetricValue(float):
    def __new__(cls, value, **attrs):
        obj = float.__new__(cls, value)
        for key, val in attrs.items():
            setattr(obj, key, val)
        return obj


class AverageMeter(object):
    """Computes and stores the average and current value"""
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0.
        self.avg = 0.
        self.sum = 0.
        self.count = 0

    def update(self, val, n=1):
        if hasattr(val, 'item'):
            val = val.item()
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count




class Metric2:
    """
    点云语义分割指标（pred: [N,C], label: [N]）
    - 支持 ignore_index（如 -1/255）
    - 使用混淆矩阵统计，避免 mIoU NaN（仅在分母>0的类上取均值）
    - 记录：哪些类在 GT/Pred 中出现过（present_gt / present_pred）
    """
    def __init__(self, num_classes: int, device: str = 'cuda', ignore_index: int | None = None):
        self.K = num_classes
        self.device = device
        self.ignore_index = ignore_index
        self.reset()

    def reset(self):
        # 混淆矩阵（row=GT, col=Pred）
        self.confmat = torch.zeros(self.K, self.K, dtype=torch.int64, device=self.device)
        # 记录出现过的类别
        self.present_gt = torch.zeros(self.K, dtype=torch.bool, device=self.device)
        self.present_pred = torch.zeros(self.K, dtype=torch.bool, device=self.device)
        self.total_valid = 0

    @torch.no_grad()
    def update(self, pred: torch.Tensor, label: torch.Tensor):
        """
        pred:  [N, C] (logits/probs) or [N] (class index)
        label: [N]    (int64) or one-hot/[..., C]
        """
        if label.dim() > 1:
            if label.shape[-1] == self.K:
                label = label.reshape(-1, self.K).argmax(dim=1)
            else:
                label = label.reshape(-1)
        else:
            label = label.reshape(-1)

        if pred.dim() > 1 and pred.shape[-1] == self.K:
            pred_cls = pred.reshape(-1, self.K).argmax(dim=1)
        elif pred.dim() > 1 and pred.shape[1] == self.K and pred.numel() // self.K == label.numel():
            pred_cls = pred.movedim(1, -1).reshape(-1, self.K).argmax(dim=1)
        elif pred.numel() == label.numel():
            pred_cls = pred.reshape(-1).long()
        else:
            raise ValueError("形状或类别数不匹配")

        label = label.to(self.device).long()
        pred_cls = pred_cls.to(self.device).long()
        if pred_cls.numel() != label.numel():
            raise ValueError(
                f'pred and label must have the same number of elements, '
                f'got {pred_cls.numel()} and {label.numel()}'
            )

        # 有效点掩码：排除 ignore_index
        valid = torch.ones_like(label, dtype=torch.bool)
        if self.ignore_index is not None:
            valid &= (label != self.ignore_index)

        # 过滤无效点
        gt = label[valid]
        pr = pred_cls[valid]
        if gt.numel() == 0:
            return

        # 越界保护（历史脏标、映射错误时仍安全）
        in_range = (gt >= 0) & (gt < self.K) & (pr >= 0) & (pr < self.K)
        gt = gt[in_range]
        pr = pr[in_range]
        if gt.numel() == 0:
            return

        self.total_valid += gt.numel()

        # === 更新“出现过的类别”集合 ===
        # GT 出现过的类
        gt = gt.long()
        uniq_gt = torch.unique(gt)
        self.present_gt[uniq_gt] = True
        # Pred 出现过的类（只统计有效范围内的）
        pr = pr.long()
        uniq_pr = torch.unique(pr)
        self.present_pred[uniq_pr] = True

        # === 混淆矩阵累计 ===
        idx = gt * self.K + pr
        binc = torch.bincount(idx, minlength=self.K * self.K)
        self.confmat += binc.view(self.K, self.K)

    @property
    def intersection(self):
        return self.confmat.diag()

    @property
    def count(self):
        return self.confmat.sum(dim=1)

    @property
    def union(self):
        tp = self.confmat.diag()
        pos = self.confmat.sum(dim=1)
        pred = self.confmat.sum(dim=0)
        return pos + pred - tp

    def calc_macc(self):
        result = self.compute(digits=6)
        return torch.tensor(result["macc"], dtype=torch.float32, device=self.device)

    def calc_miou(self):
        result = self.compute(digits=6)
        return torch.tensor(result["miou_gt"], dtype=torch.float32, device=self.device)

    def calc_miou_union(self):
        result = self.compute(digits=6)
        return torch.tensor(result["miou_union"], dtype=torch.float32, device=self.device)

    def calc(self, digits=4):
        result = self.compute(digits=digits)
        acc = torch.tensor(result["acc"], dtype=torch.float32, device=self.device)
        macc = torch.tensor(result["macc"], dtype=torch.float32, device=self.device)
        miou = result["miou"]
        iou = torch.tensor(result["per_class_iou"], dtype=torch.float32, device=self.device)
        self.acc = result["acc"]
        self.macc = result["macc"]
        self.miou = result["miou"]
        self.miou_gt = result["miou_gt"]
        self.miou_union = result["miou_union"]
        self.iou = result["per_class_iou"]
        return acc, macc, miou, iou

    @torch.no_grad()
    def compute(self, digits: int = 4):
        """
        返回：
          acc / macc / miou 以及 per-class 指标；
          还返回 present_gt / present_pred / absent_gt / absent_pred 方便你排查“没出现的类”
        """
        conf = self.confmat.to(torch.float32)
        tp   = conf.diag()         # [K]
        pos  = conf.sum(dim=1)     # 每类 GT 总数 (row sum)
        pred = conf.sum(dim=0)     # 每类 Pred 总数 (col sum)

        # per-class Acc = TP / GT
        per_acc = torch.zeros(self.K, device=conf.device)
        acc_valid = pos > 0                    # 仅GT出现的类
        per_acc[acc_valid] = tp[acc_valid] / pos[acc_valid] * 100.0

        # per-class IoU = TP / (TP+FP+FN)
        denom = pos + pred - tp
        per_iou = torch.zeros(self.K, device=conf.device)
        iou_valid_gt = pos > 0                 # benchmark常用：仅GT出现的类
        iou_valid_union = denom > 0            # 更严格：GT或Pred任一出现的类
        per_iou[iou_valid_union] = tp[iou_valid_union] / denom[iou_valid_union] * 100.0

        # 平均：仅在有效类上取均值，避免 NaN
        acc_overall = (tp.sum() / pos.sum() * 100.0) if pos.sum() > 0 else torch.tensor(0., device=conf.device)
        macc = per_acc[acc_valid].mean() if acc_valid.any() else torch.tensor(0., device=conf.device)
        miou_gt = per_iou[iou_valid_gt].mean() if iou_valid_gt.any() else torch.tensor(0., device=conf.device)
        miou_union = per_iou[iou_valid_union].mean() if iou_valid_union.any() else torch.tensor(0., device=conf.device)

        # 报告“出现/未出现”的类（Python 列表，便于日志/打印）
        present_gt_idx = torch.nonzero(self.present_gt, as_tuple=False).squeeze(1).tolist()
        present_pred_idx = torch.nonzero(self.present_pred, as_tuple=False).squeeze(1).tolist()

        absent_gt_idx = torch.nonzero(~self.present_gt, as_tuple=False).squeeze(1).tolist()
        absent_pred_idx = torch.nonzero(~self.present_pred, as_tuple=False).squeeze(1).tolist()

        miou_gt_value = round(float(miou_gt), digits)
        miou_union_value = round(float(miou_union), digits)
        miou_value = MetricValue(
            miou_gt_value,
            miou_gt=miou_gt_value,
            miou_union=miou_union_value,
        )

        return {
            "acc":  round(float(acc_overall), digits),
            "macc": round(float(macc), digits),
            "miou": miou_value,
            "miou_gt": miou_value,
            "miou_union": miou_union_value,
            "per_class_acc": [round(v.item(), digits) for v in per_acc],
            "per_class_iou": [round(v.item(), digits) for v in per_iou],
            "present_gt": present_gt_idx,       # 本场景/批次中 GT 出现过的类
            "present_pred": present_pred_idx,   # 本场景/批次中 Pred 出现过的类
            "absent_gt": absent_gt_idx,         # 未在 GT 中出现
            "absent_pred": absent_pred_idx,     # 未在 Pred 中出现
            "confmat": self.confmat.clone(),
        }

    @torch.no_grad()
    def merge(self, other: "Metric2"):
        """分布式/多进程聚合"""
        assert self.K == other.K
        self.confmat += other.confmat.to(self.confmat.device)
        self.present_gt |= other.present_gt.to(self.present_gt.device)
        self.present_pred |= other.present_pred.to(self.present_pred.device)
        self.total_valid += other.total_valid

