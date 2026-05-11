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


class Metric():
    def __init__(self, num_classes=13, device='cuda', ignore_index=None):
        self.n = num_classes
        self.label = torch.arange(num_classes, dtype=torch.int64, device=device).unsqueeze(1)
        self.device = device
        self.ignore_index = ignore_index
        self.reset()

    def reset(self):
        # pred == label == i for i in 0...num_classes
        self.intersection = torch.zeros((self.n,), dtype=torch.int64, device=self.device)
        # pred == i or label == i
        self.union = torch.zeros((self.n,), dtype=torch.int64, device=self.device)
        # label == i
        self.count = torch.zeros((self.n,), dtype=torch.int64, device=self.device)
        #
        self.acc = 0.
        self.macc = 0.
        self.iou = [0.] * self.n
        self.miou = 0.

        self.ap = {}

    @torch.no_grad()
    def update(self, pred, label):
        if pred.dim() > 1:
            pred = pred.max(dim=1)[1]

        if label.dim() > 1:
            if label.shape[-1] == self.n:
                label = label.max(dim=-1)[1]
            else:
                label = label.reshape(-1)

        pred = pred.reshape(-1).to(self.device).long()
        label = label.reshape(-1).to(self.device).long()
        if pred.numel() != label.numel():
            raise ValueError(f'pred and label must have the same number of elements, got {pred.numel()} and {label.numel()}')

        valid = (label >= 0) & (label < self.n)
        valid &= (pred >= 0) & (pred < self.n)
        if self.ignore_index is not None:
            valid &= (label != self.ignore_index)
        if valid.sum() == 0:
            self.tmp_c = torch.zeros((self.n,), dtype=torch.int64, device=self.device)
            return

        pred = pred[valid].unsqueeze(0) == self.label
        label = label[valid].unsqueeze(0) == self.label
        self.tmp_c = label.sum(dim=1)
        self.count += self.tmp_c
        self.intersection += (pred & label).sum(dim=1)
        self.union += (pred | label).sum(dim=1)


    def update_few_shot(self, intersection, union, count):
        self.intersection += intersection
        self.union += union
        self.count += count

    def update_ap(self, key, ap):
        """计算每个类别的平均精度"""
        if key not in self.ap:
            self.ap[key] = [ap]
        else:
            self.ap[key].append(ap)

    
    
    def calc_macc(self):
        valid = self.count > 0
        if valid.sum() == 0:
            return torch.tensor(0., device=self.device)
        acc = self.intersection.float()[valid] / self.count.float()[valid] * 100
        return acc.mean()
    
    def calc_miou(self):
        valid = self.union > 0
        if valid.sum() == 0:
            return torch.tensor(0., device=self.device)
        iou = self.intersection.float()[valid] / self.union.float()[valid] * 100
        return iou.mean()

    def calc(self, digits=4):
        total = self.count.sum()
        if total == 0:
            acc = torch.tensor(0., device=self.device)
        else:
            acc = self.intersection.sum().float() / total.float() * 100
        self.acc = round(acc.item(), digits)
        macc = self.calc_macc()
        self.macc = round(macc.item(), digits)
        
        iou = torch.zeros((self.n,), dtype=torch.float32, device=self.device)
        valid = self.union > 0
        iou[valid] = self.intersection.float()[valid] / self.union.float()[valid] * 100
        self.iou = [round(i.item(), digits) for i in iou]

        miou = iou[valid].mean() if valid.sum() > 0 else torch.tensor(0., device=self.device)
        self.miou = round(miou.item(), digits)

        return acc, macc, miou, iou

    def cal_ap(self):
        """计算每个类别的平均精度"""
        ap_dict = {}
        for key in self.ap:
            ap_dict[key] = sum(self.ap[key]) / len(self.ap[key])
            
        return ap_dict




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
        pred:  [N, C] (logits/probs)
        label: [N]    (int64)
        """
        assert pred.dim() == 2 and label.dim() == 1, "pred:[N,C], label:[N]"
        N, C = pred.shape
        assert C == self.K and label.shape[0] == N, "形状或类别数不匹配"

        # 预测类别
        pred_cls = pred.argmax(dim=1)  # [N]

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
        in_range = (gt >= 0) & (gt < self.K)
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
        iou_valid = denom > 0                  # GT或Pred任一出现的类
        per_iou[iou_valid] = tp[iou_valid] / denom[iou_valid] * 100.0

        # 平均：仅在有效类上取均值，避免 NaN
        acc_overall = (tp.sum() / pos.sum() * 100.0) if pos.sum() > 0 else torch.tensor(0., device=conf.device)
        macc = per_acc[acc_valid].mean() if acc_valid.any() else torch.tensor(0., device=conf.device)
        miou = per_iou[iou_valid].mean() if iou_valid.any() else torch.tensor(0., device=conf.device)

        # 报告“出现/未出现”的类（Python 列表，便于日志/打印）
        present_gt_idx = torch.nonzero(self.present_gt, as_tuple=False).squeeze(1).tolist()
        present_pred_idx = torch.nonzero(self.present_pred, as_tuple=False).squeeze(1).tolist()

        absent_gt_idx = torch.nonzero(~self.present_gt, as_tuple=False).squeeze(1).tolist()
        absent_pred_idx = torch.nonzero(~self.present_pred, as_tuple=False).squeeze(1).tolist()

        return {
            "acc":  round(float(acc_overall), digits),
            "macc": round(float(macc), digits),
            "miou": round(float(miou), digits),
            "per_class_acc": [round(v.item(), digits) for v in per_acc],
            "per_class_iou": [round(v.item(), digits) for v in per_iou],
            "present_gt": present_gt_idx,       # 本场景/批次中 GT 出现过的类
            "present_pred": present_pred_idx,   # 本场景/批次中 Pred 出现过的类
            "absent_gt": absent_gt_idx,         # 未在 GT 中出现
            "absent_pred": absent_pred_idx,     # 未在 Pred 中出现
            "confmat": self.confmat.clone(),
        }

    @torch.no_grad()
    def merge(self, other: "Metric"):
        """分布式/多进程聚合"""
        assert self.K == other.K
        self.confmat += other.confmat.to(self.confmat.device)
        self.present_gt |= other.present_gt.to(self.present_gt.device)
        self.present_pred |= other.present_pred.to(self.present_pred.device)
        self.total_valid += other.total_valid

