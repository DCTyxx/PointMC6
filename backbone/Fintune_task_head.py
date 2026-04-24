import torch.nn as nn
import torch.nn.functional as F
import torch

from einops import repeat, rearrange
from torch.nn.init import trunc_normal_

from backbone.camera_outside import CameraPoints
from backbone.model import PointMC
from backbone.hyperc_modules import HyperbolicCurvatureBlockV4 as HyperbolicCurvature
    

def seg_grpo_rm_class_advantages_moe(
    expert_logits,
    targets,
    class_num,
    ignore_index=-1,
    eps=1e-6,
):
    """
    expert_logits: [K, N, C]
    targets: [N]
    return:
        advantages: [K, N, C]
        valid: [N]
    """
    prob = F.softmax(expert_logits, dim=-1)
    K, N, C = prob.shape

    valid = targets != ignore_index
    targets_valid = targets[valid].long()
    prob_valid = prob[:, valid, :]  # [K, Nv, C]

    advantages = torch.zeros_like(prob)

    Nv = prob_valid.shape[1]
    acc_reward = torch.zeros_like(prob_valid)

    target_index = targets_valid.view(1, Nv, 1).expand(K, Nv, 1)
    acc_reward.scatter_(dim=-1, index=target_index, value=float(class_num))

    uni_reward = -prob_valid

    reward = acc_reward + uni_reward  # [K, Nv, C]

    mean = reward.mean(dim=-1, keepdim=True)
    std = reward.std(dim=-1, keepdim=True)

    adv_valid = (reward - mean) / (std + eps)

    advantages[:, valid, :] = adv_valid
    return advantages, valid


def seg_expert_scores(
    expert_logits,
    targets,
    ignore_index=-1,
    iou_weight=0.5,
    eps=1e-6,
):
    """
    expert_logits: [K, N, C]
    targets: [N]
    return:
        scores: [K]
    """
    prob = F.softmax(expert_logits, dim=-1)
    K, N, C = prob.shape

    valid = targets != ignore_index
    targets_valid = targets[valid].long()
    prob_valid = prob[:, valid, :]

    target_index = targets_valid.view(1, -1, 1).expand(K, -1, 1)
    p_gt = prob_valid.gather(dim=-1, index=target_index).squeeze(-1)

    point_score = p_gt.mean(dim=1)

    pred = prob_valid.argmax(dim=-1)

    iou_scores = []
    for k in range(K):
        pred_k = pred[k]
        ious = []
        for c in range(C):
            target_c = targets_valid == c
            pred_c = pred_k == c
            union = (target_c | pred_c).sum().float()
            if union > 0:
                inter = (target_c & pred_c).sum().float()
                ious.append(inter / (union + eps))

        if len(ious) > 0:
            iou_scores.append(torch.stack(ious).mean())
        else:
            iou_scores.append(torch.tensor(0.0, device=expert_logits.device))

    iou_score = torch.stack(iou_scores)

    scores = point_score + iou_weight * iou_score
    return scores



def cls_grpo_rm_class_advantages_moe(
    expert_logits,
    targets,
    class_num,
    eps=1e-6,
):
    """
    expert_logits: [K, B, C]
    targets: [B]
    return: [K, B, C]
    """
    prob = F.softmax(expert_logits, dim=-1)
    K, B, C = prob.shape

    targets = targets.long()
    acc_reward = torch.zeros_like(prob)

    target_index = targets.view(1, B, 1).expand(K, B, 1)
    acc_reward.scatter_(dim=-1, index=target_index, value=float(class_num))

    uni_reward = -prob
    reward = acc_reward + uni_reward

    mean = reward.mean(dim=-1, keepdim=True)
    std = reward.std(dim=-1, keepdim=True)

    advantages = (reward - mean) / (std + eps)
    return advantages




def cls_expert_scores(
    expert_logits,
    targets,
):
    """
    expert_logits: [K, B, C]
    targets: [B]
    return: [K]
    """
    prob = F.softmax(expert_logits, dim=-1)
    K, B, C = prob.shape

    targets = targets.long()
    target_index = targets.view(1, B, 1).expand(K, B, 1)

    p_gt = prob.gather(dim=-1, index=target_index).squeeze(-1)
    point_score = p_gt.mean(dim=1)

    pred = prob.argmax(dim=-1)
    acc_score = (pred == targets.view(1, B)).float().mean(dim=1)

    scores = point_score + 0.5 * acc_score
    return scores




class SegSemHead_cur(nn.Module):
    def __init__(self, backbone: PointMC, num_classes=13, bn_momentum=0.02, save_middle=False, **kwargs):
        super().__init__()
        self.save_middle = save_middle
        self.head_channels = backbone.head_channels

        self.ce = HyperbolicCurvature(
            in_channels=self.head_channels,
            c=1.0,
            alpha=1.0,
            gamma=2.0,
            normalize_method="batch_max",
        )

        self.head = nn.Sequential(
            nn.BatchNorm1d(self.head_channels, momentum=bn_momentum),
            nn.GELU(),
            nn.Linear(self.head_channels, num_classes),
        )

        self.apply(self.__init_weights)

    def __init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def forward(self, cam_points: CameraPoints, encoder_output):
        curvature = cam_points.curvature
        f = encoder_output
        z_curv, _ = self.ce(f.unsqueeze(0), curvature.unsqueeze(0))
        f = z_curv.squeeze(0)
        return self.head(f)


class SegPartHead_cur(nn.Module):
    def __init__(self,
                 backbone: PointMC,
                 num_classes=50,
                 shape_classes=16,
                 bn_momentum=0.1,
                 global_max_curv = 0.33,
                 **kwargs
                 ):
        super().__init__()
        self.backbone = backbone

        self.ce = HyperbolicCurvature(
            in_channels = backbone.head_channels,
            c = 1.0,          # |K|，一般 1 就够了
            alpha = 1.0,      # 控制曲率外推强度
            gamma = 2.0,      # 控制对长尾的敏感度
            normalize_method = "log",  # 按 batch 最大值归一化
            global_max_curv = global_max_curv,
        )

        self.shape_classes = shape_classes

        self.proj = nn.Sequential(
            nn.Linear(shape_classes, 64, bias=False),
            nn.BatchNorm1d(64, momentum=bn_momentum),
            nn.Linear(64, backbone.head_channels, bias=False)
        )

        self.head = nn.Sequential(
            nn.BatchNorm1d(backbone.head_channels, momentum=bn_momentum),
            nn.GELU(),
            nn.Linear(backbone.head_channels, num_classes),
        )

        self.apply(self.__init_weights)

    def __init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def forward(self, cam_points: CameraPoints, shape, encoder_output=None):

        curvature = cam_points.curvature

        if encoder_output is None:
            p = cam_points.p
            f = cam_points.f
            f_cam = cam_points.f_cam
            f, diff = self.backbone(p, f, f_cam, cam_points)
        else:
            f = encoder_output
            diff = None

        z_curv = self.ce(f.unsqueeze(0), curvature.unsqueeze(0))
        f = z_curv.squeeze(0)

        shape = nn.functional.one_hot(shape, self.shape_classes).float()
        shape = self.proj(shape)
        shape = repeat(shape, 'b c -> b n c', n=f.shape[0]//cam_points.batch_size)
        shape = rearrange(shape, 'b n c -> (b n) c')
        f = f + shape
        if self.training:
            return self.head(f), diff
        return self.head(f)


class ClsHead_cur(nn.Module):
    def __init__(self,
                 backbone: PointMC,
                 num_classes=13,
                 bn_momentum=0.1,
                 cls_type='mean_max',
                 global_max_curv = 0.33,
                 **kwargs
                 ):
        super().__init__()
        self.backbone = backbone
        self.num_classes = num_classes
        self.cls_type = cls_type
        assert cls_type in ['mean_max', 'max', 'mean']

        self.ce = HyperbolicCurvature(
            in_channels=backbone.channel_list[-1],
            c=1.0,          # |K|，一般 1 就够了
            alpha=1.0,      # 控制曲率外推强度
            gamma=2.0,      # 控制对长尾的敏感度
            normalize_method="batch_max",  # 按 batch 最大值归一化 "batch_max" / "global_max" / "none" / "linear" / "log"
            global_max_curv = global_max_curv,
        )

        self.proj = nn.Sequential(
            nn.BatchNorm1d(backbone.channel_list[-1], momentum=bn_momentum),
            nn.Linear(backbone.channel_list[-1], backbone.head_channels),
            nn.GELU(),
        )

        self.head = nn.Sequential(
            nn.Linear(backbone.head_channels, 512, bias=False),
            nn.BatchNorm1d(512, momentum=bn_momentum),
            nn.GELU(),
            nn.Linear(512, 256, bias=False),
            nn.BatchNorm1d(256, momentum=bn_momentum),
            nn.GELU(),
            nn.Dropout(.5),
            nn.Linear(256, num_classes)
        )

        self.apply(self.__init_weights)

    def __init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def __get_cls(self, f):
        if self.cls_type == 'mean_max':
            return f.max(1)[0] + f.mean(1)[0]
        elif self.cls_type == 'max':
            return f.max(1)[0]
        elif self.cls_type == 'mean':
            return f.mean(1)[0]
        else:
            return f.max(1)[0] + f.mean(1)[0]

    def forward(self, cam_points: CameraPoints, encoder_output=None):

        curvature = cam_points.curvature

        if encoder_output is None:
            p = cam_points.p # 3D点
            f = cam_points.f # 特征
            f_cam = cam_points.f_cam # 相机看到的内容
            f, diff = self.backbone(p, f, f_cam, cam_points)
        else:
            f = encoder_output
            diff = None

        z_curv,curv_factor = self.ce(f.unsqueeze(0), curvature.unsqueeze(0))
        f = z_curv.squeeze(0)

        f = self.proj(f)
        f = f.view(cam_points.batch_size, -1, self.backbone.head_channels)
        f = self.__get_cls(f).squeeze(1)
        f = self.head(f)
        f = f.view(-1, self.num_classes)
        if self.training:
            return f, diff
        return f