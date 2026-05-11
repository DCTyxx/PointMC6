import copy

import torch
import torch.nn as nn
import torch.nn.functional as F
import io
from typing import Optional


def lovasz_grad(gt_sorted):
    """
    Compute gradient of the Lovasz extension with respect to sorted errors.

    gt_sorted: [P], sorted ground-truth foreground indicators.
    """
    p = len(gt_sorted)
    gts = gt_sorted.sum()

    intersection = gts - gt_sorted.float().cumsum(0)
    union = gts + (1 - gt_sorted).float().cumsum(0)

    jaccard = 1.0 - intersection / union.clamp_min(1e-6)

    if p > 1:
        jaccard[1:p] = jaccard[1:p] - jaccard[0:-1]

    return jaccard


def lovasz_softmax_flat(probas, labels, classes="present"):
    """
    Multi-class Lovasz-Softmax loss for flattened point predictions.

    probas: [L, C], class probabilities after softmax
    labels: [L], ground-truth labels
    classes:
        "present": only average over classes present in labels
        "all": average over all classes
    """
    if probas.numel() == 0:
        return probas.sum() * 0.0

    C = probas.size(1)
    losses = []

    class_range = range(C)

    for c in class_range:
        fg = (labels == c).float()  # [L]

        if classes == "present" and fg.sum() == 0:
            continue

        class_pred = probas[:, c]  # [L]

        errors = (fg - class_pred).abs()
        errors_sorted, perm = torch.sort(errors, descending=True)
        fg_sorted = fg[perm]

        grad = lovasz_grad(fg_sorted)

        loss = torch.dot(errors_sorted, grad)
        losses.append(loss)

    if len(losses) == 0:
        return probas.sum() * 0.0

    return torch.mean(torch.stack(losses))


def lovasz_softmax_loss(
    predict,
    target,
    ignore_index=None,
    classes="present"
):
    """
    Lovasz-Softmax loss for point cloud segmentation.

    predict: [L, C], logits
    target:  [L], labels
    """
    assert predict.dim() == 2, "predict should be [L, C]"
    assert target.dim() == 1, "target should be [L]"
    assert predict.size(0) == target.size(0), "L mismatch"

    if ignore_index is not None:
        valid_mask = target != ignore_index
        predict = predict[valid_mask]
        target = target[valid_mask]

    if predict.numel() == 0:
        return predict.sum() * 0.0

    probas = F.softmax(predict, dim=1)

    return lovasz_softmax_flat(
        probas=probas,
        labels=target,
        classes=classes
    )


class RewardWeightRegistry(nn.Module):
    """Maintain EMA stats for class confusion + low-margin correct predictions.

    This registry is used to dynamically re-weight rewards/advantages:
    - Hard classes (high mis-rate or many low-margin correct) get larger weights.
    - Common confusions (true -> predicted) can be penalized via a prior matrix.
    """

    def __init__(
        self,
        class_num: int,
        *,
        decay: float = 0.99,
        margin_threshold: float = 0.05,
        uncertain_weight: float = 1.0,
        alpha: float = 1.0,
        min_weight: float = 0.5,
        max_weight: float = 2.0,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.class_num = int(class_num)
        self.decay = float(decay)
        self.margin_threshold = float(margin_threshold)
        self.uncertain_weight = float(uncertain_weight)
        self.alpha = float(alpha)
        self.min_weight = float(min_weight)
        self.max_weight = float(max_weight)
        self.eps = float(eps)

        self.register_buffer("ema_total", torch.zeros(self.class_num, dtype=torch.float32))
        self.register_buffer("ema_uncertain", torch.zeros(self.class_num, dtype=torch.float32))
        self.register_buffer("ema_confusion", torch.zeros(self.class_num, self.class_num, dtype=torch.float32))
        self.register_buffer("steps", torch.zeros((), dtype=torch.long))

    @torch.no_grad()
    def update(self, prob: torch.Tensor, targets: torch.Tensor, valid_mask: torch.Tensor):
        """Update EMA statistics based on a batch.

        prob: [N, C]
        targets: [N]
        valid_mask: [N] bool
        """
        if prob.numel() == 0:
            return

        targets = targets.reshape(-1)
        valid_mask = valid_mask.reshape(-1)

        # Ensure shapes
        if prob.dim() != 2:
            prob = prob.reshape(-1, prob.shape[-1])

        # Filter valid label indices (ignore_index etc.)
        valid = valid_mask & (targets >= 0) & (targets < self.class_num)
        if not valid.any():
            return

        prob_v = prob[valid]
        t = targets[valid].long()

        pred = prob_v.argmax(dim=-1)
        top2 = torch.topk(prob_v, k=2, dim=-1).values
        margin = top2[:, 0] - top2[:, 1]

        correct = pred.eq(t)
        wrong = ~correct
        uncertain = correct & (margin < self.margin_threshold)

        total_count = torch.bincount(t, minlength=self.class_num).to(torch.float32)
        uncertain_count = torch.bincount(t[uncertain], minlength=self.class_num).to(torch.float32)

        if wrong.any():
            pair_index = t[wrong] * self.class_num + pred[wrong]
            conf_count = torch.bincount(pair_index, minlength=self.class_num * self.class_num)
            conf_count = conf_count.reshape(self.class_num, self.class_num).to(torch.float32)
            # safety: confusion only counts wrong predictions, but keep diagonal strictly 0
            conf_count.fill_diagonal_(0)
        else:
            conf_count = torch.zeros((self.class_num, self.class_num), device=prob.device, dtype=torch.float32)

        d = self.decay
        m = 1.0 - d
        self.ema_total.mul_(d).add_(total_count.to(self.ema_total.device) * m)
        self.ema_uncertain.mul_(d).add_(uncertain_count.to(self.ema_uncertain.device) * m)
        self.ema_confusion.mul_(d).add_(conf_count.to(self.ema_confusion.device) * m)
        self.steps.add_(1)

    @torch.no_grad()
    def class_weights(self) -> torch.Tensor:
        """Return per-class weights (shape [C]) derived from EMA stats."""
        denom = self.ema_total + self.eps
        mis_rate = self.ema_confusion.sum(dim=1) / denom
        uncertain_rate = self.ema_uncertain / denom
        score = mis_rate + self.uncertain_weight * uncertain_rate

        # z-score then exp to keep weights positive and smooth.
        z = (score - score.mean()) / (score.std() + self.eps)
        w = torch.exp(self.alpha * z)
        return w.clamp(self.min_weight, self.max_weight)

    @torch.no_grad()
    def confusion_prior(self) -> torch.Tensor:
        """Row-normalized confusion matrix prior P(pred | true, wrong). Shape [C, C]."""
        row_sum = self.ema_confusion.sum(dim=1, keepdim=True) + self.eps
        return self.ema_confusion / row_sum


def accuracy_reward(targets, rewards):
    targets = targets.reshape(-1) # [BL]
    return rewards[targets.long()] # 结果是 [BL, num_classes]

def clustering_reward(prob):
    # prob shape: [BL, num_classes]
    return -prob # 直接返回，不需要 reshape，保持 [BL, C]


def compute_advantages(
    prob,
    targets,
    rewards_matrix,
    valid_mask,
    *,
    class_weights: Optional[torch.Tensor] = None,
    confusion_prior: Optional[torch.Tensor] = None,
    confusion_gamma: float = 0.0,
    weight_clustering: bool = False,

    # R3 reward parameters
    reward_mode: str = "r3",
    hard_lambda: float = 0.5,
    hard_gamma: float = 1.0,
    wrong_lambda: float = 1.0,
    margin_lambda: float = 0.5,
    grpo_margin_threshold: float = 0.2,
):
    """
    Compute class-wise GRPO advantages.

    prob: [BL, C], usually old_probs
    targets: [BL]
    rewards_matrix: [C, C]
    valid_mask: [BL]
    """

    targets = targets.reshape(-1)
    valid_mask = valid_mask.reshape(-1)

    if prob.dim() != 2:
        prob = prob.reshape(-1, prob.shape[-1])

    reward_classes = rewards_matrix.shape[0]
    valid_label_mask = valid_mask & (targets >= 0) & (targets < reward_classes)

    prob_detach = prob.detach()
    total_reward = torch.zeros_like(prob_detach)

    if valid_label_mask.any():
        rows = torch.where(valid_label_mask)[0]
        t = targets[valid_label_mask].long()
        prob_v = prob_detach[valid_label_mask]  # [N_valid, C]
        arange = torch.arange(t.numel(), device=prob.device)

        # True-class probability: p_y
        py = prob_v[arange, t].clamp(min=0.0, max=1.0)

        # Max negative probability: max_{c != y} p_c
        neg_prob = prob_v.clone()
        neg_prob[arange, t] = -1.0
        max_neg = neg_prob.max(dim=1).values

        # Margin: p_y - max_negative
        margin = py - max_neg

        if reward_mode == "r3":
            # ---------------------------------------------------------
            # R3-1: hard-aware positive reward
            # harder point means lower p_y, so true class gets larger reward
            # ---------------------------------------------------------
            hardness = (1.0 - py).clamp(min=0.0, max=1.0).pow(hard_gamma)

            total_reward[rows, t] = reward_classes * (
                1.0 + hard_lambda * hardness
            )

            # ---------------------------------------------------------
            # R3-2: wrong-only probability suppression
            # only punish wrong classes, do not punish the true class
            # ---------------------------------------------------------
            total_reward[valid_label_mask] += -wrong_lambda * prob_v
            total_reward[rows, t] += wrong_lambda * py  # cancel true-class penalty

            # ---------------------------------------------------------
            # R3-3: margin-aware target reward
            # if margin is smaller than threshold, boost true class
            # normalized by threshold to make the scale controllable
            # ---------------------------------------------------------
            margin_gap = torch.clamp(
                grpo_margin_threshold - margin,
                min=0.0,
            )

            margin_gap = margin_gap / (grpo_margin_threshold + 1e-6)

            total_reward[rows, t] += (
                reward_classes * margin_lambda * margin_gap
            )

        else:
            # Original reward:
            # fixed accuracy reward + all-class uniformity reward
            total_reward[valid_label_mask] = rewards_matrix[t]
            total_reward = total_reward - prob_detach

    # Optional confusion prior, kept for compatibility.
    # For the first R3 experiment, I suggest setting confusion_gamma = 0.0.
    if (confusion_prior is not None) and (confusion_gamma > 0) and valid_label_mask.any():
        conf = torch.zeros_like(prob_detach)
        conf[valid_label_mask] = confusion_prior[targets[valid_label_mask].long()].to(
            device=prob.device,
            dtype=prob.dtype,
        )
        total_reward = total_reward - float(confusion_gamma) * conf

    # Initialize advantage as zeros for ignored points
    advantages = torch.zeros_like(total_reward)

    if valid_label_mask.any():
        valid_rewards = total_reward[valid_label_mask]

        mean_r = valid_rewards.mean(dim=1, keepdim=True)
        std_r = valid_rewards.std(dim=1, keepdim=True)

        advantages[valid_label_mask] = (
            valid_rewards - mean_r
        ) / (std_r + 1e-6)

        # Class-level historical weights should be applied after normalization.
        if class_weights is not None:
            w = class_weights[targets[valid_label_mask].long()].to(
                device=prob.device,
                dtype=prob.dtype,
            )
            advantages[valid_label_mask] = advantages[valid_label_mask] * w.unsqueeze(1)

    return advantages



def safe_deepcopy(model):
    buffer = io.BytesIO()
    torch.save(model, buffer)
    buffer.seek(0)
    return torch.load(buffer)

class GRPOModel(nn.Module):
    def __init__(self, model, args):
        super().__init__()
        self.model = model
        
        # Algorithm 1: 初始化时拷贝旧模型 
        self.old_model = safe_deepcopy(model)
        
        # 参数配置 [cite: 405]
        self.epsilon = getattr(args, 'epsilon', 0.2)
        self.class_num = int(getattr(args, 'class_num', getattr(args, 'num_classes', 13)))
        self.grpo_weight = getattr(args, 'grpo_weight', 0.05)
        self.lovasz_weight = getattr(args, 'lovasz_weight', 0.5)
        self.ignore_index = getattr(args, 'ignore_index', -100)


        self.reward_mode = str(getattr(args, "reward_mode", "r3"))

        self.grpo_hard_lambda = float(getattr(args, "grpo_hard_lambda", 0.5))
        self.grpo_hard_gamma = float(getattr(args, "grpo_hard_gamma", 1.0))
        self.grpo_wrong_lambda = float(getattr(args, "grpo_wrong_lambda", 1.0))
        self.grpo_margin_lambda = float(getattr(args, "grpo_margin_lambda", 0.5))
        self.grpo_margin_threshold = float(getattr(args, "grpo_margin_threshold", 0.2))

        # Dynamic reward re-weighting (opt-in)
        self.use_dynamic_reward_weight = bool(getattr(args, 'use_dynamic_reward_weight', False))
        self.reward_weight_decay = float(getattr(args, 'reward_weight_decay', 0.99))
        self.reward_margin_threshold = float(getattr(args, 'reward_margin_threshold', 0.05))
        self.reward_uncertain_weight = float(getattr(args, 'reward_uncertain_weight', 1.0))
        self.reward_weight_alpha = float(getattr(args, 'reward_weight_alpha', 1.0))
        self.reward_weight_min = float(getattr(args, 'reward_weight_min', 0.5))
        self.reward_weight_max = float(getattr(args, 'reward_weight_max', 2.0))
        self.confusion_gamma = float(getattr(args, 'confusion_gamma', 1.0))
        self.weight_clustering = bool(getattr(args, 'weight_clustering', False))

        if self.use_dynamic_reward_weight:
            self.reward_registry = RewardWeightRegistry(
                self.class_num,
                decay=self.reward_weight_decay,
                margin_threshold=self.reward_margin_threshold,
                uncertain_weight=self.reward_uncertain_weight,
                alpha=self.reward_weight_alpha,
                min_weight=self.reward_weight_min,
                max_weight=self.reward_weight_max,
            )
        else:
            self.reward_registry = None

        # 确保旧模型参数固定 [cite: 356, 690]
        for p in self.old_model.parameters(): p.requires_grad = False

        # 初始化奖励函数
        rewards = []
        for i in range(self.class_num):
            x = torch.zeros(self.class_num)
            x[i] += self.class_num
            rewards.append(x)
        self.rewards = torch.stack(rewards).cuda()


    @torch.no_grad()
    def sync_old_model(self):
        """每个 Epoch 开始时同步旧模型 (Algorithm 1, Line 3) """
        self.old_model.load_state_dict(self.model.state_dict())
        self.old_model.eval()


    def _forward(self, model, cam_points):
        """返回 Logits (用于计算 log_probs) [cite: 357]"""
        # 适配点云 backbone 接口
        logits = model(cam_points)
        return logits
    
    def forward(self, cam_points):
        """前向传播接口，返回当前模型的 Logits"""
        return self._forward(self.model, cam_points)
    


    def compute_loss(self, cam_points, target, ignore_index):
        valid_mask = target != ignore_index

        with torch.no_grad():
            self.old_model.eval()
            cam_points_old = copy.deepcopy(cam_points)
            old_logits = self._forward(self.old_model, cam_points_old)
            old_probs = F.softmax(old_logits, dim=-1)

            class_weights = None
            confusion_prior = None
            if self.reward_registry is not None:
                self.reward_registry.update(old_probs, target, valid_mask)
                class_weights = self.reward_registry.class_weights()
                confusion_prior = self.reward_registry.confusion_prior()

            advantages = compute_advantages(
                old_probs,
                target,
                self.rewards,
                valid_mask,
                class_weights=class_weights,
                confusion_prior=confusion_prior,
                confusion_gamma=self.confusion_gamma,
                weight_clustering=self.weight_clustering,
                reward_mode=self.reward_mode,
                hard_lambda=self.grpo_hard_lambda,
                hard_gamma=self.grpo_hard_gamma,
                wrong_lambda=self.grpo_wrong_lambda,
                margin_lambda=self.grpo_margin_lambda,
                grpo_margin_threshold=self.grpo_margin_threshold,
            )
            old_logps = F.log_softmax(old_logits, dim=-1)

        pred = self._forward(self.model, cam_points)
        ce_loss = F.cross_entropy(pred, target, ignore_index=ignore_index)
        lovasz_loss = lovasz_softmax_loss(pred, target, ignore_index=ignore_index, classes="present")
        logps = F.log_softmax(pred, dim=-1)

        log_ratio = logps - old_logps
        log_ratio = torch.clamp(log_ratio, -3.0, 3.0)
        ratio = torch.exp(log_ratio)

        ratio_clip = torch.clamp(ratio, 1.0 - self.epsilon, 1.0 + self.epsilon)

        surr1 = ratio * advantages
        surr2 = ratio_clip * advantages

        # 关键修改：乘以 old_probs 求解析期望
        per_point_loss = -(old_probs * torch.min(surr1, surr2)).sum(dim=-1)

        if valid_mask.any():
            grpo_loss = per_point_loss[valid_mask].mean()
        else:
            grpo_loss = pred.sum() * 0.0

        return ce_loss + self.lovasz_weight * lovasz_loss + self.grpo_weight * grpo_loss, pred
