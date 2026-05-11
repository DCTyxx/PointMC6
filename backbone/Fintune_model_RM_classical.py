import copy
import io
from typing import Optional, Sequence, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


# -----------------------------------------------------------------------------
# Class-prior utilities
# -----------------------------------------------------------------------------

def _parse_class_counts(class_counts: Optional[Union[str, Sequence[int], torch.Tensor]]):
    """Parse class counts from a list / tuple / tensor / comma-separated string."""
    if class_counts is None:
        return None
    if isinstance(class_counts, torch.Tensor):
        return class_counts.detach().float()
    if isinstance(class_counts, str):
        s = class_counts.strip()
        if s == "":
            return None
        return torch.tensor([float(x.strip()) for x in s.split(",")], dtype=torch.float32)
    return torch.tensor(list(class_counts), dtype=torch.float32)


def build_class_prior_from_counts(
    class_counts: Optional[Union[str, Sequence[int], torch.Tensor]],
    class_num: int,
    *,
    rho: float = 0.5,
    min_weight: float = 0.75,
    max_weight: float = 1.5,
    normalize: bool = True,
) -> Optional[torch.Tensor]:
    """Build a weak inverse-frequency prior for classification datasets.

    weights[c] = (mean_count / count[c]) ** rho

    The weights are normalized to have mean around 1 and then clipped. This is
    intentionally weak, so it can be combined with CE and GRPO without dominating
    the optimization. It is dataset-agnostic: pass different class_counts for
    ScanObjectNN, ModelNet40, ShapeNetCore, etc.
    """
    counts = _parse_class_counts(class_counts)
    if counts is None:
        return None
    if counts.numel() != int(class_num):
        raise ValueError(
            f"class_counts length mismatch: got {counts.numel()}, expected {class_num}."
        )

    counts = counts.float().clamp_min(1.0)
    weights = (counts.mean() / counts).pow(float(rho))
    if normalize:
        weights = weights / weights.mean().clamp_min(1e-6)
    weights = weights.clamp(float(min_weight), float(max_weight))
    return weights


# -----------------------------------------------------------------------------
# Dynamic history registry for classification
# -----------------------------------------------------------------------------

class RewardWeightRegistry(nn.Module):
    """Maintain EMA statistics for class difficulty and class confusion.

    For classification, the statistics are sample-level:
    - ema_total[c]: number of class-c samples observed by EMA.
    - ema_uncertain[c]: correct but low-margin samples of class c.
    - ema_confusion[y, p]: samples with true class y but predicted class p.

    The returned class_weights are intended to multiply advantages AFTER
    within-sample class-wise normalization, otherwise the scale may be canceled.
    """

    def __init__(
        self,
        class_num: int,
        *,
        decay: float = 0.99,
        margin_threshold: float = 0.05,
        uncertain_weight: float = 1.0,
        alpha: float = 0.5,
        min_weight: float = 0.75,
        max_weight: float = 1.5,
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
        self.register_buffer(
            "ema_confusion",
            torch.zeros(self.class_num, self.class_num, dtype=torch.float32),
        )
        self.register_buffer("steps", torch.zeros((), dtype=torch.long))

    @torch.no_grad()
    def update(
        self,
        prob: torch.Tensor,
        targets: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
    ):
        """Update EMA statistics.

        prob: [B, C]
        targets: [B]
        valid_mask: [B] bool. If None, all samples are valid.
        """
        if prob.numel() == 0:
            return
        if prob.dim() != 2:
            prob = prob.reshape(-1, prob.shape[-1])

        targets = targets.reshape(-1)
        if valid_mask is None:
            valid_mask = torch.ones_like(targets, dtype=torch.bool)
        else:
            valid_mask = valid_mask.reshape(-1).bool()

        valid = valid_mask & (targets >= 0) & (targets < self.class_num)
        if not valid.any():
            return

        prob_v = prob[valid]
        t = targets[valid].long()

        pred = prob_v.argmax(dim=-1)
        top2 = torch.topk(prob_v, k=min(2, prob_v.size(1)), dim=-1).values
        if top2.size(1) == 1:
            margin = torch.ones_like(top2[:, 0])
        else:
            margin = top2[:, 0] - top2[:, 1]

        correct = pred.eq(t)
        wrong = ~correct
        uncertain = correct & (margin < self.margin_threshold)

        total_count = torch.bincount(t, minlength=self.class_num).to(torch.float32)
        uncertain_count = torch.bincount(t[uncertain], minlength=self.class_num).to(torch.float32)

        if wrong.any():
            pair_index = t[wrong] * self.class_num + pred[wrong]
            conf_count = torch.bincount(
                pair_index,
                minlength=self.class_num * self.class_num,
            ).reshape(self.class_num, self.class_num).to(torch.float32)
            conf_count.fill_diagonal_(0)
        else:
            conf_count = torch.zeros(
                self.class_num,
                self.class_num,
                device=prob.device,
                dtype=torch.float32,
            )

        d = self.decay
        m = 1.0 - d
        self.ema_total.mul_(d).add_(total_count.to(self.ema_total.device), alpha=m)
        self.ema_uncertain.mul_(d).add_(uncertain_count.to(self.ema_uncertain.device), alpha=m)
        self.ema_confusion.mul_(d).add_(conf_count.to(self.ema_confusion.device), alpha=m)
        self.steps.add_(1)

    @torch.no_grad()
    def class_weights(self) -> torch.Tensor:
        """Return dynamic per-class difficulty weights, shape [C]."""
        denom = self.ema_total + self.eps
        mis_rate = self.ema_confusion.sum(dim=1) / denom
        uncertain_rate = self.ema_uncertain / denom
        score = mis_rate + self.uncertain_weight * uncertain_rate

        # Avoid unstable weights when statistics are nearly constant.
        if score.std() < self.eps:
            return torch.ones_like(score).clamp(self.min_weight, self.max_weight)

        z = (score - score.mean()) / (score.std() + self.eps)
        w = torch.exp(self.alpha * z)
        return w.clamp(self.min_weight, self.max_weight)

    @torch.no_grad()
    def confusion_prior(self) -> torch.Tensor:
        """Row-normalized confusion prior P(pred | true, wrong), shape [C, C]."""
        row_sum = self.ema_confusion.sum(dim=1, keepdim=True) + self.eps
        prior = self.ema_confusion / row_sum
        prior.fill_diagonal_(0)
        return prior


# -----------------------------------------------------------------------------
# Classification GRPO reward and advantage
# -----------------------------------------------------------------------------

def compute_advantages_cls(
    old_probs: torch.Tensor,
    targets: torch.Tensor,
    valid_mask: Optional[torch.Tensor] = None,
    *,
    reward_mode: str = "r3",
    hard_lambda: float = 0.5,
    hard_gamma: float = 1.0,
    wrong_lambda: float = 1.0,
    margin_lambda: float = 0.5,
    margin_threshold: float = 0.2,
    correct_bonus: Optional[float] = None,
    static_class_prior: Optional[torch.Tensor] = None,
    dynamic_class_weights: Optional[torch.Tensor] = None,
    confusion_prior: Optional[torch.Tensor] = None,
    confusion_gamma: float = 0.0,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Compute class-wise GRPO advantages for point-cloud classification.

    old_probs: [B, C], probability distribution from old_model.
    targets:   [B].

    reward_mode:
        - "base": fixed true-class reward + all-class -p penalty.
        - "r3": hard-aware true reward + wrong-only suppression + margin reward.

    The advantage is normalized along the class dimension for each sample. Static
    class priors and dynamic class weights are applied AFTER normalization.
    """
    if old_probs.dim() != 2:
        old_probs = old_probs.reshape(-1, old_probs.shape[-1])

    old_probs = old_probs.detach()
    targets = targets.reshape(-1).long()
    B, C = old_probs.shape
    device = old_probs.device

    if valid_mask is None:
        valid_mask = torch.ones(B, dtype=torch.bool, device=device)
    else:
        valid_mask = valid_mask.reshape(-1).to(device=device).bool()

    valid = valid_mask & (targets >= 0) & (targets < C)
    reward = torch.zeros_like(old_probs)
    advantages = torch.zeros_like(old_probs)

    if not valid.any():
        return advantages

    rows = torch.where(valid)[0]
    t = targets[valid]
    probs_v = old_probs[valid]
    local_rows = torch.arange(t.numel(), device=device)

    py = probs_v[local_rows, t].clamp(0.0, 1.0)

    neg_probs = probs_v.clone()
    neg_probs[local_rows, t] = -1.0
    max_neg = neg_probs.max(dim=1).values
    margin = py - max_neg

    if correct_bonus is None:
        correct_bonus = float(C)

    if reward_mode == "base":
        # Original GRPO-RM-like reward: fixed correct bonus and all-class -p.
        reward[rows, t] = float(correct_bonus)
        reward[valid] += -wrong_lambda * probs_v

    elif reward_mode == "r3":
        # R3-1: hard-aware true-class reward.
        hardness = (1.0 - py).clamp(0.0, 1.0).pow(float(hard_gamma))
        reward[rows, t] = float(correct_bonus) * (1.0 + float(hard_lambda) * hardness)

        # R3-2: wrong-only negative suppression.
        reward[valid] += -float(wrong_lambda) * probs_v
        reward[rows, t] += float(wrong_lambda) * py  # cancel true-class penalty

        # R3-3: margin-aware true-class reward.
        margin_gap = torch.clamp(float(margin_threshold) - margin, min=0.0)
        margin_gap = margin_gap / (float(margin_threshold) + eps)
        reward[rows, t] += float(correct_bonus) * float(margin_lambda) * margin_gap

    else:
        raise ValueError(f"Unsupported reward_mode: {reward_mode}. Use 'base' or 'r3'.")

    # Optional confusion-contrast prior.
    if (confusion_prior is not None) and (float(confusion_gamma) > 0):
        conf = confusion_prior[t].to(device=device, dtype=old_probs.dtype)
        conf = conf.clone()
        conf[local_rows, t] = 0.0

        # Penalize historically confused wrong classes.
        reward[valid] += -float(confusion_gamma) * conf

        # Boost true class according to the strongest historical confusion.
        max_conf = conf.max(dim=1).values
        reward[rows, t] += float(confusion_gamma) * max_conf

    valid_reward = reward[valid]
    advantages[valid] = (valid_reward - valid_reward.mean(dim=1, keepdim=True)) / (
        valid_reward.std(dim=1, keepdim=True) + eps
    )

    # Static class-frequency prior, e.g., from ScanObjectNN / ModelNet40 counts.
    if static_class_prior is not None:
        w_static = static_class_prior[t].to(device=device, dtype=old_probs.dtype)
        advantages[valid] = advantages[valid] * w_static.unsqueeze(1)

    # Dynamic historical class difficulty weight.
    if dynamic_class_weights is not None:
        w_dynamic = dynamic_class_weights[t].to(device=device, dtype=old_probs.dtype)
        advantages[valid] = advantages[valid] * w_dynamic.unsqueeze(1)

    return advantages


# -----------------------------------------------------------------------------
# Model wrapper
# -----------------------------------------------------------------------------

def safe_deepcopy(model: nn.Module) -> nn.Module:
    """Deep-copy a model with fallback for modules that fail ordinary deepcopy."""
    try:
        return copy.deepcopy(model)
    except Exception:
        buffer = io.BytesIO()
        torch.save(model, buffer)
        buffer.seek(0)
        try:
            return torch.load(buffer, weights_only=False)
        except TypeError:
            return torch.load(buffer)


class GRPOModel(nn.Module):
    """GRPO wrapper specialized for point-cloud classification.

    Expected model output:
        logits: [B, C]

    Expected target:
        target: [B]

    The old_model should be updated by the training script, preferably via EMA.
    This module keeps sync_old_model() only for initialization / ablation.
    """

    def __init__(self, model: nn.Module, args):
        super().__init__()
        self.model = model
        self.old_model = safe_deepcopy(model)

        self.epsilon = float(getattr(args, "epsilon", 0.2))
        self.class_num = int(getattr(args, "class_num", getattr(args, "num_classes", 15)))
        self.grpo_weight = float(getattr(args, "grpo_weight", 0.05))
        self.ignore_index = int(getattr(args, "ignore_index", -100))

        # Reward mode and Cls-R3 parameters.
        self.reward_mode = str(getattr(args, "reward_mode", "r3"))
        self.reward_correct_bonus = float(getattr(args, "reward_correct_bonus", self.class_num))
        self.grpo_hard_lambda = float(getattr(args, "grpo_hard_lambda", 0.5))
        self.grpo_hard_gamma = float(getattr(args, "grpo_hard_gamma", 1.0))
        self.grpo_wrong_lambda = float(getattr(args, "grpo_wrong_lambda", 1.0))
        self.grpo_margin_lambda = float(getattr(args, "grpo_margin_lambda", 0.5))
        self.grpo_margin_threshold = float(getattr(args, "grpo_margin_threshold", 0.2))

        # Static frequency prior. Use args.class_counts for each dataset.
        self.use_class_prior = bool(getattr(args, "use_class_prior", False))
        class_counts = getattr(args, "class_counts", None)
        prior = None
        if self.use_class_prior:
            prior = build_class_prior_from_counts(
                class_counts,
                self.class_num,
                rho=float(getattr(args, "prior_rho", 0.5)),
                min_weight=float(getattr(args, "prior_min_weight", 0.75)),
                max_weight=float(getattr(args, "prior_max_weight", 1.5)),
                normalize=bool(getattr(args, "prior_normalize", True)),
            )
        if prior is None:
            prior = torch.ones(self.class_num, dtype=torch.float32)
            self.use_class_prior = False
        self.register_buffer("static_class_prior", prior.float())

        # Dynamic reward re-weighting and confusion prior. Conservative defaults.
        self.use_dynamic_reward_weight = bool(getattr(args, "use_dynamic_reward_weight", False))
        self.reward_weight_decay = float(getattr(args, "reward_weight_decay", 0.99))
        self.reward_margin_threshold = float(getattr(args, "reward_margin_threshold", 0.05))
        self.reward_uncertain_weight = float(getattr(args, "reward_uncertain_weight", 1.0))
        self.reward_weight_alpha = float(getattr(args, "reward_weight_alpha", 0.5))
        self.reward_weight_min = float(getattr(args, "reward_weight_min", 0.75))
        self.reward_weight_max = float(getattr(args, "reward_weight_max", 1.5))
        self.reward_warmup_steps = int(getattr(args, "reward_warmup_steps", 200))
        self.confusion_gamma = float(getattr(args, "confusion_gamma", 0.0))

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

        # GRPO expectation over output group.
        # "old_prob" matches policy expectation; "uniform" is a pure class-group average.
        self.grpo_expectation = str(getattr(args, "grpo_expectation", "old_prob"))

        self.old_model.eval()
        for p in self.old_model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def sync_old_model(self):
        """Synchronize old_model with current model. Prefer EMA in the trainer."""
        self.old_model.load_state_dict(self.model.state_dict())
        self.old_model.eval()
        for p in self.old_model.parameters():
            p.requires_grad_(False)

    def _forward(self, model: nn.Module, data):
        """Forward wrapper. If model returns a tuple/list, use the first item as logits."""
        out = model(data)
        if isinstance(out, (tuple, list)):
            out = out[0]
        if out.dim() != 2:
            out = out.reshape(out.shape[0], -1) if out.shape[-1] == self.class_num else out.reshape(-1, self.class_num)
        return out

    def forward(self, data):
        return self._forward(self.model, data)

    def _clone_input_for_old_model(self, data):
        """Keep deepcopy for custom point-cloud data objects that may be mutated."""
        try:
            return copy.deepcopy(data)
        except Exception:
            return data

    def compute_loss(self, data, target, ignore_index=None, label_smoothing: Optional[float] = None):
        if ignore_index is None:
            ignore_index = self.ignore_index

        target = target.reshape(-1).long()
        valid_mask = target != int(ignore_index)

        with torch.no_grad():
            self.old_model.eval()
            old_data = self._clone_input_for_old_model(data)
            old_logits = self._forward(self.old_model, old_data)
            old_logits = old_logits.detach()
            old_probs = F.softmax(old_logits, dim=-1).detach()
            old_logps = F.log_softmax(old_logits, dim=-1).detach()

            dynamic_class_weights = None
            confusion_prior = None
            if self.reward_registry is not None:
                self.reward_registry.update(old_probs, target, valid_mask)
                if int(self.reward_registry.steps.item()) >= self.reward_warmup_steps:
                    dynamic_class_weights = self.reward_registry.class_weights()
                    confusion_prior = self.reward_registry.confusion_prior()

            advantages = compute_advantages_cls(
                old_probs,
                target,
                valid_mask,
                reward_mode=self.reward_mode,
                hard_lambda=self.grpo_hard_lambda,
                hard_gamma=self.grpo_hard_gamma,
                wrong_lambda=self.grpo_wrong_lambda,
                margin_lambda=self.grpo_margin_lambda,
                margin_threshold=self.grpo_margin_threshold,
                correct_bonus=self.reward_correct_bonus,
                static_class_prior=self.static_class_prior if self.use_class_prior else None,
                dynamic_class_weights=dynamic_class_weights,
                confusion_prior=confusion_prior,
                confusion_gamma=self.confusion_gamma,
            )

        logits = self._forward(self.model, data)

        if label_smoothing is not None and label_smoothing > 0.0:
            ce_loss = F.cross_entropy(
                logits,
                target,
                ignore_index=int(ignore_index),
                label_smoothing=float(label_smoothing),
            )
        else:
            ce_loss = F.cross_entropy(logits, target, ignore_index=int(ignore_index))

        logps = F.log_softmax(logits, dim=-1)
        log_ratio = torch.clamp(logps - old_logps, -3.0, 3.0)
        ratio = torch.exp(log_ratio)
        ratio_clip = torch.clamp(ratio, 1.0 - self.epsilon, 1.0 + self.epsilon)

        surr1 = ratio * advantages
        surr2 = ratio_clip * advantages
        clipped_obj = torch.min(surr1, surr2)

        if self.grpo_expectation == "old_prob":
            per_sample_loss = -(old_probs * clipped_obj).sum(dim=-1)
        elif self.grpo_expectation == "uniform":
            per_sample_loss = -clipped_obj.mean(dim=-1)
        else:
            raise ValueError("grpo_expectation must be 'old_prob' or 'uniform'.")

        if valid_mask.any():
            grpo_loss = per_sample_loss[valid_mask].mean()
        else:
            grpo_loss = logits.sum() * 0.0

        loss = ce_loss + self.grpo_weight * grpo_loss
        return loss, logits
