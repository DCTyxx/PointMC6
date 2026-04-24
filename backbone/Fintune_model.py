import torch
import torch.nn.functional as F
import logging
import os
import io

from torch import nn
from copy import deepcopy
from backbone.Fintune_task_head import cls_grpo_rm_class_advantages_moe, cls_expert_scores, seg_grpo_rm_class_advantages_moe, seg_expert_scores


def cls_expert_rewards(expert_logits, targets):
    """
    expert_logits: [K, B, C]
    targets: [B]
    return: [K, B]
    """
    prob = F.softmax(expert_logits, dim=-1)
    K, B, C = prob.shape

    targets_expand = targets.view(1, B, 1).expand(K, B, 1)
    p_gt = prob.gather(dim=-1, index=targets_expand).squeeze(-1)

    prob_wrong = prob.clone()
    prob_wrong.scatter_(-1, targets_expand, -1.0)
    p_max_wrong = prob_wrong.max(dim=-1).values

    margin = p_gt - p_max_wrong
    reward = p_gt + 0.5 * margin
    return reward

def seg_expert_rewards(expert_logits, targets, ignore_index=-1, iou_weight=0.5, eps=1e-6):
    """
    expert_logits: [K, N, C]
    targets: [N]
    return: [K]
    """
    prob = F.softmax(expert_logits, dim=-1)
    K, N, C = prob.shape

    valid = targets != ignore_index
    targets_valid = targets[valid].long()
    prob_valid = prob[:, valid, :]

    target_expand = targets_valid.view(1, -1, 1).expand(K, -1, 1)
    p_gt = prob_valid.gather(dim=-1, index=target_expand).squeeze(-1)

    # 1. soft point reward
    point_reward = p_gt.mean(dim=1)

    # 2. hard point accuracy reward
    pred = prob_valid.argmax(dim=-1)
    acc_reward = (pred == targets_valid.view(1, -1)).float().mean(dim=1)

    # 3. mIoU reward
    iou_rewards = []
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
            iou_rewards.append(torch.stack(ious).mean())
        else:
            iou_rewards.append(torch.tensor(0.0, device=expert_logits.device))

    iou_reward = torch.stack(iou_rewards)

    reward = point_reward + 0.5 * acc_reward + iou_weight * iou_reward
    return reward

def expert_advantages(rewards, eps=1e-6):
    """
    rewards: [K, B]
    return: [K, B]
    """
    mean = rewards.mean(dim=0, keepdim=True)
    std = rewards.std(dim=0, keepdim=True)
    return (rewards - mean) / (std + eps)

def cls_accuracy_reward(targets, rewards):
    return rewards[targets]

def cls_clustering_reward(prob):
    return -prob.reshape(-1, prob.shape[-1])

def cls_compute_advantages(prob, targets, class_num, rewards):
    r1 = cls_accuracy_reward(targets, rewards) # (b, c)
    r2 = cls_clustering_reward(prob) # (b, c)

    reward_func_num = 2
    rewards = torch.zeros(targets.size(0), reward_func_num, class_num) # (b, r_n, c)
    rewards[:, 0, :] = r1
    rewards[:, 1, :] = r2
    reward = rewards.sum(dim=1) # (b, c)

    mean_grouped_reward = reward.mean(dim=1).unsqueeze(1) # (b,1)
    std_grouped_reward = reward.std(dim=1).unsqueeze(1) # (b,1)

    advantages = (reward - mean_grouped_reward) / (std_grouped_reward + 1e-6) # (b, c)
    return advantages

def seg_accuracy_reward(targets, rewards):
    targets = targets.reshape(-1)
    return rewards[targets.long()]

def seg_clustering_reward(prob):
    return -prob.reshape(-1, prob.shape[-1])

def seg_compute_advantages(prob, targets, class_num, rewards):
    b, h, w= targets.shape
    r1 = seg_accuracy_reward(targets, rewards) # (b*h*w, c)
    r2 = seg_clustering_reward(prob) # (b*h*w, c)
    # r2 = torch.zeros(r1.shape)

    reward_func_num = 2
    rewards = torch.zeros(r1.size(0), reward_func_num, class_num) # (b, r_n, c)
    rewards[:, 0, :] = r1
    rewards[:, 1, :] = r2
    reward = rewards.sum(dim=1) # (b, c)
    mean_grouped_reward = reward.mean(dim=1).unsqueeze(1) # (b,1)
    std_grouped_reward = reward.std(dim=1).unsqueeze(1) # (b,1)

    advantages = (reward - mean_grouped_reward) / (std_grouped_reward + 1e-6) # (b, c)
    return advantages.reshape(b, h, w, class_num)


def _safe_clone_module(module: nn.Module) -> nn.Module:
    # Some modules (e.g. with parametrizations/weight_norm) cannot be deep-copied safely.
    buffer = io.BytesIO()
    torch.save(module, buffer)
    buffer.seek(0)
    return torch.load(buffer, map_location='cpu', weights_only=False)



class PerturbedHeadMoE(nn.Module):
    def __init__(self, base_head: nn.Module, num_experts=4, noise_std=1e-3, gate_learnable=True):
        super().__init__()
        self.num_experts = max(1, int(num_experts))
        self.noise_std = float(noise_std)
        self.experts = nn.ModuleList([_safe_clone_module(base_head) for _ in range(self.num_experts)])

        if self.noise_std > 0 and self.num_experts > 1:
            for i in range(1, self.num_experts):
                level_noise_std = self._expert_noise_std(i)
                self._perturb_expert_(self.experts[i], level_noise_std)

        gate_init = torch.zeros(self.num_experts)
        if gate_learnable:
            self.gate_logits = nn.Parameter(gate_init)
        else:
            self.register_buffer('gate_logits', gate_init)

    @staticmethod
    def _extract_logits(out):
        if isinstance(out, (tuple, list)):
            return out[0]
        return out

    def _expert_noise_std(self, expert_idx: int) -> float:
        # Gaussian noise scale grows with expert index: 0, 1x, 2x, ...
        return self.noise_std * float(expert_idx)

    @staticmethod
    def _perturb_expert_(expert: nn.Module, noise_std: float):
        with torch.no_grad():
            for p in expert.parameters():
                if p.requires_grad:
                    p.add_(torch.randn_like(p) * noise_std)

    def forward(self, *args, **kwargs):
        expert_logits = []
        for expert in self.experts:
            out = expert(*args, **kwargs)
            expert_logits.append(self._extract_logits(out))

        stacked = torch.stack(expert_logits, dim=0)  # [K, ...]
        weights = torch.softmax(self.gate_logits, dim=0)
        weights = weights.view(self.num_experts, *([1] * (stacked.dim() - 1)))

        fused = (stacked * weights).sum(dim=0)
        return fused, stacked




class GRPOModel(nn.Module):
    def __init__(self, enc, head, args):
        super().__init__()
        self.enc = enc
        self.moe_num_experts = int(getattr(args, 'moe_num_experts', 4))
        self.moe_noise_std = float(getattr(args, 'moe_noise_std', 1e-3))
        self.moe_gate_learnable = bool(getattr(args, 'moe_gate_learnable', True))

        init_ckpt = getattr(args, 'ckpt', '')
        if isinstance(init_ckpt, str) and init_ckpt != '':
            self._load_init_weights(self.enc, head, init_ckpt)

        self.head = PerturbedHeadMoE(
            base_head=head,
            num_experts=self.moe_num_experts,
            noise_std=self.moe_noise_std,
            gate_learnable=self.moe_gate_learnable,
        )
        self.old_enc = _safe_clone_module(self.enc)
        self.old_head = _safe_clone_module(self.head)

        self.epsilon = float(getattr(args, 'epsilon', 0.2))
        self.class_num = int(getattr(args, 'class_num', getattr(args, 'num_classes', 13)))
        self.softmax = nn.Softmax(dim=-1)
        self.multi_scale = bool(getattr(args, 'multi_scale', False))

        self.ignore_index = int(getattr(args, 'ignore_index', -1))
        self.grpo_weight = float(getattr(args, 'grpo_weight', 0.1))
        self.expert_tau = float(getattr(args, 'expert_tau', 1.0))
        self.expert_iou_weight = float(getattr(args, 'expert_iou_weight', 0.5))


        rewards = torch.zeros(self.class_num, self.class_num)
        for i in range(self.class_num):
            rewards[i, i] = float(self.class_num)

        self.register_buffer("rewards", rewards)


    @torch.no_grad()
    def sync_old_model(self):
        self.old_enc.load_state_dict(self.enc.state_dict())
        self.old_head.load_state_dict(self.head.state_dict())

        self.old_enc.eval()
        self.old_head.eval()

        for p in self.old_enc.parameters():
            p.requires_grad_(False)
        for p in self.old_head.parameters():
            p.requires_grad_(False)

    @staticmethod
    def _extract_ckpt_state(ckpt_state):
        if isinstance(ckpt_state, dict):
            if 'student' in ckpt_state:
                return ckpt_state['student']
            if 'model' in ckpt_state:
                return ckpt_state['model']
            if 'state_dict' in ckpt_state:
                return ckpt_state['state_dict']
        return ckpt_state

    @staticmethod
    def _normalize_ckpt_key(key: str) -> str:
        if key.startswith('module.'):
            key = key[7:]
        if key.startswith('head.experts.0.'):
            key = 'head.' + key[len('head.experts.0.'):]
        return key

    @classmethod
    def _split_init_states(cls, state_dict):
        enc_state = {}
        head_state = {}

        for k, v in state_dict.items():
            if not isinstance(k, str):
                continue

            nk = cls._normalize_ckpt_key(k)

            # Route 1: backbone -> enc
            if nk.startswith('head.backbone.'):
                enc_state[nk[len('head.backbone.'):]] = v
            elif nk.startswith('backbone.'):
                enc_state[nk[len('backbone.'):]] = v
            elif nk.startswith('enc.'):
                enc_state[nk[len('enc.'):]] = v

            # Route 2: ce -> head.ce
            if nk.startswith('head.ce.'):
                head_state['ce.' + nk[len('head.ce.'):]] = v
            elif nk.startswith('ce.'):
                head_state[nk] = v

            # Route 3: head -> head.head
            if nk.startswith('head.head.'):
                head_state['head.' + nk[len('head.head.'):]] = v
            elif nk.startswith('head.'):
                tail = nk[len('head.'):]
                if tail.startswith('backbone.'):
                    continue
                if tail.startswith('ce.'):
                    head_state['ce.' + tail[len('ce.'):]] = v
                elif tail.startswith('head.'):
                    head_state['head.' + tail[len('head.'):]] = v
                else:
                    head_state['head.' + tail] = v

        return enc_state, head_state

    @staticmethod
    def _load_module_state(module, state_dict, module_name, ckpt_path):
        if state_dict is None:
            return
        incompatible = module.load_state_dict(state_dict, strict=False)
        logging.info(f'Init-load {module_name} from {ckpt_path}')
        if len(incompatible.missing_keys) > 0:
            logging.warning(f'[{module_name}] missing_keys: {len(incompatible.missing_keys)}')
        if len(incompatible.unexpected_keys) > 0:
            logging.warning(f'[{module_name}] unexpected_keys: {len(incompatible.unexpected_keys)}')

    def _load_task_head_state(self, head, head_state, ckpt_path):
        grouped_state = {}
        for k, v in head_state.items():
            if not isinstance(k, str) or '.' not in k:
                continue
            prefix, suffix = k.split('.', 1)
            grouped_state.setdefault(prefix, {})[suffix] = v

        loaded_any = False
        for prefix, sub_state in grouped_state.items():
            if hasattr(head, prefix):
                self._load_module_state(getattr(head, prefix), sub_state, f'head.{prefix}', ckpt_path)
                loaded_any = True

        if not loaded_any:
            self._load_module_state(head, head_state, 'head', ckpt_path)

    def _load_init_weights(self, enc, head, ckpt_path):
        if not os.path.exists(ckpt_path):
            logging.warning(f'Init-load checkpoint not found: {ckpt_path}')
            return

        ckpt_state = torch.load(ckpt_path, map_location='cpu', weights_only=False)
        state_dict = self._extract_ckpt_state(ckpt_state)
        if not isinstance(state_dict, dict):
            logging.warning(f'Init-load checkpoint has invalid state_dict: {ckpt_path}')
            return

        enc_state, head_state = self._split_init_states(state_dict)
        if len(enc_state) == 0:
            enc_state = state_dict
        self._load_module_state(enc, enc_state, 'enc', ckpt_path)

        if len(head_state) == 0:
            head_state = state_dict
        self._load_task_head_state(head, head_state, ckpt_path)


    @staticmethod
    def _extract_logits(out):
        if isinstance(out, (tuple, list)):
            return out[0]
        return out


    def _forward(self, enc, head, cam_points):
        p = cam_points.p
        f = cam_points.f
        f_cam = cam_points.f_cam

        f, diff = enc(p, f, f_cam, cam_points)
        head_out = head(cam_points, f)

        if isinstance(head_out, (tuple, list)):
            fused_logits, expert_logits = head_out
        else:
            fused_logits = head_out
            expert_logits = None

        return fused_logits, expert_logits, diff


    def forward(self, cam_points):
        fused_logits, _, diff = self._forward(self.enc, self.head, cam_points)
        return fused_logits, diff



    
    def seg_compute_loss(self, cam_points):
        target = cam_points.y.long()
        ignore_index = int(getattr(self, "ignore_index", -1))
        grpo_weight = float(getattr(self, "grpo_weight", 0.1))
        expert_tau = float(getattr(self, "expert_tau", 1.0))
        expert_iou_weight = float(getattr(self, "expert_iou_weight", 0.5))

        # old policy: only for advantage / reward / ratio denominator
        with torch.no_grad():
            old_fused, old_expert_logits, _ = self._forward(
                self.old_enc, self.old_head, cam_points
            )

            class_adv, valid = seg_grpo_rm_class_advantages_moe(
                old_expert_logits,
                target,
                self.class_num,
                ignore_index=ignore_index,
            )

            expert_scores = seg_expert_scores(
                old_expert_logits,
                target,
                ignore_index=ignore_index,
                iou_weight=expert_iou_weight,
            )

            expert_weights = F.softmax(expert_scores / expert_tau, dim=0)  # [K]

        # current policy
        fused_logits, expert_logits, _ = self._forward(
            self.enc, self.head, cam_points
        )

        # supervised CE on fused logits
        loss_ce = F.cross_entropy(fused_logits[valid], target[valid])

        # GRPO-RM loss on class dimension C for each expert K
        logp = F.log_softmax(expert_logits, dim=-1)
        old_logp = F.log_softmax(old_expert_logits, dim=-1)

        ratio = torch.exp(logp - old_logp)
        ratio_clip = torch.clamp(
            ratio,
            1.0 - self.epsilon,
            1.0 + self.epsilon,
        )

        loss_grpo = -torch.min(
            ratio * class_adv,
            ratio_clip * class_adv,
        )  # [K, N, C]

        # valid points only, then get per-expert loss
        loss_grpo = loss_grpo[:, valid, :].mean(dim=(1, 2))  # [K]

        # K-dimension expert reward fusion
        loss_grpo = (expert_weights * loss_grpo).sum()

        loss = loss_ce + grpo_weight * loss_grpo
        return loss


    def cls_compute_loss(self, cam_points):
        target = cam_points.y.long()
        grpo_weight = float(getattr(self, "grpo_weight", 0.1))
        expert_tau = float(getattr(self, "expert_tau", 1.0))

        with torch.no_grad():
            old_fused, old_expert_logits, _ = self._forward(
                self.old_enc, self.old_head, cam_points
            )

            if old_expert_logits is None:
                raise RuntimeError("old_head must return expert logits for GRPO.")

            class_adv = cls_grpo_rm_class_advantages_moe(
                old_expert_logits,
                target,
                self.class_num,
            )  # [K, B, C]

            expert_scores = cls_expert_scores(
                old_expert_logits,
                target,
            )  # [K]

            expert_weights = F.softmax(expert_scores / expert_tau, dim=0)  # [K]

        fused_logits, expert_logits, _ = self._forward(
            self.enc, self.head, cam_points
        )

        if expert_logits is None:
            raise RuntimeError("head must return expert logits for GRPO.")

        loss_ce = F.cross_entropy(fused_logits, target)

        logp = F.log_softmax(expert_logits, dim=-1)
        old_logp = F.log_softmax(old_expert_logits, dim=-1)

        ratio = torch.exp(logp - old_logp)
        ratio_clip = torch.clamp(
            ratio,
            1.0 - self.epsilon,
            1.0 + self.epsilon,
        )

        loss_grpo = -torch.min(
            ratio * class_adv,
            ratio_clip * class_adv,
        )  # [K, B, C]

        loss_grpo = loss_grpo.mean(dim=(1, 2))  # [K]
        loss_grpo = (expert_weights * loss_grpo).sum()

        return loss_ce + grpo_weight * loss_grpo

