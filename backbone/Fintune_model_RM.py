import copy

import torch
import torch.nn as nn
import torch.nn.functional as F
import io


def accuracy_reward(targets, rewards):
    targets = targets.reshape(-1) # [BL]
    return rewards[targets.long()] # 结果是 [BL, num_classes]

def clustering_reward(prob):
    # prob shape: [BL, num_classes]
    return -prob # 直接返回，不需要 reshape，保持 [BL, C]


def compute_advantages(prob, targets, rewards_matrix, valid_mask):
    """
    prob: [BL, C] - 概率分布
    targets: [BL] - 真实标签
    rewards_matrix: [C, C] - 预设奖励矩阵 [cite: 554, 566]
    valid_mask: [BL] - 布尔遮罩，True 表示有效点
    """
    # 1. 计算所有点的基础奖励 [cite: 646]
    # Accuracy Reward (r1) + Uniformity Reward (r2)
    r1 = rewards_matrix[targets.long()] # [BL, C]
    r2 = -prob # [BL, C] [cite: 614]
    total_reward = r1 + r2 # [BL, C] [cite: 646]
    
    # 2. 初始化优势矩阵为 0
    advantages = torch.zeros_like(total_reward) # [BL, C]
    
    # 3. 仅对有效点进行组内归一化计算 [cite: 522]
    if valid_mask.any():
        valid_rewards = total_reward[valid_mask] # [N_valid, C]
        
        # 在类别维度(dim=1)计算每个有效点的组内统计量
        mean_r = valid_rewards.mean(dim=1, keepdim=True) # [N_valid, 1]
        std_r = valid_rewards.std(dim=1, keepdim=True)   # [N_valid, 1]
        
        # 计算相对优势 [cite: 327, 522]
        advantages[valid_mask] = (valid_rewards - mean_r) / (std_r + 1e-6)
        
    return advantages # 被忽略点的优势值为 0，不会产生梯度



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
        self.class_num = getattr(args, 'class_num', 13)
        self.grpo_weight = getattr(args, 'grpo_weight', 0.05)
        self.ignore_index = getattr(args, 'ignore_index', -100)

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
            old_logits = torch.nan_to_num(old_logits, nan=0.0, posinf=1e4, neginf=-1e4)

            old_probs = F.softmax(old_logits, dim=-1)
            advantages = compute_advantages(
                old_probs,
                target,
                self.rewards,
                valid_mask,
            )
            old_logps = F.log_softmax(old_logits, dim=-1)

        pred = self._forward(self.model, cam_points)
        pred = torch.nan_to_num(pred, nan=0.0, posinf=1e4, neginf=-1e4)

        ce_loss = F.cross_entropy(
            pred,
            target,
            ignore_index=ignore_index,
        )

        logps = F.log_softmax(pred, dim=-1)

        log_ratio = logps - old_logps
        log_ratio = torch.clamp(log_ratio, -3.0, 3.0)
        ratio = torch.exp(log_ratio)

        ratio_clip = torch.clamp(
            ratio,
            1.0 - self.epsilon,
            1.0 + self.epsilon,
        )

        surr1 = ratio * advantages
        surr2 = ratio_clip * advantages

        per_point_loss = -torch.min(surr1, surr2).sum(dim=-1)

        if valid_mask.any():
            grpo_loss = per_point_loss[valid_mask].mean()
        else:
            grpo_loss = pred.sum() * 0.0

        # total_loss = ce_loss + self.grpo_weight * grpo_loss
        # return total_loss, pred

        return ce_loss + self.grpo_weight * grpo_loss, pred