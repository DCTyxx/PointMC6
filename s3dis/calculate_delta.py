import __init__

import argparse
import logging
import time
import os
from glob import glob

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
# 新增必要的计算库
import scipy.sparse
from scipy.sparse.csgraph import shortest_path
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader
from tqdm import tqdm

from s3dis.configs import model_configs
from s3dis.dataset_base import S3DIS, s3dis_collate_fn
from utils.config import EasyConfig

# ==========================================
# 1. 新增：HyperbolicMetric 计算类
# ==========================================
class HyperbolicMetric:
    def __init__(self, device):
        self.device = device

    def compute(self, points, k=10, num_samples=50000):
        """
        计算单个点云片段的相对 Delta (NaN 修复版)
        """
        # --- 1. 数据清洗与格式化 ---
        if isinstance(points, torch.Tensor):
            points = points.float().detach().cpu().numpy()
        
        # 移除输入数据本身可能含有的 NaN/Inf
        if not np.isfinite(points).all():
            return None
            
        # S3DIS Block 有时会有重复点，去重以防万一
        # (如果很慢可以注释掉 unique，但在 debug 阶段建议保留)
        points = np.unique(points, axis=0) 

        N_total = points.shape[0]
        
        # 极端情况：点太少，根本构不成拓扑
        if N_total < 10: 
            return None

        # --- 2. 降采样 (保持拓扑骨架) ---
        if N_total > 5000:
            # 计算目标点数：原先的 50%
            target_N = int(N_total * 0.5)
            
            # 双重保险：确保不低于安全下限
            target_N = max(target_N, 5000)
            
            # 执行随机降采样
            idx = np.random.choice(N_total, target_N, replace=False)
            points = points[idx]
            
        N = points.shape[0]
        points_tensor = torch.tensor(points, dtype=torch.float32, device=self.device)

        # --- 3. 构建 k-NN 图 ---
        # 增加 k 值：防止稀疏点云断裂成太多小碎片
        safe_k = min(k + 5, N - 1) 
        
        dists = torch.cdist(points_tensor, points_tensor)
        knn_vals, knn_inds = torch.topk(dists, safe_k + 1, largest=False)
        
        src = torch.arange(N, device=self.device).unsqueeze(1).expand(N, safe_k+1).flatten().cpu().numpy()
        dst = knn_inds.flatten().cpu().numpy()
        weights = knn_vals.flatten().cpu().numpy()
        
        # 确保权重是一个极小正数，避免 0 距离导致的除以零隐患
        weights = np.maximum(weights, 1e-6) 
        
        adj = scipy.sparse.csr_matrix((weights, (src, dst)), shape=(N, N))

        # --- 4. 关键修复：严格提取最大连通分量 ---
        # 使用 scipy 查找连通分量
        n_components, labels = scipy.sparse.csgraph.connected_components(adj, directed=False)
        
        if n_components > 1:
            # 找到最大的那个簇
            unique, counts = np.unique(labels, return_counts=True)
            largest_component_label = unique[np.argmax(counts)]
            valid_indices = np.where(labels == largest_component_label)[0]
            
            # 只保留最大连通分量的点
            # 重新切分邻接矩阵 (Subgraph)
            adj = adj[valid_indices][:, valid_indices]
            N = adj.shape[0]
        
        # 再次检查：如果最大连通分量还是太小 (<4)，无法计算四点条件
        if N < 4:
            return None

        # --- 5. 计算全源最短路径 (APSP) ---
        # 因为已经提取了连通分量，理论上不会有 inf
        dist_matrix = shortest_path(adj, method='auto', directed=False, unweighted=False)
        
        # 双重保险：检查是否有遗漏的 inf (NaN 的万恶之源)
        if np.isinf(dist_matrix).any():
            return None

        # --- 6. 计算 Delta (GPU) ---
        D = torch.from_numpy(dist_matrix).float().to(self.device)
        diameter = torch.max(D).item()
        
        # 修复除以零：如果图非常小或所有点重合，直径可能极小
        if diameter < 1e-4:
            return None

        # 动态调整采样数：如果点很少，不需要采 50000 次，全排列都没那么多
        max_possible_quads = N # 粗略估计
        real_samples = num_samples
        if N < 100:
            real_samples = min(num_samples, 1000)

        quad_indices = torch.randint(0, N, (real_samples, 4), device=self.device)
        x, y, z, w = quad_indices[:, 0], quad_indices[:, 1], quad_indices[:, 2], quad_indices[:, 3]
        
        # 排除重复点的采样 (x!=y!=z!=w)，虽然概率低，但为了严谨
        # 实际上在大规模采样中，重复点只会导致 delta=0，不会导致 NaN，所以这一步可略过以提速
        
        S1 = D[x, y] + D[z, w]
        S2 = D[x, z] + D[y, w]
        S3 = D[x, w] + D[y, z]
        
        S_stack = torch.stack([S1, S2, S3], dim=1)
        top2, _ = torch.topk(S_stack, 2, dim=1)
        
        # 计算 delta
        deltas = (top2[:, 0] - top2[:, 1]) / 2.0
        
        mean_delta = torch.mean(deltas).item()
        rel_delta = 2 * mean_delta / diameter
        
        # 最后一道防线
        if np.isnan(rel_delta):
            return None

        # 清理
        del D, points_tensor
        return rel_delta

def main(cfg):
    # 配置 Logger
    logger = logging.getLogger('s3dis_hyperbolic')
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        console = logging.StreamHandler()
        logger.addHandler(console)
    
    logger.info("初始化 DataLoader...")

    # 初始化 Dataset 和 DataLoader
    # 注意：这里 train=True，warmup=False 
    # S3DIS Dataset 通常会把房间切成 block (例如 1m x 1m 或 1.5m x 1.5m)
    dataset = S3DIS(
        dataset_dir=cfg.dataset,
        area=f'!{cfg.val_area}',
        loop=cfg.train_loop,
        train=True,
        warmup=False,
        voxel_max=cfg.model_cfg.train_cfg.voxel_max,
        k=cfg.model_cfg.train_cfg.k,
        grid_size=cfg.model_cfg.train_cfg.grid_size,
        alpha=cfg.model_cfg.train_cfg.alpha,
        batch_size=cfg.batch_size,
        cam_opts=cfg.model_cfg.train_cfg.cam_opts,
        device=cfg.device
    )

    train_loader = DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        collate_fn=s3dis_collate_fn,
        shuffle=True, # 随机打乱，保证采样的多样性
        pin_memory=True,
        persistent_workers=True,
        drop_last=False, # 评估时不要丢弃最后的数据
        num_workers=cfg.num_workers,
    )
    
    # 初始化计算器
    # 注意：cfg.device 可能是 int (如 3)，需要转为 torch.device
    device_str = f'cuda:{cfg.device}' if torch.cuda.is_available() and cfg.device >= 0 else 'cpu'
    evaluator = HyperbolicMetric(device=device_str)
    
    delta_results = []
    logger.info(f"开始计算 Delta-Hyperbolicity (Batch Size: {cfg.batch_size})...")
    
    # 限制总处理的 Batch 数，防止跑太久（S3DIS 切块后数量巨大）
    # 如果想跑全量数据，可以去掉 max_batches 限制
    max_batches = 500 
    
    # 使用 tqdm 包装 loader
    pbar = tqdm(train_loader, total=min(len(train_loader), max_batches))
    
    for i, data in enumerate(pbar):
        if i >= max_batches:
            break
            
        # S3DIS Collate fn 返回的 data 通常是一个对象
        # data.p 通常是点坐标。
        # 这里需要注意 data.p 的结构：
        # 情况 A: List[Tensor] -> 每个元素是一个 batch 的点云
        # 情况 B: Tensor (B, N, 3) -> 堆叠的 Tensor
        # 情况 C: Tensor (Total_N, 3) + Batch_Index -> 稀疏格式
        
        xyz_batch = data.p 
        
        # 兼容性处理：将 batch 数据拆解为单个点云进行计算
        current_batch_deltas = []
        
        if isinstance(xyz_batch, list):
            # 列表形式
            for p in xyz_batch:
                val = evaluator.compute(p, k=24)
                if val is not None:
                    current_batch_deltas.append(val)
                    valid_count += 1
                else:
                    nan_count += 1 # 统计无效数据
                
        elif isinstance(xyz_batch, torch.Tensor):
            if xyz_batch.dim() == 3: # (B, N, 3)
                for b in range(xyz_batch.shape[0]):
                    val = evaluator.compute(xyz_batch[b], k=24)
                    if val is not None:
                        current_batch_deltas.append(val)
            elif xyz_batch.dim() == 2: 
                # (Total_N, 3) 这种情况通常伴随 offset 或 batch_idx，这里简化处理
                # 如果代码走到这里说明可能是单张图，或者需要 batch_idx 分割
                # 暂时尝试直接算（可能是一个巨大的融合点云，或者 batch=1）
                val = evaluator.compute(xyz_batch, k=24)
                if val is not None:
                    current_batch_deltas.append(val)

        # 收集结果
        delta_results.extend(current_batch_deltas)
        
        # 更新进度条描述
        if len(delta_results) > 0:
            avg_now = sum(delta_results) / len(delta_results)
            pbar.set_description(f"Avg Rel Delta: {avg_now:.4f}")

    # ==========================================
    # 3. 统计与保存
    # ==========================================
    delta_results = np.array(delta_results)
    
    if len(delta_results) == 0:
        logger.error("未计算出任何有效结果，请检查数据加载或显存。")
        return

    mean_val = np.mean(delta_results)
    std_val = np.std(delta_results)
    
    print("\n" + "="*40)
    print(f"S3DIS 数据集双曲性分析完成")
    print(f"有效样本数 (Block数量): {len(delta_results)}")
    print(f"平均相对 Delta (越低越双曲): {mean_val:.4f}")
    print(f"标准差: {std_val:.4f}")
    print("="*40 + "\n")

    # 保存结果到 npy，方便后续画论文图
    save_path = f's3dis_delta_stats_area_{cfg.val_area}.npy'
    np.save(save_path, delta_results)
    logger.info(f"原始数据已保存至: {save_path}")
    
    # 简单绘图
    try:
        plt.figure(figsize=(8, 5))
        plt.hist(delta_results, bins=50, color='royalblue', alpha=0.7, edgecolor='black')
        plt.axvline(mean_val, color='red', linestyle='--', label=f'Mean: {mean_val:.3f}')
        plt.title(f'S3DIS (Area !{cfg.val_area}) Delta-Hyperbolicity Distribution')
        plt.xlabel('Relative $\delta$')
        plt.ylabel('Count')
        plt.legend()
        plt.savefig(f's3dis_delta_hist_area_{cfg.val_area}.png')
        logger.info(f"直方图已保存至: s3dis_delta_hist_area_{cfg.val_area}.png")
    except Exception as e:
        logger.warning(f"绘图失败 (可能是无图形界面环境): {e}")


if __name__ == '__main__':

    # import multiprocessing as mp
    # mp.set_start_method('spawn', force=True)

    parser = argparse.ArgumentParser('s3dis training')
    # for prepare
    parser.add_argument('--exp', type=str, required=False, default='s3dis')
    # 既然是分析，mode 默认保持 train 或者你可以加一个 'analysis'，这里复用 train 逻辑即可
    parser.add_argument('--mode', type=str, required=False, default='train', choices=['train', 'finetune', 'resume'])
    parser.add_argument('--ckpt', type=str, required=False, default='')
    parser.add_argument('--seed', type=int, required=False, default=np.random.randint(1, 10000))
    parser.add_argument('--model_size', type=str, required=False, default='l',
                        choices=['s', 'l', 'c'])

    # for dataset
    parser.add_argument('--dataset', type=str, required=False, default='/mnt/data/0/xxyu/data/s3dis')
    # loop 可以设小一点，我们不需要跑很多轮，跑一轮数据集即可
    parser.add_argument('--train_loop', type=int, required=False, default=1) 
    parser.add_argument('--val_loop', type=int, required=False, default=1)
    parser.add_argument('--val_area', type=str, required=False, default='5')
    parser.add_argument('--batch_size', type=int, required=False, default=1)
    parser.add_argument('--num_workers', type=int, required=False, default=8) # 稍微调小一点防止卡顿

    # for train (参数保留，但不会用到 loss 和 optimizer)
    parser.add_argument('--epochs', type=int, required=False, default=150)
    parser.add_argument("--warmup_epochs", type=int, required=False, default=10)
    parser.add_argument("--lr", type=float, required=False, default=1e-3)
    parser.add_argument("--lr_decay", type=float, required=False, default=1.)
    parser.add_argument("--decay", type=float, required=False, default=0.05)
    parser.add_argument("--ls", type=float, required=False, default=0.2)
    parser.add_argument("--no_amp", action='store_true')

    # for validate
    parser.add_argument('--val_freq', type=int, required=False, default=1)

    # for model
    parser.add_argument("--use_cp", action='store_true')

    parser.add_argument("--add_info", type=str, required=False, default='')
    parser.add_argument("--device", type=int, required=False, default=0) # 默认改回 0 号卡
    parser.add_argument("--alpha", type=float, required=False, default=1)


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
    cfg.num_classes = 13
    cfg.ignore_index = -100

    main(cfg)