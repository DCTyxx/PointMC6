# 构建一个用于衡量点云重要性的模块，输入为神经网络点云特征，点云手工特征，输出为每个点的重要性分数

import torch
import torch.nn as nn

import time
import torch.nn.functional as F

from backbone.modules import index_points
from pytorch3d.ops import knn_points
from pointnet2_ops import pointnet2_utils
from .serialization import Point


def offset_to_batch(offset, feature):
    """
    :param offset: [B+1] 每个batch的起始位置
    :param feature: [N, C] 特征
    :return: [B, max_len, C] 每个batch的特征，长度不足的部分用0填充
    """
    lengths = offset[1:] - offset[:-1]
    B = lengths.numel()
    max_len = lengths.max().item()
    N = feature.size(0)

    batch_ids = torch.repeat_interleave(torch.arange(B, device=feature.device), lengths)
    starts = torch.repeat_interleave(offset[:-1], lengths)
    local_ids = torch.arange(N, device=feature.device) - starts
    pad_feature = torch.zeros(B, max_len, feature.size(1), device=feature.device, dtype=feature.dtype)
    pad_feature[batch_ids, local_ids] = feature
    mask = torch.arange(max_len, device=feature.device).unsqueeze(0) < lengths.unsqueeze(1)

    return pad_feature, mask


def batch_to_offset(batch_feature, offset):
    """
    Args:
        batch_feature: [B, max_len, C]
        offset: [B+1]

    Returns:
        feature: [N, C], where N = sum(offset[1:] - offset[:-1])
    """
    if not torch.is_tensor(offset):
        offset = torch.tensor(offset, device=batch_feature.device, dtype=torch.long)
    else:
        offset = offset.to(device=batch_feature.device, dtype=torch.long)

    lengths = offset[1:] - offset[:-1]   # [B]
    B = batch_feature.size(0)
    max_len = batch_feature.size(1)

    assert B == lengths.numel(), f"batch size mismatch: {B} vs {lengths.numel()}"

    local_ids = torch.arange(max_len, device=batch_feature.device).unsqueeze(0).expand(B, -1)
    mask = local_ids < lengths.unsqueeze(1)   # [B, max_len]

    feature = batch_feature[mask]   # [N, C]
    return feature



def downsample_to_clusters(
    xyz: torch.Tensor,
    feature: torch.Tensor,
    num_clusters: int,
    k_neighbors: int,
):
    """
    Downsample point cloud [B, N, 3] into K overlapping clusters.

    Args:
        xyz: [B, N, 3]
        num_clusters: K
        k_neighbors: M, points per cluster, 也是下采样的倍数

    Returns:
        centers:      [B, K, 3]
        center_idx:   [B, K]
        group_idx:    [B, K, M]
        grouped_xyz:  [B, K, M, 3]
        cluster_feat: [B, K, 3]   (mean pooled xyz feature)
    """
    B, N, _ = xyz.shape
    K = min(num_clusters, N)
    M = min(k_neighbors, N)

    # 1) FPS centers
    # center_idx = farthest_point_sample(xyz, K)         # [B, K]
    center_idx = pointnet2_utils.furthest_point_sample(xyz, K).long()
    centers = index_points(xyz, center_idx)            # [B, K, 3] 获得centers的坐标

    # 2) kNN grouping around each center
    #    clusters overlap naturally because different centers may share neighbors
    _, group_idx, _ = knn_points(centers, xyz, K = M)             # [B, K, M] 每个中心点对应的M个邻居的索引
    feature_grouped = index_points(feature, group_idx)   # [B, K, M, C] 每个中心点对应的M个邻居的特征

    # 3) 计算相对距离
    # grouped_xyz = index_points(xyz, group_idx)         # [B, K, M, 3] 每个中心点对应的M个邻居的坐标
    # relative_xyz = grouped_xyz - centers.unsqueeze(2)  # [B, K, M, 3] 每个邻居点的坐标减去中心点坐标，得到相对坐标
    # relative_xyz = relative_xyz.view(B, K, -1)                 # [B, K, M, 3] 保持形状不变

    # ADD
    cluster_feat = feature_grouped.mean(dim=2)
    # cluster_feat = torch.max(feature_grouped, dim=2)[0]  # [B, K, C] 每个中心点的特征由邻居特征的平均得到
    return centers, center_idx, cluster_feat



def three_nn_interpolate(
    xyz: torch.Tensor,
    centers: torch.Tensor,
    center_feat: torch.Tensor,
    eps: float = 1e-8,
):
    """
    Upsample cluster features back to point features by 3-NN interpolation.

    Args:
        xyz:         [B, N, 3]   original points
        centers:     [B, K, 3]   cluster centers
        center_feat: [B, K, C]   cluster/token features
        eps: float

    Returns:
        point_feat: [B, N, C]
    """
    _, K, _ = center_feat.shape
    dists, idx, _ = knn_points(xyz, centers, K = min(3, K))
    # inverse distance weights
    inv_dists = 1.0 / (dists + eps)               # [B, N, k]
    weight = inv_dists / inv_dists.sum(dim=-1, keepdim=True)
    # gather center features
    neighbor_feat = index_points(center_feat, idx)    # [B, N, k, C]
    # weighted sum
    point_feat = torch.sum(neighbor_feat * weight.unsqueeze(-1), dim=2)  # [B, N, C]
    return point_feat


def reverse_info(feature, info, offset):
    """
    Args:
        feature: [B, k, C]
            重要性分数最高的 k 个点的特征
        info: [top_idx, last_idx, lastk_neighbors_idx]
            top_idx: [B, k]
                top-k 点在 pad 后 max_len 空间中的索引
            last_idx: [B, m]
                其余 m 个点在 pad 后 max_len 空间中的索引
            cluster_centers: [B, m//k, 3]
                每个 centers 点对应坐标
            last_point: [B, m, 3]
                每个 last 点的坐标
        offset: [B+1]
            原始 batch 的 offset

    Returns:
        restored_feature_flat: [N, C]
            恢复到原始点云顺序后的特征(去掉 padding)
        restored_feature: [B, max_len, C]
            恢复到 pad 后空间的特征
    """

    top_idx, last_idx, cluster_centers, last_point, inv_order = info


    # 由于在 importance_module 的 forward 中，我们对输入的点云特征按照不同的 order 进行了多次 serialization，并将它们拼接在一起送入了 evaluate 模块进行重要性评估。因此，在 reverse_info 中，我们需要分别对每个 order 的输出进行反序列化，并将它们拼接回去，以恢复到原始点云的顺序。

    # feature_list = torch.split(feature, feature.size(1) // len(inv_order), dim=1)  # 将输入的 feature 按照 order 的数量分割成多个部分
    # f_mean = []
    # for i, f_part in enumerate(feature_list):
    #     f_restored = reverse_serialization(f_part, inv_order[i])
    #     f_mean.append(f_restored.unsqueeze(-1))
    # feature = torch.cat(f_mean, dim=-1).mean(dim=-1)


    top_k = top_idx.size(1)
    top_feature = feature[:, :top_k] # [B, top_k, C] 取出 top-k 的特征
    cluster_feature = feature[:, top_k:] # [B, last_k//nearby, C] 聚类得到的特征

    last_feature = three_nn_interpolate(last_point, cluster_centers, cluster_feature)

    # --------------------------------------------------
    # 恢复空间
    # --------------------------------------------------
    if not torch.is_tensor(offset):
        offset = torch.tensor(offset, device=feature.device, dtype=torch.long)
    else:
        offset = offset.to(device=feature.device, dtype=torch.long)

    lengths = offset[1:] - offset[:-1]   # [B]
    batch_size = top_idx.size(0)
    max_len = int(lengths.max().item())
    C = feature.size(-1)

    restored_feature = torch.zeros(
        batch_size, max_len, C,
        device=feature.device,
        dtype=feature.dtype
    )

    # --------------------------------------------------
    # 4. 先把 top-k 的 feature 回填回去
    #    top_idx: [B, k]
    #    feature: [B, k, C]
    # --------------------------------------------------
    restored_feature.scatter_(
        1,
        top_idx.unsqueeze(-1).expand(-1, -1, C),
        top_feature
    )

    # --------------------------------------------------
    # 5. 再把 last_feature 回填回去
    #    last_idx: [B, m]
    #    last_feature: [B, m, C]
    # --------------------------------------------------
    restored_feature.scatter_(
        1,
        last_idx.unsqueeze(-1).expand(-1, -1, C),
        last_feature
    )

    # 根据offset将f重新拼接回去
    f = batch_to_offset(restored_feature, offset)
    return f


def keep_loss(keep_score, curvature):
    """
    计算高曲率覆盖率损失

    Args:
        keep_score: [B, max_len] 重要性分数
        curvature: [B, max_len] 曲率

    Returns:
        loss: 标量损失值
    """
    # 这里我们简单地使用均方误差作为损失函数
    Cov_keep = (keep_score * curvature).sum(dim=1) / (curvature.sum(dim=1) + 1e-8)  # [B]
    loss = 1 - Cov_keep  # 希望覆盖率越高越好，所以用1减去平均覆盖率作为损失
    return loss.mean()


def ctx_loss(keep_score, curvature):
    """
    计算低曲率区域覆盖率损失

    Args:
        keep_score: [B, max_len] 重要性分数
        curvature: [B, max_len] 曲率

    Returns:
        loss: 标量损失值
    """
    ctx_score = 1 - keep_score  # [B, max_len] 低重要性分数，代表上下文覆盖率
    Cov_ctx = (ctx_score * curvature).sum(dim=1) / (ctx_score.sum(dim=1) + 1e-8)  # [B]
    loss = Cov_ctx  # 希望上下文覆盖率越低越好，所以直接用平均覆盖率作为损失
    return loss.mean()


def ctx_smoothness_loss(
    token_centers: torch.Tensor,
    p_keep: torch.Tensor,
    curvature: torch.Tensor,
    k: int = 8,
    sigma_x: float = 0.2,
    sigma_k: float = 0.2,
    low_curv_boost: bool = True,
    eps: float = 1e-8,
) -> torch.Tensor:
    """
    Smoothness loss on p_ctx = 1 - p_keep.

    Args:
        token_centers: [B, Nt, 3]       token centers
        p_keep: [B, Nt]                 keep probabilities in [0,1]
        curvature: [B, Nt]              normalized curvature in [0,1]
        k: int                          knn graph size
        sigma_x: float                  spatial bandwidth
        sigma_k: float                  curvature bandwidth
        low_curv_boost: bool            whether to emphasize low-curvature regions
        eps: float

    Returns:
        loss: scalar
    """
    # ctx probability
    p_ctx = 1.0 - p_keep  # [B, Nt]

    # knn graph
    dist2, idx, _ = knn_points(token_centers, token_centers, K=k)  # [B, Nt, k]

    # nbr_centers = index_points(token_centers, idx)  # [B, Nt, k, 3] 每个中心点对应的k个邻居的坐标
    nbr_curv = index_points(curvature.unsqueeze(-1), idx).squeeze(-1)  # [B, Nt, k]  曲率
    nbr_p_ctx = index_points(p_ctx.unsqueeze(-1), idx).squeeze(-1)  # [B, Nt, k] 重要性分数

    # center_expand = centers.unsqueeze(2)      # [B, Nt, 1, 3]
    curv_expand = curvature.unsqueeze(-1)     # [B, Nt, 1]
    p_ctx_expand = p_ctx.unsqueeze(-1)        # [B, Nt, 1]

    # squared distances
    
    curv_diff2 = (curv_expand - nbr_curv) ** 2                     # [B, Nt, k]
    prob_diff2 = (p_ctx_expand - nbr_p_ctx) ** 2                   # [B, Nt, k]

    # weights: spatial proximity + curvature similarity
    A = torch.exp(-dist2 / (sigma_x ** 2 + eps)) * \
        torch.exp(-curv_diff2 / (sigma_k ** 2 + eps))              # [B, Nt, k]

    # emphasize low-curvature regions
    if low_curv_boost:
        low_mask = 1.0 - torch.maximum(curv_expand, nbr_curv)      # [B, Nt, k]
        A = A * low_mask.clamp(min=0.0)

    loss = (A * prob_diff2).sum() / (A.sum() + eps)
    return loss



# 序列化
def serialization(pos, feat=None, x_res=None, order="z", layers_outputs=[], grid_size=0.02):
    bs, n_p, _ = pos.size()
    if not isinstance(order, list):
        order = [order]

    scaled_coord = pos / grid_size
    grid_coord = torch.floor(scaled_coord).to(torch.int64)
    min_coord = grid_coord.min(dim=1, keepdim=True)[0]
    grid_coord = grid_coord - min_coord

    batch_idx = torch.arange(0, pos.shape[0], 1.0).unsqueeze(1).repeat(1, pos.shape[1]).to(torch.int64).to(pos.device)

    point_dict = {'batch': batch_idx.flatten(), 'grid_coord': grid_coord.flatten(0, 1), }
    point_dict = Point(**point_dict)
    point_dict.serialization(order=order)

    order = point_dict.serialized_order
    inverse_order = point_dict.serialized_inverse

    pos = pos.flatten(0, 1)[order].reshape(bs, n_p, -1).contiguous()
    if feat is not None:
        feat = feat.flatten(0, 1)[order].reshape(bs, n_p, -1).contiguous()
    if x_res is not None:
        x_res = x_res.flatten(0, 1)[order].reshape(bs, n_p, -1).contiguous()

    for i in range(len(layers_outputs)):
        layers_outputs[i] = layers_outputs[i].flatten(0, 1)[order].reshape(bs, n_p, -1).contiguous()
    return pos, order, inverse_order, feat, x_res



def reverse_serialization(feat, inverse_order):
    bs, n_p, _ = feat.size()
    feat = feat.flatten(0, 1)[inverse_order].reshape(bs, n_p, -1).contiguous()
    return feat



def apply_OrderScale(x, gamma, beta):
    assert gamma.shape == beta.shape
    if x.shape[-1] == gamma.shape[0]:
        return x * gamma + beta
    elif x.shape[1] == gamma.shape[0]:
        return x * gamma.view(1, -1, 1, 1) + beta.view(1, -1, 1, 1)
    else:
        raise ValueError('the input tensor shape does not match the shape of the scale factor.')


def serialization_func(p, x, x_res, order, layers_outputs=[]):
    p, order, inverse_order, x, x_res = serialization(p, x, x_res=x_res, order=order,
                                                      layers_outputs=layers_outputs,
                                                      grid_size=0.02)
    return p, order, inverse_order, x, x_res



class ImportanceScore(nn.Module):

    def __init__(self,
                 channels: int,
                 bn_momentum: float,
                 compression_ratio: float = 0.8,
                 nearby_points: int = 8,
                 alpha: float = 0.5,
                 beta: float = 0.5,
                 hyper_keep: float = 0.05,
                 hyper_ctx: float = 0.5,
                 hyper_smooth: float = 0.1,
                 order_list: list = ['hilbert'],
                 **kwargs,
                 ):
        super().__init__()
        self.compression_ratio = compression_ratio
        self.nearby_points = nearby_points
        self.alpha = alpha
        self.beta = beta
        self.hyper_keep = hyper_keep
        self.hyper_ctx = hyper_ctx
        self.hyper_smooth = hyper_smooth
        self.order_list = order_list

        self.evaluate = nn.Sequential(
            nn.Linear(channels + 1, 128),
            nn.BatchNorm1d(128, momentum=bn_momentum),
            nn.ReLU(inplace=True),
            nn.Linear(128, 2),
        )
        
    def forward(self, point, f, curvature, cvf, offset, tau=1.0, hard=False):
        """
        :param point: [N, 3] 点云坐标
        :param f: [N, channels] 特征
        :param curvature: [N] 曲率
        :param cvf: [N, channels] 相机看到的内容特征
        :param offset: [N] 偏移量
        :return: [N, channels] 特征
        """
        assert len(point.shape) == 2
        assert len(f.shape) == 2
        assert len(curvature.shape) == 1
        assert len(cvf.shape) == 2

        # 获得batch的特征和mask
        pad_point, mask = offset_to_batch(offset, point)
        pad_f, _ = offset_to_batch(offset, f)
        pad_curvature, _ = offset_to_batch(offset, curvature.unsqueeze(-1))
        pad_cvf, _ = offset_to_batch(offset, cvf)
        

        # 将batch的特征和曲率进行拼接，得到每个batch的特征
        batch_f = torch.cat([pad_f, pad_curvature], dim=-1) # [B, max_len, channels+1]
        batch_f_l = batch_f.view(-1, batch_f.size(-1)) # [B*max_len, channels+1]
        # 写一个评价函数，根据特征和曲率计算每个点的重要性分数
        importance_score = self.evaluate(batch_f_l) # [B*max_len, 2]
        # importance_score = importance_score.sigmoid() # [B*max_len, 2] 将重要性分数映射到0-1之间
        importance_score = importance_score.view(batch_f.size(0), batch_f.size(1), 2) # [B, max_len, 2]
        # importance_score = importance_score.view(batch_f.size(0), batch_f.size(1)) # [B, max_len, 2]
        s_keep = importance_score[:, :, 0].squeeze(-1) # [B, max_len]
        o_ctx = importance_score[:, :, 1].squeeze(-1) # [B, max_len]
        keep_score = self.alpha * s_keep + self.beta*o_ctx # [B, max_len]
        keep_score = keep_score.sigmoid() # [B, max_len] 将重要性分数映射到0-1之间


        # 根据重要性分数，每个batch挑选出top k 的点，k = max_len * 压缩比例
        top_k = int(mask.sum(dim=1).max().item() * self.compression_ratio)
        top_value, top_idx = torch.topk(keep_score * mask.float(), top_k, dim=1) # [B, k]

        # 根据重要性分数，每个batch挑选出last k 个点，last k 个点是指每个batch的最后 k 个点，k = max_len * 压缩比例
        last_k = mask.sum(dim=1).max().item() - top_k
        _, last_idx = torch.topk(keep_score * mask.float() * -1, last_k, dim=1) # [B, k]

        # 挑选出topk_idx 以及 last_idx 的特征，得到新的特征
        batch_size, _, _ = batch_f.shape
        top_batch_idx = torch.arange(batch_size, device=f.device).unsqueeze(-1).expand(-1, top_k)
        top_f = pad_f[top_batch_idx, top_idx] # [B, top_k, channels]
        top_point = pad_point[top_batch_idx, top_idx] # [B, top_k, 3]
        top_cvf = pad_cvf[top_batch_idx, top_idx] # [B, top_k, channels]


        # 获取last_k的特征
        last_batch_idx = torch.arange(batch_size, device=f.device).unsqueeze(-1).expand(-1, last_k)
        last_point = pad_point[last_batch_idx, last_idx] # [B, last_k, 3]
        last_f = pad_f[last_batch_idx, last_idx] # [B, last_k, channels]
        last_cvf = pad_cvf[last_batch_idx, last_idx] # [B, last_k, channels]


        # 对last_k的点，进行下采样
        cluster_centers, cluster_center_idx, cluster_feat = downsample_to_clusters(last_point, last_f, num_clusters=last_k//self.nearby_points, k_neighbors=self.nearby_points)
        cluster_cvf = index_points(last_cvf, cluster_center_idx) # [B, K, channels] 每个中心点对应的特征由其邻居的cvf特征平均得到 


        feature = torch.cat([top_f,cluster_feat], dim=1) # [B, top_k+last_k//self.nearby_points, channels] 将聚类得到的特征和topk的cvf特征拼接起来，得到新的特征
        cvf = torch.cat([top_cvf,cluster_cvf], dim=1) # [B, top_k+last_k//self.nearby_points, channels] 将聚类得到的特征和topk的cvf特征拼接起来，得到新的cvf特征
        point = torch.cat([top_point,cluster_centers], dim=1) # [B, top_k+last_k//self.nearby_points, 3] 将聚类得到的中心点坐标和topk的坐标拼接起来，得到新的坐标


        # 序列化
        # # reordering strategy
        # order_point = None
        # order_feature = None
        # order_cvf = None
        inv_order = []

        # for o in self.order_list:
        #     o_point, order, inverse_order, o_feature, o_cvf = serialization_func(point, feature, x_res=cvf, order=o)
            
        #     order_point = o_point if order_point is None else torch.cat([order_point, o_point], dim=1)
        #     order_feature = o_feature if order_feature is None else torch.cat([order_feature, o_feature], dim=1)
        #     order_cvf = o_cvf if order_cvf is None else torch.cat([order_cvf, o_cvf], dim=1)
        #     inv_order.append(inverse_order)

        # 使用knn计算last_f找到topk_f 的邻居特征，得到新的特征
        # _,lastk_neighbors_idx,_ = knn_points(last_point, top_point, K=self.nearby_points) #[B, last_k, nearby_points]

        if self.training:
            imp_loss = self.hyper_keep * keep_loss(keep_score, pad_curvature.squeeze(-1))
            # imp_loss = self.hyper_keep * keep_loss(keep_score, pad_curvature.squeeze(-1)) + self.hyper_ctx * ctx_loss(keep_score, pad_curvature.squeeze(-1)) + self.hyper_smooth * ctx_smoothness_loss(
            #     token_centers=pad_point,
            #     p_keep=keep_score,
            #     curvature=pad_curvature.squeeze(-1),
            #     k=self.nearby_points,
            #     sigma_x=0.2,
            #     sigma_k=0.2,
            #     low_curv_boost=True,
            #     eps=1e-8
            # )
        else:
            imp_loss = None

        return feature, cvf, imp_loss, [top_idx, last_idx, cluster_centers, last_point, inv_order]
    


class GS_CurvatureSampler(nn.Module):
    def __init__(self,
                 channels: int,
                 bn_momentum: float = 0.1,
                 compression_ratio: float = 0.25, # 注意：这是保留比例
                 nearby_points: int = 8,
                 hyper_keep: float = 0.05,
                 order_list: list = ['hilbert'],
                 **kwargs):
        super().__init__()
        self.compression_ratio = compression_ratio
        self.nearby_points = nearby_points
        self.hyper_keep = hyper_keep
        self.order_list = order_list

        # 评分函数：输出 2 通道，支持类别竞争
        self.evaluate = nn.Sequential(
            nn.Linear(channels + 1, 128),
            nn.BatchNorm1d(128, momentum=bn_momentum),
            nn.ReLU(inplace=True),
            nn.Linear(128, 2), # [Keep, Cluster]
        )

    def forward(self, point, f, curvature, cvf, offset, tau=1.0, hard=False):
        """
        :param point: [N, 3] 原始坐标
        :param f: [N, C] 特征
        :param curvature: [N] 曲率 (已经归一化)
        :param cvf: [N, C] 相机内容特征
        :param offset: [B] 偏移量 (PyTorch Points 常用格式)
        """
        # 1. 坐标与特征解包至 Batch 维度 [B, N, C]
        # 假设你的 offset_to_batch 返回 (padded_data, mask)
        pad_point, mask = offset_to_batch(offset, point)
        pad_f, _ = offset_to_batch(offset, f)
        pad_curvature, _ = offset_to_batch(offset, curvature.unsqueeze(-1))
        pad_cvf, _ = offset_to_batch(offset, cvf)
        
        B, N, C = pad_f.shape

        # 2. 计算重要性 Logits [B, N, 2]
        batch_f_curv = torch.cat([pad_f, pad_curvature], dim=-1)
        # 展平处理以适配 BatchNorm1d
        logits = self.evaluate(batch_f_curv.view(-1, C + 1)).view(B, N, 2)

        # 3. Gumbel-Softmax 采样 (屏蔽 Padding)
        mask_inf = (1.0 - mask.float()).unsqueeze(-1) * -1e9
        logits_masked = logits + mask_inf
        soft_mask = F.gumbel_softmax(logits_masked, tau=tau, hard=hard)
        
        w_keep = soft_mask[:, :, 0]    # 保留概率
        w_cluster = soft_mask[:, :, 1] # 聚类/压缩概率

        # 4. 筛选 Top-K 和 Last-K
        top_k = int(N * self.compression_ratio)
        last_k = N - top_k
        
        top_val, top_idx = torch.topk(w_keep, top_k, dim=1)
        last_val, last_idx = torch.topk(w_keep, last_k, dim=1, largest=False)

        # 5. 提取 Top-K 特征并建立梯度桥梁 (使用 w_keep)
        batch_idx = torch.arange(B, device=f.device).view(-1, 1).expand(-1, top_k)
        top_f = pad_f[batch_idx, top_idx] * top_val.unsqueeze(-1)
        top_point = pad_point[batch_idx, top_idx]
        top_cvf = pad_cvf[batch_idx, top_idx] * top_val.unsqueeze(-1)

        # 6. 提取 Last-K 特征并建立梯度桥梁 (使用 w_cluster 即 1 - w_keep)
        # 获取对应的聚类概率权重
        last_w_idx = torch.arange(B, device=f.device).view(-1, 1).expand(-1, last_k)
        l_val = soft_mask[last_w_idx, last_idx, 1] # 对应 Discard/Cluster 通道的权重

        last_f = pad_f[last_w_idx, last_idx] * l_val.unsqueeze(-1)
        last_point = pad_point[last_w_idx, last_idx]
        last_cvf = pad_cvf[last_w_idx, last_idx] * l_val.unsqueeze(-1)

        # 7. 对低重要性区域进行下采样聚合 (减少 Mamba 序列长度)
        num_clusters = max(1, last_k // self.nearby_points)
        
        # 假设 downsample_to_clusters 是你的自定义聚类函数
        # 它应该返回: 聚类中心坐标, 选中的中心索引, 聚合后的特征
        cluster_centers, cluster_center_idx, cluster_feat = downsample_to_clusters(
            last_point, last_f, num_clusters=num_clusters, k_neighbors=self.nearby_points
        )
        # 同步聚合内容特征 cvf
        cluster_cvf = index_points(last_cvf, cluster_center_idx)

        # 8. 组合序列: [Top 重要点 + Cluster 压缩点]
        final_f = torch.cat([top_f, cluster_feat], dim=1)
        final_cvf = torch.cat([top_cvf, cluster_cvf], dim=1)
        final_p = torch.cat([top_point, cluster_centers], dim=1)

        # 9. 序列化 (保持 Mamba 的空间扫描一致性)
        # 这里补全你的 serialization_func 逻辑
        order_point = None
        order_feature = None
        order_cvf = None
        inv_order_list = []

        # for o in self.order_list:
            # o_point, order, inverse_order, o_feature, o_cvf = serialization_func(point, feature, x_res=cvf, order=o)
            
            # order_point = o_point if order_point is None else torch.cat([order_point, o_point], dim=1)
            # order_feature = o_feature if order_feature is None else torch.cat([order_feature, o_feature], dim=1)
            # order_cvf = o_cvf if order_cvf is None else torch.cat([order_cvf, o_cvf], dim=1)
            # inv_order_list.append(inverse_order)

        # 10. 计算辅助指导 Loss (弱监督引导)
        imp_loss = None
        if self.training:
            # 引导 evaluate 模块：曲率高的地方 w_keep 应该大
            # 使用 BCE 或 MSE 使 w_keep 逼近归一化后的曲率
            target_curvature = pad_curvature.squeeze(-1).detach()
            imp_loss = self.hyper_keep * F.mse_loss(w_keep, target_curvature)

        

        return final_f, final_cvf, imp_loss, [top_idx, last_idx, cluster_centers, last_point, inv_order_list]



class GS_reverse(nn.Module):
    def __init__(self,
                 channels: int,
                 bn_momentum: float = 0.1,
                 nearby_points: int = 8,
                 **kwargs
                ):
        super().__init__()
        self.delta_refine = nn.Sequential(
            nn.Linear(channels + 3, channels//2),
            nn.BatchNorm1d(channels//2, momentum=bn_momentum),
            nn.ReLU(inplace=True),
            nn.Linear(channels//2,channels),
        )

    def forward(self, feature, info, offset):
        top_idx, last_idx, cluster_centers, last_point, inv_order = info
        
        # 由于在 importance_module 的 forward 中，我们对输入的点云特征按照不同的 order 进行了多次 serialization，并将它们拼接在一起送入了 evaluate 模块进行重要性评估。因此，在 reverse_info 中，我们需要分别对每个 order 的输出进行反序列化，并将它们拼接回去，以恢复到原始点云的顺序。

        # feature_list = torch.split(feature, feature.size(1) // len(inv_order), dim=1)  # 将输入的 feature 按照 order 的数量分割成多个部分
        # f_mean = []
        # for i, f_part in enumerate(feature_list):
        #     f_restored = reverse_serialization(f_part, inv_order[i])
        #     f_mean.append(f_restored.unsqueeze(-1))
        # feature = torch.cat(f_mean, dim=-1).mean(dim=-1)


        top_k = top_idx.size(1)

        top_feature = feature[:, :top_k] 
        cluster_feature = feature[:, top_k:]

        last_feature = three_nn_interpolate(last_point, cluster_centers, cluster_feature)

        refine_input = torch.cat([last_feature, last_point], dim=-1)
        delta = self.delta_refine(refine_input.reshape(-1,refine_input.shape[-1]))
        last_feature = last_feature + delta.view(last_feature.shape)


        if not torch.is_tensor(offset):
            offset = torch.tensor(offset, device=feature.device, dtype=torch.long)
        else:
            offset = offset.to(device=feature.device, dtype=torch.long)

        lengths = offset[1:] - offset[:-1]   # [B]
        batch_size = top_idx.size(0)
        max_len = int(lengths.max().item())
        C = feature.size(-1)

        restored_feature = torch.zeros(
            batch_size, max_len, C,
            device=feature.device,
            dtype=feature.dtype
        )

        # 4. 先把 top-k 的 feature 回填回去
        restored_feature.scatter_(
            1,
            top_idx.unsqueeze(-1).expand(-1, -1, C),
            top_feature
        )
        # 5. 再把 last_feature 回填回去
        restored_feature.scatter_(
            1,
            last_idx.unsqueeze(-1).expand(-1, -1, C),
            last_feature
        )

        # 根据offset将f重新拼接回去
        f = batch_to_offset(restored_feature, offset)
        return f