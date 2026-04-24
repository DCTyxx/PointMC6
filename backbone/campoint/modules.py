import logging
import math

import torch
import torch.nn as nn
from timm.models.layers import DropPath
from torch.utils.checkpoint import checkpoint

from backbone.camera import CameraOptions
from backbone.mamba_ssm.custom.order import Order
from backbone.mamba_ssm.models import MambaConfig, MixerModel
from utils.cutils import knn_edge_maxpooling


import torch.nn.functional as F

def get_activation(activation):
    if activation.lower() == 'gelu':
        return nn.GELU()
    elif activation.lower() == 'rrelu':
        return nn.RReLU(inplace=True)
    elif activation.lower() == 'selu':
        return nn.SELU(inplace=True)
    elif activation.lower() == 'silu':
        return nn.SiLU(inplace=True)
    elif activation.lower() == 'hardswish':
        return nn.Hardswish(inplace=True)
    elif activation.lower() == 'leakyrelu':
        return nn.LeakyReLU(inplace=True)
    elif activation.lower() == 'leakyrelu0.2':
        return nn.LeakyReLU(negative_slope=0.2, inplace=True)
    else:
        return nn.ReLU(inplace=True)


def knn_point(nsample, xyz, new_xyz):
    """
    Input:
        nsample: max sample number in local region
        xyz: all points, [B, N, C]
        new_xyz: query points, [B, S, C]
    Return:
        group_idx: grouped points index, [B, S, nsample]
    """
    sqrdists = square_distance(new_xyz, xyz)
    _, group_idx = torch.topk(sqrdists, nsample, dim=-1, largest=False, sorted=False)
    return group_idx


def square_distance(src, dst):
    """
    Calculate Euclid distance between each two points.
    src^T * dst = xn * xm + yn * ym + zn * zm；
    sum(src^2, dim=-1) = xn*xn + yn*yn + zn*zn;
    sum(dst^2, dim=-1) = xm*xm + ym*ym + zm*zm;
    dist = (xn - xm)^2 + (yn - ym)^2 + (zn - zm)^2
         = sum(src**2,dim=-1)+sum(dst**2,dim=-1)-2*src^T*dst
    Input:
        src: source points, [B, N, C]
        dst: target points, [B, M, C]
    Output:
        dist: per-point square distance, [B, N, M]
    """
    B, N, _ = src.shape
    _, M, _ = dst.shape
    dist = -2 * torch.matmul(src, dst.permute(0, 2, 1))
    dist += torch.sum(src ** 2, -1).view(B, N, 1)
    dist += torch.sum(dst ** 2, -1).view(B, 1, M)
    return dist


def index_points(points, idx):
    """
    Input:
        points: input points data, [B, N, C]
        idx: sample index data, [B, S]
    Return:
        new_points:, indexed points data, [B, S, C]
    """
    device = points.device
    B = points.shape[0]
    view_shape = list(idx.shape)
    view_shape[1:] = [1] * (len(view_shape) - 1)
    repeat_shape = list(idx.shape)
    repeat_shape[0] = 1
    batch_indices = torch.arange(B, dtype=torch.long).to(device).view(view_shape).repeat(repeat_shape)
    new_points = points[batch_indices, idx, :]
    return new_points

class LocalFusionModule(nn.Module):
    def __init__(self,
                 layer_index=0,
                 in_channels=4,
                 channel_list=[64, 128, 256, 512],
                 bn_momentum=0.02,
                 use_cp=False,
                 ):
        super().__init__()
        self.use_cp = use_cp
        self.layer_index = layer_index
        is_head = self.layer_index == 0
        self.is_head = is_head
        self.in_channels = in_channels if is_head else channel_list[layer_index - 1]
        self.out_channels = channel_list[layer_index]

        embed_in_channels = 3 + self.in_channels if is_head else 3
        embed_hidden_channels = channel_list[0] // 2 if is_head else channel_list[0] // 4
        embed_out_channels = self.out_channels if is_head else channel_list[0] // 2

        self.embed = nn.Sequential(
            nn.Linear(embed_in_channels, embed_hidden_channels // 2, bias=False),
            nn.BatchNorm1d(embed_hidden_channels // 2, momentum=bn_momentum),
            nn.GELU(),
            nn.Linear(embed_hidden_channels // 2, embed_hidden_channels, bias=False),
            nn.BatchNorm1d(embed_hidden_channels, momentum=bn_momentum),
            nn.GELU(),
            nn.Linear(embed_hidden_channels, embed_out_channels, bias=False),
        )
        self.proj = nn.Identity() if is_head else nn.Linear(embed_out_channels, self.out_channels, bias=False)
        self.bn = nn.BatchNorm1d(self.out_channels, momentum=bn_momentum)
        nn.init.constant_(self.bn.weight, 0.8 if is_head else 0.2)

    def forward(self, p, f, group_idx):
        """
        :param p: [N, 3]
        :param f: [N, channels]
        :param group_idx: [N, K]
        :return: [N, channels]
        """
        assert len(f.shape) == 2

        p_group = p[group_idx] - p.unsqueeze(1)
        if self.is_head:
            f_group = f[group_idx]
            f_group = torch.cat([p_group, f_group], dim=-1).view(-1, 3 + self.in_channels)
        else:
            f_group = p_group.view(-1, 3)

        N, K = group_idx.shape
        embed_fn = lambda x: self.embed(x).view(N, K, -1).max(dim=1)[0]
        
        f_group = embed_fn(f_group) if not self.use_cp \
            else checkpoint(embed_fn, f_group, use_reentrant=False)
        
        f_group = self.proj(f_group)
        f_group = self.bn(f_group)

        f = f_group if self.is_head else f_group + f
        return f



class LocalAggregation(nn.Module):
    def __init__(self,
                 in_channels: int,
                 out_channels: int,
                 bn_momentum: float = 0.1,
                 init_weight: float = 0.,
                 **kwargs
                 ):
        super().__init__()

        # 改的复杂一些，比如使用类似于DGCNN的结构对其进行信息聚合，或者使用类似于PointMLP的结构进行信息聚合
        self.proj = nn.Linear(in_channels, out_channels, bias=False)
        self.bn = nn.BatchNorm1d(out_channels, momentum=bn_momentum)
        nn.init.constant_(self.bn.weight, init_weight)

    def forward(self, f, group_idx):
        """
        :param f: [B, N, channels]
        :param group_idx: [B, N, K]
        :return: [B, N, channels]
        """
        assert len(f.shape) == 3
        assert len(group_idx.shape) == 3
        B, N, C = f.shape
        # 先进行线性变换
        f = self.proj(f)
        # 再进行knn_edge_maxpooling，这一步包含了group and maxpooling
        f = knn_edge_maxpooling(f, group_idx, self.training)
        f = self.bn(f.view(B * N, -1)).view(B, N, -1)
        return f


class MLP(nn.Module):
    def __init__(self,
                 in_channels,
                 hidden_channels,
                 output_channels,
                 bn_momentum,
                 init_weight=0.,
                 **kwargs
                 ):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_channels, hidden_channels),
            nn.GELU(),
            nn.Linear(hidden_channels, output_channels, bias=False),
            nn.BatchNorm1d(output_channels, momentum=bn_momentum),
            # DyT(output_channels),
        )
        nn.init.constant_(self.mlp[-1].weight, init_weight)

    def forward(self, f):
        """
        :param f: [B, N, in_channels]
        :return: [B, N, output_channels]
        """
        assert len(f.shape) == 3
        B, N, C = f.shape
        f = self.mlp(f.view(B * N, -1)).view(B, N, -1)
        return f


class InvResMLP(nn.Module):
    '''
    残差MLP
    输入：
    :param f: [B, N, channels] 特征
    :param group_idx: [B, N, K] 分组索引
    :param pts: [B, N] 采样后的索引
    '''
    def __init__(self,
                 channels, # 输入的通道数
                 res_blocks, # 残差块的数量
                 mlp_ratio, # MLP的比例
                 bn_momentum, # 归一化的动量
                 drop_path, # 丢弃路径
                 **kwargs
                 ):
        super().__init__()
        self.res_blocks = res_blocks # 残差块的数量

        hidden_channels = round(channels * mlp_ratio) # 隐藏层的通道数
        self.mlp = MLP(channels, hidden_channels, channels, bn_momentum, 0.2) # MLP

        # 局部聚合
        self.blocks = nn.ModuleList([
            LocalAggregation(
                channels,
                channels,
                bn_momentum,
            )
            for _ in range(res_blocks)
        ])

        # 局部聚合
        self.mlps = nn.ModuleList([
            MLP(
                channels,
                hidden_channels,
                channels,
                bn_momentum,
            )
            for _ in range(res_blocks // 2)
        ])

        # 丢弃路径
        self.drop_paths = nn.ModuleList([
            DropPath(d) for d in drop_path
        ])

        # 丢弃路径
        self.use_drop = [d > 0. for d in drop_path]


    def drop_path(self, f, block_index, pts):
        if not self.use_drop[block_index] or not self.training:
            return f
        return torch.cat([self.drop_paths[block_index](x) for x in torch.split(f, pts, dim=1)], dim=1)


    def forward(self, f, group_idx, pts):
        """
        :param f: [B, N, channels]
        :param group_idx: [B, N, K]
        :return: [B, N, channels]
        """
        assert len(f.shape) == 3
        assert len(group_idx.shape) == 3
        assert pts is not None

        f = f + self.drop_path(self.mlp(f), 0, pts)

        # 两层残差块
        for i in range(self.res_blocks):
            f = f + self.drop_path(self.blocks[i](f, group_idx), i, pts) # 局部聚合
            if i % 2 == 1:
                f = f + self.drop_path(self.mlps[i // 2](f), i, pts) # 局部MLP
        return f


def make_hybrid_idx(n_layer, hybrid_type, ratio) -> list:
    assert hybrid_type in ['pre', 'post']
    n_hybrid = int(n_layer * ratio)
    if n_hybrid == 0 and ratio > 0:
        n_hybrid = 1

    attn_idx_left, attn_idx_right = 0, 0
    if hybrid_type == 'post':
        attn_idx_left, attn_idx_right = n_layer - n_hybrid, n_layer
    elif hybrid_type == 'pre':
        attn_idx_left, attn_idx_right = 0, n_hybrid
    return [i for i in range(attn_idx_left, attn_idx_right)]


def self_adapt_heads(d_model: int) -> int:
    min_heads = 8
    min_head_dims = 64
    num_heads = math.ceil(d_model / min_head_dims)
    num_heads |= num_heads >> 1
    num_heads |= num_heads >> 2
    num_heads |= num_heads >> 4
    num_heads |= num_heads >> 8
    num_heads |= num_heads >> 16
    num_heads += 1
    return max(min_heads, num_heads)


def make_scan_perm(scan_method, base):
    N = base.shape[0]
    if scan_method == 'random' or scan_method == 'random2':
        perm = torch.randperm(N)
    elif scan_method == 'flip':
        perm = torch.arange(N - 1, -1, step=-1, dtype=torch.long, device=base.device)
    else:
        perm = None
    return perm


def create_mixer(
        config: MambaConfig,
        d_model: int,
        hybrid_args: dict,
        scan_twice: bool,
):
    config.d_model = d_model
    n_layer = config.n_layer
    assert n_layer > 0
    ssm_cfg = config.ssm_cfg
    attn_cfg = config.attn_cfg
    d_intermediate = config.d_intermediate
    rms_norm = config.rms_norm
    residual_in_fp32 = config.residual_in_fp32

    # 初始化混合
    # 混合参数的作用是控制混合层的数量和位置。混合参数包括混合类型（hybrid_type）和混合比例（hybrid_ratio）。混合类型可以是'pre'或'post'，表示混合层在注意力层之前或之后。混合比例是一个介于0和1之间的浮点数，表示混合层在总层数中的比例。

    hybrid = hybrid_args.get('hybrid', False)
    hybrid_type = hybrid_args.get('type')
    hybrid_ratio = hybrid_args.get('ratio', 0.)

    if attn_cfg.get('self_adapt_heads', False):
        num_heads = self_adapt_heads(d_model)
    else:
        num_heads = attn_cfg.get('num_heads', self_adapt_heads(d_model))

    expand = ssm_cfg.get('expand', 2)
    ssm_cfg.d_state = min(d_model * expand, 1024)
    ssm_cfg.headdim = min(d_model // num_heads, 192)
    attn_layer_idx = [] if not hybrid else make_hybrid_idx(n_layer, hybrid_type, hybrid_ratio)

    min_heads = max(d_model // ssm_cfg.headdim, 8)
    if num_heads < min_heads:
        logging.warning(f'num heads {num_heads} < min heads {min_heads}, '
                        f'will replace with {min_heads}, d_model={d_model}')
        num_heads = min_heads
    attn_cfg.num_heads = num_heads
    attn_cfg = attn_cfg if hybrid else None

    return MixerModel(
        d_model=d_model,
        n_layer=n_layer,
        d_intermediate=d_intermediate,
        ssm_cfg=ssm_cfg,
        attn_layer_idx=attn_layer_idx,# 为空
        attn_cfg=attn_cfg,
        rms_norm=rms_norm,
        residual_in_fp32=residual_in_fp32,
        scan_twice=scan_twice,
    )


class GlobalPerceptionModule(nn.Module):
    '''
    全局感知模块
    使用mamba模型,
    输入：
    :param f: [N, channels] 特征
    :param cvf: [N, n_cameras] 相机能否看到点
    输出：
    :return: [N, channels] 特征  

    这个需要着重理解
    '''
    def __init__(self,
                 layer_index: int,
                 channels: int,
                 mamba_config: MambaConfig,
                 hybrid_args: dict,
                 bn_momentum: float,
                 cam_opts: CameraOptions,
                 batch_size: int = 32,
                 **kwargs,
                 ):
        super().__init__()
        self.layer_index = layer_index
        self.mamba_config = mamba_config
        init_std = math.sqrt(1 / channels / 3)
        cpe = torch.empty([cam_opts.n_cameras * 2, 16], dtype=torch.float32)
        nn.init.trunc_normal_(cpe, mean=0, std=init_std)
        self.cpe = nn.Parameter(cpe)

        self.batch_size = batch_size
        # 初始化mlp
        self.mlp = MLP(16, 32, channels, bn_momentum)
        # 初始化扫描方法
        scan_method = mamba_config.scan_method
        self.scan_method = scan_method
        assert scan_method in ['', 'random', 'random2', 'flip']
        if scan_method == 'random' or scan_method == '':
            scan_twice = False
        else:
            scan_twice = True
        if mamba_config.n_layer <= 0:
            mamba_config.n_layer = 1
        self.mixer = create_mixer(mamba_config, channels, hybrid_args, scan_twice)
        self.bn = nn.BatchNorm1d(channels, momentum=bn_momentum)

    def forward(self, f, cvf):
        """
        :param f: [N, channels] 特征
        :param cvf: [N, n_cameras] 相机看到的内容
        :return: [N, channels] 特征
        """
        assert len(f.shape) == 2

        # 初始化cpe
        # 这个 CPE 参数的作用是为每个相机位置学习一个独特的编码表示，这些编码后续会与点云特征进行融合，帮助网络更好地理解不同相机视角下的场景信息。在前向传播中，这个编码会通过以下方式使用：
        # 1. 将相机位置编码矩阵 cvf 与可学习的位置编码矩阵 self.cpe 进行矩阵乘法运算。
        # 2. 将结果除以 cvf 的最后一个维度（即相机数量），以归一化相机位置编码。
        # 3. 将归一化后的结果通过一个 MLP 层进行处理。

        # cvf[2048,9]
        # self.cpe[9,16]
        cpe = cvf @ self.cpe / cvf.shape[-1]
        cpe = self.mlp(cpe.unsqueeze(0))

        perm = make_scan_perm(self.scan_method, f)
        if perm is not None:
            order = Order(perm.unsqueeze(0))
        else:
            order = None
        f = f.unsqueeze(0)
        B, N, C = f.shape
        f = f + self.mixer(input_ids=f, order=order, pos_embed=cpe)
        f = self.bn(f.view(B * N, -1))
        return f
    

class GPM_Dist(nn.Module):

    def __init__(self,
                 layer_index: int,
                 channels: int,
                 mamba_config: MambaConfig,
                 hybrid_args: dict,
                 bn_momentum: float,
                 cam_opts: CameraOptions,
                 batch_size: int = 32,
                 **kwargs,
                 ):
        super().__init__()
        self.layer_index = layer_index
        self.mamba_config = mamba_config
        init_std = math.sqrt(1 / channels / 3)
        cpe = torch.empty([cam_opts.n_cameras * 2, 16], dtype=torch.float32)
        nn.init.trunc_normal_(cpe, mean=0, std=init_std)
        self.cpe = nn.Parameter(cpe)

        self.batch_size = batch_size

        self.mlp = MLP(16, 32, channels, bn_momentum)

        scan_method = mamba_config.scan_method
        self.scan_method = scan_method
        assert scan_method in ['', 'random', 'random2', 'flip']
        if scan_method == 'random' or scan_method == '':
            scan_twice = False
        else:
            scan_twice = True
        if mamba_config.n_layer <= 0:
            mamba_config.n_layer = 1
        self.mixer = create_mixer(mamba_config, channels, hybrid_args, scan_twice)
        self.bn = nn.BatchNorm1d(channels, momentum=bn_momentum)

    def forward(self, f, cvf, offset):
        """
        :param f: [N, channels] 特征
        :param cvf: [N, n_cameras] 相机看到的内容
        :return: [N, channels] 特征
        """
        assert len(f.shape) == 2

        # 在dist的基础中根据offset进行分组，其中offset的间隔不一定相同
        # 首先计算offset中的最大长度
        max_len = max([offset[i+1] - offset[i] for i in range(len(offset)-1)])
        # 对f和cvf进行padding，使得每个组的长度都相同
        pad_f = torch.zeros((len(offset)-1, max_len, f.shape[1]), device=f.device)
        pad_cvf = torch.zeros((len(offset)-1, max_len, cvf.shape[1]), device=cvf.device)
        for i in range(len(offset)-1):
            start, end = offset[i], offset[i+1]
            pad_f[i, :end-start] = f[start:end]
            pad_cvf[i, :end-start] = cvf[start:end]

        # 现在pad_f和pad_cvf的形状都是[batch_size, max_len, channels]和[batch_size, max_len, n_cameras]

        # 接下来进行cpe的计算
        cpe = pad_cvf @ self.cpe / pad_cvf.shape[-1]
        cpe = self.mlp(cpe)
        B, N, C = pad_f.shape
        f = pad_f + self.mixer(input_ids=pad_f, order=None, pos_embed=cpe)
        f = self.bn(f.view(B * N, -1))
        f = f.view(B, N, -1)

        # 根据offset将f重新拼接回去
        f_list = []
        for i in range(len(offset)-1):
            start, end = offset[i], offset[i+1]
            f_list.append(f[i, :end-start])
        f = torch.cat(f_list, dim=0)

        return f
    

class HyperbolicCurvatureBlockV3(nn.Module):
    """
    Hyperbolic Curvature Block (Version 3)
    --------------------------------------
    用于：在 backbone 与 task head 之间，将欧氏特征映射到庞加莱球中，
    并根据点的曲率沿测地线做径向外推。

    输入:
        feat: [B, L, C]  欧氏特征 (backbone 输出)
        curv: [B, L]     每个 token 的曲率

    输出:
        z_curv: [B, L, C]  曲率调节后的双曲特征（仍然是一个张量，可以直接给 head 用）
    """

    def __init__(
        self,
        in_channels: int,
        c: float = 1.0,      # |K|, 双曲曲率 -c
        alpha: float = 1.0,  # 步长放大系数
        gamma: float = 1.0,  # 对长尾的敏感度
        eps: float = 1e-6,
        normalize_curv: str = "batch_max",  # "batch_max" / "global_max" / "none"
    ):
        super().__init__()
        assert c > 0, "Hyperbolic curvature |K| = c must be positive"
        self.c = c
        self.alpha = alpha
        self.gamma = gamma
        self.eps = eps
        self.normalize_curv = normalize_curv
        self.in_channels = in_channels  # 在第一次前向时确定

        # 点云曲率修正器
        self.curv_refiner = LocalCurvatureRefiner(
            in_channels=self.in_channels,
            hidden_dim=32
        )

        # 在logmap输出后，残差相加前
        self.norm = nn.LayerNorm(in_channels)

    # ------- 基本的双曲工具函数（Poincaré Ball, curvature = -c） -------

    def _expmap0(self, v: torch.Tensor) -> torch.Tensor:
        """
        exp_0^c(v) = tanh( sqrt(c) * ||v|| ) / (sqrt(c) * ||v||) * v
        v: [..., C]
        """
        c = self.c
        v_norm = torch.norm(v, dim=-1, keepdim=True).clamp_min(self.eps)
        sqrt_c = c ** 0.5
        factor = torch.tanh(sqrt_c * v_norm) / (sqrt_c * v_norm)
        return factor * v

    def _logmap0(self, x: torch.Tensor) -> torch.Tensor:
        """
        log_0^c(x) = artanh( sqrt(c) * ||x|| ) / (sqrt(c) * ||x||) * x
        x: [..., C], ||x|| < 1/sqrt(c)
        """
        c = self.c
        x_norm = torch.norm(x, dim=-1, keepdim=True).clamp_min(self.eps)
        sqrt_c = c ** 0.5
        # clamp 半径，避免数值靠近边界
        max_norm = (1.0 - self.eps) / sqrt_c
        x_scaled = x * (max_norm / x_norm).clamp(max=1.0)
        x_norm = torch.norm(x_scaled, dim=-1, keepdim=True).clamp_min(self.eps)

        factor = torch.atanh(sqrt_c * x_norm) / (sqrt_c * x_norm)
        return factor * x_scaled

    def _mobius_scalar_mul(self, s: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """
        Möbius scalar multiplication: s ⊗ x = exp_0( s * log_0(x) )
        s: [..., 1]
        x: [..., C]
        """
        v = self._logmap0(x)          # [..., C]
        v_scaled = s * v              # 这里 s 是标量，广播到通道
        return self._expmap0(v_scaled)

    # ------- 曲率归一化函数 -------

    def _normalize_curv(self, curv: torch.Tensor) -> torch.Tensor:
        """
        curv: [B, L]
        返回: 同形状的归一化曲率 \tilde{kappa} ∈ [0, 1]（或原值）
        """
        if self.normalize_curv == "none":
            return curv

        if self.normalize_curv == "batch_max":
            # 每个 batch 独立归一化到 [0, 1]
            max_val, _ = curv.view(curv.size(0), -1).max(dim=1, keepdim=True)  # [B,1]
            max_val = max_val.clamp_min(self.eps)
            curv_norm = curv / max_val  # [B,L] / [B,1] -> [B,L]
            return curv_norm.clamp_min(0.0)

        if self.normalize_curv == "global_max":
            max_val = curv.max().clamp_min(self.eps)
            curv_norm = curv / max_val
            return curv_norm.clamp_min(0.0)

        raise ValueError(f"Unknown normalize_curv mode: {self.normalize_curv}")

    # ------- 前向 -------

    def forward(self, feat: torch.Tensor, curv: torch.Tensor) -> torch.Tensor:
        """
        feat: [B, L, C]
        curv: [B, L]
        """

        B, L, C = feat.shape
        assert curv.shape == (B, L)

        # 1) 先把欧氏特征当作 0 点切平面向量，映射到庞加莱球
        #    z0: [B, L, C] in Poincaré ball
        z0 = self._expmap0(feat) 

        # 2) 曲率归一化 & 步长系数 s = 1 + alpha * kappa_norm^gamma
        curv_norm = self._normalize_curv(curv)          # [B, L]
        # 曲率修正系数
        # curv_factor = self.curv_refiner(feat, curv)     # [B, L]
        # s = 1.0 + curv_factor * torch.pow(curv_norm, self.gamma)   # [B, L]
        s = 1.0 + self.alpha * torch.pow(curv_norm, self.gamma)   # [B, L]

        # 3) 在庞加莱球中做 Möbius 标量乘法: s ⊗ z0
        #    为了广播，把 s 变成 [B,L,1]
        s_ = s.unsqueeze(-1)                             # [B, L, 1]
        z_curv = self._mobius_scalar_mul(s_, z0)        # [B, L, C]

        # === 新增步骤 4: 映射回切空间 (Log Map) ===
        # 这一步将双曲坐标这一“非线性坐标”线性化，使其适合 Linear 层
        output_euclidean = self._logmap0(z_curv)

        # 强制归一化，防止模长爆炸
        output_euclidean = self.norm(output_euclidean)

        return output_euclidean



class SemanticCurvatureGate(nn.Module):
    """
    语义-几何融合门控 (Semantic-Geometric Gating)
    ---------------------------------------------
    输入: 
        feat: [B, L, C] 语义特征
        curv: [B, L]    物理曲率
    输出: 
        gate: [B, L, 1] 推斥系数
    """
    def __init__(self, in_channels, hidden_dim=32, max_scale=5.0, init_bias=-1.0):
        super().__init__()
        
        self.max_scale = max_scale
        
        # 输入维度变成了 C + 1
        self.mlp = nn.Sequential(
            # Layer 1: 融合语义和几何
            nn.Linear(in_channels + 1, hidden_dim), 
            nn.BatchNorm1d(hidden_dim), 
            nn.ReLU(),
            
            # Layer 2: 压缩并输出系数
            nn.Linear(hidden_dim, 1)
        )
        
        # 初始化 bias
        nn.init.constant_(self.mlp[-1].bias, init_bias)

    def forward(self, feat, curv):
        """
        feat: [B, L, C]
        curv: [B, L] 或 [B, L, 1]
        """
        B, L, C = feat.shape
        
        # 1. 准备曲率数据
        if curv.dim() == 2:
            curv = curv.unsqueeze(-1) # [B, L, 1]
            
        # 2. 特征拼接 (Concatenation)
        # 将几何信息(1维)拼接到语义信息(C维)后面
        # input: [B, L, C+1]
        cat_input = torch.cat([feat, curv], dim=-1)
        
        # 3. 调整形状以适应 Linear / BN
        # view: [B*L, C+1]
        x = cat_input.view(-1, C + 1)
        
        # 4. 通过 MLP
        x = self.mlp(x)
        
        # 5. 输出缩放
        gate = torch.sigmoid(x) * self.max_scale
        
        return gate.view(B, L, 1)
    

class LocalCurvatureRefiner(nn.Module):
    """
    局部可学习曲率修整器 (Local Learnable Curvature Refiner)
    -------------------------------------------------------
    功能:
    融合 [语义特征] 与 [物理曲率]，输出一个智能的曲率修正系数。
    
    输入:
        feat: [B, L, C]  Backbone 输出的特征
        curv: [B, L]     原始物理曲率
        
    输出:
        refined_factor: [B, L, 1] 修正系数 (通常 >0)
        
    机制:
        New_Curvature_Effect = Raw_Curvature * Refiner(feat, Raw_Curvature)
    """
    def __init__(self, in_channels, hidden_dim=32, max_scale=5.0):
        super().__init__()
        
        self.max_scale = max_scale
        
        # 输入维度 = 特征维度(C) + 曲率维度(1)
        input_dim = in_channels + 1
        
        # 轻量级 Point-wise MLP
        self.net = nn.Sequential(
            # Layer 1: 融合特征与几何
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),  # 稳定分布
            nn.ReLU(),
            
            # Layer 2: 压缩特征
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            
            # Layer 3: 输出修正系数
            nn.Linear(hidden_dim // 2, 1)
        )
        
        # === 关键初始化 ===
        # 我们希望初始输出 (Refined Factor) 接近 1.0
        # 假设最后激活是 Sigmoid * max_scale
        # 若 max_scale=5.0, 则 Sigmoid 输出需为 0.2
        # logit = ln(0.2 / (1-0.2)) = ln(0.25) ≈ -1.38
        # 将最后一层 bias 初始化为 -1.38，weight 初始化为极小值
        nn.init.constant_(self.net[-1].bias, -1.38)
        nn.init.normal_(self.net[-1].weight, std=0.001)

    def forward(self, feat, curv):
        """
        前向传播
        """
        B, L, C = feat.shape
        
        # 1. 维度对齐
        if curv.dim() == 2:
            curv = curv.unsqueeze(-1) # [B, L, 1]
            
        # 2. 拼接语义和几何信息
        # [B, L, C+1]
        cat_input = torch.cat([feat, curv], dim=-1)
        
        # 3. 展平以通过 Linear 层
        # [B*L, C+1]
        x = cat_input.view(-1, C + 1)
        
        # 4. 计算 Logits
        logits = self.net(x)
        
        # 5. 激活与缩放
        # Sigmoid 输出 (0, 1) -> 乘以 max_scale -> (0, 5.0)
        # 初始值约为 1.0
        refine_factor = torch.sigmoid(logits) * self.max_scale
        
        # 6. 恢复形状 [B, L]
        return refine_factor.view(B, L)


class HyperbolicResidualBlock(nn.Module):
    """
    基于曲率调节的残差块 (Curvature-Modulated Residual Block)
    ----------------------------------------------
    输入:
        in_channels: 输入特征通道数
        out_channels: 输出特征通道数
        embed_hidden_channels: 曲率嵌入隐藏层通道数
        embed_out_channels: 曲率嵌入输出通道数
        bn_momentum: 批归一化动量
        is_head: 是否为网络头部 (影响投影方式)
        use_cp: 是否使用梯度检查点 (节省内存)
    """
    def __init__(self,
                 in_channels: int,
                 is_head: bool = False,
                 use_cp: bool = False,
                 c: float = 1.0,
                 alpha: float = 1.0,
                 gamma: float = 1.0,
                 **kwargs
                 ):
        super().__init__()
        self.in_channels = in_channels
        self.is_head = is_head
        self.use_cp = use_cp
        self.alpha = alpha
        self.gamma = gamma
        self.c = c

        self.ce = HyperbolicCurvatureBlockV3(
            in_channels=in_channels,
            c=self.c,          # |K|，一般 1 就够了
            alpha=self.alpha,      # 控制曲率外推强度
            gamma=self.gamma,      # 控制对长尾的敏感度
            normalize_curv="batch_max",  # 按 batch 最大值归一化
        )


        # === 新增：残差投影层 ===
        # 用于对齐双曲特征和欧氏特征的语义空间
        self.fusion_mlp = nn.Sequential(
            nn.Linear(in_channels*2, in_channels, bias=False),
            nn.BatchNorm1d(in_channels),
            nn.GELU(),
            nn.Linear(in_channels, in_channels, bias=False),
            nn.BatchNorm1d(in_channels),
            nn.GELU(),
            nn.Linear(in_channels, in_channels, bias=False),
        )


    def forward(self, x, curv):

        # 1. 保存原始特征 (Identity)
        identity = x

        # 2. 计算推斥结果 
        z_curv = self.ce(x, curv)  # [B, L, C]
        
        # 3. 执行加法 (Element-wise Add)
        combined = torch.cat([identity, z_curv], dim=-1)
        
        # 4. 通过残差投影层
        # fusion_mlp 包含 Linear + BatchNorm1d 等模块，BatchNorm1d 期望通道维在 dim=1。
        # 这里的 `combined` 形状为 [B, L, 2*C]（batch, tokens, channels），
        # 需要先展平为二维 [B*L, 2*C] 再送入 fusion_mlp，最后恢复形状为 [B, L, C]
        B, L, _ = combined.shape
        combined = self.fusion_mlp(combined.view(B * L, -1)).view(B, L, -1)

        return combined
