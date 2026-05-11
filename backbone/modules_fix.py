import logging
import math

import torch
import torch.nn as nn
from timm.models.layers import DropPath
from torch.utils.checkpoint import checkpoint

from backbone.camera_outside import CameraOptions
from backbone.mamba_ssm.custom.order import Order
from backbone.mamba_ssm.models import MambaConfig, MixerModel
from utils.cutils import knn_edge_maxpooling
from pointnet2_ops import pointnet2_utils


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
    src^T * dst = xn * xm + yn * ym + zn * zm
    sum(src^2, dim=-1) = xn*xn + yn*yn + zn*zn
    sum(dst^2, dim=-1) = xm*xm + ym*ym + zm*zm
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


def get_biase(p_group, biase_fn='n2f'):
    distance_large = torch.norm(p_group, dim=-1) # [N, K]
    if biase_fn == 'n2f':
        # 距离越大，biase越大
        biase = distance_large.unsqueeze(-1) # [N, K, 1]
    elif biase_fn == 'f2n':
        # 距离越大，biase越小
        max_distance = torch.max(distance_large, dim=-1)[0] # [N]
        # 限制最大biase为1/max_distance
        biase = max_distance.unsqueeze(-1) / distance_large # [N, K, 1]
        biase = torch.clamp(biase, max=32)
        biase = biase.unsqueeze(-1)
    else:
        biase = torch.ones_like(distance_large)
    return biase.reshape(-1, 1)


class LocalFusionModule(nn.Module):
    def __init__(self,
                 layer_index=0,
                 in_channels=4,
                 channel_list=[64, 128, 256, 512],
                 bn_momentum=0.02,
                 use_cp=False,
                 act='gelu',
                 ):
        super().__init__()
        self.use_cp = use_cp
        self.layer_index = layer_index

        self.is_head = self.layer_index == 0
        self.in_channels = in_channels if self.is_head else channel_list[layer_index - 1]
        self.out_channels = channel_list[layer_index]

        # 关键：forward 中非 head 层传入的 f 已经是 out_channels
        self.feat_channels = self.in_channels if self.is_head else self.out_channels

        # Head: [delta_p, neighbor_f]
        # Non-head: [delta_p, delta_f]
        embed_in_channels = 3 + self.feat_channels

        embed_hidden_channels = max(self.out_channels // 4, 32)
        embed_out_channels = self.out_channels if self.is_head else self.out_channels // 2

        self.embed = nn.Sequential(
            nn.Linear(embed_in_channels, embed_hidden_channels, bias=False),
            nn.BatchNorm1d(embed_hidden_channels, momentum=bn_momentum),
            nn.GELU(),
            nn.Linear(embed_hidden_channels, embed_hidden_channels, bias=False),
            nn.BatchNorm1d(embed_hidden_channels, momentum=bn_momentum),
            nn.GELU(),
            nn.Linear(embed_hidden_channels, embed_out_channels, bias=False),
        )

        self.proj = (
            nn.Identity()
            if embed_out_channels == self.out_channels
            else nn.Linear(embed_out_channels, self.out_channels, bias=False)
        )

        self.bn = nn.BatchNorm1d(self.out_channels, momentum=bn_momentum)
        nn.init.constant_(self.bn.weight, 0.8 if self.is_head else 0.2)

        # small branch
        self.embed_small = nn.Sequential(
            nn.Linear(embed_in_channels, embed_hidden_channels, bias=False),
            nn.BatchNorm1d(embed_hidden_channels, momentum=bn_momentum),
            nn.GELU(),
            nn.Linear(embed_hidden_channels, embed_out_channels, bias=False),
        )

        self.proj_small = (
            nn.Identity()
            if embed_out_channels == self.out_channels
            else nn.Linear(embed_out_channels, self.out_channels, bias=False)
        )

        self.bn_small = nn.BatchNorm1d(self.out_channels, momentum=bn_momentum)
        nn.init.constant_(self.bn_small.weight, 0.2)

        # 建议修复：原来的 self.alpha 写法不会正确注册为 Parameter
        self.local_alpha = nn.Parameter(torch.tensor(1.0))

    def _make_local_input(self, p, f, group_idx, biase_fn=None):
        """
        p: [N, 3]
        f: [N, C]
        group_idx: [N, K]
        """
        p_group = p[group_idx] - p.unsqueeze(1)   # [N, K, 3]

        if self.is_head:
            # Head 层：原始输入特征还没有充分语义化，使用 neighbor_f 即可
            f_group = f[group_idx]                # [N, K, C_in]
            local_input = torch.cat([p_group, f_group], dim=-1)
        else:
            # 深层：使用 feature relation，而不是只用坐标
            f_center = f.unsqueeze(1)             # [N, 1, C]
            f_neighbor = f[group_idx]             # [N, K, C]
            delta_f = f_neighbor - f_center       # [N, K, C]

            local_input = torch.cat([p_group, delta_f], dim=-1)

        if biase_fn is not None:
            biase = get_biase(p_group, biase_fn).view(-1, 1)
            local_input = local_input.view(-1, local_input.shape[-1])
            local_input = local_input * biase
        else:
            local_input = local_input.view(-1, local_input.shape[-1])

        return local_input

    def forward(self, p, f, group_idx, group_idx_small=None, biase_fn=None, alpha=None):
        assert len(f.shape) == 2

        N, K = group_idx.shape

        # ---------- large neighborhood branch ----------
        local_input = self._make_local_input(p, f, group_idx, biase_fn=biase_fn)

        def embed_fn(x):
            x = self.embed(x)
            x = x.view(N, K, -1)
            x = x.max(dim=1)[0]
            return x

        f_group = embed_fn(local_input) if not self.use_cp else checkpoint(
            embed_fn, local_input, use_reentrant=False
        )

        f_group = self.proj(f_group)
        f_group = self.bn(f_group)

        # ---------- small neighborhood branch ----------
        if group_idx_small is None:
            group_idx_small = group_idx[:, :max(1, group_idx.shape[1] // 4)]

        Ns, Ks = group_idx_small.shape

        local_input_small = self._make_local_input(
            p, f, group_idx_small, biase_fn=biase_fn
        )

        def embed_small_fn(x):
            x = self.embed_small(x)
            x = x.view(Ns, Ks, -1)
            x = x.max(dim=1)[0]
            return x

        f_group_small = embed_small_fn(local_input_small) if not self.use_cp else checkpoint(
            embed_small_fn, local_input_small, use_reentrant=False
        )

        f_group_small = self.proj_small(f_group_small)
        f_group_small = self.bn_small(f_group_small)

        # 如果外部传 alpha，则用外部；否则用可学习 alpha
        if alpha is None:
            alpha_value = torch.sigmoid(self.local_alpha)
        else:
            alpha_value = alpha

        if self.is_head:
            out = f_group + alpha_value * f_group_small
        else:
            out = f + f_group + alpha_value * f_group_small

        return out




class LocalAggregation(nn.Module):
    def __init__(self,
                 in_channels: int,
                 out_channels: int,
                 bn_momentum: float = 0.1,
                 init_weight: float = 0.,
                 **kwargs
                 ):
        super().__init__()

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
        f = self.proj(f)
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
                 channels, 
                 res_blocks, 
                 mlp_ratio, 
                 bn_momentum, 
                 drop_path, 
                 **kwargs
                 ):
        super().__init__()
        self.res_blocks = res_blocks 
        hidden_channels = round(channels * mlp_ratio) 
        self.mlp = MLP(channels, hidden_channels, channels, bn_momentum, 0.2) 

        self.blocks = nn.ModuleList([
            LocalAggregation(
                channels,
                channels,
                bn_momentum,
            )
            for _ in range(res_blocks)
        ])

        self.mlps = nn.ModuleList([
            MLP(
                channels,
                hidden_channels,
                channels,
                bn_momentum,
            )
            for _ in range(res_blocks // 2)
        ])

        self.drop_paths = nn.ModuleList([
            DropPath(d) for d in drop_path
        ])

        self.use_drop = [d > 0. for d in drop_path]


    def drop_path(self, f, block_index, pts):
        if not self.use_drop[block_index] or not self.training:
            return f
        return torch.cat([self.drop_paths[block_index](x) for x in torch.split(f, pts, dim=1)], dim=1)


    def forward(self, f, group_idx, pts):

        assert len(f.shape) == 3
        assert len(group_idx.shape) == 3
        assert pts is not None

        f = f + self.drop_path(self.mlp(f), 0, pts)

        for i in range(self.res_blocks):
            f = f + self.drop_path(self.blocks[i](f, group_idx), i, pts) 
            if i % 2 == 1:
                f = f + self.drop_path(self.mlps[i // 2](f), i, pts) 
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
        attn_layer_idx=attn_layer_idx,
        attn_cfg=attn_cfg,
        rms_norm=rms_norm,
        residual_in_fp32=residual_in_fp32,
        scan_twice=scan_twice,
    )


class GlobalPerceptionModule(nn.Module):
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

    def forward(self, f, cvf, offset=None):
        """
        :param f: [N, channels] 特征
        :param cvf: [N, n_cameras] 相机看到的内容
        :return: [N, channels] 特征
        """
        assert len(f.shape) == 2

        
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
        f:      [N_total, channels]
        cvf:    [N_total, n_cameras]
        offset: [B + 1], e.g. [0, n1, n1+n2, ...]
        return: [N_total, channels]
        """
        assert len(f.shape) == 2
        assert len(cvf.shape) == 2

        # ---------- 1. normalize offset ----------
        if not torch.is_tensor(offset):
            offset = torch.as_tensor(offset, device=f.device, dtype=torch.long)
        else:
            offset = offset.to(device=f.device, dtype=torch.long)

        lengths = offset[1:] - offset[:-1]          # [B]
        B = lengths.numel()
        max_len = int(lengths.max().item())
        C = f.shape[1]
        C_cam = cvf.shape[1]

        # ---------- 2. pack to padded batch ----------
        pad_f = f.new_zeros((B, max_len, C))
        pad_cvf = cvf.new_zeros((B, max_len, C_cam))

        for i in range(B):
            start = int(offset[i].item())
            end = int(offset[i + 1].item())
            cur_len = end - start

            pad_f[i, :cur_len] = f[start:end]
            pad_cvf[i, :cur_len] = cvf[start:end]

        # valid_mask: [B, max_len]
        arange = torch.arange(max_len, device=f.device)
        valid_mask = arange.unsqueeze(0) < lengths.unsqueeze(1)

        # ---------- 3. compute positional embedding ----------
        cpe = pad_cvf @ self.cpe.to(dtype=pad_cvf.dtype, device=pad_cvf.device)
        cpe = cpe / pad_cvf.shape[-1]
        cpe = self.mlp(cpe)

        # Padding positions should not carry position information.
        cpe = cpe.masked_fill(~valid_mask.unsqueeze(-1), 0.0)
        pad_f = pad_f.masked_fill(~valid_mask.unsqueeze(-1), 0.0)

        # ---------- 4. Mamba global modeling ----------
        mixed = self.mixer(
            input_ids=pad_f,
            order=None,
            pos_embed=cpe,
        )

        # Remove padded token outputs before residual and BN.
        mixed = mixed.masked_fill(~valid_mask.unsqueeze(-1), 0.0)

        out = pad_f + mixed
        out = out.masked_fill(~valid_mask.unsqueeze(-1), 0.0)

        # ---------- 5. BatchNorm only on valid tokens ----------
        out_bn = out.new_zeros(out.shape)

        valid_out = out[valid_mask]       # [N_total, C]
        valid_out = self.bn(valid_out)    # BN sees only real points

        out_bn[valid_mask] = valid_out

        # ---------- 6. unpack ----------
        out = out_bn[valid_mask]          # [N_total, C], same order as original f

        return out
    


class GPM(nn.Module):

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

    def forward(self, pad_f, pad_cvf):
        """
        :param f: [N, channels] 特征
        :param cvf: [N, n_cameras] 相机看到的内容
        :return: [N, channels] 特征
        """
        assert len(pad_f.shape) == 3
        assert len(pad_cvf.shape) == 3

        # 现在pad_f和pad_cvf的形状都是[batch_size, max_len, channels]和[batch_size, max_len, n_cameras]

        # 接下来进行cpe的计算
        cpe = pad_cvf @ self.cpe / pad_cvf.shape[-1]
        cpe = self.mlp(cpe)
        B, N, C = pad_f.shape
        f = pad_f + self.mixer(input_ids=pad_f, order=None, pos_embed=cpe)
        f = self.bn(f.view(B * N, -1))
        f = f.view(B, N, -1)
        return f
    