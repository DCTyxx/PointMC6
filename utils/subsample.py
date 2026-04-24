import torch
from einops import repeat
# from pytorch3d.ops import sample_farthest_points

def farthest_point_sample(xyz, npoint):
    """
    Input:
        xyz: pointcloud data, [B, N, 3]
        npoint: number of samples
    Return:
        centroids: sampled pointcloud index, [B, npoint]
    """
    device = xyz.device
    B, N, C = xyz.shape
    # 创建大小为(B, npoint)的零张量，用于存储采样点的索引
    centroids = torch.zeros(B, npoint, dtype=torch.long).to(device)
    # 创建大小为(B, N)的张量，并初始化为一个较大的值，用于存储每个点到采样点的距离
    distance = torch.ones(B, N).to(device) * 1e10
    # 从点云中随机选择一个点作为初始采样点
    farthest = torch.randint(0, N, (B,), dtype=torch.long).to(device)
    batch_indices = torch.arange(B, dtype=torch.long).to(device)
    for i in range(npoint):#循环采样npoint个点
        # 将当前最远点的索引添加到centroids中
        centroids[:, i] = farthest
        # 获取上一个采样点的坐标，形状为(B, 1, -1)
        centroid = xyz[batch_indices, farthest, :].view(B, 1, -1)
        # 计算每个点与上一个采样点的距离平方,-1表示沿着最后一个维度(坐标维度)求欧式距离
        dist = torch.sum((xyz - centroid) ** 2, -1)
        mask = dist < distance
        distance[mask] = dist[mask]
        # 选择距离最远的点作为下一个采样点
        farthest = torch.max(distance, -1)[1]
    return centroids

def index_points(points, idx):
    """
    Index points with batched indices.

    Args:
        points: Tensor of shape (B, N, C) or (N, C) for single batch
        idx: LongTensor of indices with shape (B, S) or (S,) for single batch

    Returns:
        Tensor of shape (B, S, C) or (S, C) matching idx shape, containing points selected by idx.

    Example:
        centroids = farthest_point_sample(xyz, npoint)  # (B, npoint)
        sampled = index_points(xyz, centroids)          # (B, npoint, 3)
    """
    if not isinstance(points, torch.Tensor):
        points = torch.tensor(points)

    if not isinstance(idx, torch.Tensor):
        idx = torch.tensor(idx, dtype=torch.long)

    # single-batch support: points (N, C), idx (S,)
    if points.dim() == 2:
        return points[idx]

    # points: (B, N, C)
    B, N, C = points.shape

    # idx can be shape (B, S) or (S,) or (B, S, K)
    if idx.dim() == 2:
        # (B, S)
        S = idx.shape[1]
        if idx.dtype != torch.long:
            idx = idx.long()
        batch_indices = torch.arange(B, dtype=torch.long, device=points.device).unsqueeze(1).expand(-1, S)
        return points[batch_indices, idx, :]
    else:
        # fallback to gather for higher-dim idx: expand last dim
        if idx.dtype != torch.long:
            idx = idx.long()
        # idx: (B, S, ...), we want to gather along dim=1
        expand_shape = list(idx.shape) + [C]
        idx_expand = idx.unsqueeze(-1).expand(*expand_shape)
        return torch.gather(points, 1, idx_expand)

def create_sampler(sampler='random', **kwargs):

    if sampler == 'random':
        return random_sample
    elif sampler == 'fps':
        return fps_sample
    elif sampler == 'visible':
        return visible_sample
    elif sampler == 'trunc':
        return trunc_sample
    else:
        raise NotImplementedError(
            f'sampler {sampler} not implemented')


def trunc_sample(xyz, n_samples, **kwargs):

    xyz_idx = torch.arange(0, n_samples, dtype=torch.long, device=xyz.device)
    xyz_idx = repeat(xyz_idx, 'n -> b n', b=xyz.shape[0])
    xyz_sampled = xyz[:, :n_samples, :]
    return xyz_sampled, xyz_idx


def fps_sample(xyz, n_samples, **kwargs):
    """
    :param xyz: [B, N, 3]
    :return: [B, n_samples, 3], [B, n_samples]
    """
    xyz_idx = farthest_point_sample(xyz,n_samples)
    xyz_sampled = index_points(xyz, xyz_idx)
    return xyz_sampled, xyz_idx

# def fps_sample(xyz, n_samples, **kwargs):
#     """
#     :param xyz: [B, N, 3]
#     :return: [B, n_samples, 3], [B, n_samples]
#     """
#     random_start_point = kwargs.get('random_start', False)
#     xyz_sampled, xyz_idx = sample_farthest_points(
#         points=xyz,
#         K=n_samples,
#         random_start_point=random_start_point,
#     )
#     return xyz_sampled, xyz_idx



def random_sample(xyz, n_samples, **kwargs):
    """
    :param xyz: [B, N, 3]
    :return: [B, n_samples, 3], [B, n_samples]
    """
    B, N, _ = xyz.shape
    xyz_idx = torch.randint(0, N, (B, n_samples), device=xyz.device)
    xyz_sampled = torch.gather(xyz, 1, xyz_idx.unsqueeze(-1).expand((-1, -1, 3)))
    return xyz_sampled, xyz_idx


def visible_sample(xyz, visible, n_samples, **kwargs):
    """
    :param xyz: [B, N, 3]
    :param visible: [B, N, 1, n_cameras*2]
    :return: [B, n_samples, 3], [B, n_samples]
    """
    B, N, _ = xyz.shape
    n_cameras = visible.shape[-1]
    visible = visible.sum(dim=-1, keepdim=False).squeeze(-1)
    visible = visible / n_cameras
    xyz_idx = torch.multinomial(visible.float().softmax(dim=1), n_samples, replacement=False)
    xyz_sampled = torch.gather(xyz, 1, xyz_idx.unsqueeze(-1).expand((-1, -1, 3)))
    return xyz_sampled, xyz_idx
