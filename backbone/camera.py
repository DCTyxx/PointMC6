import math
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from kiui.op import safe_normalize
from pykdtree.kdtree import KDTree

from utils.cutils import grid_subsampling
from utils.gaussian_splatting_batch import project_points, shelter_points
from utils.subsample import create_sampler, fps_sample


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


def points_centroid(xyz):
    """
    :param xyz: [B, N, 3]
    :return: [B, 3]
    """
    return torch.mean(xyz, dim=1)


def points_scaler(xyz, scale=1.):
    """
    :param xyz: [B, N, 3]
    :param scale: float, scale factor, by default 1.0, which means scale points xyz into [0, 1]
    :return: [B, N, 3]]
    """
    mi, ma = xyz.min(dim=1, keepdim=True)[0], xyz.max(dim=1, keepdim=True)[0]
    xyz = (xyz - mi) / (ma - mi + 1e-12)
    return xyz * scale


def look_at(campos, target, opengl=True, device='cuda'):
    """construct pose rotation matrix by look-at. a pytorch implementation @kiui

    Args:
        campos (torch.Tensor): camera position, float [3]
        target (torch.Tensor): target position to look at, float [3]
        opengl (bool, optional): whether to use opengl camera convention. by default True.
        device (str, optional): device. by default torch.device('cuda')

    Returns:
        torch.Tensor: the camera pose rotation matrix, float [3, 3], normalized.
    """
    if not opengl:
        # forward is camera --> target
        forward_vector = safe_normalize(target - campos)
        up_vector = torch.tensor([0, 1, 0], dtype=torch.float32, device=device)
        right_vector = safe_normalize(torch.cross(forward_vector, up_vector))
        up_vector = safe_normalize(torch.cross(right_vector, forward_vector))
    else:
        # forward is target --> camera
        forward_vector = safe_normalize(campos - target)
        up_vector = torch.tensor([0, 1, 0], dtype=torch.float32, device=device)
        right_vector = safe_normalize(torch.cross(up_vector, forward_vector, dim=-1))
        up_vector = safe_normalize(torch.cross(forward_vector, right_vector, dim=-1))
    R = torch.stack([right_vector, up_vector, forward_vector], dim=1)
    return R


class OrbitCamera:
    """ An orbital camera class. a custom pytorch implementation @kiui
    """

    def __init__(self, camid: int, width: int, height: int, campos: tuple, target: tuple = None,
                 fovy: float = 60, cam_index=-1, target_index=-1, device='cuda'):
        """init function

        Args:
            camid (int): camera id.
            width (int): view width of camera field size.
            height (int): view height of camera field size.
            campos (tuple): camera position.
            target (tuple, optional): look at target position. by default (0, 0, 0).
            fovy (float, optional): camera field of view in degree along y-axis. by default 60.
            cam_index (float, optional): the camera index in point cloud, for visualization. by default -1.
            target_index (float, optional): the target index in point cloud, for visualization. by default -1.
            device (str, optional): device. by default 'cuda'
        """
        self.camid = torch.tensor(camid, device=device)
        self.W = width
        self.H = height
        self.campos = torch.tensor(campos, dtype=torch.float32, device=device)
        self.fovy = torch.deg2rad(torch.tensor([fovy], dtype=torch.float32, device=device))[0]
        if target is None:
            target = (0, 0, 0)
        self.target = torch.tensor(target, dtype=torch.float32, device=device)  # look at this point
        self.cam_index = cam_index
        self.target_index = target_index
        self.device = device

    @property
    def fovx(self):
        return 2 * torch.arctan(torch.tan(self.fovy / 2) * self.W / self.H)

    @property
    def pose(self):
        pose = torch.eye(4, dtype=torch.float32, device=self.device)
        pose[:3, :3] = look_at(self.campos, self.target, device=self.device)
        pose[:3, 3] = self.campos
        return pose

    @property
    def intrinsics(self):
        focal = self.H / (2 * torch.tan(self.fovy / 2))
        return torch.tensor([focal, focal, self.W // 2, self.H // 2], dtype=torch.float32, device=self.device)



@dataclass
class CameraOptions(dict):
    # virtual camera numbers used by projection-based camera features
    n_cameras: int = 4
    # camera feature mode. None/int keeps visibility features; [total_dim, num_scales] enables RFF features.
    cam_feature: object = None
    # camera field of view in degree along y-axis.
    cam_fovy: float = 60.0
    # camera field size, [width, height]
    cam_field_size: list = field(default_factory=list)
    # use shelter points
    use_shelter: bool = False
    # camera sampler, ['random', 'fps', ...]
    cam_sampler: str = 'fps'
    # generate camera method, ['center', 'cycle', 'farthest', 'rff']; 'centroid' is kept as an alias of 'center'.
    cam_gen_method: str = 'center'
    # RFF bandwidth range and deterministic seed
    rff_sigma_min: float = 0.01
    rff_sigma_max: float = 10.0
    rff_seed: int = 0

    @classmethod
    def default(cls, n_cameras=4, cam_gen_method='center', cam_feature=None):
        if isinstance(n_cameras, (list, tuple)):
            cam_feature = list(n_cameras)
            n_cameras = 1
        if cam_gen_method == 'rff' and cam_feature is None:
            cam_feature = [256, 4]
        return CameraOptions(
            n_cameras=n_cameras,
            cam_feature=cam_feature,
            cam_fovy=120.0,
            cam_field_size=[512, 512],
            use_shelter=False,
            cam_sampler='fps',
            cam_gen_method=cam_gen_method
        )

    def __str__(self):
        return f'''CameraOptions(
            n_cameras={self.n_cameras},
            cam_feature={self.cam_feature},
            cam_fovy={self.cam_fovy},
            cam_field_size={self.cam_field_size},
            use_shelter={self.use_shelter},
            cam_sampler={self.cam_sampler},
            cam_gen_method={self.cam_gen_method})'''


def _as_feature_config(opt: CameraOptions):
    cam_feature = getattr(opt, 'cam_feature', None)
    if cam_feature is None and isinstance(getattr(opt, 'n_cameras', None), (list, tuple)):
        cam_feature = opt.n_cameras
    return cam_feature


def use_rff_camera_feature(opt: CameraOptions) -> bool:
    return getattr(opt, 'cam_gen_method', 'center') == 'rff' or isinstance(_as_feature_config(opt), (list, tuple))


def get_camera_count(opt: CameraOptions) -> int:
    n_cameras = getattr(opt, 'n_cameras', 1)
    if isinstance(n_cameras, (list, tuple)):
        return 1
    return int(n_cameras)


def get_camera_feature_dim(opt: CameraOptions) -> int:
    cam_feature = _as_feature_config(opt)
    if isinstance(cam_feature, (list, tuple)):
        return int(cam_feature[0])
    return get_camera_count(opt) * 2


def get_rff_feature_config(opt: CameraOptions):
    cam_feature = _as_feature_config(opt)
    if not isinstance(cam_feature, (list, tuple)):
        return None
    if len(cam_feature) < 2:
        raise ValueError('RFF cam_feature should be [total_dim, num_scales].')
    return int(cam_feature[0]), int(cam_feature[1])


class MultiScaleRFF(nn.Module):
    def __init__(self, in_dim=3, total_dim=256, num_scales=4, sigma_min=0.01, sigma_max=10.0, seed=0):
        super().__init__()
        if total_dim % (2 * num_scales) != 0:
            raise ValueError('total_dim must be divisible by 2 * num_scales for sin/cos RFF features.')

        self.num_scales = num_scales
        self.total_dim = total_dim
        dim_per_scale = total_dim // num_scales // 2
        sigmas = np.logspace(np.log10(sigma_min), np.log10(sigma_max), num_scales)

        generator = torch.Generator(device='cpu')
        generator.manual_seed(seed)
        for s, sigma in enumerate(sigmas):
            b_s = torch.randn(in_dim, dim_per_scale, generator=generator) * float(sigma)
            self.register_buffer(f'B_{s}', b_s)

    def forward(self, x):
        features = []
        for s in range(self.num_scales):
            b_s = getattr(self, f'B_{s}').to(device=x.device, dtype=x.dtype)
            proj = x @ b_s
            feat_s = torch.cat([torch.cos(proj), torch.sin(proj)], dim=-1)
            feat_s = feat_s * (2.0 / feat_s.shape[-1]) ** 0.5
            features.append(feat_s)
        return torch.cat(features, dim=-1)


class CameraPoints(object):
    def __init__(self, batch_size, device):
        self.batch_size = batch_size
        self.device = device

    def __set_attr__(self, key, value):
        assert not self.__is_attr_exists__(key)
        self.__dict__[key] = value

    def __update_attr__(self, key, value):
        self.__dict__[key] = value

    def __get_attr__(self, key):
        if not self.__is_attr_exists__(key):
            return None
        return self.__dict__[key]

    def __del_attr__(self, key):
        if not self.__is_attr_exists__(key):
            return
        self.__dict__.pop(key)

    def __is_attr_exists__(self, key):
        return key in self.__dict__.keys()

    def keys(self):
        return self.__dict__.keys()

    def to_cuda(self, device=None, non_blocking=True):
        keys = self.keys()
        for key in keys:
            item = self.__get_attr__(key)
            if isinstance(item, torch.Tensor):
                if device is not None:
                    item = item.to(device, non_blocking=non_blocking)
                else:
                    item = item.cuda(non_blocking=non_blocking)
            if isinstance(item, list):
                for i in range(len(item)):
                    if isinstance(item[i], torch.Tensor):
                        if device is not None:
                            item[i] = item[i].to(device, non_blocking=non_blocking)
                        else:
                            item[i] = item[i].cuda(non_blocking=non_blocking)
            self.__update_attr__(key, item)
        if device is not None:
            self.device = device
        else:
            self.device = 'cuda'

    @property
    def layer_idx(self):
        return self.__get_attr__('layer_idx')

    @property
    def idx_ds(self):
        return self.__get_attr__('idx_ds')

    @property
    def idx_us(self):
        return self.__get_attr__('idx_us')

    @property
    def idx_group(self):
        return self.__get_attr__('idx_group')

    @property
    def pts_list(self):
        return self.__get_attr__('pts_list')

    @property
    def p(self):
        return self.__get_attr__('p')

    @property
    def f(self):
        return self.__get_attr__('f')

    @property
    def y(self):
        return self.__get_attr__('y')

    @property
    def f_cam(self):
        return self.__get_attr__('f_cam')

    @property
    def cameras(self):
        cameras = self.__get_attr__('orbit_cameras')
        return cameras

    @property
    def uv(self):
        item = self.__get_attr__('uv')
        return item

    @property
    def depths(self):
        item = self.__get_attr__('depths')
        return item

    @property
    def visible(self):
        item = self.__get_attr__('visible')
        return item

    @property
    def cam_intr(self):
        return self.__get_attr__('cam_intr')

    @property
    def cam_extr(self):
        return self.__get_attr__('cam_extr')

    @property
    def camera_positions(self):
        return self.__get_attr__('camera_positions')


    @property
    def offset(self):
        return self.__get_attr__('offset')

    @property
    def dete_info(self):
        return self.__get_attr__('dete_info')

    @property
    def label_pts(self):
        return self.__get_attr__('label_pts')

    @property
    def inverse_map(self):
        return self.__get_attr__('inverse_map')


    @property
    def curvature(self):
        return self.__get_attr__('curvature')


def generate_cameras(xyz, opt: CameraOptions):
    """
    :param xyz: [N, 3]
    :return: cameras, intrinsics, extrinsics according to opt.cam_gen_method
    """
    method = getattr(opt, 'cam_gen_method', 'center')
    if method in ('center', 'centroid'):
        return generate_cameras_by_center(xyz, opt)
    if method == 'farthest':
        return generate_cameras_by_farthest(xyz, opt)
    if method == 'cycle':
        camera_positions, _ = generate_spiral_cameras(xyz, n_cameras=get_camera_count(opt) * 2, radius=0.5)
        return [], None, None, camera_positions
    if method == 'rff':
        return [], None, None, None
    raise ValueError(f'Unknown camera generation method: {method}')



@torch.no_grad()
def generate_cameras_by_center(xyz, opt):
    """
    :param xyz: [N, 3]
    :return: n_cameras*2 cameras
    """
    n_cameras = get_camera_count(opt)
    cam_fovy = opt.cam_fovy
    cam_width, cam_height = opt.cam_field_size
    cam_sampler = create_sampler(opt.cam_sampler)

    centroid = points_centroid(xyz.unsqueeze(0)).squeeze(0)
    xyz_sampled, _ = cam_sampler(xyz=xyz.unsqueeze(0), n_samples=n_cameras)
    xyz_sampled = xyz_sampled.squeeze(0)
    cam_intr_all = []
    cam_extr_all = []
    cameras_all = []
    for j in range(n_cameras):
        cx, cy, cz = centroid
        x, y, z = xyz_sampled[j]
        outside_c = OrbitCamera(
            camid=2 * j + 1,
            width=cam_width,
            height=cam_height,
            campos=(x, y, z),
            target=(cx, cy, cz),
            fovy=cam_fovy,
            device=xyz.device,
        )
        cam_intr = outside_c.intrinsics
        cam_extr = outside_c.pose
        cam_intr_all.append(cam_intr)
        cam_extr_all.append(cam_extr)

        inside_c = OrbitCamera(
            camid=2 * j + 2,
            width=cam_width,
            height=cam_height,
            campos=(cx, cy, cz),
            target=(x, y, z),
            fovy=cam_fovy,
            device=xyz.device,
        )
        cam_intr = inside_c.intrinsics
        cam_extr = inside_c.pose
        cam_intr_all.append(cam_intr)
        cam_extr_all.append(cam_extr)
        cameras_all.append(outside_c)
        cameras_all.append(inside_c)
    cam_intr = torch.stack(cam_intr_all, dim=0)
    cam_extr = torch.stack(cam_extr_all, dim=0)
    return cameras_all, cam_intr, cam_extr


def generate_cameras_by_centroid(xyz, opt):
    return generate_cameras_by_center(xyz, opt)


@torch.no_grad()
def generate_cameras_by_farthest(xyz, opt):
    """
    :param xyz: [N, 3]
    :return: n_cameras*2 cameras
    """
    n_cameras = get_camera_count(opt)
    cam_fovy = opt.cam_fovy
    cam_width, cam_height = opt.cam_field_size
    cam_sampler = create_sampler(opt.cam_sampler)
    assert opt.cam_sampler == 'fps'

    xyz_sampled, idx = cam_sampler(xyz=xyz.unsqueeze(0), n_samples=n_cameras * 2 + 1)
    xyz_sampled = xyz_sampled.squeeze(0)
    cam_intr_all = []
    cam_extr_all = []
    cameras_all = []
    for j in range(1, n_cameras * 2 + 1):
        cx, cy, cz = xyz_sampled[j - 1]
        x, y, z = xyz_sampled[j]
        c = OrbitCamera(
            camid=j,
            width=cam_width,
            height=cam_height,
            campos=(x, y, z),
            target=(cx, cy, cz),
            fovy=cam_fovy,
            cam_index=idx[0][j],
            target_index=idx[0][j-1],
            device=xyz.device,
        )
        cam_intr = c.intrinsics
        cam_extr = c.pose
        cam_intr_all.append(cam_intr)
        cam_extr_all.append(cam_extr)
        cameras_all.append(c)
    cam_intr = torch.stack(cam_intr_all, dim=0)
    cam_extr = torch.stack(cam_extr_all, dim=0)
    return cameras_all, cam_intr, cam_extr


@torch.no_grad()
def generate_spiral_cameras(xyz, n_cameras=16, radius=2.0):
    """
    Generate cycle cameras on a golden spiral around the point-cloud center.
    """
    center = torch.mean(xyz, dim=0)
    phi = (1 + np.sqrt(5)) / 2
    indices = torch.arange(n_cameras, device=xyz.device, dtype=torch.float32)
    denom = max(n_cameras - 1, 1)

    y = 1 - (indices / float(denom)) * 2
    radius_at_y = torch.sqrt((1 - y * y).clamp(min=0))
    theta = 2 * np.pi * indices / phi

    x = torch.cos(theta) * radius_at_y
    z = torch.sin(theta) * radius_at_y
    camera_positions = torch.stack([x, y, z], dim=1) * radius + center

    def build_view_matrix(position):
        forward = F.normalize(center - position, dim=0)
        up = torch.tensor([0, 1, 0], dtype=torch.float32, device=xyz.device)
        right = torch.cross(up, forward, dim=0)
        if torch.norm(right) < 1e-6:
            up = torch.tensor([1, 0, 0], dtype=torch.float32, device=xyz.device)
            right = torch.cross(up, forward, dim=0)
        right = F.normalize(right, dim=0)
        up = torch.cross(forward, right, dim=0)
        return torch.stack([right, up, forward], dim=0)

    rotation_matrices = torch.stack([build_view_matrix(pos) for pos in camera_positions])
    points_centered = xyz.unsqueeze(0) - camera_positions.unsqueeze(1)
    camera_coords = torch.bmm(points_centered, rotation_matrices.transpose(1, 2))
    depths = camera_coords[..., 2]
    return camera_positions, depths


@torch.no_grad()
def project_points_to_cycle_camera(xyz, camera_positions, image_width=512, image_height=512, focal_length=120):
    """
    Project points to cycle cameras and return [N, C, 2], [N, C], [N, C].
    """
    n_cameras = camera_positions.shape[0]
    center = torch.mean(xyz, dim=0)

    cx = image_width / 2
    cy = image_height / 2
    fx = fy = focal_length

    forward = F.normalize(center.unsqueeze(0) - camera_positions, dim=1)
    global_up = torch.tensor([0, 1, 0], dtype=torch.float32, device=xyz.device).expand(n_cameras, -1)
    right = torch.cross(global_up, forward, dim=1)
    near_parallel = torch.norm(right, dim=1) < 1e-6
    if near_parallel.any():
        alt_up = torch.tensor([1, 0, 0], dtype=torch.float32, device=xyz.device).expand(n_cameras, -1)
        right[near_parallel] = torch.cross(alt_up[near_parallel], forward[near_parallel], dim=1)
    right = F.normalize(right, dim=1)
    up = torch.cross(forward, right, dim=1)
    rotation_matrices = torch.stack([right, up, forward], dim=2)

    points_centered = xyz.unsqueeze(1) - camera_positions.unsqueeze(0)
    points_cam = torch.einsum('nci,cij->ncj', points_centered, rotation_matrices.transpose(1, 2))
    depths = points_cam[:, :, 2]

    z_mask = depths > 0
    safe_z = torch.where(z_mask, depths, torch.ones_like(depths))
    x_proj = (points_cam[:, :, 0] * fx / safe_z) + cx
    y_proj = (points_cam[:, :, 1] * fy / safe_z) + cy
    pixel_coords = torch.stack([x_proj, y_proj], dim=-1)
    valid_mask = (x_proj >= 0) & (x_proj < image_width) & (y_proj >= 0) & (y_proj < image_height) & z_mask
    return pixel_coords, depths, valid_mask


class CameraHelper:
    def __init__(self,
                 opt: CameraOptions = None,
                 batch_size: int = 8,
                 device: str = 'cuda',
                 **kwargs):
        if opt is None:
            opt = CameraOptions.default(cam_gen_method='cycle')
        self.opt = opt
        self.batch_size = batch_size
        self.device = device
        rff_config = get_rff_feature_config(self.opt) if use_rff_camera_feature(self.opt) else None
        if rff_config is None:
            self.rff_encoder = None
        else:
            total_dim, num_scales = rff_config or (get_camera_feature_dim(self.opt), 4)
            self.rff_encoder = MultiScaleRFF(
                in_dim=3,
                total_dim=total_dim,
                num_scales=num_scales,
                sigma_min=getattr(self.opt, 'rff_sigma_min', 0.01),
                sigma_max=getattr(self.opt, 'rff_sigma_max', 10.0),
                seed=getattr(self.opt, 'rff_seed', 0),
            )
        self.cam_points = CameraPoints(batch_size=self.batch_size, device=self.device)

    def init_points(self):
        self.cam_points = CameraPoints(batch_size=self.batch_size, device=self.device)

    def to(self, device):
        self.device = device
        return self

    @torch.no_grad()
    def projects(self, xyz, scale=1., cam_batch=128):
        """
        :param xyz: [N, 3]
        :param scale: xyz scale factor
        :param cam_batch: projection batch size of camera
        :return: [N, 3]
        """
        assert len(xyz.shape) == 2
        method = getattr(self.opt, 'cam_gen_method', 'center')
        n_cameras = self.opt.n_cameras
        cam_width, cam_height = self.opt.cam_field_size
        use_shelter = self.opt.use_shelter
        if scale > 0:
            xyz_scaled = points_scaler(xyz.unsqueeze(0), scale=scale).squeeze(0)
        else:
            xyz_scaled = xyz

        if use_rff_camera_feature(self.opt):
            visible_camera = self.rff_encoder(xyz_scaled)
            self.cam_points.__update_attr__('visible', visible_camera.unsqueeze(0).float())
            self.cam_points.__update_attr__('depths', None)
            self.cam_points.__update_attr__('f_cam', visible_camera.float())
            self.cam_points.__update_attr__('camera_positions', None)
            return

        if method == 'cycle':
            camera_positions, _ = generate_spiral_cameras(xyz_scaled, n_cameras=n_cameras * 2, radius=0.5)
            _, depths, visible_camera = project_points_to_cycle_camera(
                xyz_scaled,
                camera_positions,
                image_width=cam_width,
                image_height=cam_height,
            )
            self.cam_points.__update_attr__('visible', visible_camera.unsqueeze(0).float())
            self.cam_points.__update_attr__('depths', depths)
            self.cam_points.__update_attr__('f_cam', visible_camera.float())
            self.cam_points.__update_attr__('camera_positions', camera_positions.unsqueeze(0))
            return

        cam_result = generate_cameras(xyz_scaled, self.opt)
        cam_all, cam_intr, cam_extr = cam_result[:3]
        self.cam_points.__update_attr__('orbit_cameras', cam_all)
        self.cam_points.__update_attr__('cam_intr', cam_intr)
        self.cam_points.__update_attr__('cam_extr', cam_extr)
        self.cam_points.__update_attr__('camera_positions', cam_extr[:, :3, 3].unsqueeze(0))

        total_cameras = cam_intr.shape[0]
        cam_batch = min(cam_batch, total_cameras)
        extent = 1.3
        uv_all, depths_all, visible_all = [], [], []
        for start in range(0, total_cameras, cam_batch):
            end = min(start + cam_batch, total_cameras)
            uv, depths = project_points(
                xyz_scaled,
                cam_intr[start:end],
                cam_extr[start:end],
                cam_width,
                cam_height,
                nearest=0,
                extent=extent,
            )
            uv = uv.permute(1, 2, 0)
            depths = depths.permute(1, 2, 0)
            if use_shelter:
                mW, mH = int(extent * cam_width) + 1, int(extent * cam_height) + 1
                bucket_size = (mH + 1) * (mW + 1)
                bucket = torch.zeros([bucket_size * (end - start)], device=xyz.device)
                offset = torch.arange(0, end - start, 1, device=xyz.device)
                uv, depths, visible = shelter_points(uv, depths, mW, mH, offset=offset, bucket=bucket)
            else:
                visible = (depths != 0).int()

            uv_all.append(uv)
            depths_all.append(depths)
            visible_all.append(visible)
        uv = torch.cat(uv_all, dim=-1)
        depths = torch.cat(depths_all, dim=-1)
        visible = torch.cat(visible_all, dim=-1)
        self.cam_points.__update_attr__('uv', uv)
        self.cam_points.__update_attr__('depths', depths)
        self.cam_points.__update_attr__('visible', visible)
        self.cam_points.__update_attr__('f_cam', visible.squeeze().float())

def calc_distance_scaler(full_p):
    # estimating a distance in Euclidean space as the scaler by random fps
    ps, _ = fps_sample(full_p.unsqueeze(0), 2, random_start_point=True)
    ps = ps.squeeze(0)
    p0, p1 = ps[0], ps[1]
    scaler = math.sqrt((p0[0] - p1[0]) ** 2 + (p0[1] - p1[1]) ** 2 + (p0[2] - p1[2]) ** 2)
    return scaler


def estimate_curvature_svd(p: torch.Tensor,
                           idx: torch.Tensor,
                           eps: float = 1e-8) -> torch.Tensor:
    """
    使用 batched SVD 计算点云 PCA 曲率（更快版本）

    p   : [N, 3] float32 或 float16, on GPU
    idx : [N, k] long, 每个点的 k 邻域索引
    return:
        curvature : [N] 非负曲率张量 (GPU)
    """

    # 1) 取邻域点: [N, k, 3]
    # 等价于 numpy 的 np.take(p, idx, axis=0)
    neighbor_pts = p[idx]          # [N, k, 3]

    # 2) 去中心化: diffs = neighbor - center
    diffs = neighbor_pts - p.unsqueeze(1)   # [N, k, 3]

    # 3) 对每个局部点集做 SVD
    #    diffs.shape = [N, k, 3] => torch.linalg.svdvals
    #    返回奇异值 s: [N, min(k, 3)] = [N, 3]，已按降序排序
    #    协方差矩阵 = (diffs^T diffs) / k
    #    协方差的特征值 λ_i = s_i^2 / k
    N, k, _ = diffs.shape
    # 如果你不需要梯度，确保在 no_grad 中调用这个函数更快
    s = torch.linalg.svdvals(diffs)       # [N, 3], s1 >= s2 >= s3

    # 4) 特征值 λ_i
    eigvals = (s ** 2) / float(k)         # [N, 3]

    # 5) 曲率 κ = λ_min / (λ1 + λ2 + λ3)
    #    λ_min = 最小特征值 = s3^2 / k
    #    为了数值稳定，做 clamp 保证 >= 0
    lambda_min = eigvals[:, -1].clamp(min=0.0)  # [N]
    eigvals_sum = eigvals.sum(dim=1) + eps      # [N]

    curvature = lambda_min / eigvals_sum        # [N]

    return curvature


def make_cam_points(cam_points, ks, grid_size=None, n_samples=None, up_sample=True, alpha=0.) -> CameraPoints:
    assert (grid_size is not None and n_samples is not None) is False
    assert (grid_size is None and n_samples is None) is False
    n_layers = len(ks)
    full_p = cam_points.p
    full_visible = cam_points.visible.squeeze().byte()
    scaler = calc_distance_scaler(full_p)

    full_p = full_p.contiguous()
    full_visible = full_visible.contiguous()
    visible = full_visible
    p = full_p

    idx_ds = []
    idx_us = []
    idx_group = []
    idx_group_small = []
    idx_gs_group = []

    curvature = None
    c = None

    c_flag = False

    for i in range(n_layers):
        # down sample by grid sample or fps
        if i > 0:
            if grid_size is not None:
                gsize = grid_size[i-1]
                if p.is_cuda:
                    ds_idx = grid_subsampling(p.detach().cpu(), gsize)
                else:
                    ds_idx = grid_subsampling(p, gsize)
            else:
                _, ds_idx = fps_sample(p.unsqueeze(0), n_samples[i-1])
                ds_idx = ds_idx.squeeze(0)

            # 对ds_idx按照升序进行排序
            ds_idx = torch.sort(ds_idx)[0]
            p = p[ds_idx]
            c = c[ds_idx]   

            visible = visible[ds_idx]
            idx_ds.append(ds_idx)

        # knn group by kdtree
        k = ks[i]
        kdt = KDTree(p.numpy(), visible.numpy())
        _, idx = kdt.query(p.numpy(), visible.numpy(), k=k, alpha=alpha, scaler=scaler)
        # 这个idx是按照顺序排列的，越近的越靠前
        idx_small = idx[:,:k//4]

        # 计算曲率
        if c_flag == False:
            # 计算曲率
            curvature = estimate_curvature_svd(p, torch.from_numpy(idx).long().to(p.device))
            c = curvature
            c_flag = True

        idx_group.append(torch.from_numpy(idx).long())
        idx_group_small.append(torch.from_numpy(idx_small).long())

        # up sample by nn interpolation
        if i > 0 and up_sample:
            _, us_idx = kdt.query(full_p.numpy(), full_visible.numpy(), k=1, alpha=alpha, scaler=scaler)
            idx_us.append(torch.from_numpy(us_idx).long())

    cam_points.__update_attr__('idx_ds', idx_ds)
    cam_points.__update_attr__('idx_us', idx_us)
    cam_points.__update_attr__('idx_group', idx_group)
    cam_points.__update_attr__('idx_group_small', idx_group_small)
    cam_points.__update_attr__('idx_gs_group', idx_gs_group)

    if not up_sample:
        cam_points.__update_attr__('curvature', c)

    if up_sample and c_flag == True:
        cam_points.__update_attr__('curvature', curvature)

    return cam_points


# 在merge_cam_points中，尝试加入offset(偏移)的数据
def merge_cam_points(cam_points_list, up_sample=True, detect_set=False, inverse=False) -> CameraPoints:
    assert len(cam_points_list) > 0
    new_cam_points = CameraPoints(batch_size=len(cam_points_list),
                                  device=cam_points_list[0].device)

    p_all = []
    f_cam_all = []
    f_all = []
    curvature_all = []
    rgb_all = []
    y_all = []
    idx_ds_all = []
    idx_us_all = []
    idx_group_all = []
    idx_group_small_all = []
    pts_all = []

    if detect_set:
        dete_info_all = {}

    if inverse:
        inverse_map_all = []
        label_pts_all = []
        inverse_offset_all = [0]

    n_layers = len(cam_points_list[0].idx_group)

    # offset = [[0] for _ in range(n_layers)]
    offset = [[0] for _ in range(n_layers)]

    pts_per_layer = [0] * n_layers


    for i in range(len(cam_points_list)):
        cam_points = cam_points_list[i] # 拿到的是一个完整的点云
        p_all.append(cam_points.p)
        curvature_all.append(cam_points.curvature)
        f_cam_all.append(cam_points.f_cam)
        f_all.append(cam_points.f)
        
        if inverse:
            inverse_map_all.append(cam_points.inverse_map)
            label_pts_all.append(cam_points.label_pts)
            inverse_offset_all.append(inverse_offset_all[-1] + cam_points.label_pts.shape[0])
        
        
        rgb = cam_points.__get_attr__('rgb')
        if rgb is not None:
            rgb_all.append(rgb)
        y_all.append(cam_points.y)

        idx_ds = cam_points.idx_ds
        idx_us = cam_points.idx_us
        idx_group = cam_points.idx_group # 每一层的group
        idx_group_small = cam_points.idx_group_small # 每一层的small group
        
        pts = []

        for layer_idx in range(n_layers):
            
            if layer_idx < len(idx_ds):
                idx_ds[layer_idx].add_(pts_per_layer[layer_idx])
                if up_sample:
                    idx_us[layer_idx].add_(pts_per_layer[layer_idx + 1])
            
            idx_group[layer_idx].add_(pts_per_layer[layer_idx]) # 第n层的group
            idx_group_small[layer_idx].add_(pts_per_layer[layer_idx])

            pts.append(idx_group[layer_idx].shape[0])

        idx_ds_all.append(idx_ds)
        idx_us_all.append(idx_us)
        idx_group_all.append(idx_group)
        idx_group_small_all.append(idx_group_small)
        pts_all.append(pts)
        pts_per_layer = [pt + idx.shape[0] for (pt, idx) in zip(pts_per_layer, idx_group)]

        for layer_idx, pts in enumerate(pts_per_layer):
            offset[layer_idx].append(pts)

        if detect_set:
            for key in cam_points.dete_info.keys():
                # 获取数据
                info = cam_points.dete_info[key]
                info = np.expand_dims(info, axis=0)
                info = torch.from_numpy(info)

                # 创建key
                if key not in dete_info_all:
                    dete_info_all[key] = info
                else:
                    data_origin = dete_info_all[key]
                    data_new = torch.cat((data_origin, info), dim=0)
                    dete_info_all[key] = data_new

    p = torch.cat(p_all, dim=0) 
    new_cam_points.__update_attr__('p', p)

    f_cam = torch.cat(f_cam_all, dim=0)
    new_cam_points.__update_attr__('f_cam', f_cam)

    curvature = torch.cat(curvature_all, dim=0)
    new_cam_points.__update_attr__('curvature', curvature)

    f = torch.cat(f_all, dim=0)
    new_cam_points.__update_attr__('f', f)

    if len(rgb_all) > 0:
        rgb = torch.cat(rgb_all, dim=0)
        new_cam_points.__update_attr__('rgb', rgb)

    y = torch.cat(y_all, dim=0)
    new_cam_points.__update_attr__('y', y)

    # layer_idx is [1, 2, 3] when CamPoint layers = 4
    idx_ds = [torch.cat(idx, dim=0) for idx in zip(*idx_ds_all)]
    new_cam_points.__update_attr__('idx_ds', idx_ds)

    # layer_idx is [2, 1, 0] when CamPoint layers = 4
    idx_us = [torch.cat(idx, dim=0) for idx in zip(*idx_us_all)]
    new_cam_points.__update_attr__('idx_us', idx_us)

    # layer_idx is [0, 1, 2, 3] when CamPoint layers = 4
    idx_group = [torch.cat(idx, dim=0) for idx in zip(*idx_group_all)]
    new_cam_points.__update_attr__('idx_group', idx_group)


    idx_group_small = [torch.cat(idx, dim=0) for idx in zip(*idx_group_small_all)]
    new_cam_points.__update_attr__('idx_group_small', idx_group_small)

    # batch_size * layer_idx is [0, 1, 2, 3] when CamPoint layers = 4
    pts_list = torch.tensor(pts_all, dtype=torch.int64)
    pts_list = pts_list.view(-1, n_layers).transpose(0, 1).contiguous()
    new_cam_points.__update_attr__('pts_list', pts_list)
    

    offset = [torch.tensor(off, dtype=torch.int64) for off in offset]
    new_cam_points.__update_attr__('offset', offset)

    if detect_set:
        new_cam_points.__update_attr__('dete_info', dete_info_all)

    if inverse:
        inverse_map = torch.cat(inverse_map_all, dim=0)
        new_cam_points.__update_attr__('inverse_map', inverse_map)

        label_pts = torch.cat(label_pts_all, dim=0)
        new_cam_points.__update_attr__('label_pts', label_pts)

        inverse_offset = torch.tensor(inverse_offset_all, dtype=torch.int64)
        new_cam_points.__update_attr__('inverse_offset', inverse_offset)

    return new_cam_points
