import math
from dataclasses import dataclass, field

import torch
from pykdtree.kdtree import KDTree

from utils.cutils import grid_subsampling
from utils.subsample import fps_sample
import torch.nn.functional as F
import numpy as np



def grid_sample(xyz, grid_size, hash_type="fnv", return_grid_coord=False):
    """
    :param xyz: [B, N, 3]
    :param grid_size: float, the size of the grid
    :param hash_type: str, the hash type
    :return: [B, N, 3]
    """
    B, N, _ = xyz.shape
    grid = (xyz / grid_size).floor().long()
    grid = grid.clamp(min=0)
    return grid


def points_scaler(xyz, scale=1.):
    """
    :param xyz: [B, N, 3]
    :param scale: float, scale factor, by default 1.0, which means scale points xyz into [0, 1]
    :return: [B, N, 3]]
    """
    mi, ma = xyz.min(dim=1, keepdim=True)[0], xyz.max(dim=1, keepdim=True)[0]
    xyz = (xyz - mi) / (ma - mi + 1e-12)
    return xyz * scale



@dataclass
class CameraOptions(dict):
    # virtual camera numbers 虚拟相机数量
    n_cameras: int = 8
    # camera field of view in degree along y-axis. 相机视图角度
    cam_fovy: float = 60.0
    # camera field size, [width, height] 相机视图大小
    cam_field_size: list = field(default_factory=list)
    # use shelter points 使用遮罩点
    use_shelter: bool = False
    # camera sampler, ['random', 'fps', ...] 相机采样器
    cam_sampler: str = 'fps'
    # generate camera method, ['cycle', 'center']; 'centroid' is kept as an alias of 'center'.
    cam_gen_method: str = 'cycle'

    @classmethod
    def default(cls, n_cameras=8, cam_gen_method='cycle'):
        return CameraOptions(
            n_cameras=n_cameras,
            cam_fovy=120.0,
            cam_field_size=[512, 512],
            use_shelter=False,
            cam_sampler='fps',
            cam_gen_method=cam_gen_method
        )

    def __str__(self):
        return f'''CameraOptions(
            n_cameras={self.n_cameras},
            cam_fovy={self.cam_fovy},
            cam_field_size={self.cam_field_size},
            use_shelter={self.use_shelter},
            cam_sampler={self.cam_sampler},
            cam_gen_method={self.cam_gen_method})'''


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
    def preenc_xyz(self):
        return self.__get_attr__('preenc_xyz')
    

    @property
    def curvature(self):
        return self.__get_attr__('curvature')
        


def generate_spiral_cameras(xyz, n_cameras=16, radius=2.0):
    """
    使用黄金螺旋算法在点云周围生成摄像头
    Args:
        xyz: [N, 3] 点云
        n_cameras: 摄像头数量
        radius: 摄像头到点云中心的距离
    Returns:
        camera_positions: [n_cameras, 3] 摄像头位置
        depths: [N, n_cameras] 每个点到每个摄像头的深度
    """
    # 1. 计算点云中心
    center = torch.mean(xyz, dim=0)  # [3]
    
    # 2. 使用黄金螺旋算法生成摄像头位置
    phi = (1 + np.sqrt(5)) / 2  # 黄金比例
    indices = torch.arange(n_cameras, device=xyz.device)
    
    # 计算球面坐标
    denom = max(n_cameras - 1, 1)
    y = 1 - (indices / float(denom)) * 2  # y从1变化到-1
    radius_at_y = torch.sqrt((1 - y * y).clamp(min=0))  # 在当前y值的圆半径
    
    theta = 2 * np.pi * indices / phi  # 黄金角旋转
    
    x = torch.cos(theta) * radius_at_y
    z = torch.sin(theta) * radius_at_y
    
    # 组合成相机位置
    camera_positions = torch.stack([x, y, z], dim=1) * radius
    camera_positions = camera_positions + center  # 将相机位置移动到点云中心周围

    # 3. 构建相机外参矩阵
    def build_view_matrix(position):
        # 计算相机坐标系
        forward = center - position  # 摄像头朝向中心
        forward = forward / torch.norm(forward)
        up = torch.tensor([0,1,0], dtype=torch.float32, device=xyz.device)  # 全局上方向
        right = torch.cross(up, forward, dim=0)
        if torch.norm(right) < 1e-6:
            up = torch.tensor([1,0,0], dtype=torch.float32, device=xyz.device)
            right = torch.cross(up, forward, dim=0)
        right = right / torch.norm(right)
        up = torch.cross(forward, right, dim=0)
        return torch.stack([right, up, forward], dim=0)  # [3,3]旋转矩阵

    # 4. 批量计算所有相机的变换矩阵
    rotation_matrices = torch.stack([build_view_matrix(pos) for pos in camera_positions])  # [n_cameras,3,3]
    
    # 5. 计算深度
    # 将点云转换到每个相机的坐标系
    points_centered = xyz.unsqueeze(0) - camera_positions.unsqueeze(1)  # [n_cameras,N,3]
    camera_coords = torch.bmm(points_centered, rotation_matrices.transpose(1, 2))  # [n_cameras,N,3]
    depths = camera_coords[..., 2]  # 取Z轴作为深度 [n_cameras,N]
    
    return camera_positions, depths


def project_points_to_camera(xyz, camera_positions, image_width=512, image_height=512, focal_length=120):
    """
    使用GPU并行将点云投影到每个相机的图像平面上
    Args:
        xyz: [N, 3] 点云
        camera_positions: [n_cameras, 3] 相机位置
        image_width: 图像宽度
        image_height: 图像高度
        focal_length: 焦距
    Returns:
        pixel_coords: [N, n_cameras, 2] 每个点在每个相机上的像素坐标
        depths: [N, n_cameras] 每个点到每个相机的深度
        valid_mask: [N, n_cameras] 每个点是否在相机视野内的掩码
    """
    n_cameras = camera_positions.shape[0]
    n_points = xyz.shape[0]
    center = torch.mean(xyz, dim=0)
    
    # 相机内参
    cx = image_width / 2
    cy = image_height / 2
    fx = fy = focal_length
    
    # 批量计算所有相机的视图矩阵
    # 计算相机朝向
    forward = center.unsqueeze(0) - camera_positions  # [n_cameras, 3]
    forward = F.normalize(forward, dim=1)  # 归一化
    
    # 计算相机坐标系
    global_up = torch.tensor([0, 1, 0], dtype=torch.float32, device=xyz.device).expand(n_cameras, -1)
    right = torch.cross(global_up, forward, dim=1)
    near_parallel = torch.norm(right, dim=1) < 1e-6
    if near_parallel.any():
        alt_up = torch.tensor([1, 0, 0], dtype=torch.float32, device=xyz.device).expand(n_cameras, -1)
        right[near_parallel] = torch.cross(alt_up[near_parallel], forward[near_parallel], dim=1)
    right = F.normalize(right, dim=1)
    up = torch.cross(forward, right, dim=1)
    
    # 构建旋转矩阵 [n_cameras, 3, 3]
    rotation_matrices = torch.stack([right, up, forward], dim=2)
    
    # 将点云扩展为 [N, 1, 3] 以便广播
    points_expanded = xyz.unsqueeze(1)  # [N, 1, 3]
    
    # 将相机位置扩展为 [1, n_cameras, 3] 以便广播
    cam_pos_expanded = camera_positions.unsqueeze(0)  # [1, n_cameras, 3]
    
    # 计算点云在每个相机坐标系中的坐标 [N, n_cameras, 3]
    points_centered = points_expanded - cam_pos_expanded
    
    # 旋转矩阵转置 [n_cameras, 3, 3]
    rotation_matrices_t = rotation_matrices.transpose(1, 2)
    
    # 批量矩阵乘法 [N, n_cameras, 3] = [N, n_cameras, 3] @ [n_cameras, 3, 3]
    # 使用爱因斯坦求和约定进行批量矩阵乘法
    points_cam = torch.einsum('nci,cij->ncj', points_centered, rotation_matrices_t)
    
    # 提取深度值 [N, n_cameras]
    depths = points_cam[:, :, 2]
    
    # 透视投影
    # 避免除以零，使用掩码
    z_mask = depths > 0
    safe_z = torch.where(z_mask, depths, torch.ones_like(depths))
    
    # 计算投影坐标 [N, n_cameras, 2]
    x_proj = (points_cam[:, :, 0] * fx / safe_z) + cx
    y_proj = (points_cam[:, :, 1] * fy / safe_z) + cy
    pixel_coords = torch.stack([x_proj, y_proj], dim=-1)
    
    # 创建有效性掩码
    valid_mask = (x_proj >= 0) & (x_proj < image_width) & \
                 (y_proj >= 0) & (y_proj < image_height) & \
                 z_mask
    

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
        method = getattr(self.opt, 'cam_gen_method', 'cycle')
        n_cameras = self.opt.n_cameras

        if method in ('center', 'centroid', 'farthest'):
            from backbone.camera import CameraHelper as CenterCameraHelper
            center_helper = CenterCameraHelper(opt=self.opt, batch_size=self.batch_size, device=self.device)
            center_helper.projects(xyz, scale=scale, cam_batch=cam_batch)
            center_points = center_helper.cam_points
            for key in center_points.keys():
                self.cam_points.__update_attr__(key, center_points.__get_attr__(key))
            return

        if method != 'cycle':
            raise ValueError(f'Unknown camera generation method: {method}')

        if scale > 0:
            # recommend to use scaler
            xyz_scaled = points_scaler(xyz.unsqueeze(0), scale=scale).squeeze(0)
        else:
            xyz_scaled = xyz

        cam_width, cam_height = self.opt.cam_field_size
        camera_positions, _ = generate_spiral_cameras(xyz_scaled, n_cameras=n_cameras * 2, radius=0.5)
        _, depths, visible_camera = project_points_to_camera(
            xyz_scaled,
            camera_positions,
            image_width=cam_width,
            image_height=cam_height,
        )

        self.cam_points.__update_attr__('visible', visible_camera.unsqueeze(0).float())
        self.cam_points.__update_attr__('depths', depths)
        self.cam_points.__update_attr__('f_cam', visible_camera.float())
        self.cam_points.__update_attr__('camera_positions', camera_positions.unsqueeze(0))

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



def estimate_curvature_mls(p: torch.Tensor, 
                           idx: torch.Tensor, 
                           h: float = 0.1, 
                           eps: float = 1e-8) -> torch.Tensor:
    """
    使用移动最小二乘法 (MLS) 拟合局部二次曲面并计算平均曲率。
    
    参数:
        p   : [N, 3] 点云坐标 (GPU)
        idx : [N, k] 近邻索引
        h   : MLS 权重函数的平滑参数 (通常取邻域平均距离)
        eps : 数值稳定性常数
        
    返回:
        mean_curvature : [N] 每个点的绝对平均曲率
    """
    N, k = idx.shape
    device = p.device

    # 1. 提取邻域点并中心化
    # neighbors: [N, k, 3], points_expanded: [N, 1, 3]
    neighbors = p[idx]
    neighbors_centered = neighbors - p.unsqueeze(1) 

    # 2. 初始法线估计 (用于建立局部坐标系 u, v, w)
    # 使用 PCA 获取最小特征值对应的特征向量作为局部 z 轴 (w)
    cov = torch.matmul(neighbors_centered.transpose(1, 2), neighbors_centered) / k
    # linalg.eigh 针对对称矩阵更快，eigenvectors[:, :, 0] 是最小特征值对应的法线
    _, eigenvectors = torch.linalg.eigh(cov)
    w = eigenvectors[:, :, 0] # [N, 3]

    # 3. 构造局部正交基 (Gram-Schmidt)
    # 找到一个不与 w 平行的参考向量
    ref = torch.tensor([1.0, 0.0, 0.0], device=device).expand(N, 3).clone()
    is_parallel = torch.abs(torch.sum(w * ref, dim=-1)) > 0.9
    ref[is_parallel] = torch.tensor([0.0, 1.0, 0.0], device=device)
    
    u = torch.linalg.cross(ref, w)
    u = u / (torch.norm(u, dim=-1, keepdim=True) + eps)
    v = torch.linalg.cross(w, u) # [N, 3]

    # 4. 转换邻域点到局部坐标系 (u_coord, v_coord, w_coord)
    u_coords = torch.sum(neighbors_centered * u.unsqueeze(1), dim=-1) # [N, k]
    v_coords = torch.sum(neighbors_centered * v.unsqueeze(1), dim=-1) # [N, k]
    w_coords = torch.sum(neighbors_centered * w.unsqueeze(1), dim=-1) # [N, k]

    # 5. MLS 二次曲面拟合: w = a*u^2 + b*uv + c*v^2 + d*u + e*v + f
    # 构造设计矩阵 X: [N, k, 6]
    X = torch.stack([
        u_coords**2, 
        u_coords * v_coords, 
        v_coords**2, 
        u_coords, 
        v_coords, 
        torch.ones_like(u_coords)
    ], dim=-1)

    # 计算权重 (高斯核)
    dists_sq = torch.sum(neighbors_centered**2, dim=-1) # [N, k]
    weights = torch.exp(-dists_sq / (h**2 + eps)) # [N, k]

    # 求解加权最小二乘 (WLS): (X^T W X) beta = X^T W w_coords
    # 优化计算: X^T W -> [N, 6, k]
    XTW = X.transpose(1, 2) * weights.unsqueeze(1)
    # A = X^T W X: [N, 6, 6]
    A = torch.matmul(XTW, X)
    # B = X^T W w_coords: [N, 6, 1]
    B = torch.matmul(XTW, w_coords.unsqueeze(-1))

    # 解线性方程组 A * beta = B
    # 加入微小正则化防止矩阵奇异
    reg = torch.eye(6, device=device).unsqueeze(0) * eps
    beta = torch.linalg.solve(A + reg, B).squeeze(-1) # [N, 6] -> (a, b, c, d, e, f)

    # 6. 计算微分几何曲率
    # 在原点 (u=0, v=0) 处，系数 d, e 分别是一阶偏导 f_u, f_v
    # a, b, c 与二阶偏导相关: f_uu=2a, f_vv=2c, f_uv=b
    a, b, c, d, e = beta[:, 0], beta[:, 1], beta[:, 2], beta[:, 3], beta[:, 4]
    
    # 平均曲率公式: H = ((1+f_v^2)f_uu - 2f_u*f_v*f_uv + (1+f_u^2)f_vv) / (2 * (1+f_u^2+f_v^2)^1.5)
    num = (1 + e**2) * (2 * a) - 2 * d * e * b + (1 + d**2) * (2 * c)
    den = 2 * torch.pow(1 + d**2 + e**2, 1.5)
    
    mean_curvature = torch.abs(num / (den + eps))

    return mean_curvature



def make_cam_points(cam_points, ks, grid_size=None, n_samples=None, up_sample=True, alpha=0., preenc_npoints=None) -> CameraPoints:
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
                    ds_idx = grid_subsampling(p.detach().cpu(), gsize)  # 网格下采样
                else:
                    ds_idx = grid_subsampling(p, gsize)

                # 保障最后的采样不会少于preenc_npoints
                if preenc_npoints!= None and ds_idx.shape[0] < preenc_npoints:
                    ds_idx = fps_sample(p.unsqueeze(0), preenc_npoints)[1].squeeze(0)

                if i == n_layers - 1 and preenc_npoints is not None:
                    # 最后一层采样保障等于preenc_npoints
                    if ds_idx.shape[0] > preenc_npoints:
                        ds_idx = fps_sample(p.unsqueeze(0), preenc_npoints)[1].squeeze(0)

            else:
                # 在推理过程中使用fps直接进行下采样会导致信息丢失
                _, ds_idx = fps_sample(p.unsqueeze(0), n_samples[i-1])
                ds_idx = ds_idx.squeeze(0)
            

            # 对ds_idx按照升序进行排序
            ds_idx = torch.sort(ds_idx)[0]
            p = p[ds_idx]
            c = c[ds_idx]


            if i == n_layers - 1 and preenc_npoints is not None:
                preenc_xyz = p

            visible = visible[ds_idx]
            idx_ds.append(ds_idx)

        # knn group by kdtree
        k = ks[i]

        kdt = KDTree(p.numpy(), visible.numpy()) # 构建KDTree
        _, idx = kdt.query(p.numpy(), visible.numpy(), k=k, alpha=alpha, scaler=scaler) # 
        
        # 这个idx是按照顺序排列的，越近的越靠前
        idx_small = idx[:,:k//4]

        # 计算曲率
        if c_flag == False:
            # 计算曲率
            curvature = estimate_curvature_svd(p, torch.from_numpy(idx).long().to(p.device))
            c = curvature
            c_flag = True

        # 对idx按照升序进行排序
        idx_group.append(torch.from_numpy(idx).long())
        idx_group_small.append(torch.from_numpy(idx_small).long())
        
        # up sample by nn interpolation
        if i > 0 and up_sample:
            _, us_idx = kdt.query(full_p.numpy(), full_visible.numpy(), k=1, alpha=alpha, scaler=scaler)  # KNN 差值上采样
            # 对us_idx按照升序进行排序
            # np.random.shuffle(us_idx.T)
            # us_idx = np.sort(us_idx)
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

    if preenc_npoints is not None:
        cam_points.__update_attr__('preenc_xyz', preenc_xyz)
    return cam_points


# 在merge_cam_points中，尝试加入offset(偏移)的数据
def merge_cam_points(cam_points_list, up_sample=True, detect_set=False, inverse=False) -> CameraPoints:
    assert len(cam_points_list) > 0
    new_cam_points = CameraPoints(batch_size=len(cam_points_list),
                                  device=cam_points_list[0].device)

    p_all = []
    curvature_all = []
    f_cam_all = []
    f_all = []
    camera_positions_all = [cam_points_list[0].camera_positions]
    rgb_all = []
    y_all = []
    idx_ds_all = []
    idx_us_all = []
    idx_group_all = []
    idx_group_small_all = []
    pts_all = []

    if detect_set:
        dete_info_all = {}
        preenc_xyz_all = []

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
            preenc_xyz_all.append(cam_points.preenc_xyz)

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

    curvature = torch.cat(curvature_all, dim=0)
    new_cam_points.__update_attr__('curvature', curvature)

    f_cam = torch.cat(f_cam_all, dim=0)
    new_cam_points.__update_attr__('f_cam', f_cam)

    camera_positions = torch.cat(camera_positions_all, dim=0)
    new_cam_points.__update_attr__('camera_positions', camera_positions)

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

        new_preenc_xyz = torch.cat(preenc_xyz_all, dim=0) 
        new_cam_points.__update_attr__('preenc_xyz', new_preenc_xyz)

    if inverse:
        inverse_map = torch.cat(inverse_map_all, dim=0)
        new_cam_points.__update_attr__('inverse_map', inverse_map)

        label_pts = torch.cat(label_pts_all, dim=0)
        new_cam_points.__update_attr__('label_pts', label_pts)

        inverse_offset = torch.tensor(inverse_offset_all, dtype=torch.int64)
        new_cam_points.__update_attr__('inverse_offset', inverse_offset)

    return new_cam_points