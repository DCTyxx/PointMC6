import __init__

import math
import random
import os
import numpy as np
import scipy
import torch

from pathlib import Path
from torch.utils.data import Dataset

from backbone.camera import CameraOptions, CameraHelper, make_cam_points, merge_cam_points
from utils.cutils import grid_subsampling, grid_subsampling_test


class ElasticDistortion(object): # 对点云数据进行弹性形变数据增强
    def __init__(self, distortion_params=None):
        self.distortion_params = [[0.2, 0.4], [0.8, 1.6]] if distortion_params is None else distortion_params

    @staticmethod
    def elastic_distortion(coords, granularity, magnitude):
        """
        Apply elastic distortion on sparse coordinate space.
        pointcloud: numpy array of (number of points, at least 3 spatial dims)
        granularity: size of the noise grid (in same scale[m/cm] as the voxel grid)
        magnitude: noise multiplier
        """
        blurx = np.ones((3, 1, 1, 1)).astype('float32') / 3
        blury = np.ones((1, 3, 1, 1)).astype('float32') / 3
        blurz = np.ones((1, 1, 3, 1)).astype('float32') / 3
        coords_min = coords.min(0)

        # Create Gaussian noise tensor of the size given by granularity.
        noise_dim = ((coords - coords_min).max(0) // granularity).astype(int) + 3
        noise = np.random.randn(*noise_dim, 3).astype(np.float32)

        # Smoothing.
        for _ in range(2):
            noise = scipy.ndimage.convolve(noise, blurx, mode='constant', cval=0)
            noise = scipy.ndimage.convolve(noise, blury, mode='constant', cval=0)
            noise = scipy.ndimage.convolve(noise, blurz, mode='constant', cval=0)

        # Trilinear interpolate noise filters for each spatial dimensions.
        ax = [
            np.linspace(d_min, d_max, d)
            for d_min, d_max, d in zip(coords_min - granularity, coords_min + granularity *
                                       (noise_dim - 2), noise_dim)
        ]
        interp = scipy.interpolate.RegularGridInterpolator(ax, noise, bounds_error=False, fill_value=0)
        coords += interp(coords) * magnitude
        return coords

    def __call__(self, coord):

        if random.random() < 0.95:
            for granularity, magnitude in self.distortion_params:
                coord = self.elastic_distortion(coord, granularity, magnitude)
        return coord


class ScannetppDataset(Dataset):
    def __init__(
            self, 
            dataset_dir="/mnt/data/1/xxyu/pointcloud/scannet",
            split='train',
            loop=6, # 训练集循环次数
            warmup=False, # 是否使用warmup
            voxel_max=64000, # 体素最大数量
            k=[24, 24, 24, 24, 24], # 每层相机采样点数量
            grid_size=[0.04, 0.08, 0.16, 0.32], # 每层体素大小
            alpha=0.,
            batch_size=8,
            cam_opts: CameraOptions = CameraOptions.default(cam_gen_method='center')):
        super().__init__()

        self.data_root = Path(dataset_dir)
        self.split = split

        if split == 'train':
            self.train = True
        else:
            self.train = False

        # 场景路径
        self.data_root = os.path.join(self.data_root, split)
        # 场景列表
        self.data_list = os.listdir(self.data_root)
        # 场景列表路径
        self.data_paths = [os.path.join(self.data_root, data_name) for data_name in self.data_list]

        self.loop = loop # 训练集循环次数
        self.warmup = warmup
        self.voxel_max = voxel_max
        self.k = k
        self.grid_size = grid_size
        self.alpha = alpha
        self.batch_size = batch_size
        self.cam_opts = cam_opts

        assert len(self.data_paths) > 0

        if self.train and warmup:
            max_n = 0
            selected_data = self.data_paths[0]
            for path in self.data_paths:
                coord_path = os.path.join(path, 'coord.npy')
                n = np.load(coord_path).astype(np.float32).shape[0]
                if n > max_n:
                    max_n = n
                    selected_data = path

            # use selected data with max n to warmup model
            self.data_paths = [selected_data]  

        self.datas = [self.load_data(path) for path in self.data_paths]
        self.els = ElasticDistortion() # 弹性形变数据增强


    def load_data(self, path):

        sp_path = os.path.join(path, 'superpoint.npy')
        super_point = np.load(sp_path).astype(np.float32)

        seg_path = os.path.join(path, 'segment.npy')
        segment = np.load(seg_path).astype(np.int32)

        norm_path = os.path.join(path, 'normal.npy')
        normal = np.load(norm_path).astype(np.float32)

        ins_path = os.path.join(path, 'instance.npy')
        instance = np.load(ins_path).astype(np.int32)

        coord_path = os.path.join(path, 'coord.npy')
        coord = np.load(coord_path).astype(np.float32)

        color_path = os.path.join(path, 'color.npy')
        color = np.load(color_path).astype(np.float32)

        return {
            'super_point': super_point,
            'segment': segment,
            'normal': normal,
            'instance': instance,
            'coord': coord,
            'color': color
        }


    def __len__(self):
        return len(self.datas) * self.loop

    def __getitem__(self, idx):
        
        if not self.train:
            return self.get_test_item(idx)

        idx //= self.loop


        scene = self.datas[idx]

        xyz = scene['coord']
        col = scene['color']
        norm = scene['normal']
        instance = scene['instance']
        sp = scene['super_point']
        lbl = scene['segment'][:,0]

        # 数据增强，旋转
        angle = random.random() * 2 * math.pi
        cos, sin = math.cos(angle), math.sin(angle)
        rotmat = np.array([[cos, sin, 0], [-sin, cos, 0], [0, 0, 1]])
        norm = norm @ rotmat
        rotmat *= random.uniform(0.8, 1.2)
        xyz = xyz @ rotmat
        xyz = self.els(xyz) # 弹性形变数据增强
        xyz -= xyz.min(axis=0)[0]
        
        xyz = torch.from_numpy(xyz).float()
        col = torch.from_numpy(col).float()
        norm = torch.from_numpy(norm).float()
        lbl = torch.from_numpy(lbl).long()
        sp = torch.from_numpy(sp).long()
        instance = torch.from_numpy(instance).long()

        # 采样稀疏化
        indices = grid_subsampling(xyz, 0.02, 2.5 / 1.5)
        xyz = xyz[indices]

        # 随机选择voxel_max个点，稀疏化之后实现random crop
        if xyz.shape[0] > self.voxel_max:
            pt = random.choice(xyz)
            condition = (xyz - pt).square().sum(dim=1).argsort()[:self.voxel_max].sort()[0]  # sort to preserve locality
            xyz = xyz[condition]
            indices = indices[condition]

        col = col[indices].float()
        lbl = lbl[indices]
        norm = norm[indices]

        sp = sp[indices]
        instance = instance[indices]

        # 数据增强，颜色抖动
        if random.random() < 0.2:
            col.fill_(0.)
        else:
            if random.random() < 0.2:
                colmin = col.min(dim=0, keepdim=True)[0]
                colmax = col.max(dim=0, keepdim=True)[0]
                scale = 255 / (colmax - colmin)
                alpha = random.random()
                col = (1 - alpha + alpha * scale) * col - alpha * colmin * scale
            col.mul_(1 / 250.)
        if self.train and random.random() < 0.2:
            norm.fill_(0.)

        height = xyz[:, 2:]
        feature = torch.cat([col, height, norm], dim=1) # 点的特征：颜色+高度+法向量
        
        cam_helper = CameraHelper(self.cam_opts, batch_size=self.batch_size, device=xyz.device)
        cam_helper.projects(xyz, scale=0)
        cam_helper.cam_points.__update_attr__('p', xyz)
        cam_helper.cam_points = make_cam_points(
            cam_helper.cam_points, 
            self.k, 
            self.grid_size,
            None, 
            up_sample=True, 
            alpha=self.alpha
        )
        cam_helper.cam_points.__update_attr__('f', feature)
        cam_helper.cam_points.__update_attr__('y', lbl)

        return cam_helper.cam_points
    


    def get_test_item(self, idx):

        rotations = [0, 0.5, 1, 1.5]
        scales = [0.95, 1, 1.05]
        augs = len(rotations) * len(scales)
        aug = idx % self.loop
        pick = aug // augs
        aug %= augs

        idx //= self.loop
        scene = self.datas[idx]

        xyz = scene['coord']
        col = scene['color']
        norm = scene['normal']
        instance = scene['instance']
        sp = scene['super_point']
        lbl = scene['segment'][:,0]

        # 数据增强，旋转
        angle = random.random() * 2 * math.pi
        cos, sin = math.cos(angle), math.sin(angle)
        rotmat = np.array([[cos, sin, 0], [-sin, cos, 0], [0, 0, 1]])
        norm = norm @ rotmat
        rotmat *= random.uniform(0.8, 1.2)
        xyz = xyz @ rotmat
        xyz = self.els(xyz) # 弹性形变数据增强
        xyz -= xyz.min(axis=0)[0]
        
        xyz = torch.from_numpy(xyz).float()
        col = torch.from_numpy(col).float()
        norm = torch.from_numpy(norm).float()
        lbl = torch.from_numpy(lbl).long()
        sp = torch.from_numpy(sp).long()
        instance = torch.from_numpy(instance).long()

        # 采样稀疏化
        indices = grid_subsampling_test(xyz, 0.02, 2.5 / 1.5, pick=pick)
        xyz = xyz[indices]

        if xyz.shape[0] > 400000:
            pt = random.choice(xyz)
            condition = (xyz - pt).square().sum(dim=1).argsort()[:self.voxel_max].sort()[0]  # sort to preserve locality
            xyz = xyz[condition]
            indices = indices[condition]



        col = col[indices].float()
        lbl = lbl[indices]
        norm = norm[indices]
        sp = sp[indices]
        instance = instance[indices]
        col.mul_(1 / 250.)
        xyz -= xyz.min(dim=0)[0]
        feature = torch.cat([col, xyz[:, 2:], norm], dim=1)


        cam_helper = CameraHelper(self.cam_opts, batch_size=self.batch_size, device=xyz.device)
        cam_helper.projects(xyz, scale=0)

        cam_helper.cam_points.__update_attr__('p', xyz)
        cam_helper.cam_points = make_cam_points(
            cam_helper.cam_points, 
            self.k, 
            self.grid_size,
            None, 
            up_sample=True, 
            alpha=self.alpha
        )
        cam_helper.cam_points.__update_attr__('f', feature)
        cam_helper.cam_points.__update_attr__('y', lbl)

        return cam_helper.cam_points




def scannetpp_collate_fn(batch):
    cam_points_list = list(batch)
    new_cam_points = merge_cam_points(cam_points_list)
    return new_cam_points