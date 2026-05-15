import __init__

import os
import sys
import math
import random
import numpy as np
import scipy
import torch
import glob
import json
from typing import Sequence
from pathlib import Path
from torch.utils.data import Dataset

from backbone.camera import CameraOptions, CameraHelper, make_cam_points, merge_cam_points
from backbone.data_augmentation import Compose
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
    


class ScanNetV2(Dataset):
    classes = [
        'otherfurniture', 'wall', 'floor', 'cabinet', 'bed',
        'chair', 'sofa', 'table', 'door',
        'window', 'bookshelf', 'picture', 'counter',
        'desk', 'curtain', 'refrigerator', 'shower curtain',
        'toilet', 'sink', 'bathtub']
    num_classes = len(classes)
    label2color = {
        0: (0., 0., 0.),
        1: (174., 199., 232.),
        2: (152., 223., 138.),
        3: (31., 119., 180.),
        4: (255., 187., 120.),
        5: (188., 189., 34.),
        6: (140., 86., 75.),
        7: (255., 152., 150.),
        8: (214., 39., 40.),
        9: (197., 176., 213.),
        10: (148., 103., 189.),
        11: (196., 156., 148.),
        12: (23., 190., 207.),
        14: (247., 182., 210.),
        15: (66., 188., 102.),
        16: (219., 219., 141.),
        17: (140., 57., 197.),
        18: (202., 185., 52.),
        19: (51., 176., 203.),
        20: (200., 54., 131.),
        21: (92., 193., 61.),
        22: (78., 71., 183.),
        23: (172., 114., 82.),
        24: (255., 127., 14.),
        25: (91., 163., 138.),
        26: (153., 98., 156.),
        27: (140., 153., 101.),
        28: (158., 218., 229.),
        29: (100., 125., 154.),
        30: (178., 127., 135.),
        32: (146., 111., 194.),
        33: (44., 160., 44.),
        34: (112., 128., 144.),
        35: (96., 207., 209.),
        36: (227., 119., 194.),
        37: (213., 92., 176.),
        38: (94., 106., 211.),
        39: (82., 84., 163.),
        40: (100., 85., 144.),
    }

    def __init__(self,
                 base_dir="/mnt/data/1/xxyu/pointcloud/scannet",
                 loop=6, # 训练集循环次数
                 train=True, # 训练集/验证集
                 warmup=False, # 是否使用warmup
                 voxel_max=64000, # 体素最大数量
                 k=[24, 24, 24, 24, 24], # 每层相机采样点数量
                 grid_size=[0.04, 0.08, 0.16, 0.32], # 每层体素大小
                 alpha=0.,
                 batch_size=8,
                 cam_opts: CameraOptions = CameraOptions.default(cam_gen_method='center'),
                 serialize=False,
                 order_list=None,
                 hwd=False,
                 train_transform=None,
                 train_geom_transform=None,
                 train_color_transform=None,
        ):
        self.data_root = Path(base_dir)
        self.split = "train" if train else "val"
        self.data_paths = self.get_data_list()
        self.loop = loop
        self.train = train
        self.warmup = warmup
        self.voxel_max = voxel_max
        self.k = k
        self.grid_size = grid_size
        self.alpha = alpha
        self.batch_size = batch_size
        self.cam_opts = cam_opts
        self.serialize = serialize
        self.order_list = order_list
        self.hwd = hwd

        assert len(self.data_paths) > 0

        if train and warmup:
            max_n = 0
            selected_data = self.data_paths[0]
            for data in self.data_paths:
                n = self._unpack_scene(torch.load(data))[0].shape[0]
                if n > max_n:
                    max_n = n
                    selected_data = data
            # use selected data with max n to warmup model
            self.data_paths = [selected_data]

        self.datas = [torch.load(path) for path in self.data_paths]
        self.train_transform = Compose(train_transform) if self.train and train_transform is not None else None
        default_geom_transform = [
            dict(type='RandomRotate', angle=[-1, 1], axis='z', always_apply=True),
            dict(type='RandomScale', scale=[0.95, 1.05]),
            dict(type='RandomJitter', sigma=0.005, clip=0.02),
            dict(type='ElasticDistortion', distortion_params=[[0.2, 0.2], [0.8, 0.8]], p=0.5),
        ]
        default_color_transform = [
            dict(type='ChromaticAutoContrast', p=0.2),
            dict(type='RandomColorDrop', p=0.2, color_augment=0.0),
            dict(type='NormalizeColor'),
        ]
        if self.train and train_geom_transform is None and train_transform is None:
            train_geom_transform = default_geom_transform
        self.train_geom_transform = Compose(train_geom_transform) if self.train and train_geom_transform is not None else None
        self.train_color_transform = Compose(default_color_transform if train_color_transform is None else train_color_transform) if self.train else None
        self.els = ElasticDistortion() # 仅保留给当前 test-time 路径使用



    def __len__(self):
        return len(self.data_paths) * self.loop


    def get_data_list(self):
        if isinstance(self.split, str):
            split_list = [self.split]
        elif isinstance(self.split, Sequence):
            split_list = list(self.split)
        else:
            raise TypeError("split must be str or sequence")

        data_list = []
        for split_name in split_list:
            split_path = os.path.join(self.data_root, split_name)
            if os.path.isfile(split_path):
                with open(split_path, "r", encoding="utf-8") as f:
                    scenes = json.load(f)
                data_list.extend([os.path.join(self.data_root, s) for s in scenes])
            else:
                data_list.extend(glob.glob(os.path.join(split_path, "*")))
        return sorted(data_list)


    @classmethod
    def get_classes(cls):
        return cls.classes


    @staticmethod
    def _unpack_scene(data):
        if isinstance(data, dict):
            xyz = data['coord']
            col = data['color']
            norm = data['normal']
            instance = data.get('instance', None)
            if 'segment20' in data:
                lbl = data['segment20']
            elif 'semantic_gt20' in data:
                lbl = data['semantic_gt20']
            elif 'segment' in data:
                lbl = data['segment']
            else:
                raise KeyError('Expected segment20, semantic_gt20, or segment in ScanNetV2 dict data.')
            return xyz, col, norm, instance, lbl

        if isinstance(data, (tuple, list)):
            if len(data) == 5:
                xyz, col, norm, instance, lbl = data
                return xyz, col, norm, instance, lbl
            if len(data) == 4:
                xyz, col, norm, lbl = data
                return xyz, col, norm, None, lbl

        raise TypeError(f'Unsupported ScanNetV2 sample format: {type(data)}')

    def __getitem__(self, idx):
        if not self.train:
            return self.get_test_item(idx)

        idx //= self.loop
        xyz, col, norm, instance, lbl = self._unpack_scene(self.datas[idx])

        if torch.is_tensor(xyz):
            xyz = xyz.detach().cpu().numpy()
        if torch.is_tensor(col):
            col = col.detach().cpu().numpy()
        if torch.is_tensor(norm):
            norm = norm.detach().cpu().numpy()
        if instance is not None and torch.is_tensor(instance):
            instance = instance.detach().cpu().numpy()
        if torch.is_tensor(lbl):
            lbl = lbl.detach().cpu().numpy()

        data_dict = {"coord": xyz, "color": col, "normal": norm, "segment": lbl}
        if instance is not None:
            data_dict["instance"] = instance
        if self.train_transform is not None:
            data_dict = self.train_transform(data_dict)
        if self.train_geom_transform is not None:
            data_dict = self.train_geom_transform(data_dict)

        xyz = data_dict["coord"]
        col = data_dict["color"]
        norm = data_dict["normal"]
        lbl = data_dict["segment"]
        instance = data_dict.get("instance", None)

        xyz = torch.from_numpy(xyz).float()
        col = torch.from_numpy(col).float()
        norm = torch.from_numpy(norm).float()
        lbl = torch.from_numpy(lbl).long()
        instance = torch.from_numpy(instance).long() if instance is not None else None
        xyz = xyz - xyz.min(dim=0).values

        # here grid size is assumed 0.02, so estimated downsampling ratio is ~1.5 (2.5 / 1.5 = 1.66) 
        # 能否设定下限，使得点数不至于太少？，下采样的目的是稀疏化
        indices = grid_subsampling(xyz, 0.02, 2.5 / 1.5)
        xyz = xyz[indices]

        # 随机选择voxel_max个点，稀疏化之后实现random crop
        if xyz.shape[0] > self.voxel_max:
            pt = random.choice(xyz)
            condition = (xyz - pt).square().sum(dim=1).argsort()[:self.voxel_max].sort()[0]  # sort to preserve locality
            xyz = xyz[condition]
            indices = indices[condition]

        col = col[indices].float()
        rgb = col.clone()
        lbl = lbl[indices]
        norm = norm[indices]
        instance = instance[indices] if instance is not None else None

        if self.train_color_transform is not None:
            data_dict = {"color": col.numpy()}
            data_dict = self.train_color_transform(data_dict)
            col = torch.from_numpy(data_dict["color"]).float()
        else:
            col = col / 255.0
        if torch.rand(()) < 0.2:
            norm = torch.zeros_like(norm)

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
        cam_helper.cam_points.__update_attr__('rgb', rgb)
        if instance is not None:
            cam_helper.cam_points.__update_attr__('instance', instance)
        return cam_helper.cam_points

    def get_test_item(self, idx):
        rotations = [0, 0.5, 1, 1.5]
        scales = [0.95, 1, 1.05]
        augs = len(rotations) * len(scales)
        aug = idx % self.loop
        pick = aug // augs
        aug %= augs

        idx //= self.loop
        xyz, col, norm, instance, lbl = self._unpack_scene(self.datas[idx])

        if isinstance(xyz, np.ndarray):
            xyz = torch.from_numpy(xyz).float()
        else:
            xyz = xyz.float()
        if isinstance(col, np.ndarray):
            col = torch.from_numpy(col).float()
        else:
            col = col.float()
        if isinstance(norm, np.ndarray):
            norm = torch.from_numpy(norm).float()
        else:
            norm = norm.float()
        if instance is not None:
            if isinstance(instance, np.ndarray):
                instance = torch.from_numpy(instance).long()
            else:
                instance = instance.long()
        if isinstance(lbl, np.ndarray):
            lbl = torch.from_numpy(lbl).long()
        else:
            lbl = lbl.long()


        indices = grid_subsampling_test(xyz, 0.02, 2.5 / 1.5, pick=pick)
        xyz = xyz[indices]
        lbl = lbl[indices]
        col = col[indices].float()
        rgb = col.clone()
        norm = norm[indices]
        instance = instance[indices] if instance is not None else None

        col.mul_(1 / 250.)

        xyz -= xyz.min(dim=0)[0]
        feature = torch.cat([col, xyz[:, 2:], norm], dim=1)

        cam_helper = CameraHelper(self.cam_opts, batch_size=self.batch_size, device=xyz.device)
        cam_helper.projects(xyz)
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
        cam_helper.cam_points.__update_attr__('rgb', rgb)
        if instance is not None:
            cam_helper.cam_points.__update_attr__('instance', instance)
        return cam_helper.cam_points



def scannetv2_collate_fn(batch):
    cam_points_list = list(batch)
    new_cam_points = merge_cam_points(cam_points_list)
    return new_cam_points