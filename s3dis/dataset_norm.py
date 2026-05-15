import __init__

import math
import random
import torch
import numpy as np

from pathlib import Path
from torch.utils.data import Dataset
from backbone.camera import CameraOptions, CameraHelper, make_cam_points, merge_cam_points
from backbone.data_augmentation import Compose
from utils.cutils import grid_subsampling, grid_subsampling_test

# 这个数据集包含了normal信息, 尝试加上offset的内容

class S3DIS(Dataset):
    classes = [
        'ceiling', 'floor', 'wall', 'beam',
        'column', 'window', 'door', 'chair',
        'table', 'bookcase', 'sofa', 'board',
        'clutter']
    num_classes = len(classes)
    class2color = {'ceiling': (23., 190., 207.),
                   'floor': (152., 223., 138.),
                   'wall': (174., 199., 232.),
                   'beam': (255., 187., 120.),
                   'column': (255., 127., 14.),
                   'window': (197., 176., 213.),
                   'door': (214., 39., 40.),
                   'table': (255., 152., 150.),
                   'chair': (188., 189., 34.),
                   'sofa': (140., 86., 75.),
                   'bookcase': (148., 103., 189.),
                   'board': (196., 156., 148.),
                   'clutter': [0, 0, 0]}
    cmap = [*class2color.values()]

    def __init__(self,
                 dataset_dir: Path,
                 area="!5",
                 loop=30,
                 train=True,
                 warmup=False,
                 voxel_max=24000,
                 k=[24, 24, 24, 24],
                 grid_size=[0.08, 0.16, 0.32],
                 alpha=0.,
                 batch_size=8,
                 cam_opts: CameraOptions = CameraOptions.default(cam_gen_method='cycle'),
                 device='cuda',
                 train_color_transform=None,
                 ):
        dataset_dir = Path(dataset_dir)
        self.data_paths = list(dataset_dir.glob(f'[{area}]*.pth'))
        self.loop = loop
        self.train = train
        self.warmup = warmup
        self.voxel_max = voxel_max
        self.k = k
        self.grid_size = grid_size
        self.alpha = alpha
        self.batch_size = batch_size
        self.cam_opts = cam_opts
        self.device = device
        self.train_color_transform = Compose(train_color_transform) if self.train and train_color_transform is not None else None

        assert len(self.data_paths) > 0

        if train and warmup:
            max_n = 0
            selected_data = self.data_paths[0]
            for data in self.data_paths:
                n = torch.load(data, weights_only=False)[0].shape[0]
                if n > max_n:
                    max_n = n
                    selected_data = data
            # use selected data with max n to warmup model
            self.data_paths = [selected_data]

        self.datas = [torch.load(path, weights_only=False) for path in self.data_paths]

    def __len__(self):
        return len(self.data_paths) * self.loop

    @classmethod
    def get_classes(cls):
        return cls.classes

    def __getitem__(self, idx):
        if not self.train:
            return self.get_test_item(idx)

        idx //= self.loop
        xyz, col, norm, lbl = self.datas[idx]

        # 数据增强，旋转
        angle = random.random() * 2 * math.pi
        cos, sin = math.cos(angle), math.sin(angle)
        rotmat = np.array([[cos, sin, 0], [-sin, cos, 0], [0, 0, 1]])
        norm = norm @ rotmat
        rotmat *= random.uniform(0.8, 1.2)
        xyz = xyz @ rotmat
        xyz -= xyz.min(axis=0)[0]


        xyz = torch.from_numpy(xyz).float()
        col = torch.from_numpy(col).float()
        norm = torch.from_numpy(norm).float()
        lbl = torch.from_numpy(lbl).long()


        # here grid size is assumed 0.04, so estimated downsampling ratio is ~14
        indices = grid_subsampling(xyz, 0.04, 2.5 / 14)
        xyz = xyz[indices]


        if xyz.shape[0] > self.voxel_max:
            pt = random.choice(xyz)
            condition = (xyz - pt).square().sum(dim=1).argsort()[:self.voxel_max].sort()[0]  # sort to preserve locality
            xyz = xyz[condition]
            indices = indices[condition]

        col = col[indices].float()
        rgb = col.clone()
        lbl = lbl[indices]
        norm = norm[indices]


        if self.train_color_transform is not None:
            data_dict = {"color": col.numpy()}
            data_dict = self.train_color_transform(data_dict)
            col = torch.from_numpy(data_dict["color"]).float()
        else:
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
        feature = torch.cat([col, height, norm], dim=1)

        cam_helper = CameraHelper(
            self.cam_opts, 
            batch_size=self.batch_size, 
            device=xyz.device
        )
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
        return cam_helper.cam_points

    def get_test_item(self, idx):
        pick = idx % self.loop * 5

        idx //= self.loop
        xyz, col, norm, lbl = self.datas[idx]

        xyz = torch.from_numpy(xyz).float()
        lbl = torch.from_numpy(lbl).long()
        col = torch.from_numpy(col).float()
        norm = torch.from_numpy(norm).float()

        indices = grid_subsampling_test(xyz, 0.04, 2.5 / 14, pick=pick)
        xyz = xyz[indices]
        lbl = lbl[indices]
        col = col[indices].float()
        rgb = col.clone()
        norm = norm[indices]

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
        return cam_helper.cam_points


def s3dis_collate_fn(batch):
    cam_points_list = list(batch)
    new_cam_points = merge_cam_points(cam_points_list)
    return new_cam_points
