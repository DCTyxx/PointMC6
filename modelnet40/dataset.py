import __init__

from pathlib import Path

import h5py
import torch
import numpy as np
from torch.utils.data import Dataset

from backbone.camera import CameraOptions, CameraHelper, make_cam_points, merge_cam_points

from backbone.data_augmentation import Compose

class ModelNet40(Dataset):
    def __init__(self,
                 dataset_dir: Path,
                 train=True,
                 warmup=False,
                 num_points=1024,
                 k=[20, 20, 20],# 这里的k相当于knn的k近邻
                 n_samples=[1024, 256, 64],
                 alpha=0.,
                 batch_size=32,
                 cam_opts: CameraOptions = CameraOptions.default(cam_gen_method='cycle'),
                 ):
        dataset_dir = Path(dataset_dir)

        self.data_paths = dataset_dir.glob(f"ply_data_{'train' if train else 'test'}*.h5")
        self.train = train
        self.warmup = warmup
        self.num_points = num_points
        self.k = k
        self.n_samples = n_samples
        self.alpha = alpha
        self.batch_size = batch_size
        self.cam_opts = cam_opts

        datas, label = [], []
        for p in self.data_paths:
            f = h5py.File(p, 'r')
            datas.append(torch.from_numpy(f['data'][:]).float())
            label.append(torch.from_numpy(f['label'][:]).long())
            f.close()
        self.datas = torch.cat(datas)
        self.label = torch.cat(label)


        # data_augment = [
        #     dict(type='RandomRotate', angle=[-1, 1], axis='z', always_apply=True),
        #     dict(type='RandomScale', scale=[0.9, 1.1]),
        #     dict(type='RandomJitter', sigma=0.005, clip=0.02),
        #     dict(type='RandomDropout', p=0.5, drop_augment=0.5),
        #     dict(type='RandomShuffle'),
        # ]

        train_transform = [
            dict(type="CenterShift", apply_z=False),
            dict(type="RandomRotate", angle=[-1, 1], axis="z", p=1.0),
            dict(type="RandomScale", scale=[0.8, 1.2]),
            dict(type="RandomShift", shift=[-0.1, 0.1], p=1.0),
            dict(type="RandomJitter", sigma=0.01, clip=0.05),
            dict(type="RandomDropout", dropout_ratio=0.2, dropout_application_ratio=0.5),
            dict(type="RandomShuffle"),
            dict(type="RandomSample", num_points=self.num_points),
        ]

        self.data_augment = Compose(train_transform) if self.train else None



    def __len__(self):
        return self.datas.shape[0]

    def __getitem__(self, idx):
        xyz = self.datas[idx].clone().numpy().astype("float32")
        label = self.label[idx].long().squeeze()

        data_dict = {"coord": xyz}

        if self.data_augment is not None:
            data_dict = self.data_augment(data_dict)

        xyz = torch.from_numpy(np.ascontiguousarray(data_dict["coord"])).float()

        # 将坐标平移到正坐标空间
        xyz = xyz - xyz.min(dim=0, keepdim=True)[0]

        height = xyz[:, 2:3] * 4
        height = height - height.min(dim=0, keepdim=True)[0]

        if self.train:
            height = height + torch.empty((1, 1)).uniform_(-0.2, 0.2) * 4

        feature = torch.cat([xyz, height], dim=-1)

        cam_helper = CameraHelper(
            self.cam_opts,
            batch_size=self.batch_size,
            device=xyz.device
        )

        cam_helper.projects(xyz)
        cam_helper.cam_points.__update_attr__('p', xyz)

        cam_helper.cam_points = make_cam_points(
            cam_points=cam_helper.cam_points,
            ks=self.k,
            grid_size=None,
            n_samples=self.n_samples,
            up_sample=False,
            alpha=self.alpha
        )

        cam_helper.cam_points.__update_attr__('y', label)
        cam_helper.cam_points.__update_attr__('f', feature)

        return cam_helper.cam_points


def modelnet40_collate_fn(batch):
    cam_list = list(batch)
    new_cam_points = merge_cam_points(cam_list, up_sample=False)
    return new_cam_points
