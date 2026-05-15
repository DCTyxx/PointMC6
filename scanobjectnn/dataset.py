import __init__

from pathlib import Path

import h5py
import torch
from torch.utils.data import Dataset

from backbone.camera import CameraOptions, CameraHelper, make_cam_points, merge_cam_points, fps_sample
from backbone.data_augmentation import Compose

from backbone.serialization import Point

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





class ScanObjectNN(Dataset):
    def __init__(self,
                 dataset_dir: Path,
                 train=True,
                 warmup=False,
                 num_points=1024,
                 k=[24, 24, 24],
                 n_samples=[1024, 256, 64],
                 alpha=0.,
                 batch_size=32,
                 data_name = 'PB_T50_RS',
                 cam_opts: CameraOptions = CameraOptions.default(cam_gen_method='cycle'),
                 train_transform=None,
                 ):
        dataset_dir = Path(dataset_dir)

        if data_name == 'PB_T50_RS':
            self.data_path = dataset_dir.joinpath(
                f"main_split/{'training' if train else 'test'}_objectdataset_augmentedrot_scale75.h5")
        elif data_name == 'OBJ_ONLY':
            self.data_path = dataset_dir.joinpath(
                f"main_split_nobg/{'training' if train else 'test'}_objectdataset.h5")
        elif data_name == 'OBJ_BG':
            self.data_path = dataset_dir.joinpath(
                f"main_split/{'training' if train else 'test'}_objectdataset.h5")
        else:
            raise ValueError(f"Invalid data name: {data_name}")
        

        self.train = train
        self.warmup = warmup
        self.num_points = num_points
        self.k = k
        self.n_samples = n_samples
        self.alpha = alpha
        self.batch_size = batch_size
        self.cam_opts = cam_opts
        default_train_transform = [
            dict(type='RandomRotate', angle=[-1, 1], axis='y', always_apply=True),
            dict(type='RandomScale', scale=[0.9, 1.1], anisotropic=True),
            dict(type='RandomJitter', sigma=0.01, clip=0.03),
            dict(type='RandomShift', shift=[-0.05, 0.05], p=0.5),
            dict(type='RandomPointDropout', max_dropout_ratio=0.2, p=0.3),
            dict(type='RandomShuffle'),
        ]
        train_transform = default_train_transform if train_transform is None else train_transform
        self.train_transform = Compose(train_transform) if self.train else None


        f = h5py.File(self.data_path, 'r')
        self.datas = torch.from_numpy(f['data'][:]).float()
        self.label = torch.from_numpy(f['label'][:]).long()
        f.close()

    def __len__(self):
        return self.datas.shape[0]

    def __getitem__(self, idx):
        xyz = self.datas[idx]
        label = self.label[idx]

        if self.train and self.train_transform is not None:
            data_dict = {"coord": xyz.numpy()}
            data_dict = self.train_transform(data_dict)
            xyz = torch.from_numpy(data_dict["coord"]).float()

        label = label.unsqueeze(0)
        if self.train:
            xyz, _ = fps_sample(xyz.unsqueeze(0), self.num_points)
        else:
            xyz, _ = fps_sample(xyz.unsqueeze(0), self.num_points + 200)
            xyz = xyz[:, torch.randperm(self.num_points + 200)[:self.num_points]]
        

        xyz = xyz.squeeze(0)

        xyz -= xyz.min(dim=0)[0]
        height = xyz[:, 2:] * 4
        height -= height.min(dim=0, keepdim=True)[0]
        if self.train:
            height += torch.empty((1, 1)).uniform_(-0.2, 0.2) * 4
        feature = torch.cat([xyz, height], dim=-1)
        
        # 在这里开始序列化
        # xyz, _, _, feature, _ = serialization(pos = xyz.unsqueeze(0), feat=feature.unsqueeze(0), order="hilbert", layers_outputs=[], grid_size=0.02)

        xyz = xyz.squeeze(0)
        feature = feature.squeeze(0)

        cam_helper = CameraHelper(self.cam_opts, batch_size=self.batch_size, device=xyz.device)
        cam_helper.projects(xyz, scale=0) 

        cam_helper.cam_points.__update_attr__('p', xyz) 
        cam_helper.cam_points = make_cam_points(
            cam_helper.cam_points, 
            ks = self.k, 
            grid_size = None,
            n_samples = self.n_samples, 
            up_sample=False, 
            alpha=self.alpha
        )
        cam_helper.cam_points.__update_attr__('y', label) 
        cam_helper.cam_points.__update_attr__('f', feature)
        return cam_helper.cam_points


def scanobjectnn_collate_fn(batch):
    cam_list = list(batch)
    new_cam_points = merge_cam_points(cam_list, up_sample=False)
    return new_cam_points
