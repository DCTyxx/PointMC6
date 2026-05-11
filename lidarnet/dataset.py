import __init__ 

import os
import torch
import numpy as np
import random
import math

from pathlib import Path
from plyfile import PlyData
from torch.utils.data import Dataset

from backbone.camera import CameraOptions, CameraHelper, make_cam_points, merge_cam_points

def load_data(path: str):
    """
    读取一个 .ply 点云文件，返回：
    - points: (N,3) float32 点坐标
    - colors: (N,3) uint8 RGB 颜色（如存在）
    - sem:    (N,) int32 语义标签（如存在，属性名为 'sem'）
    - ins:    (N,) int32 实例标签（如存在，属性名为 'ins'）

    说明：
    Open3D 的经典接口 o3d.io.read_point_cloud 只会读取 points / colors / normals，
    而不会保留 PLY 中的自定义属性（如 sem/ins）。
    因此这里用 plyfile 直接解析 PLY，把自定义属性读出来。
    """
    # 用 plyfile 读取所有顶点属性
    ply = PlyData.read(path)

    vertex = ply['vertex']
    names = vertex.data.dtype.names or ()

    points = np.vstack([vertex['x'], vertex['y'], vertex['z']]).T.astype(np.float32)
    colors = np.vstack([vertex['red'], vertex['green'], vertex['blue']]).T.astype(np.uint8)

    # 语义/实例标签（可选）
    sem = np.asarray(vertex['sem'], dtype=np.int32) if 'sem' in names else None

    return {
        'points': points,          # (N,3) float32
        'colors': colors,          # (N,3) uint8 或 None
        'sem': sem,                # (N,) int32 或 None（语义标签）
    }


def fnv_hash_vec(arr):
    """
    FNV64-1A
    """
    assert arr.ndim == 2
    # Floor first for negative coordinates
    arr = arr.copy()
    arr = arr.astype(np.uint64, copy=False)
    hashed_arr = np.uint64(14695981039346656037) * np.ones(
        arr.shape[0], dtype=np.uint64
    )
    for j in range(arr.shape[1]):
        hashed_arr *= np.uint64(1099511628211)
        hashed_arr = np.bitwise_xor(hashed_arr, arr[:, j])
    return hashed_arr

def ravel_hash_vec(arr):
    """
    Ravel the coordinates after subtracting the min coordinates.
    """
    assert arr.ndim == 2
    arr = arr.copy()
    arr -= arr.min(0)
    arr = arr.astype(np.uint64, copy=False)
    arr_max = arr.max(0).astype(np.uint64) + 1

    keys = np.zeros(arr.shape[0], dtype=np.uint64)
    # Fortran style indexing
    for j in range(arr.shape[1] - 1):
        keys += arr[:, j]
        keys *= arr_max[j + 1]
    keys += arr[:, -1]
    return keys


def voxelize_and_inverse(coord, hash_type="fnv", mode=0):
    if hash_type == "ravel":
        key = ravel_hash_vec(coord)
    else:
        key = fnv_hash_vec(coord)
    idx_sort = np.argsort(key)
    N = coord.shape[0]
    inv_sort = np.zeros(N, dtype=np.int32)
    inv_sort[idx_sort] = np.arange(N)
    key_sort = key[idx_sort]
    assert np.array_equal(key_sort[inv_sort], key)
    uniq_key, _, inv_idx, counts = np.unique(
        key_sort, return_index=True, return_inverse=True, return_counts=True
    )
    # select the first
    idx_select = np.cumsum(np.insert(counts, 0, 0)[0:-1])
    uniq_idx = idx_sort[idx_select]
    inv_idx = inv_idx[inv_sort]

    assert len(uniq_idx) == len(uniq_key)
    assert np.array_equal(key[uniq_idx], uniq_key)
    assert len(inv_idx), len(key)
    assert np.array_equal(uniq_key[inv_idx], key)
    return uniq_idx, inv_idx



def data_prepare_3dses_point(
    coord,
    feat,
    label,
    split="train",
    voxel_size=0.04,
    voxel_max=None, # 最大体素数量 现存够大不使用
    shuffle_index=True,
):

    if split=="train":
        # 加入随机扰动，打乱顺序
        if shuffle_index:
            shuf_idx = np.arange(coord.shape[0])
            np.random.shuffle(shuf_idx)
            coord, feat, label = coord[shuf_idx], feat[shuf_idx], label[shuf_idx]
        label_pts = label
        if voxel_size:
            coord_min = np.min(coord, 0)
            coord -= coord_min
            coord = coord.astype(np.float32)
            coord = coord / voxel_size
            int_coord = coord.astype(np.int32)
            unique_map, inverse_map = voxelize_and_inverse(int_coord, voxel_size)
            coord = coord[unique_map]
            feat = feat[unique_map]
            label = label[unique_map]

        if voxel_max and label.shape[0] > voxel_max:
            init_idx = (
                np.random.randint(label.shape[0])
                if "train" in split
                else label.shape[0] // 2
            )
            crop_idx = np.argsort(np.sum(np.square(coord - coord[init_idx]), 1))[:voxel_max]
            coord, feat, label = coord[crop_idx], feat[crop_idx], label[crop_idx]

        # 数据增强，旋转
        angle = random.random() * 2 * math.pi
        cos, sin = math.cos(angle), math.sin(angle)
        rotmat = np.array([[cos, sin, 0], [-sin, cos, 0], [0, 0, 1]])
        rotmat *= random.uniform(0.8, 1.2)
        coord = coord @ rotmat
        coord -= coord.min(axis=0)[0]

        coord = torch.FloatTensor(coord)
        feat = torch.FloatTensor(feat)
        label_pts = torch.LongTensor(label_pts)
        label = torch.LongTensor(label)
        inverse_map = torch.LongTensor(inverse_map)

        col = feat[:, 0:3]
        # 颜色随机增强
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
        feat[:, 0:3] = col
    
    else:

        label_pts = label
        
        if voxel_size:
            coord_min = np.min(coord, 0)
            coord -= coord_min
            coord = coord.astype(np.float32)
            coord = coord / voxel_size
            int_coord = coord.astype(np.int32)

            unique_map, inverse_map = voxelize_and_inverse(int_coord, voxel_size)
            coord = coord[unique_map]
            feat = feat[unique_map]
            label = label[unique_map]

        coord = torch.FloatTensor(coord)
        feat = torch.FloatTensor(feat)
        label_pts = torch.LongTensor(label_pts)
        label = torch.LongTensor(label)
        inverse_map = torch.LongTensor(inverse_map)

    return coord, feat, label, label_pts, inverse_map


class Lidar_Point(Dataset):
    '''
      Class to load and prepare 3DSES point clouds for Swin3D - dedicated to validation & test
      In:
        - split: String specifying the data splitting 标签
        - data_root: The directory of 3DSES point clouds 数据集根目录
        - test_area: The name of validation point clouds 验证集名称
        - fea_channels: string indicating whether additional features like Intensity should be loaded and whether Real or Pseudo labels should be imported. 增加特征通道选择
            * fea_channels='intensity'                      : RGB & Intensity & Pseudo labels 标签类型为 颜色，强度，伪标签
            * fea_channels='intensity,manual_label'         : RGB & Intensity & Pseudo labels 标签类型为 颜色，强度，标签
            * fea_channels='manual_label'                   : RGB & Real labels 标签类型为 颜色，真实标签
            * fea_channels=''                               : RGB & Pseudo labels 标签类型为 颜色，伪标签
      Out:
        - coord: XYZ coordinates 坐标
        - feat: Features of point cloud 特征
        - label: Label for each point 标签
    '''
    def __init__(
        self,
        split="train", # 分类标签
        data_root="/mnt/data/0/xxyu/data_origin/3dses", # 数据集根目录
        voxel_size=0.04, # 体素大小
        voxel_max=None, # 最大体素数量
        shuffle_index=False, # 是否打乱索引
        loop=1, # 重复次数
        k=[24, 24, 24, 24],
        grid_size=[0.08, 0.16, 0.32],
        alpha=0.,
        batch_size=8,
        cam_opts: CameraOptions = CameraOptions.default(cam_gen_method='cycle'),
        device='cuda',
        fold_idx=0, # 折叠索引
        fold_list="/home/xxyu/project/PointMC4-distillation/lidarnet/splits/kfold_5", # 折叠列表
    ):
        super().__init__()
        self.split = split
        self.voxel_size = voxel_size
        self.voxel_max = voxel_max
        self.shuffle_index = shuffle_index
        self.loop = loop
        self.k = k
        self.grid_size = grid_size
        self.alpha = alpha
        self.batch_size = batch_size
        self.cam_opts = cam_opts
        self.device = device

        assert split in ["train", "val", "test"], "split must be train/val/test"

        if split == "train" or split == "val":
            fold_list = os.path.join(fold_list, 'fold_{}'.format(fold_idx))
            # 读取text文件，获取当前fold的训练/验证集划分
            with open(os.path.join(fold_list, '{}.txt'.format(split)), 'r') as f:
                valid_rooms = [line.strip() for line in f.readlines()]
            data_list = [os.path.join(data_root, item) for item in valid_rooms] # 只保留.ply文件

        else:
            split_list = os.listdir(os.path.join(data_root, 'test')) # 获取测试集目录下的所有文件名称列表
            data_list = [item for item in split_list if item.endswith('.ply')] # 只保留.ply文件

            self.name_list = data_list

            data_list = [os.path.join(data_root, 'test', item) for item in data_list]
            


        # 载入完整的数据
        self.dataset = [load_data(item) for item in data_list]

    def __len__(self):
        return len(self.dataset) * self.loop
    

    def file_name_list(self):
        return self.name_list
    


    def __getitem__(self, idx):

        scene = self.dataset[idx % len(self.dataset)]

        coord, feat, label = scene['points'], scene['colors'], scene['sem']
        feat[:, 0:3] = feat[:,0:3] / 127.5 - 1 # 归一化颜色特征
        
        coord, feat, label, label_pts, inverse_map = data_prepare_3dses_point(
            coord,
            feat,
            label,
            self.split,
            self.voxel_size,
            self.voxel_max,
            self.shuffle_index,
        )


        # 开始根据voxel_max进行裁剪
        if self.voxel_max and label.shape[0] > self.voxel_max:
            pt = random.choice(coord)
            crop_idx = (coord - pt).square().sum(dim=1).argsort()[:self.voxel_max].sort()[0]
            coord, feat, label = coord[crop_idx], feat[crop_idx], label[crop_idx]

        height = coord[:, 2:]
        feature = torch.cat([feat, height], dim=1)

        # 进行投影
        cam_helper = CameraHelper(self.cam_opts, batch_size=self.batch_size, device=coord.device)

        # 投影
        cam_helper.projects(coord)

        cam_helper.cam_points.__update_attr__('p', coord)
        cam_helper.cam_points = make_cam_points(
            cam_helper.cam_points, 
            self.k, 
            self.grid_size,
            None, 
            up_sample=True, 
            alpha=self.alpha,
        )
        cam_helper.cam_points.__update_attr__('f', feature)
        cam_helper.cam_points.__update_attr__('y', label)
        cam_helper.cam_points.__update_attr__('label_pts', label_pts)
        cam_helper.cam_points.__update_attr__('inverse_map', inverse_map)


        return cam_helper.cam_points
    



def lidar_collate_fn(batch):
    cam_points_list = list(batch)
    new_cam_points = merge_cam_points(cam_points_list, inverse=True)
    return new_cam_points



if __name__ == '__main__':

    from torch.utils.data import DataLoader

    data_root = "/mnt/data/0/xxyu/data/lidarnet"

    dataset = Lidar_Point(
        split="val",
        data_root=data_root,
        voxel_size=0.04,
        voxel_max=None,
        shuffle_index=False,
        loop=1,
        fold_idx=0,
    )

    dataloader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=True,
        num_workers=4,
        drop_last=True,
        collate_fn=lidar_collate_fn,
    )


    for i, cam_points in enumerate(dataloader):
        print(cam_points.p.shape)
        print(cam_points.f.shape)
        print(cam_points.y.shape)
