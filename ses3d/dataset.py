import __init__ 

import math
import random
import os
import numpy as np
import torch
from torch.utils.data import Dataset

# 开始附魔
from backbone.camera import CameraOptions, CameraHelper, make_cam_points, merge_cam_points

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


def voxelize(coord, voxel_size=0.05, hash_type="fnv", mode=0):
    '''
        Function dedicated to create voxel from point clouds
        In:
            - coord: XYZ coordinantes of point cloud
            - voxel_size: the size of each voxel
            - hash_type: type of hash that's will be used to create voxel
            - mode: int value
        Out:
            - idx: the index of points
    '''
    discrete_coord = np.floor(coord / np.array(voxel_size))
    if hash_type == "ravel":
        key = ravel_hash_vec(discrete_coord)
    else:
        key = fnv_hash_vec(discrete_coord)

    idx_sort = np.argsort(key)
    key_sort = key[idx_sort]
    _, count = np.unique(key_sort, return_counts=True)
    if mode == 0:  # train mode
        # idx_select = np.cumsum(np.insert(count, 0, 0)[0:-1])
        idx_select = (
            np.cumsum(np.insert(count, 0, 0)[0:-1])
            + np.random.randint(0, count.max(), count.size) % count
        )
        idx_unique = idx_sort[idx_select]
        return idx_unique
    else:  # val mode
        return idx_sort, count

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


def data_prepare_3dses(
    coord,
    feat,
    label,
    split="train",
    voxel_size=0.04,
    voxel_max=None,
    transform=None,
    shuffle_index=False,
):
    '''
        Function dedicated to prepare point cloud to validation step
        In:
            -coord: XYZ coordinates
            -feat: Features for each point (RGB, intensity or others)
            -label: Label for each point
            -split: String specifying the data splitting
            -voxel_size: The size of voxel
            -voxel_max: The maximum number of voxels to control memory usage.
            -transform: Boolean indicating whether a transformation needs to be applied to the data.
            -shuffled_index: Boolean indicating whether the data needs to be rearranged.
        Out:
            -coord: XYZ coordinates
            -feat: Features for each point (RGB, intensity or others)
            -label: Label for each point
    '''
    if transform:
        color = feat[:, 0:3]
        coord, color = transform(coord, color)
        feat[:, 0:3] = color
    if voxel_size:
        coord_min = np.min(coord, 0)
        coord -= coord_min
        coord = coord.astype(np.float32)
        uniq_idx = voxelize(coord, voxel_size)
        coord, feat, label = coord[uniq_idx], feat[uniq_idx], label[uniq_idx]
        coord = coord / voxel_size
    if voxel_max and label.shape[0] > voxel_max:
        init_idx = (
            np.random.randint(label.shape[0])
            if "train" in split
            else label.shape[0] // 2
        )
        crop_idx = np.argsort(np.sum(np.square(coord - coord[init_idx]), 1))[:voxel_max]
        coord, feat, label = coord[crop_idx], feat[crop_idx], label[crop_idx]
    if shuffle_index:
        shuf_idx = np.arange(coord.shape[0])
        np.random.shuffle(shuf_idx)
        coord, feat, label = coord[shuf_idx], feat[shuf_idx], label[shuf_idx]

    coord = torch.FloatTensor(coord)
    feat = torch.FloatTensor(feat)
    label = torch.LongTensor(label)
    return coord, feat, label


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


class ESGT(Dataset):
    '''
      Class to load and prepare 3DSES point clouds for Swin3D - designed for training
      In:
        - split: String specifying the data splitting
        - data_root: The directory of 3DSES point clouds
        - test_area: The name of validation point clouds
        - fea_channels: string indicating whether additional features like Intensity should be loaded and whether Real or Pseudo labels should be imported.
            * fea_channels='intensity'                      : RGB & Intensity & Pseudo labels
            * fea_channels='intensity,manual_label'         : RGB & Intensity & Pseudo labels
            * fea_channels='manual_label'                   : RGB & Real labels
            * fea_channels=''                               : RGB & Pseudo labels
      Out:
        - coord: XYZ coordinates
        - feat: Features of point cloud
        - label: Label for each point
    '''
    def __init__(
        self,
        split="train", # 分类标签
        variant="Silver", # 数据集变体
        data_root="/mnt/data/0/xxyu/data_origin/3dses", # 数据集根目录
        test_area=[172], # 验证集名称
        voxel_size=0.04, # 体素大小
        voxel_max=None, # 最大体素数量
        shuffle_index=False, # 是否打乱索引
        loop=1, # 重复次数
        vote_num=1, # 投票次数
        fea_channels=[3,4,5], # 特征通道选择
        k=[24, 24, 24, 24],
        grid_size=[0.08, 0.16, 0.32],
        alpha=0.,
        batch_size=8,
        cam_opts: CameraOptions = CameraOptions.default(cam_gen_method='cycle'),
        device='cuda'
    ):
        
        super().__init__()
        self.split = split
        self.variant = variant
        self.voxel_size = voxel_size
        self.voxel_max = voxel_max
        self.shuffle_index = shuffle_index
        self.loop = loop
        self.fea_channels = fea_channels

        self.k = k
        self.grid_size = grid_size
        self.alpha = alpha
        self.batch_size = batch_size
        self.cam_opts = cam_opts
        self.device = device


        data_root = os.path.join(data_root, 'train', variant) # 数据集路径
        data_list = sorted(os.listdir(data_root)) # 对数据集目录进行排序

        self.test_area = ['S{}'.format(x) for x in test_area] # 验证集名称列表

        data_list = [item[:-4] for item in data_list if "S" in item] # 提取数据集名称列表
        
        if split == "train":
            self.data_list = [
                item for item in data_list if item not in self.test_area
            ]
        else:
            self.data_list = [
                item for item in data_list if item in self.test_area
            ]
        self.data_root = data_root 
        self.data_idx = np.arange(len(self.data_list))
        print("Totally {} samples in {} set.".format(len(self.data_idx), split))

        self.data_idx = np.repeat(self.data_idx, vote_num)
        print("Total repeated {} samples in {} set.".format(len(self.data_idx), split))

    def __getitem__(self, idx):
        data_idx = self.data_idx[idx % len(self.data_idx)]

        item = self.data_list[data_idx]
        data_path = os.path.join(self.data_root, item + ".npy")
        data = np.load(data_path)   # Load point cloud (stored as npy file)

        if 'intensity' in self.fea_channels : # Store coord (XYZ), feat (RGB + Intensity) and auto label
            coord, feat, label = data[:, 0:3], data[:, 3:7], data[:, -1]

        else : # Store coord (XYZ), feat (RGB) and auto label
            coord, feat, label = data[:, 0:3], data[:, 3:6], data[:, -1]

        # Add an option to differentiate Manual and Auto labels.
        if 'manuallabel' in self.fea_channels :
            label = data[:, -2]
            
        feat[:, 0:3] = feat[:, 0:3] / 127.5 - 1
        coord, feat, label = data_prepare_3dses(
            coord,
            feat,
            label,
            self.split,
            self.voxel_size,
            self.voxel_max,
            self.transform,
            self.shuffle_index,
        )
        return coord, feat, label

    def __len__(self):
        return len(self.data_idx) * self.loop


class ESGT_Point(ESGT):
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
    def __getitem__(self, idx):
        data_idx = self.data_idx[idx % len(self.data_idx)] # 获取数据索引

        item = self.data_list[data_idx] # 获取数据名称
        data_path = os.path.join(self.data_root, item + ".npy") # 获取数据路径
        data = np.load(data_path) # Load point cloud (stored as npy file) # 加载点云数据

        if 'intensity' in self.fea_channels : # Store coord (XYZ), feat (RGB + Intensity) and auto label
            coord, feat, label = data[:, 0:3], data[:, 3:7], data[:, -1]
        else : # Store coord (XYZ), feat (RGB) and auto label
            coord, feat, label = data[:, 0:3], data[:, 3:6], data[:, -1]

        # Add an option to differentiate Manual and Auto labels.
        if 'manuallabel' in self.fea_channels :
            label = data[:, -2] # 选择真实标签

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

        # 进行投影
        cam_helper = CameraHelper(self.cam_opts, batch_size=self.batch_size, device=coord.device)
        # 投影
        cam_helper.projects(coord)

        # 开始根据voxel_max进行裁剪
        if self.voxel_max and label.shape[0] > self.voxel_max:
            init_idx = (
                np.random.randint(label.shape[0])
            )
            crop_idx = np.argsort(np.sum(np.square(coord - coord[init_idx]), 1))[:self.voxel_max]

            visible = cam_helper.visible
            f_cam = cam_helper.f_cam

            visible = visible[:, crop_idx]
            f_cam = f_cam[crop_idx]

            # 计算裁剪后的索引映射
            self.cam_points.__update_attr__('visible', visible.float())
            self.cam_points.__update_attr__('f_cam', f_cam.float())

            coord, feat, label = coord[crop_idx], feat[crop_idx], label[crop_idx]


        cam_helper.cam_points.__update_attr__('p', coord)
        cam_helper.cam_points = make_cam_points(
            cam_helper.cam_points, 
            self.k, 
            self.grid_size,
            None, 
            up_sample=True, 
            alpha=self.alpha,
            device=self.device
        )
        cam_helper.cam_points.__update_attr__('f', feat)
        cam_helper.cam_points.__update_attr__('y', label)

        cam_helper.cam_points.__update_attr__('label_pts', label_pts)
        cam_helper.cam_points.__update_attr__('inverse_map', inverse_map)


        return cam_helper.cam_points




class ESGT_test(Dataset):
    '''
      Class to load and prepare 3DSES point clouds for Swin3D - designed for training
      In:
        - split: String specifying the data splitting
        - data_root: The directory of 3DSES point clouds
        - test_area: The name of validation point clouds
        - fea_channels: string indicating whether additional features like Intensity should be loaded and whether Real or Pseudo labels should be imported.
            * fea_channels='intensity'                      : RGB & Intensity & Pseudo labels
            * fea_channels='intensity,manual_label'         : RGB & Intensity & Pseudo labels
            * fea_channels='manual_label'                   : RGB & Real labels
            * fea_channels=''                               : RGB & Pseudo labels
      Out:
        - coord: XYZ coordinates
        - feat: Features of point cloud
        - label: Label for each point
    '''
    def __init__(
        self,
        data_root="/mnt/data/0/xxyu/data_origin/3dses/test", # 数据集根目录
        voxel_size=0.04, # 体素大小
        voxel_max=None, # 最大体素数量
        shuffle_index=False, # 是否打乱索引
        fea_channels=[3,4,5], # 特征通道选择
        k=[24, 24, 24, 24],
        grid_size=[0.08, 0.16, 0.32],
        alpha=0.,
        batch_size=8,
        cam_opts: CameraOptions = CameraOptions.default(cam_gen_method='cycle'),
        device='cuda'
    ):
        
        super().__init__()
        self.voxel_size = voxel_size
        self.voxel_max = voxel_max
        self.shuffle_index = shuffle_index
        self.fea_channels = fea_channels

        self.k = k
        self.grid_size = grid_size
        self.alpha = alpha
        self.batch_size = batch_size
        self.cam_opts = cam_opts
        self.device = device


        data_list = ['S180','S171','S170']

        self.data_list = [item[:-4] for item in data_list if "S" in item] # 提取数据集名称列表
        

        self.data_root = data_root 
        self.data_idx = np.arange(len(self.data_list))

    def __getitem__(self, idx):
        data_idx = self.data_idx[idx % len(self.data_idx)] # 获取数据索引

        item = self.data_list[data_idx] # 获取数据名称
        data_path = os.path.join(self.data_root, item + ".npy") # 获取数据路径
        data = np.load(data_path) # Load point cloud (stored as npy file) # 加载点云数据

        if 'intensity' in self.fea_channels : # Store coord (XYZ), feat (RGB + Intensity) and auto label
            coord, feat = data[:, 0:3], data[:, 3:7]
        else : # Store coord (XYZ), feat (RGB) and auto label
            coord, feat = data[:, 0:3], data[:, 3:6]

        label = np.zeros(coord.shape[0])  # 测试阶段不使用标签

        feat[:, 0:3] = feat[:,0:3] / 127.5 - 1 # 归一化颜色特征
        
        coord, feat, label, label_pts, inverse_map = data_prepare_3dses_point(
            coord,
            feat,
            label,
            'test',
            self.voxel_size,
            self.voxel_max,
            self.shuffle_index,
        )

        # 进行投影
        cam_helper = CameraHelper(self.cam_opts, batch_size=self.batch_size, device=coord.device)
        cam_helper.projects(coord)
        cam_helper.cam_points.__update_attr__('p', coord)
        cam_helper.cam_points = make_cam_points(
            cam_helper.cam_points, 
            self.k, 
            self.grid_size,
            None, 
            up_sample=True, 
            alpha=self.alpha,
            device=self.device
        )
        cam_helper.cam_points.__update_attr__('f', feat)
        cam_helper.cam_points.__update_attr__('y', label)

        cam_helper.cam_points.__update_attr__('label_pts', label_pts)
        cam_helper.cam_points.__update_attr__('inverse_map', inverse_map)

        return cam_helper.cam_points

    def __len__(self):
        return len(self.data_idx)


def esgt_collate_fn(batch):
    cam_points_list = list(batch)
    new_cam_points = merge_cam_points(cam_points_list, inverse=True)
    return new_cam_points


if __name__ == "__main__":
    
    from torch.utils.data import DataLoader
    
    data_root = "/mnt/data/0/xxyu/data_origin/3dses"  

    gold_real_labels = ESGT_Point(
            split="train",
            data_root=data_root,
            voxel_size=0.04,
            voxel_max=80000,
            fea_channels='intensity, manuallabel')
    

    cam_points = gold_real_labels.__getitem__(0)

    # # inverse_map: 下采样后点云到原始点云的映射
    # pred_down = cam_points.p
    # pred_full = pred_down[cam_points.inverse_map]
    

    gold_real_loader = DataLoader(
        gold_real_labels,
        batch_size=2,
        collate_fn=esgt_collate_fn,
        shuffle=False,
        pin_memory=True,
        persistent_workers=True,
        num_workers=4,
        drop_last=False,
    )

    name = ['S180','S171','S170']

    for i, data in enumerate(gold_real_loader):
        # inverse_map: 下采样后点云到原始点云的映射
        # 根据inverse_map还原点云到原始顺序
        coord = data.p
        feat = data.f
        inverse_map = data.inverse_map

        print(data.offset)










