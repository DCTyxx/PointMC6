

import os
import numpy as np
import torch
from torch.utils.data import Dataset

# 开始附魔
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
    voxel_max=None,
    transform=None,
    shuffle_index=False,
):
    '''
        Same as previous function
    '''
    # if transform:
    #     color = feat[:, 0:3]
    #     coord, color = transform(coord, color)
    #     feat[:, 0:3] = color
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
        transform=None, # 数据增强
        shuffle_index=False, # 是否打乱索引
        loop=1, # 重复次数
        vote_num=1, # 投票次数
        fea_channels=[3,4,5], # 特征通道选择
    ):
        
        super().__init__()
        self.split = split
        self.variant = variant
        self.voxel_size = voxel_size
        self.transform = transform
        self.voxel_max = voxel_max
        self.shuffle_index = shuffle_index
        self.loop = loop
        self.fea_channels = fea_channels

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
            self.transform,
            self.shuffle_index,
        )



        return coord, feat, label, label_pts, inverse_map



if __name__ == "__main__":
    # 进行数据加载测试
    data_root = "/mnt/data/0/xxyu/data_origin/3dses"    

    gold_real_labels = ESGT_Point("train",
               data_root=data_root,
               variant="Gold",
               test_area=[169, 179],
               voxel_size=0.04,
               voxel_max=None,
               loop=30,
               vote_num=1,
               fea_channels='intensity, manuallabel')

    # Get the first point cloud
    coord, feat, label, label_pts, inverse_map = gold_real_labels.__getitem__(0)

    # Print some info
    print('==> After voxelization, the first point clouds have %d points.'%coord[0].shape[0])

    print(coord.shape)
    print(feat.shape)
    print(label.shape)
    print(label_pts.shape)
    print(inverse_map.shape)