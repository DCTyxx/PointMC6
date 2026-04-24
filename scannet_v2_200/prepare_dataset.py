# 准备数据集
import __init__

import torch
import numpy as np
import os
import random
import math
import scipy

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




if __name__ == "__main__":

    device = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")


    data_dir = "/mnt/data/1/xxyu/pointcloud/scannet"

    train_data_dir = [os.path.join(data_dir, "train", file) for file in os.listdir(os.path.join(data_dir, "train")) if file.endswith(".pth")]
    val_data_dir = [os.path.join(data_dir, "val", file) for file in os.listdir(os.path.join(data_dir, "val")) if file.endswith(".pth")]
    test_data_dir = [os.path.join(data_dir, "test", file) for file in os.listdir(os.path.join(data_dir, "test")) if file.endswith(".pth")]

    train_data_dir.sort()

    print(f"train data num: {len(train_data_dir)}")

    point_num = []

    els = ElasticDistortion()

    for file_name in train_data_dir:

        data = torch.load(file_name, weights_only=False)

        xyz = data['coord']
        col = data['color']
        norm = data['normal']
        lbl = data['semantic_gt20']
        semantic_gt200 = data['semantic_gt200']


        angle = random.random() * 2 * math.pi
        cos, sin = math.cos(angle), math.sin(angle)
        rotmat = np.array([[cos, sin, 0], [-sin, cos, 0], [0, 0, 1]])
        norm = norm @ rotmat
        rotmat *= random.uniform(0.8, 1.2)
        xyz = xyz @ rotmat
        xyz = els(xyz)
        xyz -= xyz.min(axis=0)[0]

        xyz = torch.from_numpy(xyz).float().to(device)
        col = torch.from_numpy(col).float().to(device)
        norm = torch.from_numpy(norm).float().to(device)
        lbl = torch.from_numpy(lbl).long().to(device)

        # here grid size is assumed 0.02, so estimated downsampling ratio is ~1.5
        indices = grid_subsampling(xyz, 0.02, 2.5 / 1.5) # 网格化采样
        xyz = xyz[indices]

        print(f"{file_name}: {xyz.shape[0]}")
        point_num.append(xyz.shape[0])

        break





        



        
    

