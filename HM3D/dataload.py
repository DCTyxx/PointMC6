# 进行简单的数据测试
import os
import torch
import numpy as np



if __name__ == "__main__":
    data_dir = "/mnt/data/a/xxyu/pointcept_data/hm3d/train/00000_kfPV7w3FaU5_000_002"
    # 加载点云数据
    point_cloud_path = os.path.join(data_dir, "coord.npy")
    point_cloud = torch.from_numpy(np.load(point_cloud_path)).float()  # 假设点云数据是以.npy格式存储的

    color_path = os.path.join(data_dir, "coord.npy")
    color = torch.from_numpy(np.load(color_path)).float()  # 假设颜色数据也是以.npy格式存储的
    
    normal_path = os.path.join(data_dir, "normal.npy")
    normal = torch.from_numpy(np.load(normal_path)).float()  # 假设法线数据也是以.npy格式存储的
    
    print("Point Cloud Shape:", point_cloud.shape)
    print("Color Shape:", color.shape)
    print("Normal Shape:", normal.shape)