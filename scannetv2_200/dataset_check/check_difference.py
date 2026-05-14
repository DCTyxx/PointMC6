import torch
import numpy as np


if __name__ == '__main__':
    data_name = 'scene0191_00.pth'
    our_data = "/mnt/data/1/xxyu/pointcloud/scannet/train/" + data_name

    cam_data = "/mnt/data/0/xxyu/data/scannetv2/" + data_name.replace('.pth', '.pt')



    # 分别读取两个数据
    our_data = torch.load(our_data)
    cam_data = torch.load(cam_data)


    # 比较点云坐标
    our_coord = our_data['coord']

    our_coord -= our_coord.min(axis=0)

    cam_coord = cam_data[0].cpu().numpy()
    cam_coord -= cam_coord.min(axis=0)


    print("Our data point cloud coordinates:")
    print(our_coord)

    print("Camera data point cloud coordinates:")
    print(cam_coord)


    # 比较label
    our_label = our_data['semantic_gt20']
    cam_label = cam_data[-1].cpu().numpy()

    remapper = torch.zeros(256, dtype=torch.uint8) + 20
    for i, x in enumerate([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 16, 24, 28, 33, 34, 36, 39]):
        remapper[x] = i

    # our_label = remapper[our_label].numpy()

    print("Unique labels in our data:")
    print(np.unique(our_label))

    print("Unique labels in camera data:")
    print(np.unique(cam_label))


    # 逐一比对
    coord_diff = np.abs(our_coord - cam_coord)
    print("Max coordinate difference:", coord_diff.max())

