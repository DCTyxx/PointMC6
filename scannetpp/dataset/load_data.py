# 测试数据加载
import os
import numpy as np
from pathlib import Path


def load_data(path):

        sp_path = os.path.join(path, 'superpoint.npy')
        super_point = np.load(sp_path).astype(np.float32)

        seg_path = os.path.join(path, 'segment.npy')
        segment = np.load(seg_path).astype(np.int32)

        norm_path = os.path.join(path, 'normal.npy')
        normal = np.load(norm_path).astype(np.float32)

        ins_path = os.path.join(path, 'instance.npy')
        instance = np.load(ins_path).astype(np.int32)

        coord_path = os.path.join(path, 'coord.npy')
        coord = np.load(coord_path).astype(np.float32)

        color_path = os.path.join(path, 'color.npy')
        color = np.load(color_path).astype(np.float32)

        return {
            'super_point': super_point,
            'segment': segment,
            'normal': normal,
            'instance': instance,
            'coord': coord,
            'color': color
        }

if __name__ == '__main__':

    dataset_dir="/mnt/data/0/xxyu/data/scannetpp"
    split='train'

    data_root = Path(dataset_dir)
    # 场景路径
    data_root = os.path.join(data_root, split)
    # 场景列表
    data_list = os.listdir(data_root)
    # 场景列表路径
    data_paths = [os.path.join(data_root, data_name) for data_name in data_list]

    print(f"Total number of scenes in {split} set: {len(data_paths)}")


    # 随机加载一个看看大小，尝尝咸淡
    random_scene = np.random.choice(data_paths)
    scene = load_data(random_scene)
    print(f"Loaded scene from: {random_scene}")
    print(f"Coordinate shape: {scene['coord'].shape}")
    print(f"Color shape: {scene['color'].shape}")
    print(f"Normal shape: {scene['normal'].shape}")
    print(f"Instance shape: {scene['instance'].shape}")
    print(f"Superpoint shape: {scene['super_point'].shape}")
    print(f"Segment shape: {scene['segment'].shape}")


    print(scene['segment'][:, 0])
    print(scene['segment'])
    # 检查标签的唯一值
    unique_segments_1 = np.unique(scene['segment'][:, 1])
    unique_segments_2 = np.unique(scene['segment'][:, 2])


    print(f"Unique segment labels in the scene: {unique_segments_1}")
    print(f"Unique segment labels in the scene: {unique_segments_2}")

    

