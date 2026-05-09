# check the dataset 



import os
import math
import random
import numpy as np
import torch
import torch.nn.functional as F






if __name__ == '__main__':
    data_path = "/mnt/data/0/xxyu/data_origin/scannet_v2/scans/scene0703_00/scene0703_00_vh_clean_2.ply"
    # 读取data
    