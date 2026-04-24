import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../'))

from scannet_v2_200.configs import scannet_200_l, scannet_200_l2

model_configs = {
    'l': scannet_200_l.ModelConfig(),
    'l2': scannet_200_l2.ModelConfig(),
}
