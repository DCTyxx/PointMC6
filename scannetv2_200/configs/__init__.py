import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../'))

from scannetv2_200.configs import scannet_200_l, scannet_200_l_RFF

model_configs = {
    'l': scannet_200_l.ModelConfig(),
    'l_RFF': scannet_200_l_RFF.ModelConfig(),
}
