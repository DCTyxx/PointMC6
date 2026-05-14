import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../'))

from scannet_v2.configs import scannet_l,scannet_l_RFF

model_configs = {
    'l': scannet_l.ModelConfig(),
    'l_RFF': scannet_l_RFF.ModelConfig(),
}
