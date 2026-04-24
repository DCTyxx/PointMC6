import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../'))

from scannet_v2.configs import scannet_l

model_configs = {
    'l': scannet_l.ModelConfig(),
}
