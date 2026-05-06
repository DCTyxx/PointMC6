import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../'))

from scannet_v2_GRPO.configs import scannet_l,scannet_l2

model_configs = {
    'l': scannet_l2.ModelConfig(),
}
