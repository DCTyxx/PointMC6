import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../'))

from scannetpp.configs import scannetpp_l, scannetpp_l2

model_configs = {
    'l': scannetpp_l.ModelConfig(),
    'l2': scannetpp_l2.ModelConfig(),
}
