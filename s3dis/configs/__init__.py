import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../'))

from s3dis.configs import s3dis_l, s3dis_l_RFF

model_configs = {
    'l': s3dis_l.ModelConfig(),
    'l_RFF': s3dis_l_RFF.ModelConfig(),
}
