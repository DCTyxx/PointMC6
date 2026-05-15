import __init__

import torch

from backbone.camera import CameraOptions
from backbone.mamba_ssm.models import MambaConfig
from utils.config import EasyConfig


class ModelNet40Config(EasyConfig):
    def __init__(self):
        super().__init__()
        self.name = 'ModelNet40Config'
        self.k = [32, 32, 32]
        self.n_samples = [2048, 512, 128]
        self.num_points = 2048
        self.n_cameras = 8
        self.cam_opts = CameraOptions.default(n_cameras=self.n_cameras, cam_gen_method='cycle')
        self.alpha = 0.1
        self.train_transform = [
            dict(type='CenterShift', apply_z=False),
            dict(type='RandomRotate', angle=[-1, 1], axis='z', p=1.0),
            dict(type='RandomScale', scale=[0.8, 1.2]),
            dict(type='RandomShift', shift=[-0.1, 0.1], p=1.0),
            dict(type='RandomJitter', sigma=0.01, clip=0.05),
            dict(type='RandomDropout', dropout_ratio=0.2, dropout_application_ratio=0.5),
            dict(type='RandomShuffle'),
            dict(type='RandomSample', num_points=self.num_points),
        ]
        if self.alpha == 0:
            self.cam_opts.n_cameras = 1  # whatever


class ModelConfig(EasyConfig):
    def __init__(self):
        super().__init__()
        self.name = 'ModelConfig'
        self.train_cfg = ModelNet40Config()
        self.num_classes = 40
        self.bn_momentum = 0.1
        drop_path = 0.15
        backbone_cfg = EasyConfig()
        backbone_cfg.name = 'CamPointModelConfig'
        backbone_cfg.in_channels = 4
        backbone_cfg.channel_list = [128, 256, 512]
        backbone_cfg.head_channels = 2048 # 原先为2048
        backbone_cfg.mamba_blocks = [1, 1, 1]
        backbone_cfg.res_blocks = [4, 4, 4]
        backbone_cfg.mlp_ratio = 2.
        backbone_cfg.bn_momentum = self.bn_momentum
        drop_rates = torch.linspace(0., drop_path, sum(backbone_cfg.res_blocks)).split(backbone_cfg.res_blocks)
        backbone_cfg.drop_paths = [d.tolist() for d in drop_rates]
        backbone_cfg.mamba_config = MambaConfig.default()
        backbone_cfg.hybrid_args = {'hybrid': False}  # whether hybrid mha, {'hybrid': True, 'type': 'post', 'ratio': 0.5}
        backbone_cfg.cam_opts = self.train_cfg.cam_opts
        backbone_cfg.diff_factor = 40.
        backbone_cfg.diff_std = [2.8, 5.3, 10]
        backbone_cfg.n_cameras = self.train_cfg.n_cameras
        # backbone_cfg.diff_std = None
        self.backbone_cfg = backbone_cfg
