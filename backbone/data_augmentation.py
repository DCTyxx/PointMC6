import random

import torch
import torch.nn.functional as F


def _rand_prob(p, device=None):
    return torch.rand((), device=device).item() < p


def _as_tensor(value, ref, dtype=None):
    return torch.as_tensor(value, dtype=dtype or ref.dtype, device=ref.device)


def _normalize_vector(vec, eps=1e-12):
    norm = torch.linalg.norm(vec, dim=1, keepdim=True)
    return vec / norm.clamp_min(eps)


def index_operator(data_dict, index):
    """Index all point-wise tensors in a data dict with the same keep index."""
    if "coord" not in data_dict:
        return data_dict
    n_points = data_dict["coord"].shape[0]
    out = {}
    for key, value in data_dict.items():
        if torch.is_tensor(value) and value.shape[0] == n_points:
            out[key] = value[index.to(value.device)]
        else:
            out[key] = value
    return out


def build_transform(cfg):
    cfg = dict(cfg)
    transform_type = cfg.pop("type", cfg.pop("name", None))
    if transform_type is None:
        raise KeyError("Transform config must contain 'type' or 'name'.")
    if transform_type not in TRANSFORMS:
        raise KeyError(f"Unknown transform: {transform_type}")
    return TRANSFORMS[transform_type](**cfg)


# Compose: 按顺序串联多个 transform，输入和输出都是 data_dict。
class Compose:
    def __init__(self, transforms=None):
        self.transforms = []
        for t in transforms or []:
            if isinstance(t, dict):
                self.transforms.append(build_transform(t))
            else:
                self.transforms.append(t)

    def __call__(self, data_dict):
        for t in self.transforms:
            data_dict = t(data_dict)
        return data_dict


# NormalizeColor: 将 RGB 从 0~255 缩放到 0~1，通常放在颜色增强之后。
class NormalizeColor:
    def __call__(self, data_dict):
        if "color" in data_dict:
            data_dict["color"] = data_dict["color"] / 255.0
        return data_dict


# CenterShift: 将点云平移到局部中心；apply_z=True 时把最低 z 对齐到 0。
class CenterShift:
    def __init__(self, apply_z=True):
        self.apply_z = apply_z

    def __call__(self, data_dict):
        if "coord" not in data_dict:
            return data_dict
        coord = data_dict["coord"]
        xyz_min = coord.min(dim=0).values
        xyz_max = coord.max(dim=0).values
        shift = torch.stack([(xyz_min[0] + xyz_max[0]) / 2, (xyz_min[1] + xyz_max[1]) / 2, xyz_min[2] if self.apply_z else coord.new_tensor(0.0)])
        data_dict["coord"] = coord - shift
        return data_dict


# RandomDropout: 随机删除一部分点，模拟点云缺失或遮挡。
class RandomDropout:
    def __init__(self, dropout_ratio=0.2, dropout_application_ratio=0.5):
        self.dropout_ratio = dropout_ratio
        self.dropout_application_ratio = dropout_application_ratio

    def __call__(self, data_dict):
        if "coord" not in data_dict or not _rand_prob(self.dropout_application_ratio, data_dict["coord"].device):
            return data_dict
        n = data_dict["coord"].shape[0]
        keep_num = max(int(n * (1.0 - self.dropout_ratio)), 1)
        keep = torch.randperm(n, device=data_dict["coord"].device)[:keep_num]
        if "sampled_index" in data_dict and "segment" in data_dict:
            sampled = data_dict["sampled_index"].to(keep.device).long()
            keep = torch.unique(torch.cat([keep, sampled], dim=0))
            mask = torch.zeros_like(data_dict["segment"], dtype=torch.bool, device=keep.device)
            mask[sampled] = True
            data_dict["sampled_index"] = torch.where(mask[keep])[0]
        return index_operator(data_dict, keep)


# RandomRotate: 围绕指定轴随机旋转；室内场景通常绕 z，物体分类常按数据坐标绕 up axis。
class RandomRotate:
    def __init__(self, angle=None, center=None, axis="z", always_apply=False, p=0.5):
        self.angle = [-1, 1] if angle is None else angle
        self.center = center
        self.axis = axis
        self.p = 1.0 if always_apply else p

    def _rot_matrix(self, angle, ref):
        c = torch.cos(angle)
        s = torch.sin(angle)
        z = ref.new_tensor(0.0)
        o = ref.new_tensor(1.0)
        if self.axis == "x":
            rows = [[o, z, z], [z, c, -s], [z, s, c]]
        elif self.axis == "y":
            rows = [[c, z, s], [z, o, z], [-s, z, c]]
        elif self.axis == "z":
            rows = [[c, -s, z], [s, c, z], [z, z, o]]
        else:
            raise ValueError(f"Unsupported axis: {self.axis}")
        return torch.stack([torch.stack(row) for row in rows])

    def __call__(self, data_dict):
        if "coord" not in data_dict or not _rand_prob(self.p, data_dict["coord"].device):
            return data_dict
        coord = data_dict["coord"]
        low, high = self.angle
        angle = (torch.rand((), device=coord.device, dtype=coord.dtype) * (high - low) + low) * torch.pi
        rot = self._rot_matrix(angle, coord)
        if self.center is None:
            center = (coord.min(dim=0).values + coord.max(dim=0).values) / 2
        else:
            center = _as_tensor(self.center, coord)
        data_dict["coord"] = (coord - center) @ rot.T + center
        if "normal" in data_dict:
            data_dict["normal"] = data_dict["normal"] @ rot.T
        return data_dict


# RandomRotateTargetAngle: 从固定角度集合中随机选一个旋转，常用于确定角度的 TTA 或增强。
class RandomRotateTargetAngle:
    def __init__(self, angle=(1 / 2, 1, 3 / 2), center=None, axis="z", always_apply=False, p=0.75):
        self.angle = angle
        self.center = center
        self.axis = axis
        self.p = 1.0 if always_apply else p

    def __call__(self, data_dict):
        if "coord" not in data_dict or not _rand_prob(self.p, data_dict["coord"].device):
            return data_dict
        coord = data_dict["coord"]
        idx = torch.randint(len(self.angle), (1,), device=coord.device).item()
        angle = self.angle[idx]
        return RandomRotate(angle=[angle, angle], center=self.center, axis=self.axis, always_apply=True)(data_dict)


# RandomScale: 随机缩放坐标；anisotropic=True 表示 x/y/z 三轴分别缩放。
class RandomScale:
    def __init__(self, scale=None, anisotropic=False):
        self.scale = scale if scale is not None else [0.95, 1.05]
        self.anisotropic = anisotropic

    def __call__(self, data_dict):
        if "coord" in data_dict:
            coord = data_dict["coord"]
            shape = (3,) if self.anisotropic else (1,)
            s = torch.rand(shape, device=coord.device, dtype=coord.dtype) * (self.scale[1] - self.scale[0]) + self.scale[0]
            data_dict["coord"] = coord * s
        return data_dict


# RandomFlip: 随机翻转 x/y 轴，适合水平对称性较强的场景增强。
class RandomFlip:
    def __init__(self, p=0.5):
        self.p = p

    def __call__(self, data_dict):
        if "coord" not in data_dict:
            return data_dict
        device = data_dict["coord"].device
        for axis in [0, 1]:
            if _rand_prob(self.p, device):
                data_dict["coord"][:, axis] = -data_dict["coord"][:, axis]
                if "normal" in data_dict:
                    data_dict["normal"][:, axis] = -data_dict["normal"][:, axis]
        return data_dict


# RandomJitter: 给坐标添加截断高斯噪声，模拟扫描或采样误差。
class RandomJitter:
    def __init__(self, sigma=0.01, clip=0.05):
        self.sigma = sigma
        self.clip = clip

    def __call__(self, data_dict):
        if "coord" in data_dict:
            coord = data_dict["coord"]
            jitter = (torch.randn_like(coord) * self.sigma).clamp(-self.clip, self.clip)
            data_dict["coord"] = coord + jitter
        return data_dict


# RandomGaussianNoise: RandomJitter 的别名，保留常见命名习惯。
class RandomGaussianNoise(RandomJitter):
    pass


# RandomShift: 对整个点云做随机平移，增强对绝对位置的鲁棒性。
class RandomShift:
    def __init__(self, shift=None, p=1.0):
        self.shift = shift if shift is not None else [-0.1, 0.1]
        self.p = p

    def __call__(self, data_dict):
        if "coord" in data_dict and _rand_prob(self.p, data_dict["coord"].device):
            coord = data_dict["coord"]
            shift = torch.rand(3, device=coord.device, dtype=coord.dtype) * (self.shift[1] - self.shift[0]) + self.shift[0]
            data_dict["coord"] = coord + shift
        return data_dict


# RandomSample: 随机采样固定数量点；点不足时可自动有放回采样。
class RandomSample:
    def __init__(self, num_points, replace=None):
        self.num_points = num_points
        self.replace = replace

    def __call__(self, data_dict):
        if "coord" not in data_dict:
            return data_dict
        coord = data_dict["coord"]
        n = coord.shape[0]
        replace = n < self.num_points if self.replace is None else self.replace
        if replace:
            index = torch.randint(n, (self.num_points,), device=coord.device)
        else:
            index = torch.randperm(n, device=coord.device)[: self.num_points]
        return index_operator(data_dict, index)


# RandomChoice: RandomSample 的别名，兼容常见配置命名。
class RandomChoice(RandomSample):
    pass


# RandomShuffle: 随机打乱点顺序，避免模型依赖输入顺序。
class RandomShuffle:
    def __call__(self, data_dict):
        if "coord" not in data_dict:
            return data_dict
        index = torch.randperm(data_dict["coord"].shape[0], device=data_dict["coord"].device)
        return index_operator(data_dict, index)


# SphereCrop: 以随机点或中心点为球形邻域中心，保留最近的 point_max 个点。
class SphereCrop:
    def __init__(self, point_max=80000, sample_rate=None, mode="random"):
        self.point_max = point_max
        self.sample_rate = sample_rate
        self.mode = mode

    def __call__(self, data_dict):
        if "coord" not in data_dict:
            return data_dict
        coord = data_dict["coord"]
        n = coord.shape[0]
        point_max = int(n * self.sample_rate) if self.sample_rate is not None else self.point_max
        point_max = min(point_max, n)
        if point_max <= 0 or n <= point_max:
            return data_dict
        if self.mode == "center":
            center = (coord.min(dim=0).values + coord.max(dim=0).values) / 2
        elif self.mode == "random":
            center = coord[torch.randint(n, (1,), device=coord.device).item()]
        else:
            raise ValueError(f"Unsupported crop mode: {self.mode}")
        dist = torch.sum((coord - center) ** 2, dim=1)
        index = torch.argsort(dist)[:point_max]
        return index_operator(data_dict, index)


# RandomCrop: 随机裁剪一个轴对齐 3D box，常用于大场景局部块训练。
class RandomCrop:
    def __init__(self, crop_size=None, crop_ratio=None, p=1.0):
        self.crop_size = crop_size
        self.crop_ratio = crop_ratio
        self.p = p

    def __call__(self, data_dict):
        if "coord" not in data_dict or not _rand_prob(self.p, data_dict["coord"].device):
            return data_dict
        coord = data_dict["coord"]
        xyz_min = coord.min(dim=0).values
        xyz_max = coord.max(dim=0).values
        scene_size = xyz_max - xyz_min
        if self.crop_size is not None:
            crop_size = _as_tensor(self.crop_size, coord)
        else:
            ratio = self.crop_ratio if self.crop_ratio is not None else [0.8, 0.8, 1.0]
            crop_size = scene_size * _as_tensor(ratio, coord)
        crop_size = torch.minimum(crop_size, scene_size)
        start = xyz_min + torch.rand(3, device=coord.device, dtype=coord.dtype) * torch.clamp(scene_size - crop_size, min=0)
        end = start + crop_size
        mask = torch.all((coord >= start) & (coord <= end), dim=1)
        if not mask.any():
            return data_dict
        return index_operator(data_dict, torch.where(mask)[0])


# RandomCutout3D: 删除一个随机 3D box 区域，模拟局部遮挡或缺失。
class RandomCutout3D:
    def __init__(self, ratio=None, p=0.5):
        self.ratio = ratio if ratio is not None else [0.2, 0.2, 0.2]
        self.p = p

    def __call__(self, data_dict):
        if "coord" not in data_dict or not _rand_prob(self.p, data_dict["coord"].device):
            return data_dict
        coord = data_dict["coord"]
        scene_size = coord.max(dim=0).values - coord.min(dim=0).values
        cut_size = scene_size * _as_tensor(self.ratio, coord)
        center = coord[torch.randint(coord.shape[0], (1,), device=coord.device).item()]
        low = center - cut_size / 2
        high = center + cut_size / 2
        cut_mask = torch.all((coord >= low) & (coord <= high), dim=1)
        keep = torch.where(~cut_mask)[0]
        if keep.numel() == 0:
            return data_dict
        return index_operator(data_dict, keep)


# GridSample: 体素网格下采样，每个 voxel 选择一个代表点，用于均衡点密度。
class GridSample:
    def __init__(self, grid_size=0.05, mode="random"):
        self.grid_size = grid_size
        self.mode = mode

    def __call__(self, data_dict):
        if "coord" not in data_dict:
            return data_dict
        coord = data_dict["coord"]
        grid_coord = torch.floor((coord - coord.min(dim=0).values) / self.grid_size).long()
        _, inverse, counts = torch.unique(grid_coord, dim=0, return_inverse=True, return_counts=True)
        if self.mode == "first":
            index = []
            for i in range(counts.numel()):
                index.append(torch.where(inverse == i)[0][0])
            index = torch.stack(index)
        elif self.mode == "random":
            index = []
            for i in range(counts.numel()):
                group = torch.where(inverse == i)[0]
                index.append(group[torch.randint(group.numel(), (1,), device=coord.device).item()])
            index = torch.stack(index)
        else:
            raise ValueError(f"Unsupported grid sample mode: {self.mode}")
        return index_operator(data_dict, index)


# VoxelSample: GridSample 的别名，强调体素采样语义。
class VoxelSample(GridSample):
    pass


# DensityDropout: 根据局部体素密度丢点，密集区域丢得更多，缓解密度不均。
class DensityDropout:
    def __init__(self, grid_size=0.05, max_dropout_ratio=0.5, p=0.5):
        self.grid_size = grid_size
        self.max_dropout_ratio = max_dropout_ratio
        self.p = p

    def __call__(self, data_dict):
        if "coord" not in data_dict or not _rand_prob(self.p, data_dict["coord"].device):
            return data_dict
        coord = data_dict["coord"]
        grid_coord = torch.floor((coord - coord.min(dim=0).values) / self.grid_size).long()
        _, inverse, counts = torch.unique(grid_coord, dim=0, return_inverse=True, return_counts=True)
        density = counts[inverse].float()
        denom = density.max() - density.min()
        if denom < 1e-12:
            drop_prob = torch.full((coord.shape[0],), self.max_dropout_ratio * 0.5, device=coord.device)
        else:
            drop_prob = (density - density.min()) / denom * self.max_dropout_ratio
        keep = torch.where(torch.rand(coord.shape[0], device=coord.device) > drop_prob)[0]
        if keep.numel() == 0:
            return data_dict
        return index_operator(data_dict, keep)


# RandomShear: 随机剪切坐标，属于较强形变增强，分类可试，室内分割需谨慎。
class RandomShear:
    def __init__(self, shear=None, p=0.2):
        self.shear = shear if shear is not None else [-0.1, 0.1]
        self.p = p

    def __call__(self, data_dict):
        if "coord" not in data_dict or not _rand_prob(self.p, data_dict["coord"].device):
            return data_dict
        coord = data_dict["coord"]
        shear = torch.rand(6, device=coord.device, dtype=coord.dtype) * (self.shear[1] - self.shear[0]) + self.shear[0]
        one = coord.new_tensor(1.0)
        matrix = torch.stack([
            torch.stack([one, shear[0], shear[1]]),
            torch.stack([shear[2], one, shear[3]]),
            torch.stack([shear[4], shear[5], one]),
        ])
        data_dict["coord"] = coord @ matrix.T
        if "normal" in data_dict:
            data_dict["normal"] = _normalize_vector(data_dict["normal"] @ matrix.T)
        return data_dict


# RandomAffine: 组合旋转、缩放、可选剪切和平移的一体化几何增强。
class RandomAffine:
    def __init__(self, scale=None, shift=None, shear=None, rotate_axis="z", rotate_angle=None, p=0.5):
        self.scale = scale if scale is not None else [0.95, 1.05]
        self.shift = shift if shift is not None else [-0.05, 0.05]
        self.shear = shear
        self.rotate_axis = rotate_axis
        self.rotate_angle = rotate_angle if rotate_angle is not None else [-1, 1]
        self.p = p

    def __call__(self, data_dict):
        if "coord" not in data_dict or not _rand_prob(self.p, data_dict["coord"].device):
            return data_dict
        data_dict = RandomRotate(angle=self.rotate_angle, axis=self.rotate_axis, always_apply=True)(data_dict)
        data_dict = RandomScale(scale=self.scale)(data_dict)
        if self.shear is not None:
            data_dict = RandomShear(shear=self.shear, p=1.0)(data_dict)
        data_dict = RandomShift(shift=self.shift, p=1.0)(data_dict)
        return data_dict


# RandomAxisSwap: 随机交换坐标轴，适合轴方向不固定的数据；室内重力场景慎用。
class RandomAxisSwap:
    def __init__(self, axes=(0, 1), p=0.2):
        self.axes = axes
        self.p = p

    def __call__(self, data_dict):
        if "coord" not in data_dict or not _rand_prob(self.p, data_dict["coord"].device):
            return data_dict
        order = torch.arange(3, device=data_dict["coord"].device)
        a, b = self.axes
        order[a], order[b] = order[b].clone(), order[a].clone()
        data_dict["coord"] = data_dict["coord"][:, order]
        if "normal" in data_dict:
            data_dict["normal"] = data_dict["normal"][:, order]
        return data_dict


# PointCloudDropout: PointNet 风格 dropout，将随机点替换成首点或中心点而不是删除。
class PointCloudDropout:
    def __init__(self, max_dropout_ratio=0.875, p=0.5, replace_with="first"):
        self.max_dropout_ratio = max_dropout_ratio
        self.p = p
        self.replace_with = replace_with

    def __call__(self, data_dict):
        if "coord" not in data_dict or not _rand_prob(self.p, data_dict["coord"].device):
            return data_dict
        coord = data_dict["coord"]
        n = coord.shape[0]
        dropout_ratio = torch.rand((), device=coord.device).item() * self.max_dropout_ratio
        drop_idx = torch.where(torch.rand(n, device=coord.device) <= dropout_ratio)[0]
        if drop_idx.numel() == 0:
            return data_dict
        if self.replace_with == "first":
            repl = 0
        elif self.replace_with == "center":
            center = (coord.min(dim=0).values + coord.max(dim=0).values) / 2
            repl = torch.argmin(torch.sum((coord - center) ** 2, dim=1)).item()
        else:
            raise ValueError(f"Unsupported replace_with: {self.replace_with}")
        for key, value in data_dict.items():
            if torch.is_tensor(value) and value.shape[0] == n:
                value = value.clone()
                value[drop_idx] = value[repl].clone()
                data_dict[key] = value
        return data_dict


# RandomPointDropout: PointCloudDropout 的别名，兼容常见增强命名。
class RandomPointDropout(PointCloudDropout):
    pass


# ChromaticAutoContrast: 对 RGB 做自动对比度拉伸，并按比例与原颜色混合。
class ChromaticAutoContrast:
    def __init__(self, p=0.2, blend_factor=None):
        self.p = p
        self.blend_factor = blend_factor

    def __call__(self, data_dict):
        if "color" not in data_dict or not _rand_prob(self.p, data_dict["color"].device):
            return data_dict
        color = data_dict["color"][:, :3]
        lo = color.min(dim=0, keepdim=True).values
        hi = color.max(dim=0, keepdim=True).values
        diff = hi - lo
        if not torch.any(diff > 0):
            return data_dict
        scale = torch.where(diff > 0, 255.0 / diff.clamp_min(1e-12), torch.ones_like(diff))
        contrast = (color - lo) * scale
        blend = torch.rand((), device=color.device, dtype=color.dtype) if self.blend_factor is None else color.new_tensor(self.blend_factor)
        data_dict["color"][:, :3] = (1 - blend) * color + blend * contrast
        return data_dict


# ChromaticTranslation: 给 RGB 加随机偏移，模拟光照或白平衡变化。
class ChromaticTranslation:
    def __init__(self, p=0.95, ratio=0.05):
        self.p = p
        self.ratio = ratio

    def __call__(self, data_dict):
        if "color" in data_dict and _rand_prob(self.p, data_dict["color"].device):
            color = data_dict["color"]
            tr = (torch.rand(1, 3, device=color.device, dtype=color.dtype) - 0.5) * 255 * 2 * self.ratio
            data_dict["color"][:, :3] = (color[:, :3] + tr).clamp(0, 255)
        return data_dict


# ChromaticJitter: 给 RGB 添加随机高斯噪声，增强颜色鲁棒性。
class ChromaticJitter:
    def __init__(self, p=0.95, std=0.005):
        self.p = p
        self.std = std

    def __call__(self, data_dict):
        if "color" in data_dict and _rand_prob(self.p, data_dict["color"].device):
            color = data_dict["color"]
            noise = torch.randn(color.shape[0], 3, device=color.device, dtype=color.dtype) * self.std * 255
            data_dict["color"][:, :3] = (color[:, :3] + noise).clamp(0, 255)
        return data_dict


# HueSaturationTranslation: 在 HSV 空间扰动色相和饱和度，模拟颜色风格变化。
class HueSaturationTranslation:
    def __init__(self, hue_max=0.5, saturation_max=0.2):
        self.hue_max = hue_max
        self.saturation_max = saturation_max

    @staticmethod
    def rgb_to_hsv(rgb):
        rgb = rgb.float()
        r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
        maxc = torch.max(rgb, dim=-1).values
        minc = torch.min(rgb, dim=-1).values
        delta = maxc - minc
        h = torch.zeros_like(maxc)
        mask = delta > 1e-12
        h = torch.where(mask & (maxc == r), torch.remainder((g - b) / delta.clamp_min(1e-12), 6.0), h)
        h = torch.where(mask & (maxc == g), (b - r) / delta.clamp_min(1e-12) + 2.0, h)
        h = torch.where(mask & (maxc == b), (r - g) / delta.clamp_min(1e-12) + 4.0, h)
        h = torch.remainder(h / 6.0, 1.0)
        s = torch.where(maxc > 1e-12, delta / maxc.clamp_min(1e-12), torch.zeros_like(maxc))
        return torch.stack([h, s, maxc], dim=-1)

    @staticmethod
    def hsv_to_rgb(hsv):
        h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
        h6 = torch.remainder(h * 6.0, 6.0)
        c = v * s
        x = c * (1 - torch.abs(torch.remainder(h6, 2.0) - 1))
        m = v - c
        zeros = torch.zeros_like(h)
        rp = torch.zeros_like(h)
        gp = torch.zeros_like(h)
        bp = torch.zeros_like(h)
        conds = [h6 < 1, (h6 >= 1) & (h6 < 2), (h6 >= 2) & (h6 < 3), (h6 >= 3) & (h6 < 4), (h6 >= 4) & (h6 < 5), h6 >= 5]
        vals = [(c, x, zeros), (x, c, zeros), (zeros, c, x), (zeros, x, c), (x, zeros, c), (c, zeros, x)]
        for cond, (rv, gv, bv) in zip(conds, vals):
            rp = torch.where(cond, rv, rp)
            gp = torch.where(cond, gv, gp)
            bp = torch.where(cond, bv, bp)
        return torch.stack([rp + m, gp + m, bp + m], dim=-1)

    def __call__(self, data_dict):
        if "color" not in data_dict:
            return data_dict
        color = data_dict["color"][:, :3]
        hsv = self.rgb_to_hsv(color)
        hue_val = (torch.rand((), device=color.device, dtype=color.dtype) - 0.5) * 2 * self.hue_max
        sat_ratio = 1 + (torch.rand((), device=color.device, dtype=color.dtype) - 0.5) * 2 * self.saturation_max
        hsv[..., 0] = torch.remainder(hue_val + hsv[..., 0] + 1, 1)
        hsv[..., 1] = (hsv[..., 1] * sat_ratio).clamp(0, 1)
        data_dict["color"][:, :3] = self.hsv_to_rgb(hsv).clamp(0, 255)
        return data_dict


# RandomColorDrop: 随机丢弃或压低颜色信息，迫使模型更多依赖几何。
class RandomColorDrop:
    def __init__(self, p=0.2, color_augment=0.0):
        self.p = p
        self.color_augment = color_augment

    def __call__(self, data_dict):
        if "color" in data_dict and _rand_prob(self.p, data_dict["color"].device):
            data_dict["color"] = data_dict["color"] * self.color_augment
        return data_dict


# ChromaticNormalize: 将 RGB 缩放到 0~1 后按 mean/std 标准化。
class ChromaticNormalize:
    def __init__(self, mean=None, std=None, scale=255.0):
        self.mean = mean if mean is not None else [0.485, 0.456, 0.406]
        self.std = std if std is not None else [0.229, 0.224, 0.225]
        self.scale = scale

    def __call__(self, data_dict):
        if "color" in data_dict:
            color = data_dict["color"][:, :3]
            if color.max() > 2.0:
                color = color / self.scale
            mean = _as_tensor(self.mean, color)
            std = _as_tensor(self.std, color)
            data_dict["color"][:, :3] = (color - mean) / std
        return data_dict


# RandomBrightnessContrast: 随机调整亮度和对比度，模拟光照变化。
class RandomBrightnessContrast:
    def __init__(self, brightness=0.2, contrast=0.2, p=0.5):
        self.brightness = brightness
        self.contrast = contrast
        self.p = p

    def __call__(self, data_dict):
        if "color" not in data_dict or not _rand_prob(self.p, data_dict["color"].device):
            return data_dict
        color = data_dict["color"]
        alpha = 1.0 + (torch.rand((), device=color.device, dtype=color.dtype) * 2 - 1) * self.contrast
        beta = (torch.rand((), device=color.device, dtype=color.dtype) * 2 - 1) * self.brightness * 255
        data_dict["color"][:, :3] = (color[:, :3] * alpha + beta).clamp(0, 255)
        return data_dict


# RandomGrayScale: 随机转灰度，降低模型对颜色通道差异的依赖。
class RandomGrayScale:
    def __init__(self, p=0.2):
        self.p = p

    def __call__(self, data_dict):
        if "color" not in data_dict or not _rand_prob(self.p, data_dict["color"].device):
            return data_dict
        color = data_dict["color"][:, :3]
        weight = _as_tensor([0.299, 0.587, 0.114], color)
        gray = color @ weight
        data_dict["color"][:, :3] = gray[:, None].repeat(1, 3)
        return data_dict


# NormalizeNormal: 将 normal 归一化为单位向量，避免法向量尺度漂移。
class NormalizeNormal:
    def __call__(self, data_dict):
        if "normal" in data_dict:
            data_dict["normal"] = _normalize_vector(data_dict["normal"])
        return data_dict


# RandomNormalNoise: 给 normal 添加小噪声后重新归一化，模拟法线估计误差。
class RandomNormalNoise:
    def __init__(self, sigma=0.01, clip=0.05, p=0.5):
        self.sigma = sigma
        self.clip = clip
        self.p = p

    def __call__(self, data_dict):
        if "normal" not in data_dict or not _rand_prob(self.p, data_dict["normal"].device):
            return data_dict
        normal = data_dict["normal"]
        noise = (torch.randn_like(normal) * self.sigma).clamp(-self.clip, self.clip)
        data_dict["normal"] = _normalize_vector(normal + noise)
        return data_dict


# ElasticDistortion: 对坐标做平滑随机形变，常用于室内语义分割增强，但强度过大可能不稳定。
class ElasticDistortion:
    """Torch elastic distortion without scipy/numpy dependency."""

    def __init__(self, distortion_params=None, p=0.95):
        self.distortion_params = distortion_params or [[0.2, 0.4], [0.8, 1.6]]
        self.p = p

    @staticmethod
    def _smooth_noise(noise):
        return F.avg_pool3d(noise, kernel_size=3, stride=1, padding=1)

    @staticmethod
    def _elastic_once(coords, granularity, magnitude):
        coords_min = coords.min(dim=0).values
        noise_dim = torch.floor((coords - coords_min).max(dim=0).values / granularity).long() + 3
        dims = [max(int(v), 2) for v in noise_dim.tolist()]
        noise = torch.randn(1, 3, dims[0], dims[1], dims[2], device=coords.device, dtype=coords.dtype)
        noise = ElasticDistortion._smooth_noise(ElasticDistortion._smooth_noise(noise))
        g = torch.floor((coords - coords_min) / granularity).long() + 1
        g[:, 0].clamp_(0, dims[0] - 1)
        g[:, 1].clamp_(0, dims[1] - 1)
        g[:, 2].clamp_(0, dims[2] - 1)
        noise_grid = noise[0].permute(1, 2, 3, 0)
        return coords + noise_grid[g[:, 0], g[:, 1], g[:, 2]] * magnitude

    def __call__(self, data_dict):
        if "coord" not in data_dict or not _rand_prob(self.p, data_dict["coord"].device):
            return data_dict
        coord = data_dict["coord"]
        for granularity, magnitude in self.distortion_params:
            coord = self._elastic_once(coord, granularity, magnitude)
        data_dict["coord"] = coord
        return data_dict


TRANSFORMS = {
    cls.__name__: cls
    for cls in [
        Compose,
        NormalizeColor,
        CenterShift,
        RandomDropout,
        RandomRotate,
        RandomRotateTargetAngle,
        RandomScale,
        RandomFlip,
        RandomJitter,
        RandomGaussianNoise,
        RandomShift,
        RandomSample,
        RandomShuffle,
        RandomChoice,
        SphereCrop,
        RandomCrop,
        RandomCutout3D,
        GridSample,
        VoxelSample,
        DensityDropout,
        RandomShear,
        RandomAffine,
        RandomAxisSwap,
        PointCloudDropout,
        RandomPointDropout,
        ChromaticAutoContrast,
        ChromaticTranslation,
        ChromaticJitter,
        HueSaturationTranslation,
        RandomColorDrop,
        ChromaticNormalize,
        RandomBrightnessContrast,
        RandomGrayScale,
        NormalizeNormal,
        RandomNormalNoise,
        ElasticDistortion,
    ]
}


__all__ = list(TRANSFORMS.keys()) + ["TRANSFORMS", "build_transform", "index_operator"]
