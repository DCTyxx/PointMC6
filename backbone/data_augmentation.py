import random

import numpy as np


def index_operator(data_dict, index):
    """Index all point-wise numpy arrays in a data dict with the same keep index."""
    index = np.asarray(index)
    n_points = len(data_dict["coord"]) if "coord" in data_dict else None
    out = {}
    for key, value in data_dict.items():
        if isinstance(value, np.ndarray) and n_points is not None and value.shape[0] == n_points:
            out[key] = value[index]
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


def _normalize_vector(vec, eps=1e-12):
    norm = np.linalg.norm(vec, axis=1, keepdims=True)
    return vec / np.maximum(norm, eps)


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
        x_min, y_min, z_min = data_dict["coord"].min(axis=0)
        x_max, y_max, _ = data_dict["coord"].max(axis=0)
        z_shift = z_min if self.apply_z else 0
        shift = np.array([(x_min + x_max) / 2, (y_min + y_max) / 2, z_shift], dtype=data_dict["coord"].dtype)
        data_dict["coord"] = data_dict["coord"] - shift
        return data_dict


# RandomDropout: 随机删除一部分点，模拟点云缺失或遮挡。
class RandomDropout:
    def __init__(self, dropout_ratio=0.2, dropout_application_ratio=0.5):
        self.dropout_ratio = dropout_ratio
        self.dropout_application_ratio = dropout_application_ratio

    def __call__(self, data_dict):
        if "coord" not in data_dict or random.random() >= self.dropout_application_ratio:
            return data_dict
        n = len(data_dict["coord"])
        keep_num = max(int(n * (1.0 - self.dropout_ratio)), 1)
        keep = np.random.choice(n, keep_num, replace=False)
        if "sampled_index" in data_dict and "segment" in data_dict:
            keep = np.unique(np.append(keep, data_dict["sampled_index"]))
            mask = np.zeros_like(data_dict["segment"], dtype=bool)
            mask[data_dict["sampled_index"]] = True
            data_dict["sampled_index"] = np.where(mask[keep])[0]
        return index_operator(data_dict, keep)


# RandomRotate: 围绕指定轴随机旋转；室内场景通常绕 z，物体分类常按数据坐标绕 up axis。
class RandomRotate:
    def __init__(self, angle=None, center=None, axis="z", always_apply=False, p=0.5):
        self.angle = [-1, 1] if angle is None else angle
        self.center = center
        self.axis = axis
        self.p = 1.0 if always_apply else p

    def _rot_matrix(self, angle):
        c = np.cos(angle)
        s = np.sin(angle)
        if self.axis == "x":
            return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
        if self.axis == "y":
            return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
        if self.axis == "z":
            return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        raise ValueError(f"Unsupported axis: {self.axis}")

    def __call__(self, data_dict):
        if "coord" not in data_dict or random.random() > self.p:
            return data_dict
        angle = np.random.uniform(self.angle[0], self.angle[1]) * np.pi
        rot = self._rot_matrix(angle).astype(data_dict["coord"].dtype)
        coord = data_dict["coord"]
        center = (coord.min(axis=0) + coord.max(axis=0)) / 2 if self.center is None else np.asarray(self.center, dtype=coord.dtype)
        data_dict["coord"] = np.dot(coord - center, rot.T) + center
        if "normal" in data_dict:
            data_dict["normal"] = np.dot(data_dict["normal"], rot.T)
        return data_dict


# RandomRotateTargetAngle: 从固定角度集合中随机选一个旋转，常用于确定角度的 TTA 或增强。
class RandomRotateTargetAngle:
    def __init__(self, angle=(1 / 2, 1, 3 / 2), center=None, axis="z", always_apply=False, p=0.75):
        self.angle = angle
        self.center = center
        self.axis = axis
        self.p = 1.0 if always_apply else p

    def __call__(self, data_dict):
        if random.random() > self.p:
            return data_dict
        angle = np.random.choice(self.angle)
        return RandomRotate(angle=[angle, angle], center=self.center, axis=self.axis, always_apply=True)(data_dict)


# RandomScale: 随机缩放坐标；anisotropic=True 表示 x/y/z 三轴分别缩放。
class RandomScale:
    def __init__(self, scale=None, anisotropic=False):
        self.scale = scale if scale is not None else [0.95, 1.05]
        self.anisotropic = anisotropic

    def __call__(self, data_dict):
        if "coord" in data_dict:
            s = np.random.uniform(self.scale[0], self.scale[1], 3 if self.anisotropic else 1).astype(data_dict["coord"].dtype)
            data_dict["coord"] = data_dict["coord"] * s
        return data_dict


# RandomFlip: 随机翻转 x/y 轴，适合水平对称性较强的场景增强。
class RandomFlip:
    def __init__(self, p=0.5):
        self.p = p

    def __call__(self, data_dict):
        if "coord" not in data_dict:
            return data_dict
        for axis in [0, 1]:
            if np.random.rand() < self.p:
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
            jitter = np.clip(self.sigma * np.random.randn(*data_dict["coord"].shape), -self.clip, self.clip).astype(data_dict["coord"].dtype)
            data_dict["coord"] = data_dict["coord"] + jitter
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
        if "coord" in data_dict and random.random() < self.p:
            shift = np.random.uniform(self.shift[0], self.shift[1], 3).astype(data_dict["coord"].dtype)
            data_dict["coord"] = data_dict["coord"] + shift
        return data_dict


# RandomSample: 随机采样固定数量点；点不足时可自动有放回采样。
class RandomSample:
    def __init__(self, num_points, replace=None):
        self.num_points = num_points
        self.replace = replace

    def __call__(self, data_dict):
        if "coord" not in data_dict:
            return data_dict
        n = len(data_dict["coord"])
        replace = n < self.num_points if self.replace is None else self.replace
        index = np.random.choice(n, self.num_points, replace=replace)
        return index_operator(data_dict, index)


# RandomChoice: RandomSample 的别名，兼容常见配置命名。
class RandomChoice(RandomSample):
    pass


# RandomShuffle: 随机打乱点顺序，避免模型依赖输入顺序。
class RandomShuffle:
    def __call__(self, data_dict):
        if "coord" not in data_dict:
            return data_dict
        return index_operator(data_dict, np.random.permutation(len(data_dict["coord"])))


# SphereCrop: 以随机点或中心点为球形邻域中心，保留最近的 point_max 个点。
class SphereCrop:
    def __init__(self, point_max=80000, sample_rate=None, mode="random"):
        self.point_max = point_max
        self.sample_rate = sample_rate
        assert mode in ["random", "center", "all"]
        self.mode = mode

    def __call__(self, data_dict):
        if "coord" not in data_dict:
            return data_dict
        coord = data_dict["coord"]
        n = len(coord)
        point_max = int(np.random.uniform(self.sample_rate, 1) * n) if self.sample_rate is not None else self.point_max
        point_max = min(point_max, n)
        if point_max <= 0 or n <= point_max:
            return data_dict
        if self.mode == "random":
            center = coord[np.random.randint(n)]
        elif self.mode == "center":
            center = coord[n // 2]
        elif self.mode == "all":
            raise NotImplementedError
        else:
            raise NotImplementedError
        index = np.argsort(np.sum((coord - center) ** 2, axis=1))[:point_max]
        return index_operator(data_dict, index)


# RandomCrop: 随机裁剪一个轴对齐 3D box，常用于大场景局部块训练。
class RandomCrop:
    def __init__(self, crop_size=None, crop_ratio=None, p=1.0):
        self.crop_size = crop_size
        self.crop_ratio = crop_ratio
        self.p = p

    def __call__(self, data_dict):
        if "coord" not in data_dict or random.random() > self.p:
            return data_dict
        coord = data_dict["coord"]
        xyz_min = coord.min(axis=0)
        xyz_max = coord.max(axis=0)
        scene_size = xyz_max - xyz_min
        crop_size = np.asarray(self.crop_size, dtype=coord.dtype) if self.crop_size is not None else scene_size * np.asarray(self.crop_ratio or [0.8, 0.8, 1.0], dtype=coord.dtype)
        crop_size = np.minimum(crop_size, scene_size)
        start = xyz_min + np.random.rand(3).astype(coord.dtype) * np.maximum(scene_size - crop_size, 0)
        end = start + crop_size
        mask = np.all((coord >= start) & (coord <= end), axis=1)
        return index_operator(data_dict, np.where(mask)[0]) if np.any(mask) else data_dict


# RandomCutout3D: 删除一个随机 3D box 区域，模拟局部遮挡或缺失。
class RandomCutout3D:
    def __init__(self, ratio=None, p=0.5):
        self.ratio = ratio if ratio is not None else [0.2, 0.2, 0.2]
        self.p = p

    def __call__(self, data_dict):
        if "coord" not in data_dict or random.random() > self.p:
            return data_dict
        coord = data_dict["coord"]
        scene_size = coord.max(axis=0) - coord.min(axis=0)
        cut_size = scene_size * np.asarray(self.ratio, dtype=coord.dtype)
        center = coord[np.random.randint(len(coord))]
        mask = np.all((coord >= center - cut_size / 2) & (coord <= center + cut_size / 2), axis=1)
        keep = np.where(~mask)[0]
        return index_operator(data_dict, keep) if len(keep) > 0 else data_dict


# GridSample: 体素网格下采样，每个 voxel 选择一个代表点，用于均衡点密度。
class GridSample:
    def __init__(self, grid_size=0.05, mode="random"):
        self.grid_size = grid_size
        self.mode = mode

    def __call__(self, data_dict):
        if "coord" not in data_dict:
            return data_dict
        coord = data_dict["coord"]
        grid_coord = np.floor((coord - coord.min(axis=0)) / self.grid_size).astype(np.int64)
        _, inverse, counts = np.unique(grid_coord, axis=0, return_inverse=True, return_counts=True)
        if self.mode == "first":
            _, index = np.unique(inverse, return_index=True)
        elif self.mode == "random":
            order = np.argsort(inverse)
            groups = np.split(order, np.cumsum(counts)[:-1])
            index = np.array([group[np.random.randint(len(group))] for group in groups], dtype=np.int64)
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
        if "coord" not in data_dict or random.random() > self.p:
            return data_dict
        coord = data_dict["coord"]
        grid_coord = np.floor((coord - coord.min(axis=0)) / self.grid_size).astype(np.int64)
        _, inverse, counts = np.unique(grid_coord, axis=0, return_inverse=True, return_counts=True)
        density = counts[inverse].astype(np.float32)
        denom = density.max() - density.min()
        drop_prob = np.full(len(coord), self.max_dropout_ratio * 0.5, dtype=np.float32) if denom < 1e-12 else (density - density.min()) / denom * self.max_dropout_ratio
        keep = np.where(np.random.rand(len(coord)) > drop_prob)[0]
        return index_operator(data_dict, keep) if len(keep) > 0 else data_dict


# RandomShear: 随机剪切坐标，属于较强形变增强，分类可试，室内分割需谨慎。
class RandomShear:
    def __init__(self, shear=None, p=0.2):
        self.shear = shear if shear is not None else [-0.1, 0.1]
        self.p = p

    def __call__(self, data_dict):
        if "coord" not in data_dict or random.random() > self.p:
            return data_dict
        shear = np.random.uniform(self.shear[0], self.shear[1], 6)
        matrix = np.array([[1, shear[0], shear[1]], [shear[2], 1, shear[3]], [shear[4], shear[5], 1]], dtype=data_dict["coord"].dtype)
        data_dict["coord"] = data_dict["coord"] @ matrix.T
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
        if random.random() > self.p:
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
        if "coord" not in data_dict or random.random() > self.p:
            return data_dict
        order = list(range(3))
        a, b = self.axes
        order[a], order[b] = order[b], order[a]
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
        if "coord" not in data_dict or random.random() > self.p:
            return data_dict
        n = len(data_dict["coord"])
        drop_idx = np.where(np.random.random(n) <= np.random.random() * self.max_dropout_ratio)[0]
        if len(drop_idx) == 0:
            return data_dict
        if self.replace_with == "first":
            repl = 0
        elif self.replace_with == "center":
            center = (data_dict["coord"].min(axis=0) + data_dict["coord"].max(axis=0)) / 2
            repl = np.argmin(np.sum((data_dict["coord"] - center) ** 2, axis=1))
        else:
            raise ValueError(f"Unsupported replace_with: {self.replace_with}")
        for key, value in data_dict.items():
            if isinstance(value, np.ndarray) and value.shape[0] == n:
                value = value.copy()
                value[drop_idx] = value[repl].copy()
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
        if "color" not in data_dict or np.random.rand() >= self.p:
            return data_dict
        color = data_dict["color"][:, :3]
        lo = color.min(axis=0, keepdims=True)
        hi = color.max(axis=0, keepdims=True)
        diff = hi - lo
        if not np.any(diff > 0):
            return data_dict
        scale = np.divide(255, diff, out=np.ones_like(diff), where=diff > 0)
        contrast = (color - lo) * scale
        blend = np.random.rand() if self.blend_factor is None else self.blend_factor
        data_dict["color"][:, :3] = (1 - blend) * color + blend * contrast
        return data_dict


# ChromaticTranslation: 给 RGB 加随机偏移，模拟光照或白平衡变化。
class ChromaticTranslation:
    def __init__(self, p=0.95, ratio=0.05):
        self.p = p
        self.ratio = ratio

    def __call__(self, data_dict):
        if "color" in data_dict and np.random.rand() < self.p:
            tr = (np.random.rand(1, 3) - 0.5) * 255 * 2 * self.ratio
            data_dict["color"][:, :3] = np.clip(data_dict["color"][:, :3] + tr, 0, 255)
        return data_dict


# ChromaticJitter: 给 RGB 添加随机高斯噪声，增强颜色鲁棒性。
class ChromaticJitter:
    def __init__(self, p=0.95, std=0.005):
        self.p = p
        self.std = std

    def __call__(self, data_dict):
        if "color" in data_dict and np.random.rand() < self.p:
            noise = np.random.randn(data_dict["color"].shape[0], 3) * self.std * 255
            data_dict["color"][:, :3] = np.clip(data_dict["color"][:, :3] + noise, 0, 255)
        return data_dict


# HueSaturationTranslation: 在 HSV 空间扰动色相和饱和度，模拟颜色风格变化。
class HueSaturationTranslation:
    def __init__(self, hue_max=0.5, saturation_max=0.2):
        self.hue_max = hue_max
        self.saturation_max = saturation_max

    @staticmethod
    def rgb_to_hsv(rgb):
        rgb = rgb.astype(float)
        hsv = np.zeros_like(rgb)
        r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
        maxc = np.max(rgb, axis=-1)
        minc = np.min(rgb, axis=-1)
        hsv[..., 2] = maxc
        mask = maxc != minc
        hsv[mask, 1] = (maxc - minc)[mask] / maxc[mask]
        rc = np.zeros_like(r)
        gc = np.zeros_like(g)
        bc = np.zeros_like(b)
        rc[mask] = (maxc - r)[mask] / (maxc - minc)[mask]
        gc[mask] = (maxc - g)[mask] / (maxc - minc)[mask]
        bc[mask] = (maxc - b)[mask] / (maxc - minc)[mask]
        hsv[..., 0] = np.select([r == maxc, g == maxc], [bc - gc, 2.0 + rc - bc], default=4.0 + gc - rc)
        hsv[..., 0] = (hsv[..., 0] / 6.0) % 1.0
        return hsv

    @staticmethod
    def hsv_to_rgb(hsv):
        h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
        i = (h * 6.0).astype(np.uint8)
        f = (h * 6.0) - i
        p = v * (1.0 - s)
        q = v * (1.0 - s * f)
        t = v * (1.0 - s * (1.0 - f))
        i = i % 6
        conditions = [s == 0.0, i == 1, i == 2, i == 3, i == 4, i == 5]
        out = np.empty_like(hsv)
        out[..., 0] = np.select(conditions, [v, q, p, p, t, v], default=v)
        out[..., 1] = np.select(conditions, [v, v, v, q, p, p], default=t)
        out[..., 2] = np.select(conditions, [v, p, t, v, v, q], default=p)
        return out.astype(np.uint8)

    def __call__(self, data_dict):
        if "color" not in data_dict:
            return data_dict
        hsv = self.rgb_to_hsv(data_dict["color"][:, :3])
        hue_val = (np.random.rand() - 0.5) * 2 * self.hue_max
        sat_ratio = 1 + (np.random.rand() - 0.5) * 2 * self.saturation_max
        hsv[..., 0] = np.remainder(hue_val + hsv[..., 0] + 1, 1)
        hsv[..., 1] = np.clip(hsv[..., 1] * sat_ratio, 0, 1)
        data_dict["color"][:, :3] = np.clip(self.hsv_to_rgb(hsv), 0, 255)
        return data_dict


# RandomColorDrop: 随机丢弃或压低颜色信息，迫使模型更多依赖几何。
class RandomColorDrop:
    def __init__(self, p=0.2, color_augment=0.0):
        self.p = p
        self.color_augment = color_augment

    def __call__(self, data_dict):
        if "color" in data_dict and np.random.rand() < self.p:
            data_dict["color"] = data_dict["color"] * self.color_augment
        return data_dict


# ChromaticNormalize: 将 RGB 缩放到 0~1 后按 mean/std 标准化。
class ChromaticNormalize:
    def __init__(self, mean=None, std=None, scale=255.0):
        self.mean = np.asarray(mean if mean is not None else [0.485, 0.456, 0.406])
        self.std = np.asarray(std if std is not None else [0.229, 0.224, 0.225])
        self.scale = scale

    def __call__(self, data_dict):
        if "color" in data_dict:
            color = data_dict["color"][:, :3]
            if color.max() > 2.0:
                color = color / self.scale
            data_dict["color"][:, :3] = (color - self.mean) / self.std
        return data_dict


# RandomBrightnessContrast: 随机调整亮度和对比度，模拟光照变化。
class RandomBrightnessContrast:
    def __init__(self, brightness=0.2, contrast=0.2, p=0.5):
        self.brightness = brightness
        self.contrast = contrast
        self.p = p

    def __call__(self, data_dict):
        if "color" not in data_dict or random.random() > self.p:
            return data_dict
        alpha = 1.0 + np.random.uniform(-self.contrast, self.contrast)
        beta = np.random.uniform(-self.brightness, self.brightness) * 255
        data_dict["color"][:, :3] = np.clip(data_dict["color"][:, :3] * alpha + beta, 0, 255)
        return data_dict


# RandomGrayScale: 随机转灰度，降低模型对颜色通道差异的依赖。
class RandomGrayScale:
    def __init__(self, p=0.2):
        self.p = p

    def __call__(self, data_dict):
        if "color" not in data_dict or random.random() > self.p:
            return data_dict
        gray = data_dict["color"][:, :3] @ np.array([0.299, 0.587, 0.114])
        data_dict["color"][:, :3] = np.repeat(gray[:, None], 3, axis=1)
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
        if "normal" not in data_dict or random.random() > self.p:
            return data_dict
        noise = np.clip(self.sigma * np.random.randn(*data_dict["normal"].shape), -self.clip, self.clip)
        data_dict["normal"] = _normalize_vector(data_dict["normal"] + noise)
        return data_dict


# ElasticDistortion: 对坐标做平滑随机形变，常用于室内语义分割增强，但强度过大可能不稳定。
class ElasticDistortion:
    """Pure numpy elastic distortion without scipy dependency."""

    def __init__(self, distortion_params=None, p=0.95):
        self.distortion_params = distortion_params or [[0.2, 0.4], [0.8, 1.6]]
        self.p = p

    @staticmethod
    def _smooth_noise(noise):
        padded = np.pad(noise, ((1, 1), (1, 1), (1, 1), (0, 0)), mode="constant")
        smoothed = np.zeros_like(noise)
        for dx in range(3):
            for dy in range(3):
                for dz in range(3):
                    smoothed += padded[dx : dx + noise.shape[0], dy : dy + noise.shape[1], dz : dz + noise.shape[2], :]
        return smoothed / 27.0

    @staticmethod
    def _elastic_once(coords, granularity, magnitude):
        coords_min = coords.min(0)
        noise_dim = ((coords - coords_min).max(0) // granularity).astype(int) + 3
        noise = np.random.randn(noise_dim[0], noise_dim[1], noise_dim[2], 3).astype(np.float32)
        noise = ElasticDistortion._smooth_noise(ElasticDistortion._smooth_noise(noise))
        g = np.floor((coords - coords_min) / granularity).astype(int) + 1
        g[:, 0] = np.clip(g[:, 0], 0, noise.shape[0] - 1)
        g[:, 1] = np.clip(g[:, 1], 0, noise.shape[1] - 1)
        g[:, 2] = np.clip(g[:, 2], 0, noise.shape[2] - 1)
        return coords + noise[g[:, 0], g[:, 1], g[:, 2]] * magnitude

    def __call__(self, data_dict):
        if "coord" not in data_dict or random.random() > self.p:
            return data_dict
        coord = data_dict["coord"]
        for granularity, magnitude in self.distortion_params:
            coord = self._elastic_once(coord, granularity, magnitude)
        data_dict["coord"] = coord
        return data_dict


# get_instance_masks: 根据 instance/segment 选出要做实例级增强的实例 mask。
def get_instance_masks(data_dict, segment_ignore_index=-1, p=0.5):
    if "instance" not in data_dict or "segment" not in data_dict:
        return []
    instance = data_dict["instance"]
    segment = data_dict["segment"]
    valid_mask = segment != segment_ignore_index
    instance_ids = np.unique(instance[valid_mask])
    instance_ids = instance_ids[instance_ids >= 0]
    if len(instance_ids) == 0:
        return []
    chosen = instance_ids[np.random.rand(len(instance_ids)) < p]
    return [instance == inst_id for inst_id in chosen]


# InstanceParser: 重新整理实例 id，并生成每个点的实例中心与实例 bbox 信息。
class InstanceParser:
    def __init__(self, segment_ignore_index=(-1, 0, 1), instance_ignore_index=-1):
        self.segment_ignore_index = tuple(segment_ignore_index) if isinstance(segment_ignore_index, (list, tuple)) else (segment_ignore_index,)
        self.instance_ignore_index = instance_ignore_index

    def __call__(self, data_dict):
        if "coord" not in data_dict or "segment" not in data_dict or "instance" not in data_dict:
            return data_dict
        coord = data_dict["coord"]
        segment = data_dict["segment"]
        instance = data_dict["instance"].copy()
        mask = ~np.isin(segment, self.segment_ignore_index)
        instance[~mask] = self.instance_ignore_index
        unique, inverse = np.unique(instance[mask], return_inverse=True)
        instance_num = len(unique)
        instance[mask] = inverse

        centroid = np.ones((coord.shape[0], 3), dtype=coord.dtype) * self.instance_ignore_index
        bbox = np.ones((instance_num, 8), dtype=coord.dtype) * self.instance_ignore_index
        vacancy = [index for index in self.segment_ignore_index if index >= 0]

        for instance_id in range(instance_num):
            mask_ = instance == instance_id
            coord_ = coord[mask_]
            if coord_.size == 0:
                continue
            bbox_min = coord_.min(0)
            bbox_max = coord_.max(0)
            bbox_centroid = coord_.mean(0)
            bbox_center = (bbox_max + bbox_min) / 2
            bbox_size = bbox_max - bbox_min
            bbox_theta = np.zeros(1, dtype=coord.dtype)
            bbox_class = np.array([segment[mask_][0]], dtype=coord.dtype)
            if vacancy:
                bbox_class -= np.greater(bbox_class, vacancy).sum()
            centroid[mask_] = bbox_centroid
            bbox[instance_id] = np.concatenate([bbox_center, bbox_size, bbox_theta, bbox_class])

        data_dict["instance"] = instance
        data_dict["instance_centroid"] = centroid
        data_dict["bbox"] = bbox
        return data_dict


# InstanceRotate: 对随机选中的实例绕指定轴旋转，不改变其它实例位置。
class InstanceRotate:
    def __init__(self, angle=(-1, 1), axis="z", p=0.5, segment_ignore_index=-1):
        self.angle = angle
        self.axis = axis
        self.p = p
        self.segment_ignore_index = segment_ignore_index

    def _rot_matrix(self, angle, dtype):
        c = np.cos(angle)
        s = np.sin(angle)
        if self.axis == "x":
            mat = [[1, 0, 0], [0, c, -s], [0, s, c]]
        elif self.axis == "y":
            mat = [[c, 0, s], [0, 1, 0], [-s, 0, c]]
        elif self.axis == "z":
            mat = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
        else:
            raise ValueError(f"Unsupported axis: {self.axis}")
        return np.asarray(mat, dtype=dtype)

    def __call__(self, data_dict):
        if "coord" not in data_dict:
            return data_dict
        for inst_mask in get_instance_masks(data_dict, self.segment_ignore_index, self.p):
            coords = data_dict["coord"][inst_mask]
            if len(coords) == 0:
                continue
            angle = np.random.uniform(self.angle[0], self.angle[1]) * np.pi
            rot = self._rot_matrix(angle, data_dict["coord"].dtype)
            center = coords.mean(axis=0)
            data_dict["coord"][inst_mask] = np.dot(coords - center, rot.T) + center
            if "normal" in data_dict:
                data_dict["normal"][inst_mask] = np.dot(data_dict["normal"][inst_mask], rot.T)
        return data_dict


# InstanceShift: 对随机选中的实例做独立平移。
class InstanceShift:
    def __init__(self, shift_range=(0, 0, 0), p=0.5, segment_ignore_index=-1):
        self.shift_range = shift_range
        self.p = p
        self.segment_ignore_index = segment_ignore_index

    def __call__(self, data_dict):
        if "coord" not in data_dict:
            return data_dict
        shift_range = np.asarray(self.shift_range, dtype=data_dict["coord"].dtype)
        for inst_mask in get_instance_masks(data_dict, self.segment_ignore_index, self.p):
            shift = np.random.uniform(-shift_range, shift_range).astype(data_dict["coord"].dtype)
            data_dict["coord"][inst_mask] += shift
        return data_dict


# InstanceFlip: 围绕实例自身中心随机翻转 x/y 方向。
class InstanceFlip:
    def __init__(self, flip_prob=0.5, p=0.5, segment_ignore_index=-1):
        self.flip_prob = flip_prob
        self.p = p
        self.segment_ignore_index = segment_ignore_index

    def __call__(self, data_dict):
        if "coord" not in data_dict:
            return data_dict
        for inst_mask in get_instance_masks(data_dict, self.segment_ignore_index, self.p):
            coords = data_dict["coord"][inst_mask]
            if len(coords) == 0:
                continue
            center = coords.mean(axis=0)
            centered = coords - center
            if np.random.rand() < self.flip_prob:
                centered[:, 0] = -centered[:, 0]
                if "normal" in data_dict:
                    data_dict["normal"][inst_mask, 0] = -data_dict["normal"][inst_mask, 0]
            if np.random.rand() < self.flip_prob:
                centered[:, 1] = -centered[:, 1]
                if "normal" in data_dict:
                    data_dict["normal"][inst_mask, 1] = -data_dict["normal"][inst_mask, 1]
            data_dict["coord"][inst_mask] = centered + center
        return data_dict


# InstanceScale: 对随机选中的实例围绕自身中心缩放。
class InstanceScale:
    def __init__(self, scale=(0.95, 1.05), p=0.5, segment_ignore_index=-1):
        self.scale = scale
        self.p = p
        self.segment_ignore_index = segment_ignore_index

    def __call__(self, data_dict):
        if "coord" not in data_dict:
            return data_dict
        for inst_mask in get_instance_masks(data_dict, self.segment_ignore_index, self.p):
            coords = data_dict["coord"][inst_mask]
            if len(coords) == 0:
                continue
            center = coords.mean(axis=0)
            scale = np.random.uniform(self.scale[0], self.scale[1])
            data_dict["coord"][inst_mask] = (coords - center) * scale + center
        return data_dict


# InstanceCrop: 在实例 bbox 内随机保留一个子区域，区域外点标成 ignore。
class InstanceCrop:
    def __init__(self, crop_ratio=(0.3, 0.8), p=0.5, segment_ignore_index=-1, instance_ignore_index=-1):
        self.crop_ratio = crop_ratio
        self.p = p
        self.segment_ignore_index = segment_ignore_index
        self.instance_ignore_index = instance_ignore_index

    def __call__(self, data_dict):
        if "coord" not in data_dict or "segment" not in data_dict:
            return data_dict
        for inst_mask in get_instance_masks(data_dict, self.segment_ignore_index, self.p):
            indices = np.where(inst_mask)[0]
            if indices.size == 0:
                continue
            coords = data_dict["coord"][indices]
            bbox_min = coords.min(axis=0)
            bbox_max = coords.max(axis=0)
            bbox_size = bbox_max - bbox_min
            if np.all(bbox_size == 0):
                continue
            crop_ratio = np.random.uniform(self.crop_ratio[0], self.crop_ratio[1], 3).astype(data_dict["coord"].dtype)
            crop_size = bbox_size * crop_ratio
            start = bbox_min + np.random.rand(3).astype(data_dict["coord"].dtype) * np.maximum(bbox_size - crop_size, 0)
            end = start + crop_size
            inside = np.all((coords >= start) & (coords <= end), axis=1)
            outside_indices = indices[~inside]
            if outside_indices.size == 0:
                continue
            data_dict["segment"][outside_indices] = self.segment_ignore_index
            if "instance" in data_dict:
                data_dict["instance"][outside_indices] = self.instance_ignore_index
        return data_dict


# InstanceDropOut: 随机把实例内部一部分点标成 ignore，模拟实例局部缺失。
class InstanceDropOut:
    def __init__(self, drop_ratio=0.6, p=0.5, segment_ignore_index=-1, instance_ignore_index=-1):
        self.drop_ratio = drop_ratio
        self.p = p
        self.segment_ignore_index = segment_ignore_index
        self.instance_ignore_index = instance_ignore_index

    def __call__(self, data_dict):
        if "segment" not in data_dict:
            return data_dict
        for inst_mask in get_instance_masks(data_dict, self.segment_ignore_index, self.p):
            indices = np.where(inst_mask)[0]
            if indices.size == 0:
                continue
            drop_count = int(len(indices) * self.drop_ratio)
            if drop_count <= 0:
                continue
            drop_indices = np.random.choice(indices, drop_count, replace=False)
            data_dict["segment"][drop_indices] = self.segment_ignore_index
            if "instance" in data_dict:
                data_dict["instance"][drop_indices] = self.instance_ignore_index
        return data_dict


# InstanceColorDropout: 随机把选中实例的颜色置为固定值，降低颜色依赖。
class InstanceColorDropout:
    def __init__(self, drop_value=0, p=0.5, segment_ignore_index=-1):
        self.drop_value = drop_value
        self.p = p
        self.segment_ignore_index = segment_ignore_index

    def __call__(self, data_dict):
        if "color" not in data_dict:
            return data_dict
        for inst_mask in get_instance_masks(data_dict, self.segment_ignore_index, self.p):
            data_dict["color"][inst_mask] = self.drop_value
        return data_dict


# SwapInstances: 成对交换实例中心位置，保持每个实例内部结构不变。
class SwapInstances:
    def __init__(self, p=0.5, segment_ignore_index=-1):
        self.p = p
        self.segment_ignore_index = segment_ignore_index

    def __call__(self, data_dict):
        if "coord" not in data_dict:
            return data_dict
        inst_masks = get_instance_masks(data_dict, self.segment_ignore_index, 1.0)
        if len(inst_masks) < 2:
            return data_dict
        np.random.shuffle(inst_masks)
        for pair_idx in range(len(inst_masks) // 2):
            if np.random.rand() >= self.p:
                continue
            inst_mask1 = inst_masks[2 * pair_idx]
            inst_mask2 = inst_masks[2 * pair_idx + 1]
            coords1 = data_dict["coord"][inst_mask1].copy()
            coords2 = data_dict["coord"][inst_mask2].copy()
            if len(coords1) == 0 or len(coords2) == 0:
                continue
            offset = coords2.mean(axis=0) - coords1.mean(axis=0)
            data_dict["coord"][inst_mask1] = coords1 + offset
            data_dict["coord"][inst_mask2] = coords2 - offset
        return data_dict


# InstanceCutMix: 从 HDF5 实例库中采样实例并拼接进当前场景。
class InstanceCutMix:
    def __init__(self, db_path, num_instances=10, classes=(0, 1, 2, 3, 4, 5, 6, 7)):
        self.db_path = db_path
        self.num_instances = num_instances
        self.classes = classes
        self.h5f = None
        self.counts = {}

    def _open(self):
        if self.h5f is not None:
            return
        import h5py
        self.h5f = h5py.File(self.db_path, "r")
        for cls in self.classes:
            self.counts[cls] = self.h5f[f"class_{cls}"].attrs["count"]

    def __call__(self, data_dict):
        if "coord" not in data_dict or "segment" not in data_dict or "instance" not in data_dict:
            return data_dict
        self._open()
        new_ins_id = int(data_dict["instance"].max()) + 1 if len(data_dict["instance"]) > 0 else 0
        coord_dtype = data_dict["coord"].dtype
        segment_dtype = data_dict["segment"].dtype
        instance_dtype = data_dict["instance"].dtype

        for _ in range(self.num_instances):
            cls = np.random.choice(self.classes)
            idx = np.random.randint(0, self.counts[cls])
            data = self.h5f[f"class_{cls}"][str(idx)][...]
            inst_coord = data[:, :3].astype(coord_dtype, copy=True)

            dyaw = np.random.uniform(-np.pi, np.pi)
            c, s = np.cos(dyaw), np.sin(dyaw)
            rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=coord_dtype)
            inst_coord = inst_coord @ rot.T

            scale = np.random.uniform(0.9, 1.1)
            inst_centroid = inst_coord.mean(axis=0)
            inst_coord = (inst_coord - inst_centroid) * scale + inst_centroid
            inst_coord[:, 0:2] += inst_centroid[0:2] * (np.random.uniform(0.5, 2.0) - 1)

            inst_instance = np.full(len(inst_coord), new_ins_id, dtype=instance_dtype)
            inst_segment = np.full(len(inst_coord), cls, dtype=segment_dtype)
            new_ins_id += 1

            data_dict["coord"] = np.vstack([data_dict["coord"], inst_coord])
            data_dict["segment"] = np.hstack([data_dict["segment"], inst_segment])
            data_dict["instance"] = np.hstack([data_dict["instance"], inst_instance])

            if "strength" in data_dict and data.shape[1] >= 4:
                inst_strength = data[:, 3:4].astype(data_dict["strength"].dtype, copy=True)
                data_dict["strength"] = np.vstack([data_dict["strength"], inst_strength])
            if "color" in data_dict:
                inst_color = np.zeros((len(inst_coord), data_dict["color"].shape[1]), dtype=data_dict["color"].dtype)
                data_dict["color"] = np.vstack([data_dict["color"], inst_color])
            if "normal" in data_dict:
                inst_normal = np.zeros((len(inst_coord), 3), dtype=data_dict["normal"].dtype)
                data_dict["normal"] = np.vstack([data_dict["normal"], inst_normal])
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
        RandomChoice,
        RandomShuffle,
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
        InstanceParser,
        InstanceRotate,
        InstanceShift,
        InstanceFlip,
        InstanceScale,
        InstanceCrop,
        InstanceDropOut,
        InstanceColorDropout,
        SwapInstances,
        InstanceCutMix,
    ]
}


__all__ = list(TRANSFORMS.keys()) + ["TRANSFORMS", "build_transform", "index_operator"]
