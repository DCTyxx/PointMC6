import torch
import torch.nn as nn
import torch.nn.functional as F

class AutoMaxNormalizer(nn.Module):
    def __init__(self, default_max=0.25):
        super().__init__()
        # 它不是参数(Parameter)，不会被梯度更新，但会随模型保存(save/load)
        self.observed_max = torch.tensor(float(default_max), requires_grad=False)

    def forward(self, curv, method="log"):
        # 获取分母 (为了数值稳定，加个极小值 eps)
        # 注意：在 Epoch 0 期间，这个 denom 会随着见到的数据越来越多而单调递增
        # 在 Epoch 1 之后，它就定死了
        denom = self.observed_max
        # 先截断 (这一步很关键，防止 Epoch 1 之后遇到比记录值更大的离群点)
        curv_clamped = torch.clamp(curv, min=0.0, max=denom)

        if method == "log":
            log_scale = torch.log1p(denom)
            return torch.log1p(curv_clamped) / log_scale
        
        elif method == "linear":
            return curv_clamped / denom
        
        return curv_clamped


class HyperbolicCurvatureBlock(nn.Module):
    """
    将欧氏 embedding [B, L, C] + 曲率 [B, L]
    映射为双曲空间庞加莱球上的表示 [B, L, D]。

    步骤：
      1) 切空间投影：v = W h   （在 T_0 D 上，线性空间）
      2) 曲率归一化 + 步长系数 s = 1 + α * κ^γ
      3) 曲率调节切向量：ṽ = s * v
      4) exp-map: z = tanh(||ṽ||) * ṽ / ||ṽ||
    """

    def __init__(
        self,
        c_in: int, # 输入的曲率维度
        c_tangent: int = None,  # 切空间维度，默认为 c_in
        alpha: float = 0.5, # 步长调节系数
        gamma: float = 1.0, # 步长调节指数
        use_layernorm: bool = True, # 是否在切空间上使用 LayerNorm
        eps: float = 1e-6, # 避免除 0
    ):
        super().__init__()
        self.c_in = c_in
        self.c_tangent = c_in if c_tangent is None else c_tangent
        self.alpha = alpha
        self.gamma = gamma
        self.eps = eps

        # W: 欧氏 embedding → 切空间向量
        self.proj = nn.Linear(c_in, self.c_tangent, bias=True) # 线性投影

        # 可选：在切空间上做一个 LayerNorm 增强稳定性
        self.use_layernorm = use_layernorm
        if use_layernorm:
            self.ln = nn.LayerNorm(self.c_tangent)

    def forward(self, feat: torch.Tensor, curv: torch.Tensor, mask: torch.Tensor = None):
        """
        feat: [B, L, C]  backbone 输出 embedding
        curv: [B, L]     每个 token 的曲率
        mask: [B, L]     可选，1 表示有效点，0 表示 padding（用于曲率归一化）

        返回：
          z        : [B, L, C_tangent] 庞加莱球上的 hyperbolic embedding
          v_tilde  : [B, L, C_tangent] 曲率调节后的切空间向量（可选使用）
        """
        B, L, C = feat.shape
        assert C == self.c_in, "feat 最后一维必须等于 c_in"

        # 1) 欧氏特征 → 切空间向量 v
        v = self.proj(feat)          # [B, L, C_tangent]
        if self.use_layernorm:
            v = self.ln(v)

        # 2) 曲率归一化（batch 内做 mean/std）
        # 如果有 mask，则只对有效位置统计
        if mask is not None:
            m = mask.float()
            curv_valid = curv[m > 0.5]
        else:
            curv_valid = curv

        if curv_valid.numel() > 0:
            q50 = curv_valid.quantile(0.5)
            q95 = curv_valid.quantile(0.95)
        else:
            q50 = curv.median()
            q95 = curv.quantile(0.95)

        # 避免除 0
        scale = (q95 - q50).clamp(min=self.eps)

        # 只关心高于中位数的部分
        k_centered = (curv - q50) / scale   # 大致 [0, +长尾]
        k_pos = torch.clamp(k_centered, min=0.0, max=1.0)  # 截断到 [0,1]



        # 3) 曲率 → 步长系数 s
        #    s = 1 + alpha * (k_norm^gamma)
        #    你也可以改为只放大高曲率: s = 1 + alpha * F.relu(k_norm)**gamma
        s = 1.0 + self.alpha * (k_pos ** self.gamma)
        s = torch.clamp(s, min=1.0, max=5.0)  # 不再缩小低曲率，只放大高曲率
        s_expanded = s.unsqueeze(-1)
        v_tilde = s_expanded * v

        # 让 s 稍微稳一点，防止过大或过小
        s = torch.clamp(s, min=0.1, max=5.0)

        # [B, L] → [B, L, 1]，用于广播
        s_expanded = s.unsqueeze(-1)

        # 4) 曲率调节切向量：ṽ = s * v
        v_tilde = s_expanded * v       # [B, L, C_tangent] 

        # 5) exp-map：从切空间 → 庞加莱球
        #    z = tanh(||ṽ||) * ṽ / ||ṽ||
        norm = torch.linalg.norm(v_tilde, dim=-1, keepdim=True)  # [B, L, 1]
        # 避免 0 除
        norm_safe = norm + self.eps

        # 半径 = tanh(||ṽ||)
        radius = torch.tanh(norm_safe)   # [B, L, 1]

        # 单位方向
        direction = v_tilde / norm_safe  # [B, L, C_tangent]

        # 庞加莱球上的点
        z = radius * direction           # [B, L, C_tangent]

        return z, v_tilde
    

class HyperbolicCurvatureBlockV3(nn.Module):
    """
    Hyperbolic Curvature Block (Version 3)
    --------------------------------------
    用于：在 backbone 与 task head 之间，将欧氏特征映射到庞加莱球中，
    并根据点的曲率沿测地线做径向外推。

    输入:
        feat: [B, L, C]  欧氏特征 (backbone 输出)
        curv: [B, L]     每个 token 的曲率

    输出:
        z_curv: [B, L, C]  曲率调节后的双曲特征（仍然是一个张量，可以直接给 head 用）
    """

    def __init__(
        self,
        in_channels: int,
        c: float = 1.0,      # |K|, 双曲曲率 -c
        alpha: float = 1.0,  # 步长放大系数
        gamma: float = 1.0,  # 对长尾的敏感度
        eps: float = 1e-6,
        normalize_curv: str = "batch_max",  # "batch_max" / "global_max" / "none"
    ):
        super().__init__()
        assert c > 0, "Hyperbolic curvature |K| = c must be positive"
        self.c = c
        self.alpha = alpha
        self.gamma = gamma
        self.eps = eps
        self.normalize_curv = normalize_curv
        self.in_channels = in_channels  # 在第一次前向时确定

        # 点云曲率修正器
        self.curv_refiner = LocalCurvatureRefiner(
            in_channels=self.in_channels,
            hidden_dim=32
        )

        # 在logmap输出后，残差相加前
        self.norm = nn.LayerNorm(in_channels)

    # ------- 基本的双曲工具函数（Poincaré Ball, curvature = -c） -------

    def _expmap0(self, v: torch.Tensor) -> torch.Tensor:
        """
        exp_0^c(v) = tanh( sqrt(c) * ||v|| ) / (sqrt(c) * ||v||) * v
        v: [..., C]
        """
        c = self.c
        v_norm = torch.norm(v, dim=-1, keepdim=True).clamp_min(self.eps)
        sqrt_c = c ** 0.5
        factor = torch.tanh(sqrt_c * v_norm) / (sqrt_c * v_norm)
        return factor * v

    def _logmap0(self, x: torch.Tensor) -> torch.Tensor:
        """
        log_0^c(x) = artanh( sqrt(c) * ||x|| ) / (sqrt(c) * ||x||) * x
        x: [..., C], ||x|| < 1/sqrt(c)
        """
        c = self.c
        x_norm = torch.norm(x, dim=-1, keepdim=True).clamp_min(self.eps)
        sqrt_c = c ** 0.5
        # clamp 半径，避免数值靠近边界
        max_norm = (1.0 - self.eps) / sqrt_c
        x_scaled = x * (max_norm / x_norm).clamp(max=1.0)
        x_norm = torch.norm(x_scaled, dim=-1, keepdim=True).clamp_min(self.eps)

        factor = torch.atanh(sqrt_c * x_norm) / (sqrt_c * x_norm)
        return factor * x_scaled

    def _mobius_scalar_mul(self, s: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """
        Möbius scalar multiplication: s ⊗ x = exp_0( s * log_0(x) )
        s: [..., 1]
        x: [..., C]
        """
        v = self._logmap0(x)          # [..., C]
        v_scaled = s * v              # 这里 s 是标量，广播到通道
        return self._expmap0(v_scaled)

    # ------- 曲率归一化函数 -------

    def _normalize_curv(self, curv: torch.Tensor) -> torch.Tensor:
        """
        curv: [B, L]
        返回: 同形状的归一化曲率 \tilde{kappa} ∈ [0, 1]（或原值）
        """
        if self.normalize_curv == "none":
            return curv

        if self.normalize_curv == "batch_max":
            # 每个 batch 独立归一化到 [0, 1]
            max_val, _ = curv.view(curv.size(0), -1).max(dim=1, keepdim=True)  # [B,1]
            max_val = max_val.clamp_min(self.eps)
            curv_norm = curv / max_val  # [B,L] / [B,1] -> [B,L]
            return curv_norm.clamp_min(0.0)

        if self.normalize_curv == "global_max":
            max_val = curv.max().clamp_min(self.eps)
            curv_norm = curv / max_val
            return curv_norm.clamp_min(0.0)

        raise ValueError(f"Unknown normalize_curv mode: {self.normalize_curv}")

    # ------- 前向 -------

    def forward(self, feat: torch.Tensor, curv: torch.Tensor) -> torch.Tensor:
        """
        feat: [B, L, C]
        curv: [B, L]
        """
        B, L, C = feat.shape
        assert curv.shape == (B, L)

        # 1) 先把欧氏特征当作 0 点切平面向量，映射到庞加莱球
        #    z0: [B, L, C] in Poincaré ball
        z0 = self._expmap0(feat) 

        # 2) 曲率归一化 & 步长系数 s = 1 + alpha * kappa_norm^gamma
        curv_norm = self._normalize_curv(curv)          # [B, L]
        # 曲率修正系数
        # curv_factor = self.curv_refiner(feat, curv)     # [B, L]
        # s = 1.0 + curv_factor * torch.pow(curv_norm, self.gamma)   # [B, L]
        s = 1.0 + self.alpha * torch.pow(curv_norm, self.gamma)   # [B, L]

        # 3) 在庞加莱球中做 Möbius 标量乘法: s ⊗ z0
        #    为了广播，把 s 变成 [B,L,1]
        s_ = s.unsqueeze(-1)                             # [B, L, 1]
        z_curv = self._mobius_scalar_mul(s_, z0)        # [B, L, C]

        # === 新增步骤 4: 映射回切空间 (Log Map) ===
        # 这一步将双曲坐标这一“非线性坐标”线性化，使其适合 Linear 层
        output_euclidean = self._logmap0(z_curv)

        # 强制归一化，防止模长爆炸
        output_euclidean = self.norm(output_euclidean)

        return output_euclidean



class SemanticCurvatureGate(nn.Module):
    """
    语义-几何融合门控 (Semantic-Geometric Gating)
    ---------------------------------------------
    输入: 
        feat: [B, L, C] 语义特征
        curv: [B, L]    物理曲率
    输出: 
        gate: [B, L, 1] 推斥系数
    """
    def __init__(self, in_channels, hidden_dim=32, max_scale=5.0, init_bias=-1.0):
        super().__init__()
        
        self.max_scale = max_scale
        
        # 输入维度变成了 C + 1
        self.mlp = nn.Sequential(
            # Layer 1: 融合语义和几何
            nn.Linear(in_channels + 1, hidden_dim), 
            nn.BatchNorm1d(hidden_dim), 
            nn.ReLU(),
            
            # Layer 2: 压缩并输出系数
            nn.Linear(hidden_dim, 1)
        )
        
        # 初始化 bias
        nn.init.constant_(self.mlp[-1].bias, init_bias)

    def forward(self, feat, curv):
        """
        feat: [B, L, C]
        curv: [B, L] 或 [B, L, 1]
        """
        B, L, C = feat.shape
        
        # 1. 准备曲率数据
        if curv.dim() == 2:
            curv = curv.unsqueeze(-1) # [B, L, 1]
            
        # 2. 特征拼接 (Concatenation)
        # 将几何信息(1维)拼接到语义信息(C维)后面
        # input: [B, L, C+1]
        cat_input = torch.cat([feat, curv], dim=-1)
        
        # 3. 调整形状以适应 Linear / BN
        # view: [B*L, C+1]
        x = cat_input.view(-1, C + 1)
        
        # 4. 通过 MLP
        x = self.mlp(x)
        
        # 5. 输出缩放
        gate = torch.sigmoid(x) * self.max_scale
        
        return gate.view(B, L, 1)
    


# class LocalCurvatureRefiner(nn.Module):
#     """
#     局部可学习曲率修整器 (Local Learnable Curvature Refiner)
#     -------------------------------------------------------
#     功能:
#     融合 [语义特征] 与 [物理曲率]，输出一个智能的曲率修正系数。
    
#     输入:
#         feat: [B, L, C]  Backbone 输出的特征
#         curv: [B, L]     原始物理曲率
        
#     输出:
#         refined_factor: [B, L, 1] 修正系数 (通常 >0)
        
#     机制:
#         New_Curvature_Effect = Raw_Curvature * Refiner(feat, Raw_Curvature)
#     """
#     def __init__(self, in_channels, hidden_dim=32, max_scale=5.0):
#         super().__init__()
        
#         self.max_scale = max_scale
        
#         # 输入维度 = 特征维度(C) + 曲率维度(1)
#         input_dim = in_channels + 1
        
#         # 轻量级 Point-wise MLP
#         self.net = nn.Sequential(
#             # Layer 1: 融合特征与几何
#             nn.Linear(input_dim, hidden_dim),
#             nn.BatchNorm1d(hidden_dim),  # 稳定分布
#             nn.ReLU(),
            
#             # Layer 2: 压缩特征
#             nn.Linear(hidden_dim, hidden_dim // 2),
#             nn.ReLU(),
            
#             # Layer 3: 输出修正系数
#             nn.Linear(hidden_dim // 2, 1)
#         )
        
#         # === 关键初始化 ===
#         # 我们希望初始输出 (Refined Factor) 接近 1.0
#         # 假设最后激活是 Sigmoid * max_scale
#         # 若 max_scale=5.0, 则 Sigmoid 输出需为 0.2
#         # logit = ln(0.2 / (1-0.2)) = ln(0.25) ≈ -1.38
#         # 将最后一层 bias 初始化为 -1.38，weight 初始化为极小值
#         nn.init.constant_(self.net[-1].bias, -1.38)
#         nn.init.normal_(self.net[-1].weight, std=0.001)

#     def forward(self, feat, curv):
#         """
#         前向传播
#         """
#         B, L, C = feat.shape
        
#         # 1. 维度对齐
#         if curv.dim() == 2:
#             curv = curv.unsqueeze(-1) # [B, L, 1]
            
#         # 2. 拼接语义和几何信息
#         # [B, L, C+1]
#         cat_input = torch.cat([feat, curv], dim=-1)
        
#         # 3. 展平以通过 Linear 层
#         # [B*L, C+1]
#         x = cat_input.view(-1, C + 1)
        
#         # 4. 计算 Logits
#         logits = self.net(x)
        
#         # 5. 激活与缩放
#         # Sigmoid 输出 (0, 1) -> 乘以 max_scale -> (0, 5.0)
#         # 初始值约为 1.0
#         refine_factor = torch.sigmoid(logits) * self.max_scale
        
#         # 6. 恢复形状 [B, L]
#         return refine_factor.view(B, L)



class HyperbolicResidualBlock(nn.Module):
    """
    基于曲率调节的残差块 (Curvature-Modulated Residual Block)
    ----------------------------------------------
    输入:
        in_channels: 输入特征通道数
        out_channels: 输出特征通道数
        embed_hidden_channels: 曲率嵌入隐藏层通道数
        embed_out_channels: 曲率嵌入输出通道数
        bn_momentum: 批归一化动量
        is_head: 是否为网络头部 (影响投影方式)
        use_cp: 是否使用梯度检查点 (节省内存)
    """
    def __init__(self,
                 in_channels: int,
                 is_head: bool = False,
                 use_cp: bool = False,
                 c: float = 1.0,
                 alpha: float = 1.0,
                 gamma: float = 1.0,
                 **kwargs
                 ):
        super().__init__()
        self.in_channels = in_channels
        self.is_head = is_head
        self.use_cp = use_cp
        self.alpha = alpha
        self.gamma = gamma
        self.c = c

        self.ce = HyperbolicCurvatureBlockV3(
            in_channels=in_channels,
            c=self.c,          # |K|，一般 1 就够了
            alpha=self.alpha,      # 控制曲率外推强度
            gamma=self.gamma,      # 控制对长尾的敏感度
            normalize_curv="batch_max",  # 按 batch 最大值归一化
        )


        # === 新增：残差投影层 ===
        # 用于对齐双曲特征和欧氏特征的语义空间
        self.fusion_mlp = nn.Sequential(
            nn.Linear(in_channels*2, in_channels, bias=False),
            nn.BatchNorm1d(in_channels),
            nn.GELU(),
            nn.Linear(in_channels, in_channels, bias=False),
            nn.BatchNorm1d(in_channels),
            nn.GELU(),
            nn.Linear(in_channels, in_channels, bias=False),
        )


    def forward(self, x, curv):

        # 1. 保存原始特征 (Identity)
        identity = x

        # 2. 计算推斥结果 
        z_curv = self.ce(x, curv)  # [B, L, C]
        
        # 3. 执行加法 (Element-wise Add)
        combined = torch.cat([identity, z_curv], dim=-1)
        
        # 4. 通过残差投影层
        # fusion_mlp 包含 Linear + BatchNorm1d 等模块，BatchNorm1d 期望通道维在 dim=1。
        # 这里的 `combined` 形状为 [B, L, 2*C]（batch, tokens, channels），
        # 需要先展平为二维 [B*L, 2*C] 再送入 fusion_mlp，最后恢复形状为 [B, L, C]
        B, L, _ = combined.shape
        combined = self.fusion_mlp(combined.view(B * L, -1)).view(B, L, -1)

        return combined



# ---------------------------
# 1. 点云曲率修正器（可学习权重）
# ---------------------------

class LocalCurvatureRefiner(nn.Module):
    """
    使用局部特征 feat 和归一化曲率 curv_norm，学习一个 [0, +∞) 的放大因子 g_i，
    用于调节高曲率点的径向步长。
    输入:
        feat:      [B, L, C]
        curv_norm: [B, L]   (已归一化到 [0,1])
    输出:
        factor:    [B, L]   (≥0, 通过 softplus 保证非负)
    """

    def __init__(self, in_channels: int, hidden_dim: int = 32):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_channels + 1, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1)
        )
        self.act = nn.Softplus()  # 输出非负，避免 s 出现反向缩小过多或变负

    def forward(self, feat: torch.Tensor, curv_norm: torch.Tensor) -> torch.Tensor:
        B, L, C = feat.shape
        curv_input = curv_norm.unsqueeze(-1)              # [B,L,1]
        x = torch.cat([feat, curv_input], dim=-1)         # [B,L,C+1]
        out = self.mlp(x).squeeze(-1)                     # [B,L]
        factor = self.act(out)                            # [B,L], >= 0
        return factor


class MobiusLinear(nn.Module): 
    """ Hyperbolic Möbius Linear Layer: y = exp_0^c ( W · log_0^c(x) + b ) 其中 x, y 都在 Poincaré 球上（双曲空间）， W, b 在切空间（欧氏空间）中学习。 """ 
    def __init__(self, in_features: int, out_features: int, c: float = 1.0, bias: bool = True, eps: float = 1e-6): 
        super().__init__() 
        self.in_features = in_features 
        self.out_features = out_features 
        self.c = c 
        self.eps = eps 
        self.weight = nn.Parameter(torch.Tensor(out_features, in_features)) 
        nn.init.xavier_uniform_(self.weight) 
        if bias: 
            self.bias = nn.Parameter(torch.zeros(out_features)) 
        else: 
            self.bias = None 
            
    def forward(self, x: torch.Tensor) -> torch.Tensor: 
        """ x: [B, L, C_in] in Poincaré ball return: [B, L, C_out] in Poincaré ball """ 
        c, eps = self.c, self.eps 
        sqrt_c = c ** 0.5 
        # ---- log-map to tangent space at 0 ---- 
        x_norm = torch.norm(x, dim=-1, keepdim=True).clamp_min(eps) # [B,L,1] 
        # 半径上限，防止数值靠近边界 
        max_norm = (1.0 - eps) / sqrt_c 
        x_scaled = x * (max_norm / x_norm).clamp(max=1.0) 
        x_scaled_norm = torch.norm(x_scaled, dim=-1, keepdim=True).clamp_min(eps) 
        factor = torch.atanh(sqrt_c * x_scaled_norm) / (sqrt_c * x_scaled_norm) 
        v = factor * x_scaled # [B,L,C_in] 
        # ---- Euclidean linear transform in tangent space ---- 
        vW = torch.matmul(v, self.weight.t()) # [B,L,C_out] 
        if self.bias is not None: 
            vW = vW + self.bias 
        # ---- exp-map back to hyperbolic space ---- 
        vW_norm = torch.norm(vW, dim=-1, keepdim=True).clamp_min(eps) 
        factor2 = torch.tanh(sqrt_c * vW_norm) / (sqrt_c * vW_norm) 
        y = factor2 * vW # [B,L,C_out] 
    
        return y


# ---------------------------
# 3. HyperbolicCurvatureBlockV4
# ---------------------------

class HyperbolicCurvatureBlockV4(nn.Module):
    """
    Hyperbolic Curvature Block (Version 4)
    --------------------------------------
    结构:
        feat (Euclidean)
          → expmap0
          → MöbiusLinear (可学习双曲变换)
          → MöbiusActivation (在切空间激活后再映射回)
          → MöbiusScaling (curvature-aware geodesic scaling)
          → logmap0
          → LayerNorm
        输出仍为欧氏特征，可直接接入后续 task head。

    输入:
        feat: [B, L, C]  (backbone 输出的欧氏特征)
        curv: [B, L]     (原始点云几何曲率)

    输出:
        out:  [B, L, C]  (强化了长尾曲率结构的欧氏特征)
    """

    def __init__(
        self,
        in_channels: int,
        c: float = 1.0,      # |K|, 双曲曲率 -c
        alpha: float = 1.0,  # 步长放大系数
        gamma: float = 1.0,  # 对长尾的敏感度
        eps: float = 1e-6,
        normalize_method: str = "batch_max",  # "batch_max" / "global_max" / "none" / "linear" / "log"
        use_curv_refiner: bool = True,
        act: str = "gelu",
        global_max_curv: float = 0.33,  # 用于 AutoMaxNormalizer
    ):
        super().__init__()
        assert c > 0, "Hyperbolic curvature |K| = c must be positive"
        self.c = c
        self.alpha = alpha
        self.gamma = gamma
        self.eps = eps
        self.normalize_method = normalize_method
        self.in_channels = in_channels
        self.use_curv_refiner = use_curv_refiner
        self.global_max_curv = global_max_curv
        self.curv_normalizer = AutoMaxNormalizer(default_max=self.global_max_curv)

        # 双曲线性层（在 Poincaré 球中学习）
        self.hyp_linear = MobiusLinear(
            in_features=in_channels,
            out_features=in_channels,
            c=c,
            bias=True,
            eps=eps
        )

        # 点云曲率修正器（只调节 s 的幅度，不改变曲率本身）
        if use_curv_refiner:
            self.curv_refiner = LocalCurvatureRefiner(
                in_channels=in_channels,
                hidden_dim=32
            )
        else:
            self.curv_refiner = None

        # Log-map 输出后进行 LayerNorm
        self.norm = nn.LayerNorm(in_channels)

        # 激活函数选择
        if act == "gelu":
            self.act_fn = F.gelu
        elif act == "relu":
            self.act_fn = F.relu
        elif act == "silu":
            self.act_fn = F.silu
        else:
            raise ValueError(f"Unknown activation: {act}")

    # ------- 基本的双曲工具函数（Poincaré Ball, curvature = -c） -------

    def _expmap0(self, v: torch.Tensor) -> torch.Tensor:
        """
        exp_0^c(v) = tanh( sqrt(c) * ||v|| ) / (sqrt(c) * ||v||) * v
        v: [..., C]
        """
        c, eps = self.c, self.eps
        sqrt_c = c ** 0.5
        v_norm = torch.norm(v, dim=-1, keepdim=True).clamp_min(eps)
        factor = torch.tanh(sqrt_c * v_norm) / (sqrt_c * v_norm)
        return factor * v

    def _logmap0(self, x: torch.Tensor) -> torch.Tensor:
        """
        log_0^c(x) = artanh( sqrt(c) * ||x|| ) / (sqrt(c) * ||x||) * x
        x: [..., C], ||x|| < 1/sqrt(c)
        """
        c, eps = self.c, self.eps
        sqrt_c = c ** 0.5

        x_norm = torch.norm(x, dim=-1, keepdim=True).clamp_min(eps)
        max_norm = (1.0 - eps) / sqrt_c
        x_scaled = x * (max_norm / x_norm).clamp(max=1.0)
        x_scaled_norm = torch.norm(x_scaled, dim=-1, keepdim=True).clamp_min(eps)

        factor = torch.atanh(sqrt_c * x_scaled_norm) / (sqrt_c * x_scaled_norm)
        return factor * x_scaled

    def _mobius_scalar_mul(self, s: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """
        Möbius scalar multiplication: s ⊗ x = exp_0( s * log_0(x) )
        s: [..., 1]
        x: [..., C]
        """
        v = self._logmap0(x)          # [..., C]
        v_scaled = s * v              # 这里 s 是标量，广播到通道
        return self._expmap0(v_scaled)

    # ------- Möbius Activation：在切空间做激活，再映回双曲空间 -------

    def _mobius_activation(self, x: torch.Tensor) -> torch.Tensor:
        """
        Hyperbolic activation:
            σ_⊗(x) = exp_0( σ( log_0(x) ) )
        """
        v = self._logmap0(x)              # [..., C]
        v_act = self.act_fn(v)            # [..., C]  在切空间做激活
        return self._expmap0(v_act)       # 映回双曲空间

    # ------- 曲率归一化函数 -------

    def _normalize_curv(self, curv: torch.Tensor) -> torch.Tensor:
        """
        curv: [B, L]
        返回: 同形状的归一化曲率 \tilde{kappa} ∈ [0, 1]（或原值）
        """
        eps = self.eps

        if self.normalize_method == "none":
            return curv

        if self.normalize_method == "batch_max":
            # 每个 batch 独立归一化到 [0, 1]
            max_val, _ = curv.view(curv.size(0), -1).max(dim=1, keepdim=True)  # [B,1]
            max_val = max_val.clamp_min(eps)
            curv_norm = curv / max_val  # [B,L] / [B,1] -> [B,L]
            return curv_norm.clamp_min(0.0)

        if self.normalize_method == "global_max":
            max_val = curv.max().clamp_min(eps)
            curv_norm = curv / max_val
            return curv_norm.clamp_min(0.0)
        
        if self.normalize_method == "log" or self.normalize_method == "linear":
            # 使用自动最大值归一化器
            return self.curv_normalizer(curv, method=self.normalize_method)

        raise ValueError(f"Unknown normalize_curv mode: {self.normalize_method}")

# ======================================================================
    #  核心替换: 闭式测地线重缩放 (Native Geodesic Rescaling)
    # ======================================================================
    
    def _mobius_rescale_closed_form(self, x: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        """
        [New Implementation]
        直接在流形上利用测地距离公式进行缩放，无需投影到切空间。
        公式: 
            dist_new = s * dist_old
            ||y|| = tanh( dist_new ) / sqrt(c)
        """
        c, eps = self.c, self.eps
        sqrt_c = c ** 0.5
        
        # 1. 计算当前的欧氏模长 ||x||
        x_norm = x.norm(dim=-1, keepdim=True).clamp_min(eps)
        
        # 2. 安全截断: 确保点在球内 (||x|| < 1/sqrt(c))
        # 这是闭式解数值稳定的关键
        max_norm_val = (1.0 - eps) / sqrt_c
        x_safe = x * (max_norm_val / x_norm).clamp(max=1.0)
        x_safe_norm = x_safe.norm(dim=-1, keepdim=True).clamp_min(eps)

        # 3. 获取双曲半径 (Geodesic Distance)
        # dist = artanh( sqrt(c) * ||x|| )
        dist_old = torch.atanh(sqrt_c * x_safe_norm)
        
        # 4. 应用曲率缩放系数 s
        # s 的形状通常是 [B, L], 需要 unsqueeze 对齐 [B, L, 1]
        if s.dim() == x.dim() - 1:
            s = s.unsqueeze(-1)
        dist_new = s * dist_old
        
        # 5. 映射回新的欧氏模长
        # ||x_new|| = tanh( dist_new ) / sqrt(c)
        # tanh 将值域严格限制在 (-1, 1)，天然防止越界
        new_norm_euclid = torch.tanh(dist_new) / sqrt_c
        
        # 6. 重组向量: 保持方向不变，更新模长
        # x_out = (x / ||x||) * ||x_new||
        x_out = (x_safe / x_safe_norm) * new_norm_euclid
        
        return x_out

    # ------- 前向传播 -------

    def forward(self, feat: torch.Tensor, curv: torch.Tensor) -> torch.Tensor:
        """
        feat: [B, L, C]  欧氏特征
        curv: [B, L]     原始点云曲率
        return:
            out: [B, L, C]  曲率调节后的欧氏特征
        """
        B, L, C = feat.shape
        assert curv.shape == (B, L)

        # 1) 欧氏 → 双曲空间 (切空间视为 T_0，exp-map)
        z0 = self._expmap0(feat)                  # [B,L,C]

        # 2) 在双曲空间内部做 Möbius Linear + 激活
        z1 = self.hyp_linear(z0)                  # [B,L,C]
        z1 = self._mobius_activation(z1)          # [B,L,C]

        # 3) 曲率归一化 & 步长系数 s = 1 + α * (g * κ_norm^γ)
        curv_norm = self._normalize_curv(curv)    # [B,L]

        if self.use_curv_refiner and (self.curv_refiner is not None):
            curv_factor = self.curv_refiner(feat, curv_norm)          # [B,L]  ≥0
        else:
            # 不使用 refiner 时，相当于 g=1
            curv_factor = torch.ones_like(curv_norm)

        # s_i = 1 + α * g_i * κ_i^γ
        s = 1.0 + self.alpha * curv_factor * torch.pow(curv_norm, self.gamma)  # [B,L]                             # [B,L,1]

        # 4) Hierarchy Adjustment: 闭式测地线重缩放 (关键修改点)
        # 替代了原来的 _mobius_scalar_mul (Log->Mul->Exp)
        z2 = self._mobius_rescale_closed_form(z1, s)                       # [B,L,C]

        # 5) 映射回切空间 (欧氏空间) 并做 LayerNorm
        h = self._logmap0(z2)                                   # [B,L,C]
        out = self.norm(h)                                      # [B,L,C]

        return out, curv_factor



class BasicHyperbolicCurvatureBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        c: float = 1.0,      # |K|, 双曲曲率 -c
        alpha: float = 1.0,  # 步长放大系数
        gamma: float = 1.0,  # 对长尾的敏感度
        eps: float = 1e-6,
        normalize_method: str = "batch_max",  # "batch_max" / "global_max" / "none" / "linear" / "log"
        use_curv_refiner: bool = True,
        act: str = "gelu",
        global_max_curv: float = 0.33,
    ):
        super().__init__()
        assert c > 0, "Hyperbolic curvature |K| = c must be positive"
        self.c = c
        self.alpha = alpha
        self.gamma = gamma
        self.eps = eps
        self.normalize_method = normalize_method
        self.in_channels = in_channels
        self.use_curv_refiner = use_curv_refiner

        # 曲率修正
        self.curv_refiner = LocalCurvatureRefiner(
            in_channels=in_channels,
            hidden_dim=32
        )

    def _normalize_curv(self, curv: torch.Tensor) -> torch.Tensor:
        """
        curv: [B, L]
        返回: 同形状的归一化曲率 \tilde{kappa} ∈ [0, 1]（或原值）
        """
        eps = self.eps

        if self.normalize_method == "none":
            return curv

        if self.normalize_method == "batch_max":
            # 每个 batch 独立归一化到 [0, 1]
            max_val, _ = curv.view(curv.size(0), -1).max(dim=1, keepdim=True)  # [B,1]
            max_val = max_val.clamp_min(eps)
            curv_norm = curv / max_val  # [B,L] / [B,1] -> [B,L]
            return curv_norm.clamp_min(0.0)

        if self.normalize_method == "global_max":
            max_val = curv.max().clamp_min(eps)
            curv_norm = curv / max_val
            return curv_norm.clamp_min(0.0)

        raise ValueError(f"Unknown normalize_curv mode: {self.normalize_method}")

    def forward(self, feat: torch.Tensor, curv: torch.Tensor) -> torch.Tensor:
        B, L, C = feat.shape
        assert curv.shape == (B, L)

        curv_norm = self._normalize_curv(curv)    # [B,L]
        curv_factor = self.curv_refiner(feat, curv_norm)
        s = 1.0 + self.alpha * curv_factor * torch.pow(curv_norm, self.gamma)  # [B,L]  

        feat = s.unsqueeze(-1) * feat
        
        return feat

    


# ------------------------------------------------------------------------------
# 主模块: 双曲曲率增强块 (V5 Closed-Form + Drift)
# ------------------------------------------------------------------------------
class HyperbolicCurvatureBlockV5(nn.Module):
    def __init__(
        self,
        in_channels: int,
        c: float = 1.0,
        alpha: float = 1.0,
        gamma: float = 1.0,
        eps: float = 1e-5,
        normalize_method="batch_max",
        use_curv_refiner=True,
        act: str = "gelu",
        global_max_curv: float = 0.25,
        g_max: float = 5.0,
        s_max: float = 10.0,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.alpha = alpha
        self.gamma = gamma
        self.eps = eps
        self.normalize_method = normalize_method
        self.use_curv_refiner = use_curv_refiner
        self.global_max_curv = global_max_curv
        self.g_max = g_max
        self.s_max = s_max
        
        # 1. 固定的流形曲率 c
        self.c_param = c

        # 2. 基础双曲变换 (Möbius Linear)
        self.hyp_linear = MobiusLinear(
            in_features=in_channels,
            out_features=in_channels,
            c=c,
            bias=True,
            eps=eps
        )
        
        # 3. 曲率修整器 (MLP)
        self.curv_refiner = LocalCurvatureRefiner(in_channels, hidden_dim=32) if use_curv_refiner else None

        # 4. 【核心不坍缩组件】可学习的漂移引导向量 (Drift Vector)
        # 动态漂移预测器
        self.drift_predictor = nn.Sequential(
            nn.Linear(in_channels, in_channels, bias=False),
            nn.ReLU(),
            nn.Linear(in_channels, in_channels, bias=False),
        )
        # 【关键】使用极小随机初始化，代替纯 0
        nn.init.normal_(self.drift_predictor[0].weight, mean=0.0, std=1e-6)
        nn.init.normal_(self.drift_predictor[2].weight, mean=0.0, std=1e-6)
        
        # 漂移的基础尺度 (限制最大漂移半径)
        self.drift_base_scale = 0.1 # 可以稍微大一点，反正后面有曲率 s_val 控制

        # 5. 输出归一化 (LayerNorm)
        self.norm = nn.LayerNorm(in_channels)


        # === 新增优化: 预计算 Log 归一化的分母 ===
        self.curv_normalizer = AutoMaxNormalizer(default_max=self.global_max_curv)

        # 激活函数选择
        if act == "gelu":
            self.act_fn = F.gelu
        elif act == "relu":
            self.act_fn = F.relu
        elif act == "silu":
            self.act_fn = F.silu
        else:
            raise ValueError(f"Unknown activation: {act}")

    # ==========================================================================
    #  核心数学工具：闭式解 (Closed-Form Solutions)
    # ==========================================================================

    def _expmap0(self, v, c):
        """ 切空间 -> 庞加莱球 """
        v_norm = v.norm(dim=-1, keepdim=True).clamp_min(self.eps)
        sqrt_c = c ** 0.5
        scale = torch.tanh(sqrt_c * v_norm) / (sqrt_c * v_norm)
        return scale * v

    def _logmap0(self, y, c):
        """ 庞加莱球 -> 切空间 """
        y_norm = y.norm(dim=-1, keepdim=True).clamp_min(self.eps)
        sqrt_c = c ** 0.5
        # 严格截断防止 atanh 溢出
        max_r = (1.0 - self.eps) / sqrt_c
        y_scaled = y * (max_r / y_norm).clamp(max=1.0)
        y_scaled_norm = y_scaled.norm(dim=-1, keepdim=True).clamp_min(self.eps)
        
        scale = torch.atanh(sqrt_c * y_scaled_norm) / (sqrt_c * y_scaled_norm)
        return scale * y_scaled

    def _mobius_add(self, x, y, c):
        """
        Möbius Addition (Closed-form): x ⊕_c y
        用于非线性平移和漂移
        """
        x2 = x.pow(2).sum(dim=-1, keepdim=True)
        y2 = y.pow(2).sum(dim=-1, keepdim=True)
        xy = (x * y).sum(dim=-1, keepdim=True)
        
        coef_x = 1 + 2 * c * xy + c * y2
        coef_y = 1 - c * x2
        
        num = coef_x * x + coef_y * y
        denom = 1 + 2 * c * xy + c**2 * x2 * y2
        
        return num / denom.clamp_min(self.eps)

    def _mobius_scalar_mul(self, s, x, c):
        """
        Möbius Scalar Multiplication (Closed-form): s ⊗_c x
        用于根据曲率大小，调整点在双曲空间中的深度(半径)
        公式: (1/sqrt(c)) * tanh( s * atanh(sqrt(c)*||x||) ) * (x/||x||)
        """
        x_norm = x.norm(dim=-1, keepdim=True).clamp_min(self.eps)
        sqrt_c = c ** 0.5
        
        # 1. 计算当前双曲半径 dist
        # 注意: 输入 x 必须在球内
        max_r = (1.0 - self.eps) / sqrt_c
        x_safe = x * (max_r / x_norm).clamp(max=1.0)
        x_safe_norm = x_safe.norm(dim=-1, keepdim=True).clamp_min(self.eps)
        
        dist = torch.atanh(sqrt_c * x_safe_norm)
        
        # 2. 标量缩放距离
        new_dist = s * dist
        
        # 3. 映射回欧氏模长 (new_norm)
        new_norm_euclid = torch.tanh(new_dist) / sqrt_c
        
        # 4. 重构向量 (方向不变，模长改变)
        return x_safe * (new_norm_euclid / x_safe_norm)
    
    def _mobius_activation(self, x: torch.Tensor) -> torch.Tensor:
        """
        Hyperbolic activation:
            σ_⊗(x) = exp_0( σ( log_0(x) ) )
        """
        v = self._logmap0(x, self.c_param) # [..., C]
        v_act = self.act_fn(v)            # [..., C]  在切空间做激活
        return self._expmap0(v_act, self.c_param)       # 映回双曲空间
    
    def _project(self, x: torch.Tensor, c: float) -> torch.Tensor:
        """
        Project to the epsilon-contracted Poincaré ball: ||x|| <= (1-eps)/sqrt(c).
        Also sanitizes NaN/Inf to keep training alive.
        """
        sqrt_c = c ** 0.5
        max_r = (1.0 - self.eps) / sqrt_c

        x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        x_norm = x.norm(dim=-1, keepdim=True).clamp_min(self.eps)
        return x * (max_r / x_norm).clamp(max=1.0)


    def _cap_radius(self, x: torch.Tensor, c: float, cap_ratio: float = 0.5) -> torch.Tensor:
        """
        Additional safety cap on Euclidean norm inside the ball.
        cap_ratio in (0,1): cap at cap_ratio * (1-eps)/sqrt(c).
        Useful to prevent delta from pushing points too close to the boundary.
        """
        assert 0.0 < cap_ratio < 1.0
        sqrt_c = c ** 0.5
        max_r = (1.0 - self.eps) / sqrt_c
        cap_r = cap_ratio * max_r

        x = self._project(x, c)  # ensure inside contracted ball first
        x_norm = x.norm(dim=-1, keepdim=True).clamp_min(self.eps)
        return x * (cap_r / x_norm).clamp(max=1.0)

    def _normalize_curv(self, curv: torch.Tensor) -> torch.Tensor:
        """
        curv: [B, L]
        返回: 同形状的归一化曲率 \tilde{kappa} ∈ [0, 1]（或原值）
        """
        eps = self.eps

        if self.normalize_method == "none":
            return curv

        if self.normalize_method == "batch_max":
            # 每个 batch 独立归一化到 [0, 1]
            max_val, _ = curv.view(curv.size(0), -1).max(dim=1, keepdim=True)  # [B,1]
            max_val = max_val.clamp_min(eps)
            curv_norm = curv / max_val  # [B,L] / [B,1] -> [B,L]
            return curv_norm.clamp_min(0.0)

        if self.normalize_method == "global_max":
            max_val = curv.max().clamp_min(eps)
            curv_norm = curv / max_val
            return curv_norm.clamp_min(0.0)
        
        if self.normalize_method == "log" or self.normalize_method == "linear":
            # 使用自动最大值归一化器
            return self.curv_normalizer(curv, method=self.normalize_method)

        raise ValueError(f"Unknown normalize_curv mode: {self.normalize_method}")

    # ==========================================================================
    #  前向传播逻辑
    # ==========================================================================

    def forward(self, feat: torch.Tensor, curv: torch.Tensor) -> torch.Tensor:

        # 固定流行曲率
        curr_c = self.c_param
        
        # 1. 欧氏 -> 双曲 (ExpMap) 变换到双曲空间
        z0 = self._expmap0(feat, curr_c)
        z0 = self._project(z0, curr_c)                         # 可选

        z1 = self.hyp_linear(z0)
        z1 = self._project(z1, curr_c)

        z1 = self._mobius_activation(z1)
        z1 = self._project(z1, curr_c)

        curv_norm = self._normalize_curv(curv)

        refine_factor = self.curv_refiner(feat, curv_norm) if ... else 1
        refine_factor = torch.clamp(refine_factor, max=self.g_max)  # 或 sigmoid 门控

        s_raw = self.alpha * refine_factor * (curv_norm ** self.gamma)
        s_val = self.s_max * torch.tanh(s_raw / self.s_max)              # 平滑上界
        s_val = s_val.unsqueeze(-1)

        v_raw = self.drift_predictor(feat)
        v_dir = v_raw / v_raw.norm(dim=-1, keepdim=True).clamp_min(1e-8)

        v_tangent = v_dir * self.drift_base_scale
        d_i = self._expmap0(v_tangent, curr_c)
        d_i = self._project(d_i, curr_c)

        delta = self._mobius_scalar_mul(s_val, d_i, curr_c)
        delta = self._project(delta, curr_c)
        # 再限制 delta 半径（可选但很稳）
        delta = self._cap_radius(delta, curr_c, cap_ratio=0.5)

        z2 = self._mobius_add(self._project(z1, curr_c), self._project(delta, curr_c), curr_c)
        z2 = self._project(z2, curr_c)                         # 必做

        h = self._logmap0(z2, curr_c)                          # 建议 fp32
        out = self.norm(h)
        return out


class CurvGate(nn.Module):
    """g_theta([f_i, kappa_hat]) -> (0, 1) gate"""
    def __init__(self, in_channels: int, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_channels + 1, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1)
        )

    def forward(self, feat: torch.Tensor, k_hat: torch.Tensor) -> torch.Tensor:
        # feat: [B,L,C], k_hat: [B,L]
        x = torch.cat([feat, k_hat.unsqueeze(-1)], dim=-1)   # [B,L,C+1]
        g = self.net(x).squeeze(-1)                          # [B,L]
        return torch.sigmoid(g)                              # (0,1)


class HyperbolicPolarAggregationV4(nn.Module):
    """
    Stable hyperbolic module with Euclidean output:
      Euclid feat -> hyperbolic polar embed (Lorentz) ->
      curvature-driven radial push (depth scaling) ->
      hyperbolic distance attention + Einstein midpoint ->
      Euclidean readout

    No Möbius add. No tangent-space linear transform.
    """
    def __init__(
        self,
        in_channels: int,
        c: float = 1.0,
        eps: float = 1e-6,
        # radius mapping
        beta: float = 1.0,          # for rho(t)=log(1+beta*t)/sqrt(c)
        r_max: float = 6.0,         # hyperbolic distance cap
        t_max: float = 12.0,        # cap for sqrt(c)*r to avoid cosh/sinh overflow
        # curvature scaling
        alpha: float = 1.0,
        gamma: float = 1.0,
        s_max: float = 4.0,         # cap scaling
        # attention temperature
        tau0: float = 1.0,
        tau_min: float = 0.05,
        tau_max: float = 5.0,
        tau_lambda: float = 1.0,    # tau_i = tau0/(1+lambda*k_hat)
        # gating
        use_gate: bool = True,
        gate_hidden: int = 64,
        # norm
        normalize_curv: str = "batch_max",  # "batch_max" / "global_max" / "none"
    ):
        super().__init__()
        assert c > 0
        self.in_channels = in_channels
        self.c = float(c)
        self.eps = float(eps)

        self.beta = float(beta)
        self.r_max = float(r_max)
        self.t_max = float(t_max)

        self.alpha = float(alpha)
        self.gamma = float(gamma)
        self.s_max = float(s_max)

        self.tau0 = float(tau0)
        self.tau_min = float(tau_min)
        self.tau_max = float(tau_max)
        self.tau_lambda = float(tau_lambda)

        self.use_gate = bool(use_gate)

        self.normalize_curv = normalize_curv
        
        self.gate = CurvGate(in_channels, hidden=gate_hidden) if use_gate else None

        # Euclidean readout: concat [x_space, m_space, k_hat] -> C
        self.readout = nn.Sequential(
            nn.Linear(in_channels * 2 + 1, in_channels),
            nn.GELU(),
            nn.Linear(in_channels, in_channels),
        )
        self.norm = nn.LayerNorm(in_channels)

    # ---------- Minkowski tools ----------
    def _minkowski_dot(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        # x,y: [..., d+1]
        # <x,y>_L = -x0*y0 + sum_{i>=1} xi*yi
        return -x[..., :1] * y[..., :1] + (x[..., 1:] * y[..., 1:]).sum(dim=-1, keepdim=True)

    def _minkowski_norm_factor(self, y: torch.Tensor) -> torch.Tensor:
        # return denom = sqrt(-c <y,y>_L) with clamp
        c = self.c
        yy = self._minkowski_dot(y, y)  # [...,1]
        val = (-c * yy).clamp_min(self.eps)  # must be positive
        return torch.sqrt(val)

    def _lorentz_normalize(self, y: torch.Tensor) -> torch.Tensor:
        # project y back to hyperboloid by Minkowski normalization
        denom = self._minkowski_norm_factor(y)  # [...,1]
        return y / denom

    # ---------- stable arcosh ----------
    def _arcosh(self, z: torch.Tensor) -> torch.Tensor:
        # arcosh(z) = log(z + sqrt(z^2-1)), for z>=1
        z = z.clamp_min(1.0 + self.eps)
        return torch.log(z + torch.sqrt((z * z - 1.0).clamp_min(self.eps)))

    # ---------- radius mapping & Lorentz polar embed ----------
    def _radius_from_feat(self, feat: torch.Tensor) -> torch.Tensor:
        # r = log(1 + beta*||f||)/sqrt(c)
        c = self.c
        f_norm = feat.norm(dim=-1)  # [B,L]
        r = torch.log1p(self.beta * f_norm) / (c ** 0.5)
        return r.clamp(min=0.0, max=self.r_max)

    def _unit_dir(self, feat: torch.Tensor) -> torch.Tensor:
        return feat / feat.norm(dim=-1, keepdim=True).clamp_min(self.eps)

    def _lorentz_from_ru(self, r: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        # x0 = cosh(sqrt(c)*r)/sqrt(c), x_sp = sinh(sqrt(c)*r)/sqrt(c) * u
        c = self.c
        sqrt_c = c ** 0.5
        t = (sqrt_c * r).clamp(min=0.0, max=self.t_max)  # safety cap
        x0 = torch.cosh(t) / sqrt_c                      # [B,L]
        xs = (torch.sinh(t) / sqrt_c).unsqueeze(-1) * u  # [B,L,C]
        return torch.cat([x0.unsqueeze(-1), xs], dim=-1)  # [B,L,C+1]

    # ---------- hyperbolic distance ----------
    def _dist(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        # d(x,y) = arcosh(-c <x,y>_L)/sqrt(c)
        c = self.c
        sqrt_c = c ** 0.5
        z = (-c * self._minkowski_dot(x, y)).squeeze(-1)  # [...]
        return self._arcosh(z) / sqrt_c                   # [...]

    # ---------- curvature normalization ----------
    def _normalize_curv(self, curv: torch.Tensor) -> torch.Tensor:
        """
        curv: [B, L]
        返回: 同形状的归一化曲率 \tilde{kappa} ∈ [0, 1]（或原值）
        """
        if self.normalize_curv == "none":
            return curv

        if self.normalize_curv == "batch_max":
            # 每个 batch 独立归一化到 [0, 1]
            max_val, _ = curv.view(curv.size(0), -1).max(dim=1, keepdim=True)  # [B,1]
            max_val = max_val.clamp_min(self.eps)
            curv_norm = curv / max_val  # [B,L] / [B,1] -> [B,L]
            return curv_norm.clamp_min(0.0)

        if self.normalize_curv == "global_max":
            max_val = curv.max().clamp_min(self.eps)
            curv_norm = curv / max_val
            return curv_norm.clamp_min(0.0)

        raise ValueError(f"Unknown normalize_curv mode: {self.normalize_curv}")

    # ---------- scaling gate with smooth cap ----------
    def _scale_from_curv(self, feat: torch.Tensor, k_hat: torch.Tensor) -> torch.Tensor:
        # s = 1 + alpha * gate * k^gamma, then smooth-cap to [1, s_max]
        if self.use_gate and self.gate is not None:

            g = self.gate(feat, k_hat)  # (0,1)
        else:
            g = torch.ones_like(k_hat)

        raw = self.alpha * g * torch.pow(k_hat, self.gamma)  # [B,L]
        # smooth cap: s = 1 + (s_max-1) * tanh(raw/(s_max-1))
        cap = max(self.s_max - 1.0, 1e-6)
        s = 1.0 + cap * torch.tanh(raw / cap)
        return s.clamp(min=1.0, max=self.s_max)

    def forward(self, feat: torch.Tensor, curv: torch.Tensor, neighbors: torch.Tensor) -> torch.Tensor:
        """
        feat:      [B, L, C]
        curv:      [B, L]
        neighbors: [B, L, K]  indices in [0, L-1]
        """
        B, L, C = feat.shape
        assert C == self.in_channels
        assert curv.shape == (B, L)

        # ---- Step1: polar embed ----
        k_hat = self._normalize_curv(curv)            # [B,L]
        u = self._unit_dir(feat)                      # [B,L,C]
        r = self._radius_from_feat(feat)              # [B,L]
        x = self._lorentz_from_ru(r, u)               # [B,L,C+1]

        # ---- Step2: curvature-driven radial push ----
        s = self._scale_from_curv(feat, k_hat)        # [B,L]
        r2 = (s * r).clamp(0.0, self.r_max)           # [B,L]
        x2 = self._lorentz_from_ru(r2, u)             # [B,L,C+1]

        # ---- Step3: neighbor gather ----
        # x2_nb: [B,L,K,C+1]
        idx = neighbors.unsqueeze(-1).expand(-1, -1, -1, C + 1)
        x2_nb = torch.gather(x2.unsqueeze(2).expand(-1, -1, idx.size(2), -1), dim=1, index=idx)

        # center expanded: [B,L,K,C+1]
        x2_ctr = x2.unsqueeze(2).expand_as(x2_nb)

        # ---- Step3: hyperbolic distance attention ----
        # dist: [B,L,K]
        dist = self._dist(x2_ctr.reshape(-1, C + 1), x2_nb.reshape(-1, C + 1)).view(B, L, -1)

        # tau_i = tau0/(1+lambda*k_hat), with clip
        tau = self.tau0 / (1.0 + self.tau_lambda * k_hat)     # [B,L]
        tau = tau.clamp(self.tau_min, self.tau_max).unsqueeze(-1)  # [B,L,1]

        logits = -dist / tau                                  # [B,L,K]
        w = F.softmax(logits, dim=-1)                          # [B,L,K]

        # ---- Step4: Einstein midpoint ----
        # gamma(x) = sqrt(c)*x0
        sqrt_c = self.c ** 0.5
        gamma_nb = (sqrt_c * x2_nb[..., :1]).clamp_min(1.0)    # [B,L,K,1]
        w_ = w.unsqueeze(-1)                                   # [B,L,K,1]

        y = (w_ * gamma_nb * x2_nb).sum(dim=2)                 # [B,L,C+1]
        m = self._lorentz_normalize(y)                         # [B,L,C+1]

        # ---- Step5: Euclidean readout ----
        x2_space = x2[..., 1:]                                 # [B,L,C]
        m_space = m[..., 1:]                                   # [B,L,C]
        h = torch.cat([x2_space, m_space, k_hat.unsqueeze(-1)], dim=-1)  # [B,L,2C+1]

        out = self.readout(h)                                  # [B,L,C]
        out = self.norm(out)
        return out