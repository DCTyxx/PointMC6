
import __init__

import torch
import matplotlib.pyplot as plt
from tqdm import tqdm
import argparse
from s3dis.configs import model_configs
from s3dis.dataset_origin import S3DIS, s3dis_collate_fn
from utils.config import EasyConfig
from torch.utils.data import DataLoader
from pytorch3d.ops import knn_points
import numpy as np
# ==========================================

from scipy.ndimage import gaussian_filter1d  # 用于平滑曲线，可选


# def plot_three_view_tail_analysis(
#     cur_all,
#     boundary_mask,
#     bins=256,
#     smooth_sigma=1.0,
#     tail_percentile=95,
# ):
#     """
#     三图组合：
#       左：Interior / Boundary 的 PDF（log-y）+ tail 高亮
#       中：Interior / Boundary 的 CCDF（log-y），直接看长尾
#       右：Boundary / Interior 的密度比值 ratio(x)，看谁在尾部主导

#     cur_all:       所有点曲率 (1D tensor or array)
#     boundary_mask: 是否为 boundary (1D bool tensor or array)
#     """

#     # -------- 数据准备 --------
#     cur_all = torch.as_tensor(cur_all, dtype=torch.float32).cpu().numpy()
#     boundary_mask = torch.as_tensor(boundary_mask, dtype=torch.bool).cpu().numpy()

#     cur_int = cur_all[~boundary_mask]
#     cur_bnd = cur_all[boundary_mask]

#     print("Total points    :", len(cur_all))
#     print("Interior points :", len(cur_int))
#     print("Boundary points :", len(cur_bnd))

#     # x 范围：去掉极端 outlier，避免尾部乱抖
#     max_val = float(np.percentile(cur_all, 99.9))
#     min_val = 0.0

#     bin_edges = np.linspace(min_val, max_val, bins + 1)
#     bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
#     bin_w = bin_edges[1] - bin_edges[0]

#     # -------- 1) PDF: 分别单独归一化的密度 --------
#     hist_int, _ = np.histogram(cur_int, bins=bin_edges, density=True)
#     hist_bnd, _ = np.histogram(cur_bnd, bins=bin_edges, density=True)

#     # 平滑一下更适合论文展示
#     if smooth_sigma > 0:
#         hist_int = gaussian_filter1d(hist_int, sigma=smooth_sigma)
#         hist_bnd = gaussian_filter1d(hist_bnd, sigma=smooth_sigma)

#     # Tail 阈值：用 Interior 的 95% 分位
#     # tail_th = float(np.percentile(cur_int, tail_percentile))
#     # print(f"Interior {tail_percentile}% quantile (tail start): {tail_th:.5f}")

#     # -------- 2) CDF / CCDF --------
#     # 注意：CDF 需要用“密度 * bin_width”做累积
#     cdf_int = np.cumsum(hist_int * bin_w)
#     cdf_bnd = np.cumsum(hist_bnd * bin_w)
#     # 数值上可能略偏离 1，这里 clip 一下避免 CCDF < 0
#     cdf_int = np.clip(cdf_int, 0.0, 1.0)
#     cdf_bnd = np.clip(cdf_bnd, 0.0, 1.0)

#     ccdf_int = 1.0 - cdf_int
#     ccdf_bnd = 1.0 - cdf_bnd

#     # -------- 3) ratio: p_bnd / p_int --------
#     eps = 1e-12
#     ratio = hist_bnd / (hist_int + eps)

#     # 为了避免在两者都非常接近 0 时 ratio 乱飙，可以对“极端尾部极小密度”做一个 mask
#     # 例如：只在 (hist_int + hist_bnd) 大于某个阈值时才展示 ratio
#     density_sum = hist_int + hist_bnd
#     valid = density_sum > 1e-6   # 这个阈值可以按需要调
#     # 对于无效区域，可以设为 NaN，这样不会画出来
#     ratio_plot = np.where(valid, ratio, np.nan)

#     # -------- 绘三联图 --------
#     fig, axes = plt.subplots(1, 3, figsize=(16, 4))

#     # === 左：PDF + tail 高亮 ===
#     ax = axes[0]
#     ax.plot(bin_centers, hist_int + eps, label="Interior", linewidth=2.0)
#     ax.plot(bin_centers, hist_bnd + eps, label="Boundary", linewidth=2.0)

#     # ax.axvspan(tail_th, max_val, color="grey", alpha=0.15,
#     #            label=f"Tail region (>{tail_percentile}%-quantile of Interior)")
#     # ax.axvline(tail_th, color="grey", linestyle="--", linewidth=1.5)

#     ax.set_yscale("log")
#     ax.set_xlabel("Curvature")
#     ax.set_ylabel("Density (log)")
#     ax.set_title("PDF: Interior vs Boundary")
#     ax.grid(True, linestyle="--", alpha=0.5)
#     ax.legend(fontsize=9)

#     # === 中：CCDF（1-CDF） ===
#     ax = axes[1]
#     ax.plot(bin_centers, ccdf_int + eps, label="Interior", linewidth=2.0)
#     ax.plot(bin_centers, ccdf_bnd + eps, label="Boundary", linewidth=2.0)

#     # ax.axvspan(tail_th, max_val, color="grey", alpha=0.15)
#     # ax.axvline(tail_th, color="grey", linestyle="--", linewidth=1.5)

#     ax.set_yscale("log")
#     ax.set_xlabel("Curvature")
#     ax.set_ylabel("CCDF = 1 - CDF (log)")
#     ax.set_title("CCDF: Tail Mass Comparison")
#     ax.grid(True, linestyle="--", alpha=0.5)
#     ax.legend(fontsize=9)

#     # === 右：ratio: p_bnd / p_int ===
#     ax = axes[2]
#     ax.plot(bin_centers, ratio_plot, linewidth=2.0)
#     ax.axhline(1.0, color="grey", linestyle="--", linewidth=1.0)

#     # ax.axvspan(tail_th, max_val, color="grey", alpha=0.15)
#     # ax.axvline(tail_th, color="grey", linestyle="--", linewidth=1.5)

#     ax.set_yscale("log")
#     ax.set_xlabel("Curvature")
#     ax.set_ylabel("Boundary / Interior")
#     ax.set_title("Density Ratio in Curvature Space")
#     ax.grid(True, linestyle="--", alpha=0.5)

#     plt.tight_layout()
#     plt.savefig("three_view_tail_analysis.png", dpi=300)
#     plt.close()


def plot_three_view_tail_analysis(
    cur_all,
    boundary_mask,
    bins=100,            # PDF和Ratio用的分桶数
    smooth_sigma=2.0,    # 平滑力度，建议比1.0稍大一点，曲线更好看
    tail_percentile=95,  # 定义"尾部"的分位点
    save_path="tail_analysis.png"
):
    """
    ICML风格三联图分析：
      左：PDF (Log scale) - 展示整体分布差异
      中：CCDF (Log-Log, No Binning) - 黄金标准展示长尾特性
      右：Density Ratio - 量化边界点在尾部的统治力
    """

    # -------- 0. 全局字体设置 (Paper Mode) --------
    # ICML/CVPR 建议：图里的字要比正文大，因为图会被缩小
    plt.rcParams.update({
        'font.size': 25,          # 全局基础字号
        'axes.titlesize': 25,     # 标题字号 (加大)
        'axes.labelsize': 23,     # X/Y轴标签字号 (加大)
        'xtick.labelsize': 23,    # 刻度字号
        'ytick.labelsize': 23,
        'legend.fontsize': 20,    # 图例字号
        'axes.linewidth': 1.5,    # 坐标轴线变粗
        'lines.linewidth': 2.5,   # 曲线变粗
        'font.family': 'serif'    # 学术论文常用衬线体 (Times New Roman风格)
    })
    
    # -------- 1. 数据清洗与转换 --------
    # 兼容 Tensor 和 Numpy
    if hasattr(cur_all, 'cpu'): cur_all = cur_all.cpu().numpy()
    if hasattr(boundary_mask, 'cpu'): boundary_mask = boundary_mask.cpu().numpy()
    
    cur_all = np.array(cur_all, dtype=np.float32)
    boundary_mask = np.array(boundary_mask, dtype=bool)

    cur_int = cur_all[~boundary_mask]
    cur_bnd = cur_all[boundary_mask]

    print(f"[Info] Total: {len(cur_all)}, Interior: {len(cur_int)}, Boundary: {len(cur_bnd)}")

    # 确定 X 轴范围 (去掉极端的 0.1% 防止压缩主图)
    max_val = float(np.percentile(cur_all, 99.9))
    min_val = 0.0
    
    # 计算尾部阈值 (基于内部点的 95% 分位)
    # 逻辑：一旦超过这个值，对于内部点来说就是"稀有事件"了
    tail_th = float(np.percentile(cur_int, tail_percentile))

    # -------- 2. 准备 PDF 和 Ratio 数据 (基于分桶) --------
    #为了计算 Ratio，我们需要统一的 bins
    bin_edges = np.linspace(min_val, max_val, bins + 1)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    
    # 计算密度
    hist_int, _ = np.histogram(cur_int, bins=bin_edges, density=True)
    hist_bnd, _ = np.histogram(cur_bnd, bins=bin_edges, density=True)

    # 平滑处理 (让曲线适合发表)
    if smooth_sigma > 0:
        hist_int_sm = gaussian_filter1d(hist_int, sigma=smooth_sigma)
        hist_bnd_sm = gaussian_filter1d(hist_bnd, sigma=smooth_sigma)
    else:
        hist_int_sm, hist_bnd_sm = hist_int, hist_bnd

    # 计算 Ratio (Boundary / Interior)
    eps = 1e-10
    ratio = hist_bnd_sm / (hist_int_sm + eps)

    # Mask掉密度过小的区域，防止 Ratio 在空白处乱飘
    # 只有当两者密度之和大于一个小阈值时，Ratio 才有意义
    valid_mask = (hist_int_sm + hist_bnd_sm) > 1e-4
    ratio_plot = np.where(valid_mask, ratio, np.nan)

    # -------- 3. 准备 CCDF 数据 (基于排序，无损精度) --------
    # 辅助函数：计算 ECDF
    def get_ccdf_exact(data):
        data_sorted = np.sort(data)
        n = len(data_sorted)
        # y = 1 - CDF.  Ex: 第一个数大于它的比例是 1.0 (或者 close to 1)
        y = np.arange(n, 0, -1) / n
        return data_sorted, y

    x_int_ecdf, y_int_ccdf = get_ccdf_exact(cur_int)
    x_bnd_ecdf, y_bnd_ccdf = get_ccdf_exact(cur_bnd)

    # -------- 4. 绘图 --------
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    plt.subplots_adjust(wspace=0.25)
    
    # 通用绘图设置
    def setup_ax(ax, title, ylabel):
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_xlabel("Curvature", fontsize=12)
        ax.set_ylabel(ylabel, fontsize=12)
        ax.grid(True, which="both", ls="--", alpha=0.3)
        ax.set_xlim(min_val, max_val)
        # 绘制灰色尾部区域
        ax.axvspan(tail_th, max_val, color='grey', alpha=0.1, label='Tail Region')
        ax.axvline(x=tail_th, color='grey', linestyle='--', alpha=0.5)

    # === Plot 1: PDF ===
    ax = axes[0]
    ax.plot(bin_centers, hist_int_sm + eps, color='tab:blue', lw=2, label='Interior')
    ax.plot(bin_centers, hist_bnd_sm + eps, color='tab:orange', lw=2, label='Boundary')
    ax.set_yscale('log')
    setup_ax(ax, "PDF: Distribution Shape", "Density (log)")
    ax.legend(loc='upper right')

    # === Plot 2: CCDF (The Long Tail Story) ===
    ax = axes[1]
    # 使用无损数据绘图
    ax.plot(x_int_ecdf, y_int_ccdf, color='tab:blue', lw=2.5, label='Interior')
    ax.plot(x_bnd_ecdf, y_bnd_ccdf, color='tab:orange', lw=2.5, label='Boundary')
    ax.set_yscale('log')
    setup_ax(ax, "CCDF: Tail Mass Comparison", "P(X > x) (log)")
    # CCDF 这里的 Legend 可以放右上，因为曲线是往左下走的
    ax.legend(loc='upper right') 

    # === Plot 3: Density Ratio ===
    ax = axes[2]
    ax.plot(bin_centers, ratio_plot, color='teal', lw=2, label='Boundary / Interior')
    ax.axhline(1.0, color='red', linestyle='--', lw=1.5, label='Equal Probability')
    ax.set_yscale('log')
    setup_ax(ax, "Density Ratio (Discriminative Power)", "Ratio (log)")
    ax.legend(loc='upper right')

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
    print(f"Figure saved to {save_path}")


    

def plot_three_view_tail_analysis_huge_font(
    cur_all,
    boundary_mask,
    bins=100,
    smooth_sigma=2.0,
    tail_percentile=95,
    save_path="tail_analysis_huge.png"
):
    # -------- 0. 字体大小暴力配置 (在这里调节) --------
    FONT_CONFIG = {
        'title': 32,      # 标题字号 (PDF: Distribution Shape)
        'label': 32,      # 轴标签字号 (Curvature, Density) -> 你要放大的就是这个
        'tick': 26,       # 刻度数字号 (0.0, 0.1, 10^2)
        'legend': 22,     # 图例字号
        'linewidth': 3.0  # 线条粗细
    }
    
    # 全局字体设为衬线体 (更像论文)
    plt.rcParams['font.family'] = 'serif'

    # -------- 1. 数据准备 --------
    if hasattr(cur_all, 'cpu'): cur_all = cur_all.cpu().numpy()
    if hasattr(boundary_mask, 'cpu'): boundary_mask = boundary_mask.cpu().numpy()
    
    cur_all = np.array(cur_all, dtype=np.float32)
    boundary_mask = np.array(boundary_mask, dtype=bool)

    cur_int = cur_all[~boundary_mask]
    cur_bnd = cur_all[boundary_mask]
    
    # X轴范围
    max_val = float(np.percentile(cur_all, 99.9))
    min_val = 0.0
    
    # 尾部阈值
    tail_th = float(np.percentile(cur_int, tail_percentile))

    # -------- 2. 计算部分 (PDF & Ratio & ECDF) --------
    # A. PDF & Ratio
    bin_edges = np.linspace(min_val, max_val, bins + 1)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    
    hist_int, _ = np.histogram(cur_int, bins=bin_edges, density=True)
    hist_bnd, _ = np.histogram(cur_bnd, bins=bin_edges, density=True)

    if smooth_sigma > 0:
        hist_int_sm = gaussian_filter1d(hist_int, sigma=smooth_sigma)
        hist_bnd_sm = gaussian_filter1d(hist_bnd, sigma=smooth_sigma)
    else:
        hist_int_sm, hist_bnd_sm = hist_int, hist_bnd

    eps = 1e-10
    ratio = hist_bnd_sm / (hist_int_sm + eps)
    valid_mask = (hist_int_sm + hist_bnd_sm) > 1e-4
    ratio_plot = np.where(valid_mask, ratio, np.nan)

    # B. ECDF (无损长尾)
    def get_ccdf_exact(data):
        data_sorted = np.sort(data)
        n = len(data_sorted)
        y = np.arange(n, 0, -1) / n
        return data_sorted, y

    x_int_ecdf, y_int_ccdf = get_ccdf_exact(cur_int)
    x_bnd_ecdf, y_bnd_ccdf = get_ccdf_exact(cur_bnd)

    # -------- 3. 绘图 (应用暴力字体配置) --------
    fig, axes = plt.subplots(1, 3, figsize=(24, 7)) # 画布加大，容纳大字体
    plt.subplots_adjust(wspace=0.3, bottom=0.2)     # 底部留白给巨大的X轴标签
    
    # 通用设置函数：强制应用字体大小
    def apply_styles(ax, title, xlabel, ylabel):
        # 标题
        ax.set_title(title, fontsize=FONT_CONFIG['title'], fontweight='bold', pad=15)
        # X轴 Y轴 标签 (强制 fontsize)
        ax.set_xlabel(xlabel, fontsize=FONT_CONFIG['label'], fontweight='bold', labelpad=10)
        ax.set_ylabel(ylabel, fontsize=FONT_CONFIG['label'], fontweight='bold', labelpad=10)
        # 刻度数字 (强制 labelsize)
        ax.tick_params(axis='both', which='major', labelsize=FONT_CONFIG['tick'], width=2, length=6)
        ax.tick_params(axis='both', which='minor', width=1, length=3)
        # 边框加粗
        for spine in ax.spines.values():
            spine.set_linewidth(2)
        # 尾部区域
        ax.axvspan(tail_th, max_val, color='grey', alpha=0.15)
        ax.axvline(x=tail_th, color='grey', linestyle='--', alpha=0.8, linewidth=2)
        ax.grid(True, which="both", ls="--", alpha=0.3)
        ax.set_xlim(min_val, max_val)

    # === Plot 1: PDF ===
    ax = axes[0]
    ax.plot(bin_centers, hist_int_sm + eps, color='#1f77b4', lw=FONT_CONFIG['linewidth'], label='Interior')
    ax.plot(bin_centers, hist_bnd_sm + eps, color='#ff7f0e', lw=FONT_CONFIG['linewidth'], label='Boundary')
    ax.set_yscale('log')
    apply_styles(ax, "PDF", "Curvature", "Density (log)")
    # 图例字体单独设置
    ax.legend(loc='lower left', prop={'size': FONT_CONFIG['legend']}, frameon=True, framealpha=0.9)

    # === Plot 2: CCDF ===
    ax = axes[1]
    ax.plot(x_int_ecdf, y_int_ccdf, color='#1f77b4', lw=FONT_CONFIG['linewidth'], label='Interior')
    ax.plot(x_bnd_ecdf, y_bnd_ccdf, color='#ff7f0e', lw=FONT_CONFIG['linewidth'], label='Boundary')
    ax.set_yscale('log')
    # 图例里可以解释 Tail Region
    ax.plot([], [], color='grey', alpha=0.3, linewidth=10, label='Tail Region') 
    apply_styles(ax, "CCDF", "Curvature", "P(X > x)")
    ax.legend(loc='upper right', prop={'size': FONT_CONFIG['legend']}, frameon=True, framealpha=0.9)

    # === Plot 3: Ratio ===
    ax = axes[2]
    ax.plot(bin_centers, ratio_plot, color='#2ca02c', lw=FONT_CONFIG['linewidth'], label='Bnd / Int')
    ax.axhline(1.0, color='red', linestyle='--', lw=2)
    ax.set_yscale('log')
    apply_styles(ax, "Density Ratio", "Curvature", "Ratio (log)")
    ax.legend(loc='upper right', prop={'size': FONT_CONFIG['legend']}, frameon=True, framealpha=0.9)

    plt.tight_layout() # 自动调整布局防止文字被切掉
    plt.savefig(save_path, dpi=300, bbox_inches='tight') # bbox_inches='tight' 也是关键，防止保存时白边裁切错误
    plt.show()
    print(f"Figure saved to {save_path} with FORCEFUL large fonts.")




def plot_unweighted_tail_dominance(
    cur_all,
    boundary_mask,
    bins=256,
    tail_percentile=95,
    smooth_sigma=1.0
):
    cur_all = torch.as_tensor(cur_all, dtype=torch.float32).cpu().numpy()
    boundary_mask = torch.as_tensor(boundary_mask, dtype=torch.bool).cpu().numpy()

    cur_int = cur_all[~boundary_mask]
    cur_bnd = cur_all[boundary_mask]

    # ===== 两个 95% 分位 =====
    tail_int = float(np.percentile(cur_int, 95))
    tail_bnd = float(np.percentile(cur_bnd, 95))

    print("Interior 95% quantile:", tail_int)
    print("Boundary 95% quantile:", tail_bnd)

    # x轴范围（去除极端 outlier）
    max_val = float(np.percentile(cur_all, 99.9))
    mins, maxs = 0, max_val

    bin_edges = np.linspace(mins, maxs, bins + 1)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    bin_w = bin_edges[1] - bin_edges[0]

    # 未加权 histogram
    hist_int, _ = np.histogram(cur_int, bins=bin_edges, density=True)
    hist_bnd, _ = np.histogram(cur_bnd, bins=bin_edges, density=True)

    # 平滑
    if smooth_sigma > 0:
        hist_int = gaussian_filter1d(hist_int, sigma=smooth_sigma)
        hist_bnd = gaussian_filter1d(hist_bnd, sigma=smooth_sigma)

    # 绘图
    plt.figure(figsize=(9, 5))
    eps = 1e-12

    plt.plot(bin_centers, hist_int+eps, label="Interior", linewidth=2.0)
    plt.plot(bin_centers, hist_bnd+eps, label="Boundary", linewidth=2.0)

    # ===== Interior tail 区间 =====
    plt.axvspan(tail_int, max_val, color="grey", alpha=0.12,
                label="Interior 95%-tail")
    plt.axvline(tail_int, color="grey", linestyle="--", linewidth=1.5)

    # ===== Boundary tail 区间 =====
    plt.axvspan(tail_bnd, max_val, color="orange", alpha=0.15,
                label="Boundary 95%-tail")
    plt.axvline(tail_bnd, color="darkorange", linestyle="--", linewidth=1.7)

    plt.yscale("log")
    plt.xlabel("Curvature")
    plt.ylabel("Density (log scale)")
    plt.title("Interior vs Boundary Tail Regions (95% quantiles)")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig("unweighted_tail_dominance.png", dpi=300)
    plt.close()


def plot_unweighted_tail_dominance_large_font(
    cur_all,
    boundary_mask,
    bins=256,
    tail_percentile=95,
    smooth_sigma=1.0,
    save_path="unweighted_tail_dominance.png"
):
    # -------- 0. 字体配置 (在这里修改大小) --------
    FONT_CONFIG = {
        'title': 24,      # 标题字号
        'label': 22,      # X/Y轴标签字号
        'tick': 18,       # 刻度数字号
        'legend': 16,     # 图例字号
        'linewidth': 2.5  # 线条粗细
    }
    
    # 使用衬线体 (符合学术规范)
    plt.rcParams['font.family'] = 'serif'

    # -------- 1. 数据处理 --------
    if hasattr(cur_all, 'cpu'): cur_all = cur_all.cpu().numpy()
    if hasattr(boundary_mask, 'cpu'): boundary_mask = boundary_mask.cpu().numpy()
    
    cur_all = np.array(cur_all, dtype=np.float32)
    boundary_mask = np.array(boundary_mask, dtype=bool)

    cur_int = cur_all[~boundary_mask]
    cur_bnd = cur_all[boundary_mask]

    # 计算两个 95% 分位
    tail_int = float(np.percentile(cur_int, 95))
    tail_bnd = float(np.percentile(cur_bnd, 95))

    print(f"Interior 95% quantile: {tail_int:.4f}")
    print(f"Boundary 95% quantile: {tail_bnd:.4f}")

    # x轴范围
    max_val = float(np.percentile(cur_all, 99.9))
    mins, maxs = 0, max_val

    bin_edges = np.linspace(mins, maxs, bins + 1)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

    # 直方图计算
    hist_int, _ = np.histogram(cur_int, bins=bin_edges, density=True)
    hist_bnd, _ = np.histogram(cur_bnd, bins=bin_edges, density=True)

    # 平滑
    if smooth_sigma > 0:
        hist_int = gaussian_filter1d(hist_int, sigma=smooth_sigma)
        hist_bnd = gaussian_filter1d(hist_bnd, sigma=smooth_sigma)

    # -------- 2. 绘图 (应用大字体) --------
    # 稍微加大画布，给大字体留出空间
    plt.figure(figsize=(10, 8))
    
    eps = 1e-12
    # 绘制曲线
    plt.plot(bin_centers, hist_int + eps, label="Interior", 
             color='#1f77b4', linewidth=FONT_CONFIG['linewidth'])
    plt.plot(bin_centers, hist_bnd + eps, label="Boundary", 
             color='#ff7f0e', linewidth=FONT_CONFIG['linewidth'])

    # ===== Interior tail 区间 (灰色) =====
    # 建议：为了防止遮挡，alpha值设低一点，或者加 hatch (斜线阴影)
    plt.axvspan(tail_int, max_val, color="grey", alpha=0.1,
                label="Interior Tail (95%)")
    plt.axvline(tail_int, color="grey", linestyle="--", linewidth=2)

    # ===== Boundary tail 区间 (橙色) =====
    plt.axvspan(tail_bnd, max_val, color="orange", alpha=0.1,
                label="Boundary Tail (95%)")
    plt.axvline(tail_bnd, color="#ff7f0e", linestyle="--", linewidth=2)

    # -------- 3. 样式调整 --------
    plt.yscale("log")
    
    # 应用字体配置
    plt.title("Interior vs Boundary Tail Regions", fontsize=FONT_CONFIG['title'], pad=15)
    plt.xlabel("Curvature", fontsize=FONT_CONFIG['label'])
    plt.ylabel("Density (log scale)", fontsize=FONT_CONFIG['label'])
    
    # 刻度字体调整 (通过 gca 获取当前 axes)
    ax = plt.gca()
    ax.tick_params(axis='both', which='major', labelsize=FONT_CONFIG['tick'], width=2, length=6)
    ax.tick_params(axis='both', which='minor', width=1, length=3)
    
    # 加粗边框
    for spine in ax.spines.values():
        spine.set_linewidth(2)

    plt.grid(True, linestyle="--", alpha=0.4)
    
    # 图例字体
    plt.legend(fontsize=FONT_CONFIG['legend'], loc='upper right', frameon=True, framealpha=0.9)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.show()
    plt.close()



def plot_curvature_mixture_weighted(
    cur_all,
    boundary_all,
    bins=256,
    tail_percentile=95,
    smooth_sigma=1.0,
    title="Curvature Mixture Distribution (Weighted by Class Proportion)"
):
    # ---- 数据整理 ----
    cur_all = torch.as_tensor(cur_all, dtype=torch.float32).cpu().numpy()
    boundary_all = torch.as_tensor(boundary_all, dtype=torch.bool).cpu().numpy()

    cur_int = cur_all[~boundary_all]
    cur_bnd = cur_all[boundary_all]

    N_all = len(cur_all)
    N_int = len(cur_int)
    N_bnd = len(cur_bnd)

    w_int = N_int / N_all
    w_bnd = N_bnd / N_all

    print("==== Dataset Summary ====")
    print(f"Total   : {N_all}")
    print(f"Interior: {N_int} ({100*w_int:.2f}%)")
    print(f"Boundary: {N_bnd} ({100*w_bnd:.2f}%)")

    # 统一 x 轴范围（可适当裁掉极端 outlier）
    max_val = float(np.percentile(cur_all, 99.9))
    min_val = 0.0

    bin_edges = np.linspace(min_val, max_val, bins + 1)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    bin_width = bin_edges[1] - bin_edges[0]

    # ---- 1) 统计每个 bin 的 count（不归一化）----
    hist_int_counts, _ = np.histogram(cur_int, bins=bin_edges, density=False)
    hist_bnd_counts, _ = np.histogram(cur_bnd, bins=bin_edges, density=False)

    # ---- 2) 直接按“真实比例”转换成密度 ----
    # p_int_weighted(x) ≈ count_int / (N_all * bin_width)
    # p_bnd_weighted(x) ≈ count_bnd / (N_all * bin_width)
    dens_int_weighted = hist_int_counts / (N_all * bin_width)
    dens_bnd_weighted = hist_bnd_counts / (N_all * bin_width)

    # 整体分布 = 两者之和
    dens_all = dens_int_weighted + dens_bnd_weighted

    # 可选：平滑一下曲线
    if smooth_sigma > 0:
        dens_int_weighted = gaussian_filter1d(dens_int_weighted, sigma=smooth_sigma)
        dens_bnd_weighted = gaussian_filter1d(dens_bnd_weighted, sigma=smooth_sigma)
        dens_all = gaussian_filter1d(dens_all, sigma=smooth_sigma)

    # tail 起点（依旧用 interior 的分位数定义）
    tail_th = float(np.percentile(cur_int, tail_percentile))
    print(f"Tail threshold (Interior {tail_percentile}%-quantile): {tail_th:.5f}")

    # ---- 绘图 ----
    fig, ax = plt.subplots(figsize=(7, 4))

    eps = 1e-12
    ax.plot(bin_centers, dens_int_weighted + eps,
            label="Interior (weighted)", linewidth=2.0)
    ax.plot(bin_centers, dens_bnd_weighted + eps,
            label="Boundary (weighted)", linewidth=2.0)
    ax.plot(bin_centers, dens_all + eps,
            label="All points", linewidth=2.0, linestyle="--", color="black")

    ax.set_yscale("log")
    ax.set_xlabel("Curvature")
    ax.set_ylabel("Density (log scale)")
    ax.set_title(title)

    # 高亮 tail 区域
    ax.axvspan(tail_th, max_val, color="grey", alpha=0.15,
               label=f"Tail region (>{tail_percentile}%-quantile)")
    ax.axvline(tail_th, color="grey", linestyle="--", linewidth=1.5)

    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.7)
    ax.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig("curvature_mixture_weighted.png", dpi=300)
    plt.close()



def plot_curvature_tail_paper(cur_all,
                              boundary_all,
                              bins=256,
                              tail_percentile=95,
                              smooth_sigma=1.0,
                              title="Dataset-level Curvature Distribution"):
    """
    论文版: Interior / Boundary 曲线 + 长尾高亮 (log-y)

    cur_all:      所有点曲率 (1D tensor 或 ndarray)
    boundary_all: 是否为边界点 (1D bool tensor 或 ndarray)
    bins:         直方图划分的 bin 数，用于近似 PDF
    tail_percentile: 从 interior 曲率的多少分位开始视为 tail，比如 95%
    smooth_sigma: 对直方图曲线进行高斯平滑的 sigma (0 表示不平滑)
    """

    # -------- 数据整理 --------
    cur_all = torch.as_tensor(cur_all, dtype=torch.float32).cpu().numpy()
    boundary_all = torch.as_tensor(boundary_all, dtype=torch.bool).cpu().numpy()

    cur_int = cur_all[~boundary_all]
    cur_bnd = cur_all[boundary_all]

    print("==== Dataset Summary ====")
    print(f"Total   : {len(cur_all)}")
    print(f"Interior: {len(cur_int)} ({100*len(cur_int)/len(cur_all):.2f}%)")
    print(f"Boundary: {len(cur_bnd)} ({100*len(cur_bnd)/len(cur_all):.2f}%)")

    # 去掉极端 outlier，方便画图
    max_val = float(np.percentile(cur_all, 99.9))
    min_val = 0.0

    # 统一 bin
    bin_edges = np.linspace(min_val, max_val, bins + 1)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])

    # 计算 density 直方图
    hist_int, _ = np.histogram(cur_int, bins=bin_edges, density=True)
    hist_bnd, _ = np.histogram(cur_bnd, bins=bin_edges, density=True)

    # 可选：对直方图做一点高斯平滑，让曲线更适合放论文
    if smooth_sigma > 0:
        hist_int = gaussian_filter1d(hist_int, sigma=smooth_sigma)
        hist_bnd = gaussian_filter1d(hist_bnd, sigma=smooth_sigma)

    # 计算 tail 起点（用 interior 的分位数）
    tail_threshold = float(np.percentile(cur_int, tail_percentile))
    print(f"Tail threshold (Interior {tail_percentile}% quantile): {tail_threshold:.5f}")

    # -------- 绘图 --------
    fig, ax = plt.subplots(figsize=(7, 4))

    # 曲线（加一个极小值避免 log(0)）
    eps = 1e-12
    ax.plot(bin_centers, hist_int + eps, label="Interior", linewidth=2.0)
    ax.plot(bin_centers, hist_bnd + eps, label="Boundary", linewidth=2.0)

    # y 轴取对数，突出长尾
    ax.set_yscale("log")

    # 高亮 tail 区域
    ax.axvspan(tail_threshold, max_val,
               color="grey", alpha=0.15,
               label=f"Tail region (>{tail_percentile}%-quantile)")

    # 画一条竖线标记 tail 起点
    ax.axvline(tail_threshold,
               color="grey",
               linestyle="--",
               linewidth=1.5)

    ax.set_xlabel("Curvature", fontsize=12)
    ax.set_ylabel("Density (log scale)", fontsize=12)
    ax.set_title(title, fontsize=13)

    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.7)
    ax.legend(fontsize=10)
    plt.tight_layout()
    plt.savefig("curvature_distribution_train_paper.png", dpi=300)
    plt.close()


@torch.no_grad()
def compute_curvature_and_boundary_p3d(points, labels, k=32, device=None):
    """
    使用 pytorch3d.ops.knn_points 计算单个点云的:
      - 局部曲率 (curvature)
      - 边界标记 (is_boundary)

    参数:
        points: (N, 3) float tensor
        labels: (N,)   long tensor (语义或实例标签)
        k: 邻域大小（包含自身）
    返回:
        curvatures: (N,) float tensor, 每个点的局部曲率
        is_boundary: (N,) bool tensor, True 表示边界点
    """

    assert points.ndim == 2 and points.shape[1] == 3, "points 应为 [N,3]"
    assert labels.ndim == 1 and labels.shape[0] == points.shape[0], "labels 维度不匹配"

    if device is None:
        device = points.device
    points = points.to(device)
    labels = labels.to(device)

    N = points.shape[0]

    # ---- 1. 用 pytorch3d 的 knn_points 做自邻域 KNN ----
    # knn_points 要求输入形状为 (B, N, 3)
    points_b = points.unsqueeze(0)  # [1, N, 3]
    knn = knn_points(points_b, points_b, K=k, return_nn=False)  # 自身做 query & support
    knn_idx = knn.idx[0]  # (N, K)

    # ---- 2. 邻域点 & 去均值 ----
    # neighbors: [N, K, 3]
    neighbors = points[knn_idx]           # 利用高级索引
    neighbors_centered = neighbors - neighbors.mean(dim=1, keepdim=True)  # [N, K, 3]

    # ---- 3. 协方差矩阵 (每个点一个 3x3) ----
    # cov[i] = (X_i^T X_i) / k
    # neighbors_centered: [N, K, 3]
    # 转成 [N, 3, K] @ [N, K, 3] -> [N, 3, 3]
    cov = torch.matmul(
        neighbors_centered.transpose(1, 2),  # [N, 3, K]
        neighbors_centered                  # [N, K, 3]
    ) / float(k)                             # [N, 3, 3]

    # ---- 4. 特征值 (升序) & 曲率 ----
    evals = torch.linalg.eigvalsh(cov)      # [N, 3], λ1 <= λ2 <= λ3
    evals = torch.clamp(evals, min=1e-12)
    lambda_min = evals[:, 0]                # [N]
    lambda_sum = evals.sum(dim=-1)          # [N]
    curvatures = (lambda_min / lambda_sum).to(torch.float32)  # [N]

    # ---- 5. 边界标记：邻域中是否出现不同标签 ----
    # neigh_labels: [N, K]
    neigh_labels = labels[knn_idx]
    center_labels = labels.unsqueeze(-1)    # [N, 1]
    is_boundary = torch.any(neigh_labels != center_labels, dim=-1)  # [N]

    return curvatures.cpu(), is_boundary.cpu()


def plot_dataset_curvature(cur_all, boundary_all, bins=300, log_y=True,
                           title="Dataset-level Curvature Distribution"):
    """
    数据集级别绘图
    cur_all: [M,] 所有点的曲率
    boundary_all: [M,] bool, 所有点的边界标记
    """
    cur_all = torch.tensor(cur_all)
    boundary_all = torch.tensor(boundary_all)

    cur_boundary = cur_all[boundary_all]
    cur_interior = cur_all[~boundary_all]

    print("==== Dataset Summary ====")
    print(f"Total points: {len(cur_all)}")
    print(f"Boundary: {len(cur_boundary)} ({100 * len(cur_boundary)/len(cur_all):.2f}%)")
    print(f"Interior: {len(cur_interior)} ({100 * len(cur_interior)/len(cur_all):.2f}%)")

    cur_boundary = cur_boundary.numpy()
    cur_interior = cur_interior.numpy()

    plt.figure(figsize=(8, 5))
    plt.hist(cur_interior, bins=bins, density=False, alpha=0.6, label="Interior")
    plt.hist(cur_boundary, bins=bins, density=False, alpha=0.6, label="Boundary")

    if log_y:
        plt.yscale("log")

    plt.xlabel("Curvature")
    plt.ylabel("Density" + (" (log)" if log_y else ""))
    plt.title(title)
    plt.legend()
    plt.grid(True, linestyle="--", linewidth=0.5)
    plt.tight_layout()
    plt.savefig("curvature_distribution_train.png", dpi=300)
    plt.close()


def plot_curvature_more_intuitive(cur_all,
                                  boundary_all,
                                  bins=200,
                                  head_percentile=95,
                                  title="Dataset-level Curvature (Boundary vs Interior)"):
    """
    更直观的可视化：
    - 上图：线性 y 轴 + 只显示头部区间
    - 下图：log y 轴 + 完整长尾
    cur_all:     [M,] 所有点曲率 (tensor 或 ndarray)
    boundary_all:[M,] bool，True 表示边界点
    """

    cur_all = torch.as_tensor(cur_all).float().cpu().numpy()
    boundary_all = torch.as_tensor(boundary_all).bool().cpu().numpy()

    cur_boundary = cur_all[boundary_all]
    cur_interior = cur_all[~boundary_all]

    print("==== Dataset Summary ====")
    print(f"Total points : {len(cur_all)}")
    print(f"Boundary     : {len(cur_boundary)} ({100*len(cur_boundary)/len(cur_all):.2f}%)")
    print(f"Interior     : {len(cur_interior)} ({100*len(cur_interior)/len(cur_all):.2f}%)")

    # 统一 bin
    max_val = float(np.percentile(cur_all, 99.9))  # 去掉极端 outlier，画起来更稳
    bin_edges = np.linspace(0.0, max_val, bins + 1)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])

    # 密度直方图 -> 曲线
    hist_int, _ = np.histogram(cur_interior, bins=bin_edges, density=True)
    hist_bnd, _ = np.histogram(cur_boundary, bins=bin_edges, density=True)

    # “头部”区域的上限（例如：interior 的 95% 分位）
    head_max = float(np.percentile(cur_interior, head_percentile))

    fig, (ax_head, ax_tail) = plt.subplots(2, 1, figsize=(8, 6), sharex=True)

    # ====== 上图：线性 y，只看头部 ======
    head_mask = bin_centers <= head_max

    ax_head.plot(bin_centers[head_mask], hist_int[head_mask],
                 label="Interior", linewidth=2)
    ax_head.plot(bin_centers[head_mask], hist_bnd[head_mask],
                 label="Boundary", linewidth=2)

    ax_head.axvline(head_max, color="gray", linestyle="--",
                    label=f"{head_percentile}%-quantile (Interior)")

    ax_head.set_ylabel("Density")
    ax_head.set_title(title)
    ax_head.grid(True, linestyle="--", linewidth=0.5)
    ax_head.legend()

    # ====== 下图：log y，完整长尾 ======
    ax_tail.plot(bin_centers, hist_int + 1e-12,
                 label="Interior", linewidth=2)
    ax_tail.plot(bin_centers, hist_bnd + 1e-12,
                 label="Boundary", linewidth=2)

    ax_tail.set_yscale("log")
    ax_tail.set_xlabel("Curvature")
    ax_tail.set_ylabel("Density (log)")
    ax_tail.grid(True, linestyle="--", linewidth=0.5)

    plt.tight_layout()
    plt.savefig("curvature_distribution_easy.png", dpi=300)
    plt.close()


# ==========================================
# 主流程：遍历整个数据集
# ==========================================

def process_dataset(dataset, k=32, device="cuda"):
    """
    dataset: 一个可迭代对象，每次返回 (points, labels)
        points: (N,3) torch tensor
        labels: (N,) torch tensor

    返回：
        cur_all: 所有点的曲率
        boundary_all: 所有点的边界标记
    """

    cur_all = []
    boundary_all = []

    for i, cam_points in enumerate(tqdm(dataset, desc="Processing")):
        points = cam_points.p.to(device)
        labels = cam_points.y.to(device)
        labels = labels.squeeze(-1)

        curv, is_b = compute_curvature_and_boundary_p3d(points, labels, k=k, device=points.device)

        cur_all.append(curv.cpu())
        boundary_all.append(is_b.cpu())

    cur_all = torch.cat(cur_all, dim=0)
    boundary_all = torch.cat(boundary_all, dim=0)

    return cur_all, boundary_all


def main(cfg):

    train_loader = DataLoader(
        S3DIS(
            dataset_dir=cfg.dataset,
            area=f'!{cfg.val_area}',
            loop=1,
            train=True,
            warmup=False,
            voxel_max=cfg.model_cfg.train_cfg.voxel_max,
            k=cfg.model_cfg.train_cfg.k,
            grid_size=cfg.model_cfg.train_cfg.grid_size,
            alpha=cfg.model_cfg.train_cfg.alpha,
            batch_size=cfg.batch_size,
            cam_opts=cfg.model_cfg.train_cfg.cam_opts,
            device=cfg.device
        ),
        batch_size=cfg.batch_size,
        collate_fn=s3dis_collate_fn,
        shuffle=True,
        pin_memory=True,
        persistent_workers=True,
        drop_last=True,
        num_workers=cfg.num_workers,
    )
    val_loader = DataLoader(
        S3DIS(
            dataset_dir=cfg.dataset,
            area=cfg.val_area,
            loop=cfg.val_loop,
            train=False,
            warmup=False,
            voxel_max=cfg.model_cfg.train_cfg.voxel_max,
            k=cfg.model_cfg.train_cfg.k,
            grid_size=cfg.model_cfg.train_cfg.grid_size,
            alpha=cfg.model_cfg.train_cfg.alpha,
            batch_size=1,
            cam_opts=cfg.model_cfg.train_cfg.cam_opts,
            device=cfg.device
        ),
        batch_size=1,
        collate_fn=s3dis_collate_fn,
        pin_memory=True,
        persistent_workers=True,
        num_workers=cfg.num_workers,
    )

    cur_all, boundary_all = process_dataset(train_loader, k=24, device="cuda:4")


    # 绘制全局曲率长尾分布
    # plot_dataset_curvature(cur_all, boundary_all,
    #                        bins=200,
    #                        log_y=True,
    #                        title="Dataset-level Curvature Long-tail (Boundary vs Interior)")
    
    # plot_curvature_more_intuitive(cur_all, boundary_all,
    #                               bins=200,
    #                               head_percentile=95,
    #                               title="Dataset-level Curvature (Boundary vs Interior)")
    
    # plot_curvature_tail_paper(cur_all, boundary_all,
    #                           bins=256,
    #                           tail_percentile=95,
    #                           smooth_sigma=1.0,
    #                           title="Dataset-level Curvature Distribution")
    
    # plot_curvature_mixture_weighted(cur_all, boundary_all,
    #                                bins=256,
    #                                tail_percentile=95,
    #                                smooth_sigma=1.0,
    #                                title="Curvature Mixture Distribution (Weighted by Class Proportion)")
    
    # plot_three_view_tail_analysis_huge_font(cur_all, boundary_all,
    #                               bins=256,
    #                               tail_percentile=95,
    #                               smooth_sigma=1.0)

    plot_unweighted_tail_dominance_large_font(cur_all, boundary_all,
                                  bins=256,
                                  tail_percentile=95,
                                  smooth_sigma=1.0)

    # 计算每秒处理多少点云
    # points_per_second = cfg.train_num / (e_nd - s_tart)
    # print(f"Points per second: {points_per_second:.2f} points/second")


if __name__ == "__main__":

    # import multiprocessing as mp
    # mp.set_start_method('spawn', force=True)

    parser = argparse.ArgumentParser('s3dis training')
    # for prepare
    parser.add_argument('--exp', type=str, required=False, default='s3dis')
    parser.add_argument('--mode', type=str, required=False, default='train', choices=['train', 'finetune', 'resume'])
    parser.add_argument('--ckpt', type=str, required=False, default='')
    parser.add_argument('--model_size', type=str, required=False, default='l_norm',
                        choices=['s', 'l', 'c'])

    # for dataset
    parser.add_argument('--dataset', type=str, required=False, default='/mnt/data/1/xxyu/pointcloud/s3dis')
    parser.add_argument('--train_loop', type=int, required=False, default=30)
    parser.add_argument('--val_loop', type=int, required=False, default=1)
    parser.add_argument('--val_area', type=str, required=False, default='5')
    parser.add_argument('--batch_size', type=int, required=False, default=1)
    parser.add_argument('--num_workers', type=int, required=False, default=16)

    # for train
    parser.add_argument('--epochs', type=int, required=False, default=150)
    parser.add_argument("--warmup_epochs", type=int, required=False, default=10)
    parser.add_argument("--lr", type=float, required=False, default=1e-3)
    parser.add_argument("--lr_decay", type=float, required=False, default=1.)
    parser.add_argument("--decay", type=float, required=False, default=0.05)
    parser.add_argument("--ls", type=float, required=False, default=0.2)
    parser.add_argument("--no_amp", action='store_true')

    # for validate
    parser.add_argument('--val_freq', type=int, required=False, default=1)

    # for model
    parser.add_argument("--use_cp", action='store_true')

    parser.add_argument("--add_info", type=str, required=False, default='')
    parser.add_argument("--device", type=int, required=False, default=3)
    parser.add_argument("--alpha", type=float, required=False, default=1)


    args, opts = parser.parse_known_args()
    cfg = EasyConfig()
    cfg.load_args(args)

    model_cfg = model_configs[cfg.model_size]
    cfg.model_cfg = model_cfg
    cfg.model_cfg.backbone_cfg.use_cp = cfg.use_cp
    if cfg.use_cp:
        cfg.model_cfg.backbone_cfg.bn_momentum = 1 - (1 - cfg.model_cfg.bn_momentum) ** 0.5

    if cfg.mode == 'finetune':
        assert cfg.ckpt != ''
    cfg.use_amp = not cfg.no_amp

    # s3dis
    cfg.num_classes = 13
    cfg.ignore_index = -100

    main(cfg)