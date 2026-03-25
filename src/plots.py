# -*- coding: utf-8 -*-
"""
学术论文风格可视化模块。

SHAP 归因分析基于 Lundberg & Lee (2017) [9]。
"""
import os
from typing import Dict, List, Optional

import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
import torch
import torch.nn as nn


def plot_loss_curve(
    history: Dict[str, List[float]], save_dir: str
) -> None:
    """训练/验证 loss 曲线（双图：线性 + 对数坐标）。"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    epochs = range(1, len(history["train_loss"]) + 1)

    # 左图：线性坐标（前 50 epoch，看收敛细节）
    ax = axes[0]
    n_show = min(50, len(history["train_loss"]))
    ax.plot(range(1, n_show + 1), history["train_loss"][:n_show],
            label="Train Loss", linewidth=1.5)
    ax.plot(range(1, n_show + 1), history["val_loss"][:n_show],
            label="Val Loss", linewidth=1.5)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE Loss")
    ax.set_title(f"Training Curve (First {n_show} Epochs)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 右图：对数坐标（全程，看整体趋势）
    ax = axes[1]
    ax.semilogy(epochs, history["train_loss"], label="Train Loss", linewidth=1.5)
    ax.semilogy(epochs, history["val_loss"], label="Val Loss", linewidth=1.5)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE Loss (log scale)")
    ax.set_title("Training Curve (Full, Log Scale)")
    ax.legend()
    ax.grid(True, alpha=0.3, which="both")

    plt.tight_layout()
    fig.savefig(
        os.path.join(save_dir, "fcnn_loss_curve.png"),
        bbox_inches="tight", dpi=150,
    )
    plt.close(fig)


def plot_residual_distribution(
    y_true: np.ndarray, y_pred: np.ndarray, save_dir: str
) -> None:
    """残差分布直方图 + 高斯拟合 + Shapiro-Wilk 检验。"""
    residuals = y_true - y_pred
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(
        residuals, bins=60, density=True, color="steelblue",
        edgecolor="white", alpha=0.7, label="Residual Histogram",
    )
    mu, sigma = stats.norm.fit(residuals)
    x_fit = np.linspace(residuals.min(), residuals.max(), 200)
    ax.plot(
        x_fit, stats.norm.pdf(x_fit, mu, sigma), "r-", linewidth=2,
        label=f"Gaussian ($\\mu$={mu:.2e}, $\\sigma$={sigma:.4f})",
    )
    ax.axvline(0, color="black", linestyle="--", linewidth=1, alpha=0.5)
    ax.set_xlabel("Residual (arcsec)")
    ax.set_ylabel("Probability Density")
    ax.set_title("DCRNet Residual Distribution")
    ax.legend()
    ax.grid(True, alpha=0.2)
    n_test = min(len(residuals), 5000)
    _, p_val = stats.shapiro(residuals[:n_test])
    ax.text(
        0.02, 0.95,
        f"Shapiro-Wilk p={p_val:.4f}\n"
        f"{'Normal' if p_val > 0.05 else 'Non-normal'}",
        transform=ax.transAxes, va="top", fontsize=10,
        bbox=dict(boxstyle="round", facecolor="lightyellow", alpha=0.8),
    )
    fig.savefig(
        os.path.join(save_dir, "residual_distribution.png"),
        bbox_inches="tight",
    )
    plt.close(fig)


def plot_zenith_vs_residuals(
    X_test: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    save_dir: str,
) -> None:
    """天顶距 vs 残差散点图 + 分箱统计。"""
    residuals = y_true - y_pred
    z_scaled = X_test[:, 0]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax = axes[0]
    scatter = ax.scatter(
        z_scaled, residuals, s=8, alpha=0.5,
        c=np.abs(residuals), cmap="YlOrRd",
    )
    ax.axhline(0, color="black", linestyle="--", linewidth=1)
    ax.set_xlabel("Zenith Distance (standardized)")
    ax.set_ylabel("Residual (arcsec)")
    ax.set_title("Residual vs Zenith Distance")
    fig.colorbar(scatter, ax=ax, label="|Residual|", shrink=0.8)

    ax = axes[1]
    n_bins = 10
    bin_edges = np.linspace(z_scaled.min(), z_scaled.max(), n_bins + 1)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    bin_means, bin_stds = [], []
    for i in range(n_bins):
        m = (z_scaled >= bin_edges[i]) & (z_scaled < bin_edges[i + 1])
        bin_means.append(
            np.mean(np.abs(residuals[m])) if m.sum() > 0 else 0
        )
        bin_stds.append(
            np.std(np.abs(residuals[m])) if m.sum() > 0 else 0
        )
    ax.bar(
        bin_centers, bin_means,
        width=(bin_edges[1] - bin_edges[0]) * 0.8,
        color="steelblue", alpha=0.7, edgecolor="white",
    )
    ax.errorbar(
        bin_centers, bin_means, yerr=bin_stds,
        fmt="none", ecolor="black", capsize=3,
    )
    ax.set_xlabel("Zenith Distance (standardized, binned)")
    ax.set_ylabel("Mean |Residual| (arcsec)")
    ax.set_title("Model Robustness vs Zenith Distance")
    ax.grid(True, alpha=0.2, axis="y")
    plt.tight_layout()
    fig.savefig(
        os.path.join(save_dir, "zenith_vs_residuals.png"),
        bbox_inches="tight",
    )
    plt.close(fig)


def plot_model_comparison(
    baseline_results: Dict[str, Dict[str, float]],
    fcnn_metrics: Dict[str, float],
    save_dir: str,
) -> None:
    """模型 RMSE/MAE 对比柱状图。"""
    model_names = list(baseline_results.keys()) + ["DCRNet (FCNN)"]
    rmse_vals = (
        [baseline_results[k]["rmse"] for k in baseline_results]
        + [fcnn_metrics["rmse"]]
    )
    mae_vals = (
        [baseline_results[k]["mae"] for k in baseline_results]
        + [fcnn_metrics["mae"]]
    )

    x = np.arange(len(model_names))
    width = 0.35
    fig, ax = plt.subplots(figsize=(8, 5))
    bars1 = ax.bar(
        x - width / 2, rmse_vals, width,
        label="RMSE", color="steelblue", edgecolor="white",
    )
    bars2 = ax.bar(
        x + width / 2, mae_vals, width,
        label="MAE", color="coral", edgecolor="white",
    )
    for bar in list(bars1) + list(bars2):
        ax.text(
            bar.get_x() + bar.get_width() / 2, bar.get_height(),
            f"{bar.get_height():.4f}", ha="center", va="bottom", fontsize=9,
        )
    ax.set_ylabel("Error (arcsec)")
    ax.set_title("Model Performance Comparison")
    ax.set_xticks(x)
    ax.set_xticklabels(model_names)
    ax.legend()
    ax.grid(True, alpha=0.2, axis="y")
    ax.set_ylim(0, max(rmse_vals) * 1.3)
    fig.savefig(
        os.path.join(save_dir, "model_comparison.png"),
        bbox_inches="tight",
    )
    plt.close(fig)


def plot_shap_analysis(
    model: nn.Module,
    X_train: np.ndarray,
    X_test: np.ndarray,
    device: torch.device,
    feature_names: List[str],
    save_dir: str,
) -> Optional[np.ndarray]:
    """SHAP 归因分析 (Lundberg & Lee, 2017 [9])。"""
    try:
        import shap
    except ImportError:
        print("  [警告] SHAP 未安装，跳过归因分析。")
        return None

    rng = np.random.default_rng(42)
    bg_idx = rng.choice(
        len(X_train), size=min(200, len(X_train)), replace=False
    )
    background = X_train[bg_idx]

    def model_predict(X: np.ndarray) -> np.ndarray:
        t = torch.tensor(X, dtype=torch.float32).to(device)
        with torch.no_grad():
            model.eval()
            return model(t).cpu().numpy()

    explainer = shap.KernelExplainer(model_predict, background)
    test_idx = rng.choice(
        len(X_test), size=min(200, len(X_test)), replace=False
    )
    X_explain = X_test[test_idx]
    shap_values = explainer.shap_values(X_explain)

    # Summary Plot
    plt.figure(figsize=(10, 6))
    shap.summary_plot(
        shap_values, X_explain,
        feature_names=feature_names, show=False,
    )
    plt.savefig(
        os.path.join(save_dir, "shap_summary.png"),
        bbox_inches="tight", dpi=150,
    )
    plt.close("all")

    # Bar Plot
    plt.figure(figsize=(8, 5))
    shap.summary_plot(
        shap_values, X_explain,
        feature_names=feature_names, plot_type="bar", show=False,
    )
    plt.savefig(
        os.path.join(save_dir, "shap_importance.png"),
        bbox_inches="tight", dpi=150,
    )
    plt.close("all")

    # 打印排名
    mean_abs = np.abs(shap_values).mean(axis=0)
    sorted_idx = np.argsort(mean_abs)[::-1]
    print(f"\n  SHAP 特征贡献度排名:")
    for rank, idx in enumerate(sorted_idx, 1):
        bar = "█" * int(mean_abs[idx] / mean_abs.max() * 20)
        print(
            f"    {rank}. {feature_names[idx]:>16s}: "
            f"{mean_abs[idx]:.6f}  {bar}"
        )

    return shap_values


# ================================================================
# 答辩展示用可视化
# ================================================================

def plot_before_after_correction(
    X_test_raw: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    feature_names: List[str],
    save_dir: str,
) -> None:
    """
    校正前后残差对比图 — 最直观的成果展示。

    左图: 校正前 (原始 O-C)，散点应呈现与 DCR 物理驱动量相关的趋势。
    右图: 校正后 (O-C − 预测值)，趋势被消除，残差趋于随机。
    """
    # 检查必需的特征是否存在
    has_color = ("color_index" in feature_names
                 or ("bp_g" in feature_names and "g_rp" in feature_names))
    if not has_color or "tan_z" not in feature_names:
        print(f"  [跳过] 校正前后对比图需要色指数和 tan_z 特征")
        return
    tan_z_idx = feature_names.index("tan_z")
    if "color_index" in feature_names:
        color_col = X_test_raw[:, feature_names.index("color_index")]
    else:
        # BP-RP = BP-G + G-RP，重构等效颜色指数
        color_col = (X_test_raw[:, feature_names.index("bp_g")]
                     + X_test_raw[:, feature_names.index("g_rp")])
    # DCR 物理驱动量: color_index × tan(z)  (Stone, 1996 [1])
    dcr_driver = color_col * X_test_raw[:, tan_z_idx]
    residuals_after = y_true - y_pred

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)

    # ── 左图：校正前 ──
    ax = axes[0]
    ax.scatter(dcr_driver, y_true, s=3, alpha=0.3, c="steelblue", rasterized=True)
    z1 = np.polyfit(dcr_driver, y_true, 1)
    x_range = np.linspace(dcr_driver.min(), dcr_driver.max(), 100)
    ax.plot(x_range, np.poly1d(z1)(x_range), "r-", linewidth=2,
            label=f"slope = {z1[0]:.5f}")
    ax.axhline(0, color="black", linestyle="--", linewidth=0.8)
    ax.set_xlabel(r"color_index $\times$ tan($z$)")
    ax.set_ylabel("DEC O-C (arcsec)")
    ax.set_title("Before DCRNet Correction")
    ax.legend(loc="upper left")
    ax.grid(True, alpha=0.2)

    # ── 右图：校正后 ──
    ax = axes[1]
    ax.scatter(dcr_driver, residuals_after, s=3, alpha=0.3, c="coral", rasterized=True)
    z2 = np.polyfit(dcr_driver, residuals_after, 1)
    ax.plot(x_range, np.poly1d(z2)(x_range), "r-", linewidth=2,
            label=f"slope = {z2[0]:.5f}")
    ax.axhline(0, color="black", linestyle="--", linewidth=0.8)
    ax.set_xlabel(r"color_index $\times$ tan($z$)")
    ax.set_title("After DCRNet Correction")
    ax.legend(loc="upper left")
    ax.grid(True, alpha=0.2)

    # 标注斜率变化比
    slope_reduction = (1 - abs(z2[0]) / abs(z1[0])) * 100 if z1[0] != 0 else 0
    fig.suptitle(
        f"DCR Correction Effect  (slope reduction: {slope_reduction:.1f}%)",
        fontsize=14, y=1.02,
    )
    plt.tight_layout()
    fig.savefig(
        os.path.join(save_dir, "before_after_correction.png"),
        bbox_inches="tight", dpi=150,
    )
    plt.close(fig)


def plot_predicted_vs_actual(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    save_dir: str,
) -> None:
    """预测值 vs 真实值散点图，45° 对角线为完美预测参考线。"""
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.scatter(y_true, y_pred, s=3, alpha=0.3, c="steelblue", rasterized=True)

    # 45° 参考线
    lims = [
        min(y_true.min(), y_pred.min()),
        max(y_true.max(), y_pred.max()),
    ]
    ax.plot(lims, lims, "r--", linewidth=2, label="Perfect Prediction")

    # 线性拟合
    z = np.polyfit(y_true, y_pred, 1)
    y_sorted = np.sort(y_true)
    ax.plot(y_sorted, np.poly1d(z)(y_sorted), "g-", linewidth=1.5,
            label=f"Fit: y = {z[0]:.3f}x + {z[1]:.5f}")

    r = float(np.corrcoef(y_true, y_pred)[0, 1])
    ax.text(
        0.05, 0.92, f"Pearson r = {r:.4f}",
        transform=ax.transAxes, fontsize=12,
        bbox=dict(boxstyle="round", facecolor="lightyellow", alpha=0.8),
    )
    ax.set_xlabel("True DEC O-C (arcsec)")
    ax.set_ylabel("Predicted DEC O-C (arcsec)")
    ax.set_title("DCRNet: Predicted vs Actual")
    ax.legend()
    ax.grid(True, alpha=0.2)
    ax.set_aspect("equal")
    fig.savefig(
        os.path.join(save_dir, "predicted_vs_actual.png"),
        bbox_inches="tight", dpi=150,
    )
    plt.close(fig)


def plot_dcr_heatmap(
    model: nn.Module,
    scaler,
    feature_names: List[str],
    device: torch.device,
    save_dir: str,
) -> None:
    """
    DCR 修正量热力图：展示模型在不同天顶距与颜色指数下的预测偏移量。

    X 轴: 天顶距 z (°)
    Y 轴: 颜色指数 BP-RP
    颜色: 模型预测 DCR 偏移 (arcsec)

    注意: 仅支持真实数据的 3 特征模式，模拟数据 (6 特征) 跳过。
    """
    z_range = np.linspace(5, 70, 60)
    color_range = np.linspace(-0.5, 3.0, 60)  # 等效 BP-RP 范围
    Z_grid, C_grid = np.meshgrid(z_range, color_range)

    z_flat = Z_grid.ravel()
    c_flat = C_grid.ravel()     # 等效 BP-RP
    tan_z_flat = np.tan(np.deg2rad(z_flat))

    # 构造特征字典，支持多种特征组合
    feat_dict = {
        "zenith_distance": z_flat,
        "tan_z": tan_z_flat,
    }
    if "color_index" in feature_names:
        feat_dict["color_index"] = c_flat
    if "bp_g" in feature_names and "g_rp" in feature_names:
        # 用 scaler 的训练集统计量确定 BP-G / G-RP 典型比例
        bp_g_mean = scaler.mean_[feature_names.index("bp_g")]
        g_rp_mean = scaler.mean_[feature_names.index("g_rp")]
        total = bp_g_mean + g_rp_mean
        ratio_bp_g = bp_g_mean / total if total != 0 else 0.4
        ratio_g_rp = g_rp_mean / total if total != 0 else 0.6
        feat_dict["bp_g"] = c_flat * ratio_bp_g
        feat_dict["g_rp"] = c_flat * ratio_g_rp
    # 交互特征: color × tan(z)
    if "bp_g_tan_z" in feature_names and "bp_g" in feat_dict:
        feat_dict["bp_g_tan_z"] = feat_dict["bp_g"] * tan_z_flat
    if "g_rp_tan_z" in feature_names and "g_rp" in feat_dict:
        feat_dict["g_rp_tan_z"] = feat_dict["g_rp"] * tan_z_flat

    # 检查所有特征是否已覆盖
    missing = set(feature_names) - set(feat_dict.keys())
    if missing:
        print(f"  [跳过] DCR 热力图缺少特征: {missing}")
        return
    raw_features = np.column_stack([feat_dict[f] for f in feature_names])

    # 标准化后送入模型
    X_scaled = scaler.transform(raw_features)
    t = torch.tensor(X_scaled, dtype=torch.float32).to(device)
    model.eval()
    with torch.no_grad():
        pred = model(t).cpu().numpy()

    pred_grid = pred.reshape(Z_grid.shape)

    fig, ax = plt.subplots(figsize=(10, 7))
    im = ax.pcolormesh(
        Z_grid, C_grid, pred_grid,
        cmap="RdBu_r", shading="auto",
    )
    cbar = fig.colorbar(im, ax=ax, label="Predicted DCR Offset (arcsec)")
    ax.set_xlabel("Zenith Distance (°)")
    ax.set_ylabel("Color Index (BP − RP)")
    ax.set_title("DCRNet Predicted DCR Correction Map")
    # 等高线
    cs = ax.contour(Z_grid, C_grid, pred_grid, levels=8,
                    colors="black", linewidths=0.5, alpha=0.5)
    ax.clabel(cs, inline=True, fontsize=8, fmt="%.4f")
    fig.savefig(
        os.path.join(save_dir, "dcr_heatmap.png"),
        bbox_inches="tight", dpi=150,
    )
    plt.close(fig)
