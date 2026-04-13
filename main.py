# -*- coding: utf-8 -*-
"""
DCR 全连接神经网络 — 统一验证流程入口。

本文件仅包含流程编排逻辑，所有业务代码已拆分至:
    config.py              — 全局配置（路径、超参数）
    src/physics.py         — Stone (1996/2002) DCR 物理公式
    src/data_loader.py     — 真实数据读取、模拟数据生成
    src/preprocessing.py   — 特征工程、异常值剔除、标准化
    src/dcr_net.py         — DCRNet 模型 & Dataset
    src/trainer.py         — 训练循环、早停、指标计算
    src/baselines.py       — 基准模型（学长公式、LR、XGBoost）
    src/plots.py           — 学术论文风格可视化 & SHAP

参考文献:
    [1] Stone R C, 1996, PASP, 108, 1051
    [2] Stone R C, 2002, PASP, 114, 1070
    [3] Brown A G A et al., 2021, A&A, 649, A1
    [4] Lin F et al., 2020, MNRAS, 498, 258
    [5] Cardiel N et al., 2021, MNRAS, 507, 318
    [6] LeCun Y et al., 2015, Nature, 521, 436
    [7] Gómez C et al., 2020, A&A, 641, A163
    [8] Chen T & Guestrin C, 2016, KDD, 785-794
    [9] Lundberg S M & Lee S-I, 2017, NeurIPS, 4765-4774
    [10] Zheng Z et al., 2021, MNRAS, 502, 6216
"""
import argparse
import os
import random
import warnings
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import config as cfg
from src.data_loader import load_real_data, generate_mock_data
from src.preprocessing import preprocess_features, remove_outliers, split_and_scale
from src.dcr_net import DCRNet, DCRDataset
from src.trainer import EarlyStopping, train_one_epoch, evaluate_model, compute_metrics
from src.baselines import train_baselines
from src.plots import (
    plot_loss_curve, plot_residual_distribution, plot_zenith_vs_residuals,
    plot_model_comparison, plot_shap_analysis,
    plot_before_after_correction, plot_predicted_vs_actual, plot_dcr_heatmap,
)

warnings.filterwarnings("ignore", category=UserWarning)


def set_seed(seed: int = 42) -> None:
    """全局随机种子控制，保证实验可复现性。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def main(mode: str = "auto") -> None:
    """
    统一验证流程入口。

    Args:
        mode: 数据源模式
            - "real": 强制使用真实 2.4m 望远镜观测数据
            - "sim":  强制使用 Stone (1996/2002) 物理公式模拟数据
            - "auto": 自动检测（真实数据存在则使用，否则降级为模拟）
    """
    set_seed(cfg.RANDOM_SEED)
    os.makedirs(cfg.SAVE_DIR, exist_ok=True)
    os.makedirs(cfg.MODEL_DIR, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"{'='*60}")
    print(f"  DCR 全连接神经网络 — 统一验证流程")
    print(f"  Device: {device}")
    print(f"{'='*60}")

    # ===========================================================
    # STEP 1: 数据加载与预处理
    # ===========================================================
    print(f"\n{'▓'*60}")
    print(f"  STEP 1: 数据加载与预处理")
    print(f"{'▓'*60}")

    real_data_path = Path(cfg.REAL_DATA_DIR)
    real_available = real_data_path.exists() and any(real_data_path.rglob("*.txt"))

    if mode == "real":
        if not real_available:
            raise FileNotFoundError(
                f"--mode real 但真实数据不存在: {cfg.REAL_DATA_DIR}"
            )
        using_real_data = True
    elif mode == "sim":
        using_real_data = False
    else:  # auto
        using_real_data = real_available

    if using_real_data:
        print(f"  [数据源] 真实观测数据: {cfg.REAL_DATA_DIR}")
        df_raw = load_real_data(
            cfg.REAL_DATA_DIR,
            folder_filter_map=cfg.DATA_FOLDER_FILTER_MAP,
            filter_ranges=cfg.APOPHIS_204_FILTER_RANGES,
        )
        target_col = "dec_oc"
        feature_names = [
            "zenith_distance", "color_index", "bp_g", "g_rp", "tan_z",
            "bp_g_tan_z", "g_rp_tan_z",  # 交互特征: DCR ∝ Δn(λ)×tan(z)
            "filter_N", "filter_B", "filter_I", "filter_R",  # 滤光片 One-Hot
        ]
        outlier_cols  = ["color_index", "bp_g", "g_rp", "tan_z", "dec_oc"]
        print(f"  特征: {feature_names}  目标: {target_col}")
    else:
        print(f"  [数据源] 模拟数据 (真实数据路径不存在，降级)")
        df_raw = generate_mock_data(n_samples=5000, random_seed=cfg.RANDOM_SEED)
        target_col = "dcr_offset"
        feature_names = [
            "zenith_distance", "color_index", "pressure",
            "temperature", "tan_z", "P_over_T",
        ]
        outlier_cols = ["pressure", "temperature", "tan_z", "P_over_T", "dcr_offset"]

    print(f"  原始数据: {df_raw.shape}")
    print(f"  目标变量统计: mean={df_raw[target_col].mean():.4f}, "
          f"std={df_raw[target_col].std():.4f}")

    # 数据质量筛选: Gmag < 16 (Peng 2025 [5])，剔除暗弱低信噪比星
    if using_real_data and "g_mag" in df_raw.columns:
        n_before = len(df_raw)
        df_raw = df_raw[df_raw["g_mag"] < 16.0].reset_index(drop=True)
        n_cut = n_before - len(df_raw)
        print(f"  [质量筛选] Gmag < 16: 剔除 {n_cut} / {n_before} "
              f"({n_cut / n_before * 100:.1f}%)")

    df_featured = preprocess_features(df_raw)

    # 消除每次曝光的 a1 零点漂移，使目标变量收敛到纯 DCR 信号
    if using_real_data and "exposure_id" in df_featured.columns:
        df_featured["dec_oc"] = df_featured.groupby("exposure_id")["dec_oc"].transform(
            lambda x: x - x.mean()
        )
        print(f"  [去中心化] 已按曝光分组去除 a1 零点漂移")
        print(f"  目标变量统计(去中心化后): "
              f"mean={df_featured['dec_oc'].mean():.6f}, "
              f"std={df_featured['dec_oc'].std():.4f}")

    df_clean = remove_outliers(df_featured, columns=outlier_cols)

    X_train, X_val, X_test, y_train, y_val, y_test, scaler = split_and_scale(
        df_clean, feature_columns=feature_names, target_column=target_col,
        val_size=cfg.VAL_SIZE, test_size=cfg.TEST_SIZE, random_seed=cfg.RANDOM_SEED,
    )

    # ── Validation Checkpoint: Data Check ──
    n_feat = len(feature_names)
    print(f"\n  ╔══ Validation Checkpoint: Data Check ══╗")
    print(f"  ║  X_train shape: {X_train.shape}")
    print(f"  ║  X_val   shape: {X_val.shape}")
    print(f"  ║  X_test  shape: {X_test.shape}")
    nan_count = np.isnan(X_train).sum() + np.isnan(X_val).sum() + np.isnan(X_test).sum()
    print(f"  ║  NaN count: {nan_count}")
    assert nan_count == 0, "数据中存在 NaN！"
    print(f"  ║  ✓ PASS: 无 NaN，数据维度正确")
    assert X_train.shape[1] == n_feat
    print(f"  ║  ✓ PASS: 特征维度 = {n_feat}")
    train_mean = X_train.mean(axis=0)
    assert np.allclose(train_mean, 0, atol=1e-6), "训练集均值不为 0，Scaler 可能有误"
    print(f"  ║  ✓ PASS: 训练集均值 ≈ 0 (无数据泄露)")
    print(f"  ╚═════════════════════════════════════════╝")

    np.save(os.path.join(cfg.SAVE_DIR, "X_train.npy"), X_train)
    np.save(os.path.join(cfg.SAVE_DIR, "X_val.npy"),   X_val)
    np.save(os.path.join(cfg.SAVE_DIR, "X_test.npy"),  X_test)
    np.save(os.path.join(cfg.SAVE_DIR, "y_train.npy"), y_train)
    np.save(os.path.join(cfg.SAVE_DIR, "y_val.npy"),   y_val)
    np.save(os.path.join(cfg.SAVE_DIR, "y_test.npy"),  y_test)

    # ===========================================================
    # STEP 2: 基准模型
    # ===========================================================
    print(f"\n{'▓'*60}")
    print(f"  STEP 2: 基准模型训练与评估")
    print(f"{'▓'*60}")

    baseline_results, lr_model = train_baselines(
        X_train, y_train, X_test, y_test, feature_names, scaler=scaler
    )

    # ── Validation Checkpoint: Baseline Check ──
    senior_key = "Senior's Baseline"
    senior_r2 = baseline_results[senior_key]["r2"]
    full_lr_r2 = baseline_results["Full Linear Reg."]["r2"]
    print(f"\n  ╔══ Validation Checkpoint: Baseline Check ══╗")
    print(f"  ║  Senior's Baseline R² = {senior_r2:.4f}")
    print(f"  ║  Full Linear Reg.  R² = {full_lr_r2:.4f}")
    assert senior_r2 >= 0, f"Senior R² = {senior_r2:.4f} < 0"
    print(f"  ║  ✓ PASS: Senior's Baseline R² ≥ 0")
    assert full_lr_r2 >= senior_r2, "全特征 LR 应不劣于单变量基准"
    print(f"  ║  ✓ PASS: Full LR R² ≥ Senior R²")
    tan_z_coef = lr_model.coef_[feature_names.index("tan_z")]
    # 选择主要色指数特征验证系数符号
    color_feat = "color_index" if "color_index" in feature_names else "bp_g"
    color_coef = lr_model.coef_[feature_names.index(color_feat)]
    print(f"  ║  Full LR: tan_z coef = {tan_z_coef:+.6f}")
    print(f"  ║  Full LR: {color_feat} coef = {color_coef:+.6f}")
    same_sign = (tan_z_coef > 0) == (color_coef > 0)
    if same_sign:
        print(f"  ║  ✓ PASS: 同号，符合 DCR = Δn × tan(z) 耦合关系")
    else:
        print(f"  ║  △ WARN: 异号，可能受多重共线性影响")
    print(f"  ╚═════════════════════════════════════════════╝")

    # ===========================================================
    # STEP 3: FCNN (DCRNet) 训练
    # ===========================================================
    print(f"\n{'▓'*60}")
    print(f"  STEP 3: DCRNet 训练")
    print(f"{'▓'*60}")

    train_loader = DataLoader(
        DCRDataset(X_train, y_train), batch_size=cfg.BATCH_SIZE, shuffle=True,
    )
    val_loader = DataLoader(
        DCRDataset(X_val, y_val), batch_size=256, shuffle=False,
    )
    test_loader = DataLoader(
        DCRDataset(X_test, y_test), batch_size=256, shuffle=False,
    )

    model = DCRNet(
        input_dim=n_feat,
        hidden_dims=cfg.HIDDEN_DIMS,
        dropout_rate=cfg.DROPOUT_RATE,
    )
    model.to(device)

    print(f"\n  模型架构:\n{model}")
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  参数量: {total_params:,}")

    # ── Validation Checkpoint: FCNN Dummy Pass ──
    print(f"\n  ╔══ Validation Checkpoint: FCNN Dummy Pass ══╗")
    model.eval()
    with torch.no_grad():
        dummy_X, dummy_y = next(iter(train_loader))
        dummy_X, dummy_y = dummy_X.to(device), dummy_y.to(device)
        dummy_out = model(dummy_X)
        print(f"  ║  Input  shape: {tuple(dummy_X.shape)}")
        print(f"  ║  Output shape: {tuple(dummy_out.shape)}")
        assert dummy_out.shape == dummy_y.shape
        print(f"  ║  ✓ PASS: pred.shape == target.shape")
        test_loss = nn.MSELoss()(dummy_out, dummy_y)
        print(f"  ║  MSELoss on dummy batch: {test_loss.item():.6f}")
        print(f"  ║  ✓ PASS: Loss 计算成功")
    print(f"  ╚══════════════════════════════════════════════╝")

    # ── 训练循环 ──
    # Huber Loss: 对离群点鲁棒，|error|<δ 时退化为 MSE，>δ 时为 MAE (Huber, 1964)
    criterion = nn.HuberLoss(delta=0.02)
    # 评估时仍用 MSE，保证指标可比性
    eval_criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.LEARNING_RATE, weight_decay=cfg.WEIGHT_DECAY,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min",
        factor=cfg.SCHEDULER_FACTOR, patience=cfg.SCHEDULER_PATIENCE,
    )
    early_stop = EarlyStopping(
        patience=cfg.ES_PATIENCE, min_delta=cfg.ES_MIN_DELTA,
    )

    history: Dict[str, List[float]] = {"train_loss": [], "val_loss": []}

    print(f"\n  {'Epoch':>7s}  {'Train Loss':>12s}  {'Val Loss':>12s}"
          f"  {'LR':>10s}  {'ES':>5s}")
    print(f"  {'-'*56}")

    for epoch in range(1, cfg.MAX_EPOCHS + 1):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, _, _ = evaluate_model(model, val_loader, eval_criterion, device)
        scheduler.step(val_loss)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        should_stop = early_stop.step(val_loss, model)
        current_lr = optimizer.param_groups[0]["lr"]

        if epoch % 20 == 0 or epoch == 1:
            es_info = f"{early_stop.counter}/{early_stop.patience}"
            print(f"  {epoch:>5d}  {train_loss:>12.6f}  {val_loss:>12.6f}"
                  f"  {current_lr:>10.2e}  {es_info:>5s}")

        if should_stop:
            print(f"\n  [EarlyStopping] 在 epoch {epoch} 触发，恢复最优权重 "
                  f"(best val_loss={early_stop.best_loss:.6f})")
            early_stop.restore_best(model)
            break

    actual_epochs = len(history["train_loss"])
    print(f"  {'-'*56}")
    print(f"  训练完成: 共 {actual_epochs} epoch, "
          f"Best Val={early_stop.best_loss:.6f}")

    # ── Validation Checkpoint: Training Convergence ──
    print(f"\n  ╔══ Validation Checkpoint: Training Convergence ══╗")
    first_10_val = np.mean(history["val_loss"][:10])
    last_10_val = np.mean(history["val_loss"][-10:])
    print(f"  ║  Val Loss 前10均值: {first_10_val:.6f}")
    print(f"  ║  Val Loss 后10均值: {last_10_val:.6f}")
    assert last_10_val < first_10_val, "Val Loss 未下降，训练可能失败"
    reduction = (first_10_val - last_10_val) / first_10_val * 100
    print(f"  ║  下降幅度: {reduction:.1f}%")
    print(f"  ║  ✓ PASS: 模型收敛")
    # 用 MSE 评估训练集，避免 Huber vs MSE 尺度差异导致 Gap 误报
    train_mse_val, y_train_true, train_pred = evaluate_model(
        model, train_loader, eval_criterion, device)
    train_mse = float(np.mean((y_train_true - train_pred) ** 2))
    gap = (train_mse - last_10_val) / last_10_val * 100 if last_10_val > 0 else 0
    print(f"  ║  Train-Val Gap (MSE): {gap:+.1f}%")
    if abs(gap) < 50:
        print(f"  ║  ✓ PASS: 无明显过拟合")
    else:
        print(f"  ║  △ WARN: 存在过拟合风险")
    has_nan = any(
        np.isnan(v) or np.isinf(v)
        for v in history["train_loss"] + history["val_loss"]
    )
    assert not has_nan, "训练过程中出现 NaN/Inf"
    print(f"  ║  ✓ PASS: 无 NaN/Inf")
    print(f"  ╚═══════════════════════════════════════════════════╝")

    # ===========================================================
    # STEP 4: 测试集评估与模型对比
    # ===========================================================
    print(f"\n{'▓'*60}")
    print(f"  STEP 4: 测试集评估与模型对比")
    print(f"{'▓'*60}")

    _, y_true, y_pred = evaluate_model(model, test_loader, eval_criterion, device)
    fcnn_metrics = compute_metrics(y_true, y_pred)

    print(f"\n  DCRNet 测试集指标:")
    print(f"    RMSE      = {fcnn_metrics['rmse']:.6f}")
    print(f"    MAE       = {fcnn_metrics['mae']:.6f}")
    print(f"    R²        = {fcnn_metrics['r2']:.4f}")
    print(f"    Pearson r = {fcnn_metrics['pearson_r']:.4f}")

    senior_rmse = baseline_results[senior_key]["rmse"]
    print(f"\n  {'模型':>20s}  {'RMSE':>10s}  {'MAE':>10s}  {'R²':>8s}  {'vs Senior':>12s}")
    print(f"  {'-'*68}")
    for name, m in baseline_results.items():
        imp = (senior_rmse - m["rmse"]) / senior_rmse * 100
        print(f"  {name:>20s}  {m['rmse']:>10.6f}  {m['mae']:>10.6f}  "
              f"{m['r2']:>8.4f}  {imp:>+11.2f}%")
    fcnn_imp = (senior_rmse - fcnn_metrics["rmse"]) / senior_rmse * 100
    print(f"  {'DCRNet (FCNN)':>20s}  {fcnn_metrics['rmse']:>10.6f}  "
          f"{fcnn_metrics['mae']:>10.6f}  {fcnn_metrics['r2']:>8.4f}  {fcnn_imp:>+11.2f}%")

    if fcnn_metrics["rmse"] < senior_rmse:
        print(f"\n  ✓ DCRNet 超越学长物理公式基准，RMSE 降低 {abs(fcnn_imp):.2f}%")
    else:
        print(f"\n  △ DCRNet 未超越学长基准")

    # ===========================================================
    # STEP 5: 可视化与 SHAP 归因分析
    # ===========================================================
    print(f"\n{'▓'*60}")
    print(f"  STEP 5: 可视化与 SHAP 归因分析")
    print(f"{'▓'*60}")

    plot_loss_curve(history, cfg.SAVE_DIR)
    print(f"  [1] Loss 曲线 → {cfg.SAVE_DIR}/fcnn_loss_curve.png")

    plot_residual_distribution(y_true, y_pred, cfg.SAVE_DIR)
    print(f"  [2] 残差分布 → {cfg.SAVE_DIR}/residual_distribution.png")

    plot_zenith_vs_residuals(X_test, y_true, y_pred, cfg.SAVE_DIR)
    print(f"  [3] 天顶距 vs 残差 → {cfg.SAVE_DIR}/zenith_vs_residuals.png")

    plot_model_comparison(baseline_results, fcnn_metrics, cfg.SAVE_DIR)
    print(f"  [4] 模型对比 → {cfg.SAVE_DIR}/model_comparison.png")

    # ── 答辩展示图表 ──
    X_test_raw = scaler.inverse_transform(X_test)  # 反标准化，恢复物理单位

    plot_before_after_correction(X_test_raw, y_true, y_pred, feature_names, cfg.SAVE_DIR)
    print(f"  [5] 校正前后对比 → {cfg.SAVE_DIR}/before_after_correction.png")

    plot_predicted_vs_actual(y_true, y_pred, cfg.SAVE_DIR)
    print(f"  [6] 预测 vs 真实 → {cfg.SAVE_DIR}/predicted_vs_actual.png")

    plot_dcr_heatmap(model, scaler, feature_names, device, cfg.SAVE_DIR)
    print(f"  [7] DCR 修正热力图 → {cfg.SAVE_DIR}/dcr_heatmap.png")

    print(f"\n  [8] SHAP 归因分析 (Lundberg & Lee, 2017 [9])...")
    shap_values = plot_shap_analysis(
        model, X_train, X_test, device, feature_names, cfg.SAVE_DIR,
    )
    if shap_values is not None:
        mean_abs = np.abs(shap_values).mean(axis=0)
        sorted_names = [feature_names[i] for i in np.argsort(mean_abs)[::-1]]
        top3 = set(sorted_names[:3])
        print(f"\n  ╔══ Validation: SHAP 物理一致性 ══╗")
        print(f"  ║  Top 3: {sorted_names[:3]}")
        color_feats = {"color_index", "bp_g", "g_rp"}
        if color_feats & top3:
            print(f"  ║  ✓ 色指数特征在 Top 3 (色散效应)")
        if {"tan_z", "zenith_distance"} & top3:
            print(f"  ║  ✓ 天顶距相关特征在 Top 3")
        print(f"  ╚═══════════════════════════════════╝")

    # ===========================================================
    # 保存模型
    # ===========================================================
    model_path = os.path.join(cfg.MODEL_DIR, "dcrnet_trained.pth")
    torch.save({
        "model_state_dict": model.state_dict(),
        "feature_names":    feature_names,
        "input_dim":        n_feat,
        "best_val_loss":    early_stop.best_loss,
        "history": {k: [float(v) for v in vals] for k, vals in history.items()},
        "metrics": {k: float(v) for k, v in fcnn_metrics.items()},
    }, model_path)
    print(f"\n  [保存] 模型 → {model_path}")

    # ===========================================================
    # 最终汇总
    # ===========================================================
    print(f"\n{'='*60}")
    print(f"  全流程验证完成")
    print(f"{'='*60}")
    print(f"  数据源: {'真实观测' if using_real_data else '模拟数据'}")
    print(f"  特征:   {feature_names}")
    print(f"  数据: {len(df_raw):,} → {len(df_clean):,} (清洗后) → "
          f"Train {X_train.shape[0]:,} / Val {X_val.shape[0]:,} / "
          f"Test {X_test.shape[0]:,}")
    senior_final = baseline_results["Senior's Baseline"]
    print(f"  学长基准: RMSE={senior_final['rmse']:.6f}, "
          f"R²={senior_final['r2']:.4f}")
    print(f"  Full LR:  RMSE={baseline_results['Full Linear Reg.']['rmse']:.6f}, "
          f"R²={baseline_results['Full Linear Reg.']['r2']:.4f}")
    if "XGBoost" in baseline_results:
        print(f"  XGBoost:  RMSE={baseline_results['XGBoost']['rmse']:.6f}, "
              f"R²={baseline_results['XGBoost']['r2']:.4f}")
    print(f"  DCRNet:   RMSE={fcnn_metrics['rmse']:.6f}, "
          f"R²={fcnn_metrics['r2']:.4f}, r={fcnn_metrics['pearson_r']:.4f}")
    print(f"  图表: {cfg.SAVE_DIR}/ 下共 10 张")
    print(f"  模型: {model_path}")
    print(f"{'='*60}")


def parse_args() -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(
        description="DCR 全连接神经网络 — 统一验证流程",
    )
    parser.add_argument(
        "--mode", type=str, default="auto",
        choices=["real", "sim", "auto"],
        help="数据源模式: real=真实观测, sim=物理模拟, auto=自动检测 (默认: auto)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    main(mode=args.mode)
