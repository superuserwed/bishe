# -*- coding: utf-8 -*-
"""
基准模型：学长物理公式、全特征线性回归、XGBoost。

参考:
    Chen T & Guestrin C, 2016, KDD, 785-794  [8]
"""
from typing import Dict, List, Tuple

import numpy as np
from sklearn.linear_model import LinearRegression

from src.trainer import compute_metrics


def _build_senior_feature(
    X: np.ndarray,
    feature_names: List[str],
    scaler
) -> np.ndarray:
    """
    构造学长基准的单一特征: (BP-RP) × tan(z)。

    忠实复现学长 fit_data_3.py 的做法:
        x_tan = (bp - rp) * tan(sita_rad)
        a2, a1 = curve_fit(f_1, x_tan, y_dec_oc)
    即: DCR = a1 + a2 × (BP-RP) × tan(ZD)  (公式 5-2)

    先反标准化恢复原始物理值，再计算交互项。
    LinearRegression 不要求输入标准化，因此直接使用原始值。
    """
    if scaler is not None and "color_index" in feature_names and "tan_z" in feature_names:
        # 反标准化→原始空间→计算交互项 (与学长代码完全一致)
        X_raw = scaler.inverse_transform(X)
        color_raw = X_raw[:, feature_names.index("color_index")]
        tan_z_raw = X_raw[:, feature_names.index("tan_z")]
        return (color_raw * tan_z_raw).reshape(-1, 1)
    elif "color_index" in feature_names and "tan_z" in feature_names:
        # Fallback (无 scaler): 标准化列相乘，精度较低
        return (
            X[:, feature_names.index("color_index")]
            * X[:, feature_names.index("tan_z")]
        ).reshape(-1, 1)
    else:
        raise ValueError("Senior baseline 需要 color_index 和 tan_z 特征")


def train_baselines(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    feature_names: List[str],
    scaler=None,
) -> Tuple[Dict[str, Dict[str, float]], LinearRegression]:
    """
    训练三个基准模型，返回 (评估指标字典, 全特征线性回归模型)。

    基准模型:
        1. Senior's Baseline (1-var OLS): 忠实复现学长公式 5-2
           DCR = a1 + a2 × (BP-RP) × tan(ZD)，原始空间单一回归量。
        2. Full Linear Regression: 使用全部特征。
        3. XGBoost (Chen & Guestrin, 2016 [8]): 机器学习基准。
    """
    results: Dict[str, Dict[str, float]] = {}

    # ── Baseline 1: 学长基准 (忠实复现公式 5-2) ──
    X_senior_train = _build_senior_feature(X_train, feature_names, scaler)
    X_senior_test = _build_senior_feature(X_test, feature_names, scaler)

    senior_model = LinearRegression()
    senior_model.fit(X_senior_train, y_train)
    y_pred_senior = senior_model.predict(X_senior_test)
    senior_key = "Senior's Baseline"
    results[senior_key] = compute_metrics(y_test, y_pred_senior)
    senior_m = results[senior_key]

    print(f"\n  [Baseline 1] Senior's Baseline (学长公式 5-2, 1-var OLS):")
    print(f"    公式: DCR = a1 + a2 × (BP-RP) × tan(ZD)")
    print(f"    a1 (intercept) = {senior_model.intercept_:+.6f}")
    print(f"    a2 (coef)      = {senior_model.coef_[0]:+.6f}")
    print(f"    RMSE={senior_m['rmse']:.6f}, "
          f"MAE={senior_m['mae']:.6f}, "
          f"R²={senior_m['r2']:.4f}")

    # ── Baseline 2: 全特征线性回归 ──
    lr_model = LinearRegression()
    lr_model.fit(X_train, y_train)
    y_pred_lr = lr_model.predict(X_test)
    results["Full Linear Reg."] = compute_metrics(y_test, y_pred_lr)

    n_feat = len(feature_names)
    print(f"\n  [Baseline 2] Full Linear Regression ({n_feat} features):")
    print(f"    RMSE={results['Full Linear Reg.']['rmse']:.6f}, "
          f"MAE={results['Full Linear Reg.']['mae']:.6f}, "
          f"R²={results['Full Linear Reg.']['r2']:.4f}")
    print(f"    回归系数:")
    for name, coef in zip(feature_names, lr_model.coef_):
        print(f"      {name:>16s}: {coef:+.6f}")
    print(f"      {'intercept':>16s}: {lr_model.intercept_:+.6f}")

    # ── Baseline 3: XGBoost (Chen & Guestrin, 2016 [8]) ──
    try:
        from xgboost import XGBRegressor
        xgb_model = XGBRegressor(
            n_estimators=200, max_depth=5, learning_rate=0.1,
            subsample=0.8, colsample_bytree=0.8,
            random_state=42, verbosity=0
        )
        xgb_model.fit(X_train, y_train)
        y_pred_xgb = xgb_model.predict(X_test)
        results["XGBoost"] = compute_metrics(y_test, y_pred_xgb)
        print(f"\n  [Baseline 3] XGBoost:")
        print(f"    RMSE={results['XGBoost']['rmse']:.6f}, "
              f"MAE={results['XGBoost']['mae']:.6f}, "
              f"R²={results['XGBoost']['r2']:.4f}")
    except ImportError:
        print("\n  [警告] XGBoost 未安装，跳过。")

    return results, lr_model
