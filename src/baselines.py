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


def _build_senior_interaction(
    X: np.ndarray,
    feature_names: List[str]
) -> np.ndarray:
    """
    构造学长基准的交互特征: color_index × tan_z。
    学长论文的 DCR 修正公式: DCR = a1 + a2 × (color × tan(z))
    """
    color_col = X[:, feature_names.index("color_index")]
    tan_z_col = X[:, feature_names.index("tan_z")]
    return (color_col * tan_z_col).reshape(-1, 1)


def train_baselines(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    feature_names: List[str]
) -> Tuple[Dict[str, Dict[str, float]], LinearRegression]:
    """
    训练三个基准模型，返回 (评估指标字典, 全特征线性回归模型)。

    基准模型:
        1. Senior's Baseline (1-var OLS): DCR = a1 + a2 × (color × tan_z)
           严格复现学长论文的物理公式基准。
        2. Full Linear Regression: 使用全部特征。
        3. XGBoost (Chen & Guestrin, 2016 [8]): 机器学习基准。
    """
    results: Dict[str, Dict[str, float]] = {}

    # ── Baseline 1: 学长基准 (严格复现) ──
    X_senior_train = _build_senior_interaction(X_train, feature_names)
    X_senior_test = _build_senior_interaction(X_test, feature_names)

    senior_model = LinearRegression()
    senior_model.fit(X_senior_train, y_train)
    y_pred_senior = senior_model.predict(X_senior_test)
    senior_key = "Senior's Baseline"
    results[senior_key] = compute_metrics(y_test, y_pred_senior)
    senior_m = results[senior_key]

    print(f"\n  [Baseline 1] Senior's Baseline (学长物理公式):")
    print(f"    公式: DCR = a1 + a2 × (color_index × tan_z)")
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
