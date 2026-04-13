# -*- coding: utf-8 -*-
"""
数据预处理管道：特征工程、异常值剔除、标准化与划分。
"""
from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def preprocess_features(df: pd.DataFrame) -> pd.DataFrame:
    """构造物理驱动的衍生特征: tan_z，以及可选的 P_over_T。"""
    df_out = df.copy()
    # tan(z): 大气折射的主导非线性因子 (Stone, 1996 [1])
    df_out["tan_z"] = np.tan(np.deg2rad(df_out["zenith_distance"]))
    # 交互特征: DCR ∝ Δn(λ) × tan(z) (Stone, 1996 [1])
    # 显式编码物理公式中的乘法关系，避免 FCNN 需多层近似
    if "bp_g" in df_out.columns:
        df_out["bp_g_tan_z"] = df_out["bp_g"] * df_out["tan_z"]
    if "g_rp" in df_out.columns:
        df_out["g_rp_tan_z"] = df_out["g_rp"] * df_out["tan_z"]
    # 学长公式 (薛正炀, 公式5-2): DCR = a1 + a2 × (BP-RP) × tan(z)
    # 在原始空间预计算交互项，避免标准化后相乘导致物理含义失真
    if "color_index" in df_out.columns:
        df_out["color_tan_z"] = df_out["color_index"] * df_out["tan_z"]
    # P/T: Gladstone-Dale 关系 (Stone, 1996 [1])，仅在气象数据存在时构造
    if "pressure" in df_out.columns and "temperature" in df_out.columns:
        df_out["P_over_T"] = (
            df_out["pressure"] / (df_out["temperature"] + 273.15)
        )
    # 滤光片类型 One-Hot 编码: 不同波段的有效波长不同，DCR 强度差异显著
    if "filter_type" in df_out.columns:
        for ft in ["N", "B", "I", "R"]:
            df_out[f"filter_{ft}"] = (df_out["filter_type"] == ft).astype(float)
    return df_out


def remove_outliers(
    df: pd.DataFrame,
    columns: List[str],
    method: str = "iqr",
    iqr_factor: float = 1.5
) -> pd.DataFrame:
    """基于 IQR 准则剔除异常值。"""
    n_before = len(df)
    mask = pd.Series(True, index=df.index)
    for col in columns:
        q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        iqr = q3 - q1
        col_mask = (
            (df[col] >= q1 - iqr_factor * iqr)
            & (df[col] <= q3 + iqr_factor * iqr)
        )
        n_out = (~col_mask).sum()
        if n_out > 0:
            print(f"    [IQR] '{col}': 剔除 {n_out} 个异常值")
        mask &= col_mask
    df_clean = df[mask].reset_index(drop=True)
    print(f"    [IQR] 总计剔除 {n_before - len(df_clean)} / {n_before} 样本 "
          f"({(n_before - len(df_clean)) / n_before * 100:.1f}%)")
    return df_clean


def split_and_scale(
    df: pd.DataFrame,
    feature_columns: List[str],
    target_column: str = "dcr_offset",
    val_size: float = 0.15,
    test_size: float = 0.15,
    random_seed: int = 42
) -> Tuple[np.ndarray, np.ndarray, np.ndarray,
           np.ndarray, np.ndarray, np.ndarray, StandardScaler]:
    """
    标准化特征并按 70/15/15 划分训练/验证/测试集。
    关键: StandardScaler 仅在训练集上 fit，防止数据泄露。
    验证集用于 LR Scheduler 和 EarlyStopping，测试集仅用于最终评估。
    """
    X = df[feature_columns].values
    y = df[target_column].values
    # 第一刀: 切出测试集
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_seed
    )
    # 第二刀: 从剩余数据中切出验证集
    val_ratio = val_size / (1.0 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval, test_size=val_ratio, random_state=random_seed
    )
    # 仅在训练集上 fit，避免数据泄露
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val   = scaler.transform(X_val)
    X_test  = scaler.transform(X_test)
    return X_train, X_val, X_test, y_train, y_val, y_test, scaler
