# -*- coding: utf-8 -*-
"""
数据加载模块：真实观测数据读取 & 模拟数据生成。
"""
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd

from src.physics import compute_dcr_offset


def _is_numeric(s: str) -> bool:
    """判断字符串是否为数值，用于区分 Header 行与星数据行。"""
    try:
        float(s)
        return True
    except ValueError:
        return False


def load_real_data(data_dir: str) -> pd.DataFrame:
    """
    从学长处理后的 single_file 格式文件中读取真实观测数据。

    文件格式（每个 .txt 对应一次曝光）:
        Header 行（空格分隔）:
            Col0: fits文件名  Col1: 参考星数  Col2-4: 年月日
            Col5-7: 时分秒    Col8: 曝光时间  Col9: JD
            Col10: zenith_distance (°)
        星数据行（空格分隔，14列或15列）:
            Col0: Gaia源ID  Col1-2: x,y像素  Col3-4: RA,DEC(°)
            Col5: Gmag  Col6-7: 自行  Col8-9: 像素偏移
            Col10: O-C RA (arcsec)   ← ra_oc
            Col11: O-C DEC (arcsec)  ← dec_oc (目标变量，DCR 主方向)
            Col12: BP mag            ← 与 Col13 之差为颜色指数
            Col13: RP mag

    返回 DataFrame，列: exposure_id, zenith_distance, color_index, bp_g, g_rp,
                       g_mag, ra_oc, dec_oc
    """
    records: List[dict] = []
    data_path = Path(data_dir)
    txt_files = sorted(data_path.rglob("*.txt"))

    if not txt_files:
        raise FileNotFoundError(f"在 {data_dir} 下未找到任何 .txt 文件")

    for txt_file in txt_files:
        zenith_distance: Optional[float] = None
        try:
            with open(txt_file, mode="r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    tokens = line.strip().split()
                    if not tokens:
                        continue
                    # Header 行: 首列是 fits 文件名（非数值）
                    if not _is_numeric(tokens[0]) and len(tokens) >= 11:
                        try:
                            zenith_distance = float(tokens[10])
                        except (ValueError, IndexError):
                            continue
                    # 星数据行: 首列是 Gaia 整数 ID，14列(apophis) 或 15列(a472等新数据)
                    elif _is_numeric(tokens[0]) and len(tokens) in (14, 15):
                        if zenith_distance is None:
                            continue
                        try:
                            g_mag = float(tokens[5])
                            bp = float(tokens[12])
                            rp = float(tokens[13])
                            records.append({
                                "exposure_id":     txt_file.name,
                                "zenith_distance": zenith_distance,
                                "color_index":     bp - rp,   # BP-RP: 传统单色指数
                                "bp_g":            bp - g_mag, # BP-G:  蓝端色梯度，DCR 最敏感区间
                                "g_rp":            g_mag - rp, # G-RP:  红端色梯度
                                "g_mag":           g_mag,      # G 星等，信噪比代理量
                                "ra_oc":           float(tokens[10]),
                                "dec_oc":          float(tokens[11]),
                            })
                        except ValueError:
                            continue
        except OSError:
            continue

    df = pd.DataFrame(records)
    n_files = len(txt_files)
    print(f"  [真实数据] 读取完成: {len(df):,} 个星-曝光对，"
          f"来自 {n_files} 个曝光文件")
    return df


def generate_mock_data(
    n_samples: int = 5000,
    random_seed: Optional[int] = 42
) -> pd.DataFrame:
    """
    生成符合 DCR 物理规律的模拟观测数据集。
    假设几何畸变已校正 (Zheng et al., 2021 [10])，残差仅含 DCR 分量。
    """
    rng = np.random.default_rng(seed=random_seed)

    zenith_distance = rng.uniform(0.0, 85.0, n_samples)
    color_index = rng.uniform(-0.5, 2.0, n_samples)        # Gaia DR3 [3] BP-RP
    pressure = rng.normal(750.0, 10.0, n_samples)           # hPa
    temperature = rng.normal(15.0, 5.0, n_samples)          # °C

    # Stone (1996, 2002) 完整物理公式
    dcr_signal = compute_dcr_offset(
        zenith_distance, color_index, pressure, temperature
    )
    noise = rng.normal(0.0, 0.005, n_samples)               # ~5 mas 观测误差
    dcr_offset = dcr_signal + noise

    return pd.DataFrame({
        "zenith_distance": zenith_distance,
        "color_index": color_index,
        "pressure": pressure,
        "temperature": temperature,
        "dcr_offset": dcr_offset,
    })
