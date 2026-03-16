# -*- coding: utf-8 -*-
"""
大气色散折射 (DCR) 物理公式实现。

核心参考文献:
    Stone R C, 1996, PASP, 108, 1051  [1]
    Stone R C, 2002, PASP, 114, 1070  [2]
    Cardiel N et al., 2021, MNRAS, 507, 318  [5]
"""
import numpy as np


def _owens_refractivity(wavelength_um: np.ndarray) -> np.ndarray:
    """
    Owens (1967) 色散公式，计算标准状态下的空气折射率。
    被 Stone (1996) [1] Eq.1 引用，用于计算波长依赖的折射率。

    返回: (n_s - 1) × 10^6 (ppm)
    """
    # Stone (1996) [1] Eq.1: 干空气折射率的 Cauchy 色散展开
    sigma2 = (1.0 / wavelength_um) ** 2
    n_minus_1 = 64.328 + 29498.1 / (146.0 - sigma2) + 255.4 / (41.0 - sigma2)
    return n_minus_1


def _atmospheric_refractivity(
    n_s_ppm: np.ndarray,
    pressure: np.ndarray,
    temperature_celsius: np.ndarray
) -> np.ndarray:
    """
    Stone (1996) [1] Eq.2: Gladstone-Dale 缩放到实际大气条件。
    (n-1) = (n_s - 1) × (P / P_s) × (T_s / T)
    标准状态: P_s = 1013.25 hPa, T_s = 288.15 K
    """
    P_standard = 1013.25
    T_standard = 288.15
    T_kelvin = temperature_celsius + 273.15
    return n_s_ppm * (pressure / P_standard) * (T_standard / T_kelvin)


def _bprp_to_wavelength(color_index: np.ndarray) -> np.ndarray:
    """
    Cardiel et al. (2021) [5] Table 3: BP-RP → 有效波长经验关系。
    λ_eff ≈ 0.55 + 0.12 × (BP-RP)  (微米)
    """
    lambda_eff = 0.55 + 0.12 * color_index
    return np.clip(lambda_eff, 0.35, 1.0)


def compute_dcr_offset(
    zenith_distance: np.ndarray,
    color_index: np.ndarray,
    pressure: np.ndarray,
    temperature: np.ndarray,
    lambda_ref: float = 0.55
) -> np.ndarray:
    """
    Stone (2002) [2] DCR 公式完整实现。
    DCR = [n(λ_eff) - n(λ_ref)] × tan(z)

    Lin et al. (2020) [4] 采用类似策略对 CCD 观测做 DCR 系统修正。
    """
    lambda_eff = _bprp_to_wavelength(color_index)
    n_s_eff = _owens_refractivity(lambda_eff)
    n_s_ref = _owens_refractivity(np.full_like(lambda_eff, lambda_ref))
    n_eff = _atmospheric_refractivity(n_s_eff, pressure, temperature)
    n_ref = _atmospheric_refractivity(n_s_ref, pressure, temperature)
    # Δn 从 ppm 转换为 arcsec: ×10^-6 × 206265
    delta_n_arcsec = (n_eff - n_ref) * 1e-6 * 206265.0
    z_rad = np.deg2rad(zenith_distance)
    tan_z = np.tan(z_rad)
    return delta_n_arcsec * tan_z
