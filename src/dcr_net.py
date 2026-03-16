# -*- coding: utf-8 -*-
"""
DCRNet 全连接神经网络模型定义。

参考:
    LeCun Y et al., 2015, Nature, 521, 436  [6]
    Gómez C et al., 2020, A&A, 641, A163    [7]
"""
from typing import List, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset


class DCRDataset(Dataset):
    """将 NumPy 数组封装为 PyTorch Dataset。"""

    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx: int):
        return self.X[idx], self.y[idx]


class DCRNet(nn.Module):
    """
    全连接神经网络 (LeCun et al., 2015 [6])。
    架构: Input → [Linear → BatchNorm → ReLU → Dropout] × N → Output(1)
    天文领域 DNN 应用参考 Gómez et al. (2020) [7]。
    """

    def __init__(
        self,
        input_dim: int = 3,
        hidden_dims: Optional[List[int]] = None,
        dropout_rate: float = 0.2
    ):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [128, 64, 32]
        layers: List[nn.Module] = []
        prev_dim = input_dim
        for h_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, h_dim),
                nn.BatchNorm1d(h_dim),
                nn.ReLU(),
                nn.Dropout(p=dropout_rate),
            ])
            prev_dim = h_dim
        layers.append(nn.Linear(prev_dim, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # squeeze(-1): (batch, 1) → (batch,)，与 y_batch shape 对齐
        return self.network(x).squeeze(-1)
