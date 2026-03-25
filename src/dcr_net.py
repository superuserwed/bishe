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


class _ResBlock(nn.Module):
    """残差块: LeakyReLU( BN(Linear(x)) + skip(x) ) → Dropout。"""

    def __init__(self, in_dim: int, out_dim: int, dropout_rate: float):
        super().__init__()
        self.fc = nn.Linear(in_dim, out_dim)
        self.bn = nn.BatchNorm1d(out_dim)
        self.act = nn.LeakyReLU(0.1)
        self.drop = nn.Dropout(p=dropout_rate)
        # 维度不匹配时用线性投影做 skip connection
        self.skip = nn.Linear(in_dim, out_dim) if in_dim != out_dim else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.bn(self.fc(x)) + self.skip(x))
        return self.drop(out)


class DCRNet(nn.Module):
    """
    带残差连接的全连接神经网络 (LeCun et al., 2015 [6]; He et al., 2016)。
    架构: Input → [ResBlock] × N → Dropout → Output(1)
    残差连接缓解深层网络梯度退化，LeakyReLU 避免神经元死亡。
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
        blocks: List[nn.Module] = []
        prev_dim = input_dim
        for h_dim in hidden_dims:
            blocks.append(_ResBlock(prev_dim, h_dim, dropout_rate))
            prev_dim = h_dim
        self.blocks = nn.ModuleList(blocks)
        self.head = nn.Linear(prev_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            x = block(x)
        # squeeze(-1): (batch, 1) → (batch,)，与 y_batch shape 对齐
        return self.head(x).squeeze(-1)
