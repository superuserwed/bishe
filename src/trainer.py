# -*- coding: utf-8 -*-
"""
训练与评估模块：训练循环、早停机制、指标计算。
"""
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import r2_score


class EarlyStopping:
    """
    早停机制：监控验证集 loss，连续 patience 个 epoch 无改善则停止训练。
    同时保存验证集 loss 最低时的模型权重，训练结束后自动恢复最优状态。
    """

    def __init__(self, patience: int = 20, min_delta: float = 1e-7):
        self.patience   = patience
        self.min_delta  = min_delta
        self.best_loss  = float("inf")
        self.counter    = 0
        self.best_state: Optional[dict] = None

    def step(self, val_loss: float, model: nn.Module) -> bool:
        """返回 True 表示应停止训练。"""
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss  = val_loss
            self.counter    = 0
            # 深拷贝当前最优权重
            self.best_state = {
                k: v.clone() for k, v in model.state_dict().items()
            }
        else:
            self.counter += 1
        return self.counter >= self.patience

    def restore_best(self, model: nn.Module) -> None:
        """将模型权重恢复到验证集 loss 最低时的状态。"""
        if self.best_state is not None:
            model.load_state_dict(self.best_state)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device
) -> float:
    """执行一个 epoch 的训练，返回平均 loss。"""
    model.train()
    total_loss, n_batches = 0.0, 0
    for X_batch, y_batch in loader:
        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)
        optimizer.zero_grad()
        y_pred = model(X_batch)
        loss = criterion(y_pred, y_batch)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        n_batches += 1
    return total_loss / n_batches


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device
) -> Tuple[float, np.ndarray, np.ndarray]:
    """在验证/测试集上评估，返回 (avg_loss, y_true, y_pred)。"""
    model.eval()
    total_loss, n_batches = 0.0, 0
    all_true, all_pred = [], []
    for X_batch, y_batch in loader:
        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)
        y_pred = model(X_batch)
        loss = criterion(y_pred, y_batch)
        total_loss += loss.item()
        n_batches += 1
        all_true.append(y_batch.cpu().numpy())
        all_pred.append(y_pred.cpu().numpy())
    return (
        total_loss / n_batches,
        np.concatenate(all_true),
        np.concatenate(all_pred),
    )


def compute_metrics(
    y_true: np.ndarray, y_pred: np.ndarray
) -> Dict[str, float]:
    """计算 RMSE, MAE, R², Pearson r。"""
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    mae = float(np.mean(np.abs(y_true - y_pred)))
    r2 = float(r2_score(y_true, y_pred))
    pearson_r = float(np.corrcoef(y_true, y_pred)[0, 1])
    return {"rmse": rmse, "mae": mae, "r2": r2, "pearson_r": pearson_r}
