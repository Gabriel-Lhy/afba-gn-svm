"""
loss.py — Smoothed Hinge Loss for SVM
=======================================
L(w) = Σ max(0, 1 - y_i*(x_i·w))²
梯度: ∂L/∂w = -2 Σ y_i*x_i * max(0, 1 - y_i*(x_i·w))
"""

import numpy as np


def value(u: np.ndarray) -> float:
    """
    平滑 hinge loss 值。
    u = y * (X·w), 对每个样本: 若 u_i < 1 则累加 (1-u_i)²
    """
    mask = u < 1.0
    r = 1.0 - u[mask]
    return float(np.sum(r * r))


def gradient(u: np.ndarray) -> np.ndarray:
    """
    平滑 hinge loss 对 u 的梯度。
    对每个样本: 若 u_i < 1 则梯度 = 2*(u_i - 1), 否则 0
    """
    g = np.zeros_like(u)
    mask = u < 1.0
    g[mask] = 2.0 * (u[mask] - 1.0)
    return g
