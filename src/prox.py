"""
prox.py — L1 Proximal Operator
================================
prox_{λ·||·||₁}(v) = sign(v) · max(|v| - λ, 0)

bias 项（w 的最后一维）不做 L1 正则化。
"""

import numpy as np


def l1(v: np.ndarray, threshold: float) -> np.ndarray:
    """
    L1 软阈值算子。w[-1]（bias）不受 L1 惩罚。

    Parameters
    ----------
    v : np.ndarray, shape (d+1,)
    threshold : float
        λ * step_size
    """
    w = v.copy()
    w0 = w[:-1]
    w[:-1] = np.sign(w0) * np.maximum(np.abs(w0) - threshold, 0.0)
    return w
