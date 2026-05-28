"""
momentum.py — 加速动量参数 θ 的计算
=====================================
三种加速方案的外推系数：

  FBA:   θ = 0                          (无加速)
  FISTA: θ_k = (t_{k-1} - 1) / t_k     (Nesterov 1983)
  CD:    θ_k = (k-1)/(k + α - 1)       (Chambolle-Dong 2015)
  GN:    θ_k = f(k-1)/f(k),            (广义 Nesterov, 论文核心贡献)
         其中 f(k) = a·k^ω + b
"""

import math


def fba() -> float:
    """无加速。"""
    return 0.0


def fista(t_prev: float) -> tuple[float, float]:
    """
    Nesterov 加速。

    Returns
    -------
    (t_new, theta) : (float, float)
        t_new 用于下一轮迭代
    """
    t = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t_prev * t_prev))
    theta = (t_prev - 1.0) / t
    return t, theta


def cd(k: int, alpha: float = 3.01) -> float:
    """
    Chambolle-Dong 式加速。
    θ_k = (k - 1) / (k + α - 1)
    """
    return (k - 1.0) / (k + alpha - 1.0)


def gn(k: int, a: float, b: float, omega: float = 1.0) -> float:
    """
    广义 Nesterov 加速（论文核心方法 AFBA-GN）。
    f(k) = a · k^ω + b
    θ_k = f(k-1) / f(k)
    """
    f_prev = a * ((k - 1) ** omega) + b
    f_curr = a * (k ** omega) + b
    return (f_prev - 1.0) / f_curr
