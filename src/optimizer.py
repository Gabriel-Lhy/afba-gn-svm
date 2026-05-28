"""
optimizer.py — 优化器核心
==========================
四种加速前向后向算法的统一实现：
  FBA / FISTA / AFBA-CD / AFBA-GN

前向后向分裂 (Forward-Backward Splitting):
  v_k = w_k + θ_k · (w_k - w_{k-1})       # 外推（动量）
  w_{k+1} = prox_{λβ}(v_k - β·∇f(v_k))    # 梯度步 + 近端算子
"""

import numpy as np
from dataclasses import dataclass
from typing import Optional

from . import momentum
from .loss import value as loss_value, gradient as loss_grad
from .prox import l1 as prox_l1
from .data import make_Z


@dataclass
class Problem:
    """优化问题描述。"""
    Xtr: np.ndarray       # (N, d) 训练特征 (已含 bias 列)
    ytr: np.ndarray       # (N,)  标签 ±1
    Xte: np.ndarray
    yte: np.ndarray
    lam: float            # L1 正则化系数
    beta: float           # 步长（= 1/(2·||B||²)）


def estimate_lipschitz(X: np.ndarray, y: np.ndarray,
                       iters: int = 30, seed: int = 0) -> float:
    """
    用幂迭代估计 ||B||²，其中 B = diag(y) · [X, 1]。

    用于安全步长选择：β = 1 / (2 · ||B||²)
    """
    rng = np.random.default_rng(seed)
    Z = make_Z(X)
    v = rng.standard_normal(Z.shape[1])
    v /= np.linalg.norm(v) + 1e-12

    for _ in range(iters):
        Bv = y * (Z @ v)
        BtBv = Z.T @ (y * Bv)
        v = BtBv / (np.linalg.norm(BtBv) + 1e-12)

    Bv = y * (Z @ v)
    num = float(Bv @ Bv)
    den = float(v @ v)
    return num / (den + 1e-12)


def accuracy(X: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
    """分类准确率。"""
    Z = make_Z(X)
    pred = np.where((Z @ w) >= 0.0, 1.0, -1.0)
    return float(np.mean(pred == y))


def objective(X: np.ndarray, y: np.ndarray, w: np.ndarray, lam: float) -> float:
    """目标函数值 = loss + λ·||w[:-1]||₁。"""
    Z = make_Z(X)
    u = y * (Z @ w)
    return loss_value(u) + lam * float(np.sum(np.abs(w[:-1])))


def run(prob: Problem, maxit: int, method: str,
        alpha_cd: float = 3.01,
        gn_a: float = 1/2.01, gn_b: float = 5.0,
        gn_omega: float = 1.0,
        eval_every: int = 10) -> tuple[np.ndarray, list]:
    """
    运行指定的优化算法。

    Parameters
    ----------
    prob : Problem
    maxit : int
        最大迭代次数
    method : str
        "fba" / "fista" / "cd" / "gn"
    alpha_cd, gn_a, gn_b, gn_omega : float
        各方法的超参数
    eval_every : int
        每隔多少轮记录一次

    Returns
    -------
    w : np.ndarray
        最终权重
    logs : list of (iteration, F_value, train_acc, test_acc)
    """
    d = prob.Xtr.shape[1] + 1  # +1 for bias
    wk_1 = np.zeros(d)
    wk = np.zeros(d)

    t_prev = 1.0
    logs = []

    for k in range(1, maxit + 1):
        ml = method.lower()
        if ml == "fba":
            theta = momentum.fba()
        elif ml == "fista":
            t, theta = momentum.fista(t_prev)
            t_prev = t
        elif ml == "cd":
            theta = momentum.cd(k, alpha_cd)
        elif ml == "gn":
            theta = momentum.gn(k, gn_a, gn_b, gn_omega)
        else:
            raise ValueError(f"Unknown method: {method}")

        # 外推
        vk = wk + theta * (wk - wk_1)

        # 梯度步
        Z = make_Z(prob.Xtr)
        u = prob.ytr * (Z @ vk)
        gu = loss_grad(u)
        grad = Z.T @ (prob.ytr * gu)

        # 近端步
        wk1 = prox_l1(vk - prob.beta * grad, prob.beta * prob.lam)

        wk_1, wk = wk, wk1

        if k % eval_every == 0 or k == 1:
            F = objective(prob.Xtr, prob.ytr, wk, prob.lam)
            tr = accuracy(prob.Xtr, prob.ytr, wk)
            te = accuracy(prob.Xte, prob.yte, wk)
            logs.append((k, F, tr, te))

    return wk, logs
