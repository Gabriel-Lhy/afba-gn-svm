"""
plot_paper.py — 生成论文风格收敛曲线图
=========================================
三种子图：(a) NOFV 收敛 (b) 训练准确率 (c) 测试准确率

用法:
    python plot_paper.py --dataset mnist01  --maxit 5000
    python plot_paper.py --dataset splice    --maxit 5000
"""

import argparse
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import numpy as np
import matplotlib.pyplot as plt

from src.data import load_libsvm, apply_rff, standardize, make_Z, dataset_config
from src.loss import value as loss_value, gradient as loss_grad
from src.prox import l1 as prox_l1
from src import momentum


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------

@dataclass
class Curve:
    label: str
    F: np.ndarray          # 目标函数值
    train_acc: np.ndarray
    test_acc: np.ndarray
    nofv: np.ndarray       # Normalized Objective Function Value


# ---------------------------------------------------------------------------
# 带全曲线记录的优化器（和 optimizer.run 类似，但记录每一步）
# ---------------------------------------------------------------------------

def run_curve(Xtr: np.ndarray, ytr: np.ndarray,
              Xte: np.ndarray, yte: np.ndarray,
              lam: float, beta: float,
              maxit: int, method: str,
              alpha_cd: float = 3.01,
              gn_a: float = 1/2.01, gn_b: float = 5.0,
              gn_omega: float = 1.0,
              Fref: float = None) -> Curve:
    """运行优化并记录完整收敛曲线。"""

    def objective(X, y, w):
        Z = make_Z(X)
        u = y * (Z @ w)
        return loss_value(u) + lam * float(np.sum(np.abs(w[:-1])))

    def accuracy(X, y, w):
        Z = make_Z(X)
        pred = np.where((Z @ w) >= 0.0, 1.0, -1.0)
        return float(np.mean(pred == y))

    d = Xtr.shape[1] + 1
    wk_1 = np.zeros(d)
    wk = np.zeros(d)

    F0 = objective(Xtr, ytr, wk)
    if Fref is None:
        Fref = F0

    F_list = np.empty(maxit + 1)
    tr_list = np.empty(maxit + 1)
    te_list = np.empty(maxit + 1)

    def record(i, w):
        F_list[i] = objective(Xtr, ytr, w)
        tr_list[i] = accuracy(Xtr, ytr, w)
        te_list[i] = accuracy(Xte, yte, w)

    record(0, wk)

    Ztr = make_Z(Xtr)
    t_prev = 1.0

    for k in range(1, maxit + 1):
        ml = method.lower()
        if ml == "fista":
            t, theta = momentum.fista(t_prev)
            t_prev = t
        elif ml == "cd":
            theta = momentum.cd(k, alpha_cd)
        elif ml == "gn":
            theta = momentum.gn(k, gn_a, gn_b, gn_omega)
        else:
            raise ValueError(f"Unknown method: {method}")

        vk = wk + theta * (wk - wk_1)
        u = ytr * (Ztr @ vk)
        grad = Ztr.T @ (ytr * loss_grad(u))
        wk1 = prox_l1(vk - beta * grad, beta * lam)
        wk_1, wk = wk, wk1
        record(k, wk)

    # NOFV = (F - Fref) / (F0 - Fref)
    denom = F0 - Fref if abs(F0 - Fref) > 1e-12 else 1.0
    nofv = (F_list - Fref) / denom
    nofv = np.maximum(nofv, 1e-12)

    return Curve(
        label=method, F=F_list, train_acc=tr_list,
        test_acc=te_list, nofv=nofv
    )


def compute_Fref(Xtr, ytr, lam, beta, iters=20000):
    """用长时间 FISTA 运行获得参考最小值 Fref。"""
    d = Xtr.shape[1] + 1
    wk_1 = np.zeros(d)
    wk = np.zeros(d)
    Ztr = make_Z(Xtr)
    t_prev = 1.0

    for k in range(1, iters + 1):
        t, theta = momentum.fista(t_prev)
        t_prev = t
        vk = wk + theta * (wk - wk_1)
        u = ytr * (Ztr @ vk)
        grad = Ztr.T @ (ytr * loss_grad(u))
        wk1 = prox_l1(vk - beta * grad, beta * lam)
        wk_1, wk = wk, wk1

    def objective(X, y, w):
        Z = make_Z(X)
        u = y * (Z @ w)
        return loss_value(u) + lam * np.sum(np.abs(w[:-1]))

    return objective(Xtr, ytr, wk)


# ---------------------------------------------------------------------------
# 论文风格绘图
# ---------------------------------------------------------------------------

def plot_figure(dataset: str, curves: List[Curve], out_path: Path,
                nofv_xmax: int, train_xmax: int, test_xmax: int):
    """三子图：NOFV 收敛 + 训练准确率 + 测试准确率"""

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))

    # (a) NOFV
    for c in curves:
        xs = np.arange(min(len(c.nofv), nofv_xmax + 1))
        axes[0].plot(xs, c.nofv[:len(xs)], label=c.label)
    axes[0].set_yscale("log")
    axes[0].set_xlim(0, nofv_xmax)
    axes[0].set_xlabel("Iteration")
    axes[0].set_ylabel("NOFV (log scale)")
    axes[0].set_title("(a) Convergence")
    axes[0].legend(fontsize=8)

    # (b) Train Accuracy
    for c in curves:
        xs = np.arange(min(len(c.train_acc), train_xmax + 1))
        axes[1].plot(xs, c.train_acc[:len(xs)], label=c.label)
    axes[1].set_xlim(0, train_xmax)
    axes[1].set_xlabel("Iteration")
    axes[1].set_ylabel("Train Accuracy")
    axes[1].set_title("(b) Training Accuracy")
    axes[1].legend(fontsize=8)

    # (c) Test Accuracy
    for c in curves:
        xs = np.arange(min(len(c.test_acc), test_xmax + 1))
        axes[2].plot(xs, c.test_acc[:len(xs)], label=c.label)
    axes[2].set_xlim(0, test_xmax)
    axes[2].set_xlabel("Iteration")
    axes[2].set_ylabel("Test Accuracy")
    axes[2].set_title("(c) Test Accuracy")
    axes[2].legend(fontsize=8)

    fig.suptitle(f"AFBA-GN on {dataset}", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[SAVED] {out_path.name}")


# ---------------------------------------------------------------------------
# 主程序
# ---------------------------------------------------------------------------

def main():
    ROOT = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["mnist01", "splice"], default="mnist01")
    ap.add_argument("--rff_dim", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--maxit", type=int, default=5000)
    ap.add_argument("--fref_it", type=int, default=20000,
                    help="Iterations for computing Fref via long FISTA run")
    args = ap.parse_args()

    # ---------- 加载数据 ----------
    cfg = dataset_config(args.dataset, ROOT)
    Xtr, ytr = load_libsvm(cfg["train_path"])
    Xte, yte = load_libsvm(cfg["test_path"], n_features=Xtr.shape[1])

    if cfg["standardize"]:
        Xtr, Xte = standardize(Xtr, Xte)

    Xtr_phi, Xte_phi = apply_rff(
        Xtr, Xte, gamma=cfg["gamma"],
        n_components=args.rff_dim, seed=args.seed
    )

    # ---------- 步长 ----------
    t0 = time.time()
    from src.optimizer import estimate_lipschitz
    B2 = estimate_lipschitz(Xtr_phi, ytr, iters=30, seed=args.seed)
    beta = 1.0 / (2.0 * B2)
    print(f"[DATA] {args.dataset}: train={Xtr_phi.shape}, test={Xte_phi.shape}")
    print(f"[RFF]  dim={args.rff_dim}, γ={cfg['gamma']}, λ={cfg['lam']}")
    print(f"[STEP] ||B||²≈{B2:.3e} → β={beta:.3e} ({time.time()-t0:.1f}s)")

    # ---------- Fref ----------
    print(f"[Fref] running long FISTA ({args.fref_it} iters)...")
    t0 = time.time()
    Fref = compute_Fref(Xtr_phi, ytr, cfg["lam"], beta, iters=args.fref_it)
    print(f"[Fref] {Fref:.6e} ({time.time()-t0:.1f}s)")

    # ---------- 各算法运行 ----------
    curves: List[Curve] = []

    # FISTA
    c = run_curve(Xtr_phi, ytr, Xte_phi, yte, cfg["lam"], beta,
                  args.maxit, "fista", Fref=Fref)
    c.label = "FISTA"
    curves.append(c)

    # AFBA-CD
    c = run_curve(Xtr_phi, ytr, Xte_phi, yte, cfg["lam"], beta,
                  args.maxit, "cd", alpha_cd=3.01, Fref=Fref)
    c.label = "AFBA-CD"
    curves.append(c)

    # AFBA-GN (两组参数)
    c = run_curve(Xtr_phi, ytr, Xte_phi, yte, cfg["lam"], beta,
                  args.maxit, "gn", gn_a=1/4, gn_b=0.0, Fref=Fref)
    c.label = r"AFBA-GN (a=1/4,b=0)"
    curves.append(c)

    c = run_curve(Xtr_phi, ytr, Xte_phi, yte, cfg["lam"], beta,
                  args.maxit, "gn", gn_a=1/2.01, gn_b=5.0, Fref=Fref)
    c.label = r"AFBA-GN (a=1/2.01,b=5)"
    curves.append(c)

    # ---------- 绘图 ----------
    if args.dataset == "mnist01":
        out_name = "fig_mnist01.png"
        nofv_xmax, train_xmax, test_xmax = 1000, 50, 50
    else:
        out_name = "fig_splice.png"
        nofv_xmax, train_xmax, test_xmax = 1000, 800, 500

    plot_figure(args.dataset, curves, ROOT / out_name,
                nofv_xmax, train_xmax, test_xmax)


if __name__ == "__main__":
    main()
