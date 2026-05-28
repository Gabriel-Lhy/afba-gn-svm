"""
reproduce.py — 复现 AFBA-GN 论文核心实验
===========================================
在 MNIST 01 和 Splice 数据集上对比四种加速算法：
  FBA / FISTA / AFBA-CD / AFBA-GN

用法:
    python reproduce.py --dataset mnist01  --maxit 3000
    python reproduce.py --dataset splice    --maxit 3000
"""

import argparse
import time
from pathlib import Path

import numpy as np

from src.data import load_libsvm, apply_rff, standardize, dataset_config
from src.optimizer import Problem, estimate_lipschitz, run


def main():
    ROOT = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description="Reproduce AFBA-GN paper experiments")
    ap.add_argument("--dataset", choices=["mnist01", "splice"], default="mnist01")
    ap.add_argument("--maxit", type=int, default=3000)
    ap.add_argument("--eval_every", type=int, default=20)
    ap.add_argument("--rff_dim", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit_train", type=int, default=0,
                    help="Truncate training set (0=use all)")
    args = ap.parse_args()

    # ---------- 加载数据 ----------
    cfg = dataset_config(args.dataset, ROOT)
    Xtr, ytr = load_libsvm(cfg["train_path"])
    Xte, yte = load_libsvm(cfg["test_path"], n_features=Xtr.shape[1])

    if args.limit_train and args.limit_train < Xtr.shape[0]:
        Xtr, ytr = Xtr[:args.limit_train], ytr[:args.limit_train]

    if cfg["standardize"]:
        Xtr, Xte = standardize(Xtr, Xte)

    # ---------- RFF 核近似 ----------
    Xtr_phi, Xte_phi = apply_rff(
        Xtr, Xte, gamma=cfg["gamma"],
        n_components=args.rff_dim, seed=args.seed
    )

    # ---------- 步长估计 ----------
    t0 = time.time()
    B2 = estimate_lipschitz(Xtr_phi, ytr, iters=30, seed=args.seed)
    beta = 1.0 / (2.0 * B2)
    print(f"[DATA] {args.dataset}: train={Xtr_phi.shape}, test={Xte_phi.shape}")
    print(f"[RFF]  dim={args.rff_dim}, γ={cfg['gamma']}, λ={cfg['lam']}")
    print(f"[STEP] ||B||²≈{B2:.3e} → β={beta:.3e} ({time.time()-t0:.1f}s)")

    prob = Problem(
        Xtr=Xtr_phi, ytr=ytr, Xte=Xte_phi, yte=yte,
        lam=cfg["lam"], beta=beta
    )

    # ---------- 四种算法对比 ----------
    for method in ["fba", "fista", "cd", "gn"]:
        w, logs = run(prob, args.maxit, method, eval_every=args.eval_every)
        k, F, tr, te = logs[-1]
        print(f"[{method.upper():>5}] iter={k:>4}  "
              f"F={F:.4e}  train={tr:.4f}  test={te:.4f}")

    print("Done.")


if __name__ == "__main__":
    main()
