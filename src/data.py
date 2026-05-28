"""
data.py — 数据加载与 RFF 核近似
================================
支持 MNIST 01 和 Splice 二分类数据集，
通过 Random Fourier Features 近似 RBF 核。
"""

from pathlib import Path
from typing import Optional

import numpy as np
from sklearn.datasets import load_svmlight_file
from sklearn.kernel_approximation import RBFSampler
from sklearn.preprocessing import StandardScaler


def load_libsvm(path: Path, n_features: Optional[int] = None):
    """
    加载 libsvm 格式的二分类数据。

    Returns
    -------
    X : np.ndarray, shape (N, d), dtype=float64
    y : np.ndarray, shape (N,), dtype=float64
        标签为 +1 / -1
    """
    X, y = load_svmlight_file(str(path), n_features=n_features)
    X = X.toarray().astype(np.float64)
    y = y.astype(np.float64)
    y = np.where(y > 0, 1.0, -1.0)
    return X, y


def apply_rff(Xtr: np.ndarray, Xte: np.ndarray,
              gamma: float, n_components: int = 2000,
              seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """
    Random Fourier Features 核近似。

    Parameters
    ----------
    Xtr, Xte : np.ndarray
        训练/测试原始特征
    gamma : float
        RBF 核参数 γ，越小越平滑
    n_components : int
        RFF 维度
    seed : int

    Returns
    -------
    Xtr_phi, Xte_phi : np.ndarray
        变换后的特征，shape (N, n_components)
    """
    rff = RBFSampler(gamma=gamma, n_components=n_components, random_state=seed)
    Xtr_phi = rff.fit_transform(Xtr).astype(np.float64)
    Xte_phi = rff.transform(Xte).astype(np.float64)
    return Xtr_phi, Xte_phi


def standardize(Xtr: np.ndarray, Xte: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """零均值单位方差标准化。"""
    sc = StandardScaler()
    Xtr = sc.fit_transform(Xtr)
    Xte = sc.transform(Xte)
    return Xtr, Xte


def make_Z(X: np.ndarray) -> np.ndarray:
    """追加 bias 列 (全 1)。"""
    return np.hstack([X, np.ones((X.shape[0], 1), dtype=np.float64)])


def dataset_config(name: str, root: Path) -> dict:
    """
    数据集预设参数。

    Returns
    -------
    dict with keys: train_path, test_path, gamma, lam, standardize
    """
    configs = {
        "mnist01": {
            "train_path": root / "mnist01_train.svm",
            "test_path":  root / "mnist01_test.svm",
            "gamma": 2.0 ** (-5),
            "lam": 20.0,
            "standardize": False,
        },
        "splice": {
            "train_path": root / "splice.txt",
            "test_path":  root / "splice.t",
            "gamma": 2.0 ** (-5),
            "lam": 2.0 ** (-7),
            "standardize": True,
        },
    }
    if name not in configs:
        raise ValueError(f"Unknown dataset: {name}. Choose from {list(configs.keys())}")
    return configs[name]
