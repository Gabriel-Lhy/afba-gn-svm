# AFBA-GN: Accelerated Forward-Backward Algorithm with Generalized Nesterov Momentum

[![Python](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

复现论文 [*"Convergence rate of a new accelerated forward-backward algorithm with generalized Nesterov momentum for sparse SVM"*](IJNAM_ConvRateMomentum.pdf)（IJNAM）中提出的 **AFBA-GN** 优化算法。

## 方法简介

前向后向分裂（Forward-Backward Splitting）是求解"光滑损失 + 非光滑正则项"问题的标准方法。AFBA-GN 的核心贡献是一种**广义 Nesterov 动量外推**：

$$v_k = w_k + \theta_k \cdot (w_k - w_{k-1})$$

其中 $\theta_k = \frac{f(k-1)}{f(k)}$，$f(k) = a \cdot k^\omega + b$。

当 $(a,b,\omega) = (1,0,1)$ 时退化为经典 Nesterov 加速；调整 $b > 0$ 可以抑制震荡、提升收敛稳定性。论文在理论和实验上都证明了 AFBA-GN 优于传统方法。

本项目在 **L1-正则化 SVM**（平滑 hinge loss + RFF 核近似）上复现了四种算法的对比：

| 算法 | 动量方案 | 来源 |
|------|---------|------|
| FBA | 无 | 基准线 |
| FISTA | $\theta_k = (t_{k-1}-1)/t_k$ | Nesterov (1983) |
| AFBA-CD | $\theta_k = (k-1)/(k+\alpha-1)$ | Chambolle & Dong (2015) |
| **AFBA-GN** | $\theta_k = f(k-1)/f(k)$ | **论文核心贡献** |

## 实验结果

### MNIST (0 vs 1)

![fig_mnist01](fig_mnist01.png)

### Splice

![fig_splice](fig_splice.png)

## 快速开始

```bash
# 安装依赖
pip install -r requirements.txt

# 复现数值结果
python reproduce.py --dataset mnist01
python reproduce.py --dataset splice

# 生成论文风格收敛曲线图
python plot_paper.py --dataset mnist01
python plot_paper.py --dataset splice
```

## 项目结构

```
├── src/
│   ├── loss.py          # 平滑 hinge loss 值 & 梯度
│   ├── prox.py          # L1 近端算子（软阈值）
│   ├── momentum.py      # 四种加速方案的 θ_k 计算
│   ├── optimizer.py     # 前向后向分裂统一框架
│   └── data.py          # 数据加载 + RFF 核近似
├── reproduce.py         # 复现入口：四种算法对比
├── plot_paper.py        # 生成论文风格收敛曲线图
├── requirements.txt
└── IJNAM_ConvRateMomentum.pdf   # 原始论文
```

## 数学细节

**优化问题**（L1-SVM + RFF 核近似）：

$$\min_{w,b} \sum_{i=1}^{N} \max(0, 1 - y_i(\phi(x_i)^\top w + b))^2 + \lambda \|w\|_1$$

其中 $\phi(x)$ 是 Random Fourier Features 映射，近似 RBF 核 $K(x,z) = \exp(-\gamma\|x-z\|^2)$。

**前向后向迭代**（第 k 步）：

1. 外推: $v_k = w_k + \theta_k(w_k - w_{k-1})$
2. 梯度步: $\tilde{w} = v_k - \beta \nabla f(v_k)$
3. 近端步: $w_{k+1} = \text{prox}_{\lambda\beta\|\cdot\|_1}(\tilde{w})$

步长 $\beta = 1/(2\|B\|^2)$ 通过幂迭代估计，保证收敛。

## 参考文献

- 论文原文: *Convergence rate of a new accelerated forward-backward algorithm with generalized Nesterov momentum for sparse SVM*, IJNAM.
- Beck, A. & Teboulle, M. (2009). *A Fast Iterative Shrinkage-Thresholding Algorithm*. SIAM J. Imaging Sciences.
- Chambolle, A. & Dong, C. (2015). *Convergence rates of AFBA*. Unpublished note.
- Rahimi, A. & Recht, B. (2007). *Random Features for Large-Scale Kernel Machines*. NeurIPS.

## License

MIT
