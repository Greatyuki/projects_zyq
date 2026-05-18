"""
同学A：底层算法与矩阵优化计算
智慧物流网络动态选址 —— K-means 核心算法
使用纯 NumPy 矩阵运算，不调用任何机器学习算法包
"""

import numpy as np


def compute_distance_matrix(X: np.ndarray, C: np.ndarray) -> np.ndarray:
    """
    利用展开公式高效计算距离平方矩阵：
        ||x_i - c_k||^2 = ||x_i||^2 + ||c_k||^2 - 2 * x_i @ c_k^T
    
    参数:
        X: 需求点坐标矩阵, shape = (N, d)
        C: 物流中心坐标矩阵, shape = (K, d)
    
    返回:
        D: 距离平方矩阵, shape = (N, K),  D[i, k] = ||x_i - c_k||^2
    """
    # ||x_i||^2, shape = (N, 1)
    X_sq = np.sum(X ** 2, axis=1, keepdims=True)
    # ||c_k||^2, shape = (1, K)
    C_sq = np.sum(C ** 2, axis=1, keepdims=True).T
    # 利用广播机制一次性完成矩阵运算，避免双层循环
    D = X_sq + C_sq - 2 * (X @ C.T)
    # 数值误差修正（避免出现极小负数）
    D = np.maximum(D, 0)
    return D


def assign_clusters(D: np.ndarray) -> np.ndarray:
    """
    固定中心 C，对每个需求点分配最近的物流中心（优化 R）
    
    等价于对每行取 argmin，相当于求解：
        r_ik = 1  if  k = argmin_k ||x_i - c_k||^2
    
    参数:
        D: 距离平方矩阵, shape = (N, K)
    
    返回:
        labels: 每个需求点所属中心的索引, shape = (N,)
    """
    return np.argmin(D, axis=1)


def update_centers(X: np.ndarray, labels: np.ndarray, K: int) -> np.ndarray:
    """
    固定分配矩阵 R，对每个物流中心求最优坐标（优化 C）
    
    由梯度为零的驻点条件推导：
        ∂J/∂c_k = -2 * Σ_i r_ik (x_i - c_k) = 0
        =>  c_k = Σ_i r_ik * x_i / Σ_i r_ik   （簇内均值）
    
    参数:
        X:      需求点坐标矩阵, shape = (N, d)
        labels: 每个需求点所属中心的索引, shape = (N,)
        K:      物流中心数量
    
    返回:
        C_new:  更新后的中心坐标矩阵, shape = (K, d)
    """
    d = X.shape[1]
    C_new = np.zeros((K, d))
    for k in range(K):
        mask = (labels == k)
        if mask.sum() > 0:
            # 簇内所有点的算术均值 = 梯度为零的解析解
            C_new[k] = X[mask].mean(axis=0)
        else:
            # 空簇处理：随机重新初始化该中心
            C_new[k] = X[np.random.randint(0, X.shape[0])]
    return C_new


def compute_loss(X: np.ndarray, labels: np.ndarray, C: np.ndarray) -> float:
    """
    计算目标函数值（总距离平方和）：
        J(C, R) = Σ_i Σ_k r_ik * ||x_i - c_k||^2
    
    参数:
        X:      需求点坐标矩阵, shape = (N, d)
        labels: 每个需求点所属中心的索引, shape = (N,)
        C:      物流中心坐标矩阵, shape = (K, d)
    
    返回:
        loss: 目标函数值（标量）
    """
    # 向量化计算：取每个点与其所属中心的距离平方
    diffs = X - C[labels]                      # shape = (N, d)
    loss = np.sum(diffs ** 2)
    return float(loss)


def compute_gradient_norm(X: np.ndarray, labels: np.ndarray, C: np.ndarray) -> float:
    """
    计算目标函数对中心坐标的梯度范数（用于监控收敛状态）
    
    梯度公式：∂J/∂c_k = -2 * Σ_i r_ik (x_i - c_k)
    
    参数:
        X:      需求点坐标矩阵, shape = (N, d)
        labels: 每个需求点所属中心的索引, shape = (N,)
        C:      物流中心坐标矩阵, shape = (K, d)
    
    返回:
        grad_norm: 所有中心梯度的 L2 范数之和
    """
    K = C.shape[0]
    total_grad_norm = 0.0
    for k in range(K):
        mask = (labels == k)
        if mask.sum() > 0:
            # ∂J/∂c_k = -2 * Σ r_ik (x_i - c_k)
            grad_k = -2 * np.sum(X[mask] - C[k], axis=0)
            total_grad_norm += np.linalg.norm(grad_k)
    return total_grad_norm


def kmeans(X: np.ndarray,
           K: int,
           max_iter: int = 100,
           tol: float = 1e-6,
           random_state: int = 42) -> dict:
    """
    K-means 主算法（交替最小化框架）
    
    算法流程：
        1. 随机初始化物流中心 C
        2. 交替执行：
           Step A（优化R）：将每个需求点分配给最近的中心
           Step B（优化C）：将每个中心移至其簇的算术均值（梯度驻点）
        3. 重复直至收敛（标签不再变化或损失下降量低于阈值）
    
    参数:
        X:            需求点坐标矩阵, shape = (N, d)
        K:            物流中心数量
        max_iter:     最大迭代次数
        tol:          收敛阈值（损失变化量）
        random_state: 随机种子，保证结果可复现
    
    返回:
        result: 包含如下字段的字典
            - centers_history: 每轮迭代的中心坐标列表
            - labels_history:  每轮迭代的分配结果列表
            - loss_history:    每轮迭代的目标函数值列表
            - grad_norm_history: 每轮迭代的梯度范数列表
            - n_iter:          实际迭代次数
            - converged:       是否收敛
    """
    np.random.seed(random_state)
    N, d = X.shape

    # ── 初始化：从需求点中随机选取 K 个作为初始物流中心 ──────────────────
    init_idx = np.random.choice(N, size=K, replace=False)
    C = X[init_idx].copy()

    # 记录历史数据（用于可视化）
    centers_history  = []
    labels_history   = []
    loss_history     = []
    grad_norm_history = []

    labels = None

    print(f"{'迭代':>6} {'目标函数 J':>16} {'梯度范数':>14} {'状态':>8}")
    print("─" * 54)

    for it in range(max_iter):

        # ── Step A：固定 C，优化 R（分配步骤）────────────────────────────
        D = compute_distance_matrix(X, C)
        new_labels = assign_clusters(D)

        # ── 埋点：计算本轮目标函数值与梯度状态 ──────────────────────────
        loss = compute_loss(X, new_labels, C)
        grad_norm = compute_gradient_norm(X, new_labels, C)

        centers_history.append(C.copy())
        labels_history.append(new_labels.copy())
        loss_history.append(loss)
        grad_norm_history.append(grad_norm)

        print(f"{it+1:>6} {loss:>16.4f} {grad_norm:>14.6f} {'✓ 收敛' if (labels is not None and np.array_equal(new_labels, labels)) else '迭代中':>8}")

        # ── 收敛判断：标签不再变化 ────────────────────────────────────────
        if labels is not None and np.array_equal(new_labels, labels):
            print(f"\n>>> 算法在第 {it+1} 轮收敛（标签稳定）")
            labels = new_labels
            break

        labels = new_labels

        # ── Step B：固定 R，优化 C（更新步骤）────────────────────────────
        C = update_centers(X, labels, K)

        # ── 辅助收敛判断：损失变化量低于阈值 ──────────────────────────
        if len(loss_history) >= 2 and abs(loss_history[-2] - loss_history[-1]) < tol:
            print(f"\n>>> 算法在第 {it+1} 轮收敛（损失变化 < {tol}）")
            break
    else:
        print(f"\n>>> 达到最大迭代次数 {max_iter} 轮，算法停止")

    return {
        "centers_history"  : centers_history,
        "labels_history"   : labels_history,
        "loss_history"     : loss_history,
        "grad_norm_history": grad_norm_history,
        "n_iter"           : len(loss_history),
        "converged"        : labels is not None and np.array_equal(labels_history[-1], labels_history[-2]) if len(labels_history) >= 2 else False,
        "final_labels"     : labels_history[-1],
        "final_centers"    : centers_history[-1],
    }


# ── 示例运行（供同学B调用）────────────────────────────────────────────────────
if __name__ == "__main__":
    np.random.seed(0)

    # 模拟城市需求点：3个真实簇
    X = np.vstack([
        np.random.randn(50, 2) * 1.5 + [2, 2],
        np.random.randn(50, 2) * 1.5 + [-3, 4],
        np.random.randn(50, 2) * 1.5 + [0, -3],
    ])

    K = 3
    result = kmeans(X, K=K, max_iter=50)

    print(f"\n最终目标函数值 J = {result['loss_history'][-1]:.4f}")
    print(f"实际迭代次数 = {result['n_iter']}")
    print(f"最终物流中心坐标:\n{result['final_centers']}")
