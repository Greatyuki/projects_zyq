"""
同学B：降维可视化与动态 Demo 渲染
智慧物流网络动态选址 —— Matplotlib Animation 动态演示
1x2 分屏：左侧物理空间动态选址 | 右侧目标函数收敛折线图
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.patches import FancyArrowPatch
from matplotlib.lines import Line2D

# 调用同学A的核心算法模块
from kmeans_core import kmeans


# ── 全局配色方案（K 个中心对应 K 种颜色）────────────────────────────────────
PALETTE = [
    "#E74C3C",  # 红
    "#3498DB",  # 蓝
    "#2ECC71",  # 绿
    "#F39C12",  # 橙
    "#9B59B6",  # 紫
    "#1ABC9C",  # 青
]
CENTER_COLOR = "#2C3E50"
BG_COLOR     = "#F8F9FA"
GRID_COLOR   = "#DEE2E6"


def make_animation(X: np.ndarray, result: dict, K: int,
                   interval: int = 600,
                   save_path: str = None) -> animation.FuncAnimation:
    """
    生成 1x2 分屏动态演示动画
    
    参数:
        X:         需求点坐标矩阵, shape = (N, d)
        result:    kmeans() 返回的结果字典
        K:         物流中心数量
        interval:  每帧间隔毫秒数
        save_path: 若指定路径则保存为 gif 文件
    
    返回:
        anim: FuncAnimation 对象
    """
    centers_hist = result["centers_history"]
    labels_hist  = result["labels_history"]
    loss_hist    = result["loss_history"]
    n_frames     = len(centers_hist)

    # ── 画布设置 ─────────────────────────────────────────────────────────────
    fig, (ax_map, ax_loss) = plt.subplots(
        1, 2,
        figsize=(14, 6),
        facecolor=BG_COLOR,
        gridspec_kw={"width_ratios": [1.2, 1]}
    )
    fig.suptitle(
        "智慧物流网络动态选址  ·  K-means 交替最小化演示",
        fontsize=15, fontweight="bold", color="#2C3E50",
        fontfamily="SimHei" if _has_cjk() else "DejaVu Sans",
        y=1.01
    )

    # ── 左图：物理空间 ───────────────────────────────────────────────────────
    ax_map.set_facecolor(BG_COLOR)
    ax_map.grid(True, color=GRID_COLOR, linewidth=0.8, zorder=0)
    ax_map.set_title("物理空间 · 动态选址", fontsize=12,
                     fontfamily="SimHei" if _has_cjk() else "DejaVu Sans",
                     color="#2C3E50", pad=10)
    ax_map.set_xlabel("X 坐标（经度方向）",
                      fontfamily="SimHei" if _has_cjk() else "DejaVu Sans")
    ax_map.set_ylabel("Y 坐标（纬度方向）",
                      fontfamily="SimHei" if _has_cjk() else "DejaVu Sans")

    # 固定坐标轴范围，避免动画抖动
    margin = 1.0
    x_min, x_max = X[:, 0].min() - margin, X[:, 0].max() + margin
    y_min, y_max = X[:, 1].min() - margin, X[:, 1].max() + margin
    ax_map.set_xlim(x_min, x_max)
    ax_map.set_ylim(y_min, y_max)

    # 初始化需求点散点（颜色将随迭代变化）
    scatter_points = ax_map.scatter(
        X[:, 0], X[:, 1],
        c=[PALETTE[0]] * len(X),
        s=40, alpha=0.75, zorder=2,
        edgecolors="white", linewidths=0.5
    )

    # 初始化物流中心标记
    center_scatter = ax_map.scatter(
        [], [],
        c=CENTER_COLOR, s=280, marker="*",
        zorder=5, edgecolors="white", linewidths=1.5,
        label="物流中心"
    )

    # 中心轨迹线（记录中心的移动路径）
    traj_lines = []
    for k in range(K):
        line, = ax_map.plot([], [], "--", color=PALETTE[k % len(PALETTE)],
                            linewidth=1.2, alpha=0.55, zorder=3)
        traj_lines.append(line)

    # 迭代信息文字
    iter_text = ax_map.text(
        0.02, 0.97, "", transform=ax_map.transAxes,
        fontsize=10, verticalalignment="top",
        fontfamily="SimHei" if _has_cjk() else "DejaVu Sans",
        color="#2C3E50",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="white",
                  edgecolor=GRID_COLOR, alpha=0.85)
    )

    # 图例
    legend_elements = [
        Line2D([0], [0], marker="o", color="w",
               markerfacecolor=PALETTE[k % len(PALETTE)],
               markersize=8, label=f"物流中心 {k+1} 服务区")
        for k in range(K)
    ]
    legend_elements.append(
        Line2D([0], [0], marker="*", color="w",
               markerfacecolor=CENTER_COLOR, markersize=12, label="物流中心位置")
    )
    ax_map.legend(handles=legend_elements, loc="lower right", fontsize=8,
                  framealpha=0.9, edgecolor=GRID_COLOR)

    # ── 右图：目标函数收敛曲线 ───────────────────────────────────────────────
    ax_loss.set_facecolor(BG_COLOR)
    ax_loss.grid(True, color=GRID_COLOR, linewidth=0.8, zorder=0)
    ax_loss.set_title("目标函数收敛过程  J(C,R) ↓",
                      fontfamily="SimHei" if _has_cjk() else "DejaVu Sans",
                      fontsize=12, color="#2C3E50", pad=10)
    ax_loss.set_xlabel("迭代次数",
                       fontfamily="SimHei" if _has_cjk() else "DejaVu Sans")
    ax_loss.set_ylabel("目标函数值 J（总距离平方和）",
                       fontfamily="SimHei" if _has_cjk() else "DejaVu Sans")
    ax_loss.set_xlim(0, n_frames + 1)
    ax_loss.set_ylim(
        min(loss_hist) * 0.9,
        max(loss_hist) * 1.05
    )

    loss_line, = ax_loss.plot([], [], "-o", color="#E74C3C",
                               linewidth=2, markersize=5, zorder=3,
                               label="J(C,R)")
    loss_point, = ax_loss.plot([], [], "o", color="#E74C3C",
                                markersize=10, zorder=4, alpha=0.6)

    # 最优值参考线
    ax_loss.axhline(y=min(loss_hist), color="#2ECC71", linestyle=":",
                    linewidth=1.5, alpha=0.7, label=f"最优值 {min(loss_hist):.1f}")
    ax_loss.legend(fontsize=9, framealpha=0.9, edgecolor=GRID_COLOR,
                   prop={"family": "SimHei" if _has_cjk() else "DejaVu Sans"})

    loss_text = ax_loss.text(
        0.97, 0.97, "", transform=ax_loss.transAxes,
        fontsize=10, verticalalignment="top", horizontalalignment="right",
        fontfamily="SimHei" if _has_cjk() else "DejaVu Sans",
        color="#E74C3C",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="white",
                  edgecolor="#E74C3C", alpha=0.85)
    )

    # ── 动画更新函数 ─────────────────────────────────────────────────────────
    def update(frame):
        labels  = labels_hist[frame]
        centers = centers_hist[frame]
        loss    = loss_hist[frame]

        # 左图：更新需求点颜色
        colors = [PALETTE[int(lbl) % len(PALETTE)] for lbl in labels]
        scatter_points.set_facecolors(colors)

        # 左图：更新物流中心位置与颜色
        center_scatter.set_offsets(centers)
        center_scatter.set_facecolors(
            [PALETTE[k % len(PALETTE)] for k in range(K)]
        )

        # 左图：更新轨迹线
        for k in range(K):
            xs = [centers_hist[t][k, 0] for t in range(frame + 1)]
            ys = [centers_hist[t][k, 1] for t in range(frame + 1)]
            traj_lines[k].set_data(xs, ys)

        # 左图：更新迭代信息
        iter_text.set_text(
            f"第 {frame+1} 轮迭代\nJ = {loss:.2f}"
        )

        # 右图：更新收敛曲线
        xs_loss = list(range(1, frame + 2))
        ys_loss = loss_hist[:frame + 1]
        loss_line.set_data(xs_loss, ys_loss)
        loss_point.set_data([frame + 1], [loss])

        # 右图：高亮当前损失值
        loss_text.set_text(f"当前 J = {loss:.2f}")

        return (scatter_points, center_scatter, *traj_lines,
                iter_text, loss_line, loss_point, loss_text)

    plt.tight_layout(pad=2.0)

    anim = animation.FuncAnimation(
        fig, update,
        frames=n_frames,
        interval=interval,
        blit=True,
        repeat=True,
        repeat_delay=2000
    )

    if save_path:
        writer = animation.PillowWriter(fps=max(1, 1000 // interval))
        anim.save(save_path, writer=writer, dpi=120)
        print(f">>> 动画已保存至：{save_path}")

    return anim


def _has_cjk() -> bool:
    """检测系统是否有中文字体，无则回退到英文显示"""
    import matplotlib.font_manager as fm
    fonts = [f.name for f in fm.fontManager.ttflist]
    return any(name in fonts for name in ["SimHei", "Microsoft YaHei", "PingFang SC", "Noto Sans CJK SC"])


# ── 主程序入口 ────────────────────────────────────────────────────────────────
if __name__ == "__main__":

    # 生成模拟城市需求点（3个自然簇）
    np.random.seed(0)
    X = np.vstack([
        np.random.randn(50, 2) * 1.5 + [2, 2],
        np.random.randn(50, 2) * 1.5 + [-3, 4],
        np.random.randn(50, 2) * 1.5 + [0, -3],
    ])
    K = 3

    print("=" * 54)
    print("  智慧物流网络动态选址  ·  K-means 算法运行日志")
    print("=" * 54)

    # 调用同学A的算法
    result = kmeans(X, K=K, max_iter=50, random_state=42)

    print(f"\n>>> 准备渲染 {result['n_iter']} 帧动画...")

    # 生成动画（保存为 GIF）
    anim = make_animation(X, result, K=K,
                          interval=700,
                          save_path="kmeans_demo.gif")

    plt.show()
    print(">>> 演示完毕")
