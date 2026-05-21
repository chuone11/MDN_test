import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from sklearn.cluster import KMeans
import os
import sys

# 将当前脚本的上一级目录（即项目根目录）加入到 Python 的搜索路径中
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# from src.utils import set_plot_style # 假设的样式，这里直接用内置样式即可

# 设置绘图风格与中文显示
# 修复：将 plt.style.available() 改为 plt.style.available（去掉括号）
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Black', 'DejaVu Sans'] # 支持中文
plt.rcParams['axes.unicode_minus'] = False # 支持负号

# =====================================================================
# 1. 加载生成的轻量级数据集

# =====================================================================
try:
    data = np.load('dataset/train_small.npz')
    x_train = data['x']  # 形状: (1500, 10)
    t_train = data['t']  # 形状: (1500, 3)
    dt = t_train.shape[1] # 修复：动态获取目标变量的维度，避免后续 range(dt) 报错
    print(f"成功加载数据集！训练集输入形状: {x_train.shape}, 输出形状: {t_train.shape}")
except FileNotFoundError:
    print("错误：未找到 'train_small.npz' 文件，请先运行数据生成脚本！")
    exit()

# =====================================================================
# 2. 图 1：输入变量（特征）的多维度分布展现 (Pairplot 采样热力图)
#    目的：体现 10 维输入变量在前 4 维空间的均匀独立采样状态
# =====================================================================
cols = [f'Input $x_{i}$' for i in range(4)]
df_x = pd.DataFrame(x_train[:, :4], columns=cols)
g = sns.pairplot(df_x, corner=True, diag_kind='kde', plot_kws={'alpha': 0.6, 'color': '#2ca02c'})
g.fig.suptitle("图 1：输入变量（特征）的高维空间分布（前4维示例）", y=1.02, fontsize=14, fontweight='bold')
plt.show()

# =====================================================================
# 3. 图 2：目标变量（输出）的 3D 散点图 —— 极致呈现【多模态隔离】
#    目的：直观展示 3 维目标变量是如何在空间中分裂成两组完全不同的有效解簇
# =====================================================================
fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection='3d')

# 根据三维标签在空间中的位置，用 K-Means 简单染个色以便肉眼分离两个模态（仅用于可视化）
kmeans = KMeans(n_clusters=2, random_state=42).fit(t_train)
colors = ['#1f77b4' if label == 0 else '#ff7f0e' for label in kmeans.labels_]

scatter = ax.scatter(t_train[:, 0], t_train[:, 1], t_train[:, 2],
                     c=colors, alpha=0.6, edgecolors='w', s=30)

ax.set_title("图 2：3维目标变量 $t$ 在空间中的双模态（两簇独立分布）", fontsize=14, fontweight='bold', pad=20)
ax.set_xlabel("目标维度 $t_0$", fontsize=12)
ax.set_ylabel("目标维度 $t_1$", fontsize=12)
ax.set_zlabel("目标维度 $t_2$", fontsize=12)
ax.view_init(elev=20, azim=45) # 调整视角以获得最佳多模态割裂感
plt.show()

# =====================================================================
# 4. 图 3：输入 vs 输出的边际非线性分布 —— 展现【动态多峰现象】
#    目的：展示随着输入 $x_0$ 的改变，输出 $t_0$ 是如何形成平滑分叉（双峰）的
# =====================================================================
# 优化：删除了原本会导致空白画布出现的 plt.figure(figsize=(10, 6))
sns.jointplot(x=x_train[:, 0], y=t_train[:, 0], kind="hex", color="#9467bd", height=7)
plt.subplots_adjust(top=0.9)
plt.suptitle("图 3：输入 $x_0$ 与输出 $t_0$ 的条件非线性映射（分叉展现多模态）", fontsize=13, fontweight='bold')
plt.xlabel("输入特征 $x_0$")
plt.ylabel("目标输出 $t_0$")
plt.show()

# =====================================================================
# 5. 图 4：目标变量各维度的概率密度曲线 —— 展现局部【多峰值形态】
#    目的：证明如果只看一维投影，数据呈现出明显的非对称双峰，验证 MDN 的必要性
# =====================================================================
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
fig.suptitle("图 4：目标变量（输出）各维度的经验概率密度估计（KDE）", fontsize=14, fontweight='bold', y=1.02)

for i in range(dt):
    sns.histplot(t_train[:, i], kde=True, ax=axes[i], color='#d62728', stat="density", bins=30, alpha=0.4)
    axes[i].set_title(f"目标维度 $t_{i}$ 的单变量分布（双峰展现）", fontsize=11)
    axes[i].set_xlabel(f"取值区间 ($t_{i}$)")
    axes[i].set_ylabel("条件概率密度")

plt.tight_layout()
plt.show()

# =====================================================================
# 6. 数据集基础定量描述统计 (Statistical Summary)
# =====================================================================
print("\n" + "="*50)
print("             数据集基本统计定量特征报告")
print("="*50)
print(f"【特征变量 X】全矩阵均值:\n{np.mean(x_train, axis=0)}")
print(f"【特征变量 X】全矩阵标准差:\n{np.std(x_train, axis=0)}")
print("-"*50)
print(f"【目标变量 T】各维度的多峰跨度 (Min, Max):")
for i in range(dt):
    print(f"  维度 t_{i}: 极小值 = {t_train[:, i].min():.4f} | 极大值 = {t_train[:, i].max():.4f}")
print("="*50)