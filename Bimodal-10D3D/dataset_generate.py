import numpy as np

# 设置随机种子保证结果可复现
np.random.seed(42)

# =====================================================================
# 1. ⚙️ 核心参数配置（大幅精简数据量与维度）
# =====================================================================
N_train = 1500  # 🟥 训练集：大幅缩减至 1500 个样本
N_val = 300  # 🟨 验证集：缩减至 300 个样本
num_test_points = 50  # 🟦 测试集：仅选 50 个具有代表性的多峰测试点
samples_per_point = 200  # 每个测试点采样 200 个真实解用于密度对比（测试集总计 10,000 点）

dx = 10  # 输入特征维度：10维
dt = 3  # 输出目标维度：3维

print(f"开始构建轻量级高维多峰数据集：")
print(f"输入特征维度: {dx} 维, 目标标签维度: {dt} 维")


# =====================================================================
# 2. 潜在的多模态生成函数
#    给定 10 维输入 x，目标 3 维 t 会随机落入两个截然不同的非线性分支（模态）
# =====================================================================
def generate_bimodal_data(X_samples):
    N = X_samples.shape[0]
    T_samples = np.zeros((N, dt))

    # 模拟特征通过复杂的非线性组合，决定两个离散峰值的中心
    # 分支 1 的非线性均值映射
    mu1 = np.zeros((N, dt))
    mu1[:, 0] = 3.0 * np.sin(np.pi * X_samples[:, 0]) + 2.0 * X_samples[:, 1]
    mu1[:, 1] = 2.5 * np.cos(np.pi * X_samples[:, 2]) - 1.5 * X_samples[:, 3]
    mu1[:, 2] = 4.0 * (X_samples[:, 4] ** 2) - 2.0

    # 分支 2 的非线性均值映射（与分支 1 在空间上完全割裂，形成双峰）
    mu2 = np.zeros((N, dt))
    mu2[:, 0] = 3.0 * np.sin(np.pi * X_samples[:, 0]) - 2.0 * X_samples[:, 1]
    mu2[:, 1] = -2.5 * np.cos(np.pi * X_samples[:, 2]) + 1.5 * X_samples[:, 3]
    mu2[:, 2] = -4.0 * (X_samples[:, 4] ** 2) + 2.0

    # 以 0.4 和 0.6 的非对称概率让样本随机落入分支 1 或分支 2
    for i in range(N):
        if np.random.rand() < 0.4:
            component_mean = mu1[i]
        else:
            component_mean = mu2[i]

        # 加上恒定的条件标准差 sigma = 0.3 的高斯噪声，体现异方差/不确定性
        T_samples[i] = component_mean + np.random.normal(0, 0.3, size=dt)

    return T_samples


# =====================================================================
# 3. 训练集与验证集生成
# =====================================================================
# 在 [-1, 1] 区间内均匀抽取低数量的输入特征
x_train = np.random.uniform(-1.0, 1.0, size=(N_train, dx))
t_train = generate_bimodal_data(x_train)

x_val = np.random.uniform(-1.0, 1.0, size=(N_val, dx))
t_val = generate_bimodal_data(x_val)

print(f"训练集构建完成。x_train 形状: {x_train.shape}, t_train 形状: {t_train.shape}")
print(f"验证集构建完成。x_val 形状: {x_val.shape}, t_val 形状: {t_val.shape}")

# =====================================================================
# 4.  测试集生成（精简版：用于高精度重构多峰分布）
#    将 50 个固定的测试特征，每个重复复制 200 次，独立注入噪声，生成 10,000 个测试对照点
# =====================================================================
x_test_seeds = np.random.uniform(-1.0, 1.0, size=(num_test_points, dx))

x_test = np.repeat(x_test_seeds, samples_per_point, axis=0)  # 形状变为 (10000, 10)
t_test = generate_bimodal_data(x_test)  # 形状变为 (10000, 3)

print(f"测试集构建完成。x_test 形状: {x_test.shape} (50个点×200次采样), t_test 形状: {t_test.shape}")

# =====================================================================
# 5. 保存到本地
# =====================================================================
np.savez_compressed('dataset/train_small.npz', x=x_train, t=t_train)
np.savez_compressed('dataset/val_small.npz', x=x_val, t=t_val)
np.savez_compressed('dataset/test_small.npz', x=x_test, t=t_test)
print("\n紧凑型数据集已成功打包保存在本地！")