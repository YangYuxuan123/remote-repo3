import numpy as np
import matplotlib.pyplot as plt
import os

# 设置全局字体为 Times New Roman
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['font.size'] = 14  # 默认字体大小

# 文件路径设置
file_folder = r'.\compare\mappo_16_25'
file_names = ["sinr_7.npy"]
file_paths = [os.path.join(file_folder, name) for name in file_names]

# 参数设置
y_limits = [(0, 30)]  # SINR纵轴范围
titles = ["SINR(dB) for MAPPO"]
colors = ['#1f77b4', '#ff7f0e', '#2ca02c']  # 蓝、橙、绿
markers = ['o', 's', '^']  # 圆形、方形、三角形
line_styles = ['-', '--', ':']  # 实线、虚线、点线

# 降采样参数
downsample_factor = 50  # 每隔50个点取1个点（根据数据量调整）
smoothing_window = 1  # 平滑窗口大小

for idx, file_path in enumerate(file_paths):
    # 加载数据
    data = np.load(file_path, allow_pickle=True)
    if data.ndim != 2:
        data = data.reshape((3, -1))  # 强制转为二维 (3 agents, N steps)

    fig, ax = plt.subplots(figsize=(18, 6))

    # 绘制每个Agent的曲线
    for agent_idx in range(data.shape[0]):
        agent_data_raw = data[agent_idx]

        # 检查是否为 None 或包含 None，跳过无效数据
        if agent_data_raw is None or all(x is None for x in agent_data_raw):
            print(f"Agent {agent_idx} data is None or invalid, skipping...")
            continue

        # 清洗掉 None 元素并转为 float 数组
        agent_data = np.array([x for x in agent_data_raw if x is not None], dtype=np.float32)
        print(f"Agent {agent_idx} 原始数据长度: {len(agent_data)}")

        # 如果清洗后数据太少，也跳过
        if len(agent_data) < downsample_factor:
            print(f"Agent {agent_idx} data too short after cleaning, skipping...")
            continue

        # 1. 降采样
        downsampled_data = agent_data[::downsample_factor]
        downsampled_steps = np.linspace(0, 300000, len(downsampled_data))

        # 2. 平滑处理
        smoothed_data = np.convolve(
            downsampled_data,
            np.ones(smoothing_window) / smoothing_window,
            mode='valid'
        )
        adjusted_steps = downsampled_steps[:len(smoothed_data)]

        # 3. 绘制曲线
        ax.plot(
            adjusted_steps,
            smoothed_data,
            color=colors[agent_idx],
            linestyle=line_styles[agent_idx],
            linewidth=1.5,
            marker=markers[agent_idx],
            markersize=6,
            markevery=10,
            label=f'Agent {agent_idx}',
            alpha=0.8
        )

    # 图形美化
    ax.set_title(titles[idx], fontsize=14, pad=12)  # 标题字体
    ax.set_xlabel("Training Steps", fontsize=14)  # x轴标签字体
    ax.set_ylabel("SINR (dB)", fontsize=14)  # y轴标签字体

    # 图例设置为右上角，字体大小 14，半透明背景
    ax.legend(loc='upper right', fontsize=14, framealpha=0.5)

    # 坐标轴范围与刻度
    ax.set_xlim(0, 300000)
    ax.set_ylim(y_limits[idx][0], y_limits[idx][1] * 1.05)

    ax.set_xticks(np.arange(0, 300001, 100000))
    ax.set_xticklabels([f"{int(x)}" for x in np.arange(0, 300001, 100000)], fontsize=14)
    ax.set_yticklabels(ax.get_yticks(), fontsize=14)  # y轴字体大小

    # 背景与网格
    ax.grid(True, linestyle='--', color='gray', alpha=0.3)
    ax.set_facecolor('#f8f8f8')

    # 保存和展示
    plt.tight_layout()
    plt.savefig(f"SINR_plot_mappo.png", dpi=300)
    plt.show()

