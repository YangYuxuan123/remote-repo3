import numpy as np
import matplotlib.pyplot as plt
import os

# 文件路径设置
file_folder = r'.\draw_data\hasac_6_7'
file_names = ["sinr_7_4.npy", "sinr_7_5.npy"]
file_paths = [os.path.join(file_folder, name) for name in file_names]

# 参数设置
y_limits = (0, 25)
title = "Agent SINR(dB) Comparison"
colors = ['#1f77b4', '#ff7f0e']
markers = ['o', 's']
line_styles = ['-', '-']
scenario_labels = ['Scenario 1 - Agent 0', 'Scenario 2 - Agent 0']

# 降采样参数
downsample_factor = 50
smoothing_window = 1

fig, ax = plt.subplots(figsize=(18, 6))

for file_idx, file_path in enumerate(file_paths):
    # 加载数据
    data = np.load(file_path, allow_pickle=True)
    if data.ndim != 2:
        data = data.reshape((3, -1))  # 强制转为二维 (3 agents, N steps)

    # 提取 Agent 2 的数据
    agent_data = data[0, :]
    print(f"{file_path} Agent 0 数据长度: {len(agent_data)}")

    # 检查是否有 None 或 NaN 并替换
    agent_data = np.array(agent_data, dtype=np.float64)  # 强制转为 float64
    if np.any(np.isnan(agent_data)):
        print(f"警告: {file_path} 包含 NaN 或 None，替换为 0")
        agent2_data = np.nan_to_num(agent_data)  # 替换 NaN/None 为 0

    # 降采样
    downsampled_data = agent_data[::downsample_factor]
    downsampled_steps = np.linspace(0, 500000, len(downsampled_data))

    # 平滑处理（确保数据长度足够）
    if len(downsampled_data) >= smoothing_window:
        smoothed_data = np.convolve(
            downsampled_data,
            np.ones(smoothing_window) / smoothing_window,
            mode='valid'
        )
        adjusted_steps = downsampled_steps[:len(smoothed_data)]
    else:
        smoothed_data = downsampled_data
        adjusted_steps = downsampled_steps

    # 绘制曲线
    ax.plot(
        adjusted_steps,
        smoothed_data,
        color=colors[file_idx],
        linestyle=line_styles[file_idx],
        linewidth=1.5,
        marker=markers[file_idx],
        markersize=6,
        markevery=10,
        label=scenario_labels[file_idx],
        alpha=0.8
    )

# 图形美化
ax.set_title(title, fontsize=14, pad=12)
ax.set_xlabel("Training Steps", fontsize=12)
ax.set_ylabel("SINR (dB)", fontsize=12)
ax.legend(fontsize=10, framealpha=0.5)

ax.set_xlim(0, 500000)
ax.set_ylim(y_limits[0], y_limits[1] * 1.05)

ax.set_xticks(np.arange(0, 500001, 100000))
ax.set_xticklabels([f"{int(x / 1000)}k" for x in np.arange(0, 500001, 100000)])

ax.grid(True, linestyle='--', color='gray', alpha=0.3)
ax.set_facecolor('#f8f8f8')

plt.tight_layout()
plt.savefig("Agent_SINR_Comparison.png", dpi=300)
plt.show()