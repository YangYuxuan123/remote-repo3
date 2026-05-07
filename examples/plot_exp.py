import os
import numpy as np
import matplotlib.pyplot as plt

# 设置全局字体为 Times New Roman
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['font.size'] = 14  # 默认字体大小

# 定义数据组（每个组包含文件夹路径、文件列表、标签和样式）
data_groups = [
    {
        'folder': r'.\draw_data\hasac_7_4',  # HASAC-AE
        #'folder': r'.\draw_data\hasac_6_11\15_50',  # HASAC-AE
        'file_names': [
            "reward_7.npy",  # Average Step Reward
            "reward_episode_7.npy",  # Average Episode Reward
            "fail_collision_hist_7.npy",  # Average Step Success
            "fail_PU_hist_7.npy",  # Fail PU Hist
            "fail_TDMA_hist_7.npy",
            "fail_ALOHA_hist_7.npy",
            "success_hist_7.npy",  # Success Hist
        ],
        'label': "HASAC-AE",  # 标签
        'color': '#1f77b4',  # 蓝色（带灰调的蓝色）
        'marker': 'o',  # 实心圆点（◦）
        'linestyle': '-'
    },
    {
        'folder': r'.\draw_data\hasac_6_11\21_40',  # HASAC-AE(share param)
        'file_names': [
            "reward_7.npy",
            "reward_episode_7.npy",
            "fail_collision_hist_7.npy",
            "fail_PU_hist_7.npy",
            "fail_TDMA_hist_7.npy",
            "fail_ALOHA_hist_7.npy",
            "success_hist_7.npy",
        ],
        'label': "HASAC-AE(share param)",  # 标签
        'color': '#2ca02c',  # 绿色
        'marker': '^',       # 三角形标记
        'linestyle': '-'
    },
    {
        'folder': r'.\draw_data\hasac_6_12\14_25',  # HASAC(无自适应目标熵调节机制)
        #'folder': r'.\draw_data\hasac_6_22\13_45',
        'file_names': [
            "reward_7.npy",
            "reward_episode_7.npy",
            "fail_collision_hist_7.npy",
            "fail_PU_hist_7.npy",
            "fail_TDMA_hist_7.npy",
            "fail_ALOHA_hist_7.npy",
            "success_hist_7.npy",
        ],
        'label': "HASAC",  # 标签
        'color': '#d62728',  # 红色
        'marker': 'D',       # 菱形
        'linestyle': '-'
    },
    {
        'folder': r'.\draw_data\hasac_6_23\11_00',  # HAPPO
        'file_names': [
            "average_reward_7.npy",
            "reward_episode_7.npy",
            "fail_collision_hist_7.npy",
            "fail_PU_hist_7.npy",
            "fail_TDMA_hist_7.npy",
            "fail_ALOHA_hist_7.npy",
            "success_hist_7.npy",
        ],
        'label': "HAPPO",  # 标签
        'color': '#ff7f0e',  # 橙色
        'marker': 'p',       # 五边形
        'linestyle': '-'
    },
    {
        'folder': r'.\draw_data\hasac_6_23\13_20',  # HAA2C
        'file_names': [
            "average_reward_7.npy",
            "reward_episode_7.npy",
            "fail_collision_hist_7.npy",
            "fail_PU_hist_7.npy",
            "fail_TDMA_hist_7.npy",
            "fail_ALOHA_hist_7.npy",
            "success_hist_7.npy",
        ],
        'label': "HAA2C",  # 标签
        'color': '#9467bd',  # 紫色
        'marker': 'D',       # 菱形
        'linestyle': '-'
    },
    {
        'folder': r'.\draw_data\hasac_6_23\14_45',  # MAPPO
        'file_names': [
            "average_reward_7.npy",
            "reward_episode_7.npy",
            "fail_collision_hist_7.npy",
            "fail_PU_hist_7.npy",
            "fail_TDMA_hist_7.npy",
            "fail_ALOHA_hist_7.npy",
            "success_hist_7.npy",
        ],
        'label': "MAPPO",  # 标签
        'color': '#7f7f7f',  # 灰色
        'marker': 'v',       # 倒三角型
        'linestyle': '-'
    },
    # 可以继续添加更多组数据...
]

# 设置纵轴的不同范围和标题
y_limits = [
    (30, 72),  # 对应 reward_7
    (150, 325),  # 对应 reward_episode_7
    (0, 0.6),  # 对应 fail_collision_hist_7
    (0.01, 0.025),  # 对应 fail_PU_hist_7
    (0, 0.03),  # 对应 fail_TDMA_hist_7
    (0.01, 0.035),  # 对应 fail_ALOHA_hist_1
    (0.5, 1.14),  # 对应 success_hist_7
]
titles = [
    "Average Step Reward",
    "Average Episode Reward",
    "Average Collision (with SU) Rate",
    "Average Collision (with PU) Rate",
    "Average Collision (with TDMA) Rate",
    "Average Collision (with ALOHA) Rate",
    "Average Success Rate",
]

# 生成步长为4000的等差数列
steps = np.arange(0, 500001, 4000)

# 遍历每种数据类型（共7种）
for idx in range(len(titles)):
    # 创建一个8x6英寸的图形和坐标轴对象
    fig, ax = plt.subplots(figsize=(8, 6))

    # 遍历每组数据
    for group in data_groups:
        # 检查当前组是否有这个文件（防止某些组缺少某些数据）
        if idx < len(group['file_names']):
            file_path = os.path.join(group['folder'], group['file_names'][idx])
            if os.path.exists(file_path):
                data = np.load(file_path, allow_pickle=True)
                # 数据平滑处理
                window_size = 5
                smoothed_data = np.convolve(data, np.ones(window_size) / window_size, mode='valid')
                # 调整steps数组长度
                adjusted_steps = steps[:len(smoothed_data)]
                # 确保数据长度一致
                min_length = min(len(adjusted_steps), len(smoothed_data))
                adjusted_steps = adjusted_steps[:min_length]
                smoothed_data = smoothed_data[:min_length]
                # 绘制曲线
                ax.plot(adjusted_steps[::2], smoothed_data[::2],
                        linewidth=2,
                        marker=group.get('marker', 'o'),
                        markersize=5,
                        label=group['label'],
                        color=group['color'],
                        linestyle=group.get('linestyle', '-'))

    # 设置x轴范围（前后留出5%的余量）
    buffer = 10000
    ax.set_xlim(0 - buffer, 500000 + buffer)
    # 自定义刻度
    ax.set_xticks(np.arange(0, 500001, 100000))
    ax.set_xticks(np.arange(0, 500001, 20000), minor=True)
    # 设置刻度标签
    ax.set_xticklabels([str(int(x)) if x >= 0 and x <= 500000 else "" for x in np.arange(0, 500001, 100000)])
    # 设置Y轴范围
    ax.set_ylim(y_limits[idx])
    # 设置竖直的y轴标签
    ax.set_ylabel(titles[idx], fontsize=12, labelpad=10, rotation=90)
    # 设置轴标签
    ax.set_xlabel("Training Steps", fontsize=14, labelpad=10)
    # 添加浅灰色的背景网格
    ax.grid(True, linestyle='-', color='lightgray', alpha=0.7)
    # 显示图例
    ax.legend(loc="upper right", fontsize=10)
    # 自动调整布局以适应标签
    plt.tight_layout()
    plt.show()
