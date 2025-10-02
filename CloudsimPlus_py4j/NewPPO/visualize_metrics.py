import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.gridspec import GridSpec
import numpy as np

plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")


def load_metrics():
    try:
        # 首先尝试加载新格式的JSON文件
        with open("metrics/episode_metrics.json", "r") as f:
            episode_metrics = json.load(f)

        with open("metrics/training_metrics.json", "r") as f:
            training_metrics = json.load(f)

        print(f"Loaded {len(episode_metrics)} episodes and training data for {len(training_metrics)} agents")
        return pd.DataFrame(episode_metrics), training_metrics
    except FileNotFoundError:
        print("New format metrics not found. Trying legacy format...")
        try:
            with open("episode_metrics_log.jsonl", "r") as f:
                records = [json.loads(line) for line in f]
            print(f"Loaded {len(records)} episodes from legacy format")
            return pd.DataFrame(records), None
        except FileNotFoundError:
            print("No metrics files found!")
            return pd.DataFrame(), None


def plot_comprehensive_metrics():
    df_episode, training_metrics = load_metrics()

    fig = plt.figure(figsize=(20, 20))
    gs = GridSpec(4, 2, figure=fig, hspace=0.3, wspace=0.25)

    ax1 = fig.add_subplot(gs[0, :])
    if 'total_reward' in df_episode.columns and len(df_episode) > 0:
        ax1.plot(df_episode['episode'], df_episode['total_reward'],
                 marker='o', linewidth=2, markersize=8, color='darkblue')
        ax1.fill_between(df_episode['episode'], df_episode['total_reward'],
                         alpha=0.3, color='skyblue')
        ax1.set_title('Total Reward per Episode', fontsize=16, fontweight='bold')
        ax1.set_xlabel('Episode', fontsize=12)
        ax1.set_ylabel('Total Reward', fontsize=12)
        ax1.grid(True, alpha=0.3)

        z = np.polyfit(df_episode['episode'], df_episode['total_reward'], 1)
        p = np.poly1d(z)
        ax1.plot(df_episode['episode'], p(df_episode['episode']),
                 "r--", alpha=0.8, label=f'Trend: {z[0]:.3f}x + {z[1]:.3f}')
        ax1.legend()
    else:
        ax1.text(0.5, 0.5, 'No episode reward data available',
                 ha='center', va='center', transform=ax1.transAxes, fontsize=14)
        ax1.set_title('Total Reward per Episode', fontsize=16, fontweight='bold')

    # Global Agent Training Curves
    ax2 = fig.add_subplot(gs[1, 0])
    ax3 = fig.add_subplot(gs[1, 1])

    if training_metrics and 'global' in training_metrics and training_metrics['global']['policy_loss']:
        episodes = range(1, len(training_metrics['global']['policy_loss']) + 1)
        ax2.plot(episodes, training_metrics['global']['policy_loss'],
                 label='Policy Loss', linewidth=2, color='blue')
        # 添加移动平均线
        if len(episodes) > 20:
            window = min(50, len(episodes) // 4)
            ma = np.convolve(training_metrics['global']['policy_loss'],
                           np.ones(window) / window, mode='valid')
            ax2.plot(range(window - 1, len(episodes)), ma,
                    label=f'MA({window})', linewidth=2, color='darkblue')
        ax2.set_title('Global Agent Policy Loss', fontsize=14)
        ax2.set_xlabel('Training Steps', fontsize=12)
        ax2.set_ylabel('Loss', fontsize=12)
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        # Value Loss
        ax3.plot(episodes, training_metrics['global']['value_loss'],
                 label='Value Loss', linewidth=2, color='orange')
        if len(episodes) > 20:
            window = min(50, len(episodes) // 4)
            ma = np.convolve(training_metrics['global']['value_loss'],
                           np.ones(window) / window, mode='valid')
            ax3.plot(range(window - 1, len(episodes)), ma,
                    label=f'MA({window})', linewidth=2, color='darkorange')
        ax3.set_title('Global Agent Value Loss', fontsize=14)
        ax3.set_xlabel('Training Steps', fontsize=12)
        ax3.set_ylabel('Loss', fontsize=12)
        ax3.legend()
        ax3.grid(True, alpha=0.3)
    else:
        ax2.text(0.5, 0.5, 'No global agent training data',
                ha='center', va='center', transform=ax2.transAxes, fontsize=12)
        ax2.set_title('Global Agent Policy Loss', fontsize=14)
        ax3.text(0.5, 0.5, 'No global agent training data',
                ha='center', va='center', transform=ax3.transAxes, fontsize=12)
        ax3.set_title('Global Agent Value Loss', fontsize=14)


    ax4 = fig.add_subplot(gs[2, 0])
    if len(df_episode) > 0:
        # 绿色能源利用率和比例
        if 'green_utilization' in df_episode.columns:
            ax4.plot(df_episode['episode'], df_episode['green_utilization'],
                     marker='s', linewidth=2, markersize=6, color='green',
                     label='Green Utilization %')
        if 'green_ratio' in df_episode.columns:
            ax4.plot(df_episode['episode'], df_episode['green_ratio'],
                     marker='^', linewidth=2, markersize=6, color='darkgreen',
                     label='Green Energy Ratio %')
        ax4.set_title('Green Energy Metrics', fontsize=14)
        ax4.set_xlabel('Episode', fontsize=12)
        ax4.set_ylabel('Percentage (%)', fontsize=12)
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        ax4.set_ylim(0, 105)
    else:
        ax4.text(0.5, 0.5, 'No green energy data available',
                ha='center', va='center', transform=ax4.transAxes, fontsize=12)
        ax4.set_title('Green Energy Metrics', fontsize=14)

    ax5 = fig.add_subplot(gs[2, 1])
    if len(df_episode) > 0 and 'carbon_emission_kg' in df_episode.columns:
        ax5.bar(df_episode['episode'], df_episode['carbon_emission_kg'],
                color='darkred', alpha=0.7)
        ax5.set_title('Carbon Emissions per Episode', fontsize=14)
        ax5.set_xlabel('Episode', fontsize=12)
        ax5.set_ylabel('Carbon Emission (kg CO2)', fontsize=12)
        ax5.grid(True, alpha=0.3, axis='y')
    else:
        ax5.text(0.5, 0.5, 'No carbon emission data available',
                ha='center', va='center', transform=ax5.transAxes, fontsize=12)
        ax5.set_title('Carbon Emissions per Episode', fontsize=14)

    ax6 = fig.add_subplot(gs[3, 0])
    if len(df_episode) > 0 and 'green_used' in df_episode.columns and 'brown_used' in df_episode.columns:
        width = 0.8
        # 转换为kWh显示（更常用的能源单位）
        green_kwh = df_episode['green_used'] / 3600000  # J to kWh
        brown_kwh = df_episode['brown_used'] / 3600000  # J to kWh

        green_bars = ax6.bar(df_episode['episode'], green_kwh,
                             width, label='Green Energy', color='green', alpha=0.8)
        brown_bars = ax6.bar(df_episode['episode'], brown_kwh,
                             width, bottom=green_kwh,
                             label='Brown Energy', color='brown', alpha=0.8)
        ax6.set_title('Energy Consumption Breakdown', fontsize=14)
        ax6.set_xlabel('Episode', fontsize=12)
        ax6.set_ylabel('Energy (kWh)', fontsize=12)
        ax6.legend()
        ax6.grid(True, alpha=0.3, axis='y')
    else:
        ax6.text(0.5, 0.5, 'No energy breakdown data available',
                ha='center', va='center', transform=ax6.transAxes, fontsize=12)
        ax6.set_title('Energy Consumption Breakdown', fontsize=14)

    ax7 = fig.add_subplot(gs[3, 1])
    if len(df_episode) > 0 and 'makespan' in df_episode.columns:
        ax7.plot(df_episode['episode'], df_episode['makespan'],
                 marker='d', linewidth=2, markersize=6, color='purple')
        # 添加趋势线
        if len(df_episode) > 2:
            z = np.polyfit(df_episode['episode'], df_episode['makespan'], 1)
            p = np.poly1d(z)
            ax7.plot(df_episode['episode'], p(df_episode['episode']),
                     "--", alpha=0.8, color='darkviolet',
                     label=f'Trend: {z[0]:.2f}s/ep')
            ax7.legend()
        ax7.set_title('Workflow Makespan', fontsize=14)
        ax7.set_xlabel('Episode', fontsize=12)
        ax7.set_ylabel('Makespan (seconds)', fontsize=12)
        ax7.grid(True, alpha=0.3)
    else:
        ax7.text(0.5, 0.5, 'No makespan data available',
                ha='center', va='center', transform=ax7.transAxes, fontsize=12)
        ax7.set_title('Workflow Makespan', fontsize=14)

    plt.suptitle('Federated RL Green Energy Scheduling - Comprehensive Metrics',
                 fontsize=18, fontweight='bold')

    plt.savefig('metrics/comprehensive_metrics.png', dpi=300, bbox_inches='tight')
    plt.show()


def plot_comparative_analysis():
    df_episode, _ = load_metrics()

    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('Comparative Analysis', fontsize=16, fontweight='bold')

    ax1 = axes[0, 0]
    if len(df_episode) > 0 and 'green_ratio' in df_episode.columns and 'total_reward' in df_episode.columns:
        scatter = ax1.scatter(df_episode['green_ratio'], df_episode['total_reward'],
                              c=df_episode['episode'], cmap='viridis', s=100, alpha=0.7)
        ax1.set_xlabel('Green Energy Ratio (%)', fontsize=12)
        ax1.set_ylabel('Total Reward', fontsize=12)
        ax1.set_title('Reward vs Green Energy Ratio', fontsize=14)
        plt.colorbar(scatter, ax=ax1, label='Episode')
        ax1.grid(True, alpha=0.3)
    else:
        ax1.text(0.5, 0.5, 'Insufficient data for scatter plot',
                ha='center', va='center', transform=ax1.transAxes, fontsize=12)
        ax1.set_title('Reward vs Green Energy Ratio', fontsize=14)

    ax2 = axes[0, 1]
    if len(df_episode) > 4 and 'green_utilization' in df_episode.columns:
        mid_point = len(df_episode) // 2
        early_episodes = df_episode.iloc[:mid_point]
        late_episodes = df_episode.iloc[mid_point:]

        data_to_plot = [
            early_episodes['green_utilization'].values,
            late_episodes['green_utilization'].values
        ]

        bp = ax2.boxplot(data_to_plot, tick_labels=['Early Episodes', 'Late Episodes'],
                         patch_artist=True)
        for patch in bp['boxes']:
            patch.set_facecolor('lightgreen')

        ax2.set_title('Green Utilization Progress', fontsize=14)
        ax2.set_ylabel('Green Utilization (%)', fontsize=12)
        ax2.grid(True, alpha=0.3)
    else:
        # 如果没有green_utilization，使用green_ratio代替
        if len(df_episode) > 4 and 'green_ratio' in df_episode.columns:
            mid_point = len(df_episode) // 2
            early_episodes = df_episode.iloc[:mid_point]
            late_episodes = df_episode.iloc[mid_point:]

            data_to_plot = [
                early_episodes['green_ratio'].values,
                late_episodes['green_ratio'].values
            ]

            bp = ax2.boxplot(data_to_plot, tick_labels=['Early Episodes', 'Late Episodes'],
                             patch_artist=True)
            for patch in bp['boxes']:
                patch.set_facecolor('lightgreen')

            ax2.set_title('Green Energy Ratio Progress', fontsize=14)
            ax2.set_ylabel('Green Energy Ratio (%)', fontsize=12)
            ax2.grid(True, alpha=0.3)
        else:
            ax2.text(0.5, 0.5, 'Insufficient data for progress analysis',
                    ha='center', va='center', transform=ax2.transAxes, fontsize=12)
            ax2.set_title('Green Energy Progress', fontsize=14)

    ax3 = axes[1, 0]
    if len(df_episode) > 0 and 'carbon_emission_kg' in df_episode.columns:
        cumulative_carbon = df_episode['carbon_emission_kg'].cumsum()
        ax3.plot(df_episode['episode'], cumulative_carbon,
                 linewidth=3, color='darkred', label='Cumulative CO2')
        ax3.fill_between(df_episode['episode'], cumulative_carbon,
                         alpha=0.3, color='red')

        # 添加平均排放线
        avg_emission = df_episode['carbon_emission_kg'].mean()
        avg_cumulative = avg_emission * df_episode['episode']
        ax3.plot(df_episode['episode'], avg_cumulative,
                '--', color='orange', alpha=0.8,
                label=f'Avg rate: {avg_emission:.3f} kg/ep')

        ax3.set_title('Cumulative Carbon Emissions', fontsize=14)
        ax3.set_xlabel('Episode', fontsize=12)
        ax3.set_ylabel('Cumulative CO2 (kg)', fontsize=12)
        ax3.legend()
        ax3.grid(True, alpha=0.3)
    else:
        ax3.text(0.5, 0.5, 'No carbon emission data available',
                ha='center', va='center', transform=ax3.transAxes, fontsize=12)
        ax3.set_title('Cumulative Carbon Emissions', fontsize=14)

    ax4 = axes[1, 1]
    if len(df_episode) > 3:
        # 根据可用数据动态构建相关性矩阵
        metrics_cols = []
        if 'total_reward' in df_episode.columns:
            metrics_cols.append('total_reward')
        if 'green_ratio' in df_episode.columns:
            metrics_cols.append('green_ratio')
        if 'green_utilization' in df_episode.columns:
            metrics_cols.append('green_utilization')
        if 'carbon_emission_kg' in df_episode.columns:
            metrics_cols.append('carbon_emission_kg')
        if 'makespan' in df_episode.columns:
            metrics_cols.append('makespan')
        if 'total_used' in df_episode.columns:
            metrics_cols.append('total_used')

        if len(metrics_cols) >= 2:
            corr_matrix = df_episode[metrics_cols].corr()
            sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0,
                        square=True, linewidths=1, ax=ax4, fmt='.3f')
            ax4.set_title('Metrics Correlation Matrix', fontsize=14)
        else:
            ax4.text(0.5, 0.5, 'Insufficient metrics for correlation analysis',
                    ha='center', va='center', transform=ax4.transAxes, fontsize=12)
            ax4.set_title('Metrics Correlation Matrix', fontsize=14)
    else:
        ax4.text(0.5, 0.5, 'Insufficient data for correlation analysis',
                ha='center', va='center', transform=ax4.transAxes, fontsize=12)
        ax4.set_title('Metrics Correlation Matrix', fontsize=14)

    plt.tight_layout()
    plt.savefig('metrics/comparative_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()


def plot_local_agents_training_curves(training_metrics):
    """绘制所有local agents的训练曲线"""
    # 获取所有local agents
    local_agents = sorted([k for k in training_metrics.keys() if k.startswith('local_')])

    if not local_agents:
        print("No local agent training data found.")
        return

    # 创建图形
    n_agents = len(local_agents)
    n_cols = 3
    n_rows = (n_agents + n_cols - 1) // n_cols  # 向上取整

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 4 * n_rows))
    fig.suptitle('Local Agents Training Curves', fontsize=16, fontweight='bold')

    # 如果只有一行，确保axes是二维数组
    if n_rows == 1:
        axes = axes.reshape(1, -1)

    # 扁平化axes数组以便遍历
    axes_flat = axes.flatten()

    # 绘制每个local agent的曲线
    for idx, agent_key in enumerate(local_agents):
        if idx < len(axes_flat):
            ax = axes_flat[idx]
            agent_data = training_metrics[agent_key]

            if agent_data['policy_loss']:
                # 创建次坐标轴用于entropy
                ax2 = ax.twinx()

                # 绘制losses
                steps = range(1, len(agent_data['policy_loss']) + 1)
                line1 = ax.plot(steps, agent_data['policy_loss'],
                                label='Policy Loss', color='blue', alpha=0.7)
                line2 = ax.plot(steps, agent_data['value_loss'],
                                label='Value Loss', color='orange', alpha=0.7)

                # 绘制entropy在右轴
                line3 = ax2.plot(steps, agent_data['entropy'],
                                 label='Entropy', color='green', alpha=0.7)

                # 添加移动平均线
                if len(steps) > 20:
                    window = min(50, len(steps) // 4)
                    policy_ma = np.convolve(agent_data['policy_loss'],
                                            np.ones(window) / window, mode='valid')
                    ax.plot(range(window - 1, len(steps)), policy_ma,
                            color='darkblue', linewidth=2, alpha=0.8)

                ax.set_title(f'Local Agent {idx}', fontsize=12)
                ax.set_xlabel('Training Steps')
                ax.set_ylabel('Loss', color='black')
                ax2.set_ylabel('Entropy', color='green')

                # 合并图例
                lines = line1 + line2 + line3
                labels = [l.get_label() for l in lines]
                ax.legend(lines, labels, loc='upper right')

                ax.grid(True, alpha=0.3)
                ax2.grid(False)
            else:
                ax.text(0.5, 0.5, f'No training data\nfor Local Agent {idx}',
                        ha='center', va='center', transform=ax.transAxes)
                ax.set_title(f'Local Agent {idx}', fontsize=12)

    # 隐藏多余的子图
    for idx in range(len(local_agents), len(axes_flat)):
        axes_flat[idx].axis('off')

    plt.tight_layout()
    plt.savefig('metrics/local_agents_training_curves.png', dpi=300, bbox_inches='tight')
    print("Saved local agents training curves to metrics/local_agents_training_curves.png")


def plot_agents_comparison_detailed(training_metrics):
    """创建更详细的agents比较图"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('Agents Training Comparison', fontsize=16, fontweight='bold')

    # 1. 比较所有agents的最终policy loss
    ax1 = axes[0, 0]
    agent_names = []
    final_losses = []

    # Global agent
    if 'global' in training_metrics and training_metrics['global']['policy_loss']:
        agent_names.append('Global')
        final_losses.append(np.mean(training_metrics['global']['policy_loss'][-50:]))

    # Local agents
    local_agents = sorted([k for k in training_metrics.keys() if k.startswith('local_')])
    for agent in local_agents[:10]:
        if training_metrics[agent]['policy_loss']:
            agent_names.append(agent.replace('local_', 'L'))
            final_losses.append(np.mean(training_metrics[agent]['policy_loss'][-50:]))

    if agent_names:
        bars = ax1.bar(range(len(agent_names)), final_losses)
        if 'Global' in agent_names:
            bars[0].set_color('darkblue')
        ax1.set_xticks(range(len(agent_names)))
        ax1.set_xticklabels(agent_names, rotation=45)
        ax1.set_title('Final Policy Loss by Agent (Last 50 Updates Avg)')
        ax1.set_ylabel('Policy Loss')
        ax1.grid(True, alpha=0.3, axis='y')

    # 2. 训练进度热图
    ax2 = axes[0, 1]
    all_agents = ['global'] + local_agents[:10]
    max_updates = max([len(training_metrics[agent]['policy_loss'])
                       for agent in all_agents if agent in training_metrics], default=0)

    if max_updates > 0:
        heatmap_data = []
        for agent in all_agents:
            if agent in training_metrics and training_metrics[agent]['policy_loss']:
                updates = len(training_metrics[agent]['policy_loss'])
                progress = [1] * updates + [0] * (max_updates - updates)
                # 下采样到100个点
                if max_updates > 100:
                    step = max_updates // 100
                    progress = progress[::step][:100]
                heatmap_data.append(progress)
            else:
                heatmap_data.append([0] * min(100, max_updates))

        if heatmap_data:
            sns.heatmap(heatmap_data, cmap='YlOrRd', cbar_kws={'label': 'Training Active'},
                        ax=ax2, xticklabels=False,
                        yticklabels=[a.replace('local_', 'L') for a in all_agents])
            ax2.set_title('Training Progress Heatmap')
            ax2.set_xlabel('Training Steps (normalized)')

    # 3. Policy Loss收敛曲线比较
    ax3 = axes[1, 0]
    colors = plt.cm.tab10(np.linspace(0, 1, len(all_agents[:6])))

    for idx, agent in enumerate(all_agents[:6]):  # 最多显示6个
        if agent in training_metrics and training_metrics[agent]['policy_loss']:
            losses = training_metrics[agent]['policy_loss']
            if len(losses) > 20:
                window = 50
                ma = np.convolve(losses, np.ones(window) / window, mode='valid')
                label = 'Global' if agent == 'global' else agent.replace('local_', 'Local ')
                ax3.plot(ma, label=label, color=colors[idx], linewidth=2)

    ax3.set_title('Policy Loss Convergence Comparison')
    ax3.set_xlabel('Training Steps')
    ax3.set_ylabel('Policy Loss (Moving Average)')
    ax3.legend()
    ax3.grid(True, alpha=0.3)

    ax4 = axes[1, 1]
    ax4.axis('off')

    summary_text = "Training Summary\n" + "=" * 30 + "\n\n"

    # Global agent统计
    if 'global' in training_metrics and training_metrics['global']['policy_loss']:
        global_updates = len(training_metrics['global']['policy_loss'])
        global_final_loss = np.mean(training_metrics['global']['policy_loss'][-50:])
        summary_text += f"Global Agent:\n"
        summary_text += f"  Updates: {global_updates}\n"
        summary_text += f"  Final Policy Loss: {global_final_loss:.4f}\n\n"

    # Local agents统计
    active_locals = sum(1 for agent in local_agents
                        if agent in training_metrics and training_metrics[agent]['policy_loss'])
    if active_locals > 0:
        total_local_updates = sum(len(training_metrics[agent]['policy_loss'])
                                  for agent in local_agents
                                  if agent in training_metrics and training_metrics[agent]['policy_loss'])
        avg_local_updates = total_local_updates / active_locals

        summary_text += f"Local Agents:\n"
        summary_text += f"  Active Agents: {active_locals}/{len(local_agents)}\n"
        summary_text += f"  Avg Updates: {avg_local_updates:.1f}\n"

        update_counts = [(agent, len(training_metrics[agent]['policy_loss']))
                         for agent in local_agents
                         if agent in training_metrics and training_metrics[agent]['policy_loss']]
        if update_counts:
            update_counts.sort(key=lambda x: x[1])
            summary_text += f"  Most trained: {update_counts[-1][0]} ({update_counts[-1][1]} updates)\n"
            summary_text += f"  Least trained: {update_counts[0][0]} ({update_counts[0][1]} updates)\n"

    ax4.text(0.1, 0.9, summary_text, transform=ax4.transAxes,
             fontsize=11, verticalalignment='top', fontfamily='monospace')

    plt.tight_layout()
    plt.savefig('metrics/agents_training_comparison.png', dpi=300, bbox_inches='tight')
    print("Saved agents training comparison to metrics/agents_training_comparison.png")


def plot_local_agents_training_curves_separated(training_metrics):
    """绘制所有local agents的训练曲线 - 每个指标单独绘制"""
    # 获取所有local agents
    local_agents = sorted([k for k in training_metrics.keys() if k.startswith('local_')])

    if not local_agents:
        print("No local agent training data found.")
        return

    # 限制显示的agent数量，避免图太大
    max_agents = min(4, len(local_agents))  # 最多显示4个agents
    local_agents = local_agents[:max_agents]

    # 创建图形 - 每个agent占3行（policy_loss, value_loss, entropy）
    fig, axes = plt.subplots(3, max_agents, figsize=(5 * max_agents, 12))
    fig.suptitle('Local Agents Training Curves (Separated Metrics)', fontsize=16, fontweight='bold')

    # 如果只有一个agent，确保axes是二维数组
    if max_agents == 1:
        axes = axes.reshape(-1, 1)

    # 绘制每个local agent的曲线
    for col_idx, agent_key in enumerate(local_agents):
        agent_data = training_metrics[agent_key]
        agent_num = agent_key.replace('local_', '')

        if agent_data['policy_loss']:
            steps = range(1, len(agent_data['policy_loss']) + 1)

            # Policy Loss
            ax_policy = axes[0, col_idx]
            ax_policy.plot(steps, agent_data['policy_loss'],
                           color='blue', alpha=0.6, linewidth=1)

            # 添加移动平均线
            if len(steps) > 20:
                window = min(50, len(steps) // 4)
                policy_ma = np.convolve(agent_data['policy_loss'],
                                        np.ones(window) / window, mode='valid')
                ax_policy.plot(range(window - 1, len(steps)), policy_ma,
                               color='darkblue', linewidth=2, label=f'MA({window})')

            ax_policy.set_title(f'Agent {agent_num} - Policy Loss', fontsize=11)
            ax_policy.set_xlabel('Training Steps')
            ax_policy.set_ylabel('Policy Loss')
            ax_policy.grid(True, alpha=0.3)
            ax_policy.legend(loc='upper right')

            # Value Loss
            ax_value = axes[1, col_idx]
            ax_value.plot(steps, agent_data['value_loss'],
                          color='orange', alpha=0.6, linewidth=1)

            if len(steps) > 20:
                window = min(50, len(steps) // 4)
                value_ma = np.convolve(agent_data['value_loss'],
                                       np.ones(window) / window, mode='valid')
                ax_value.plot(range(window - 1, len(steps)), value_ma,
                              color='darkorange', linewidth=2, label=f'MA({window})')

            ax_value.set_title(f'Agent {agent_num} - Value Loss', fontsize=11)
            ax_value.set_xlabel('Training Steps')
            ax_value.set_ylabel('Value Loss')
            ax_value.grid(True, alpha=0.3)
            ax_value.legend(loc='upper right')

            # Entropy
            ax_entropy = axes[2, col_idx]
            ax_entropy.plot(steps, agent_data['entropy'],
                            color='green', alpha=0.6, linewidth=1)

            if len(steps) > 20:
                window = min(50, len(steps) // 4)
                entropy_ma = np.convolve(agent_data['entropy'],
                                         np.ones(window) / window, mode='valid')
                ax_entropy.plot(range(window - 1, len(steps)), entropy_ma,
                                color='darkgreen', linewidth=2, label=f'MA({window})')

            ax_entropy.set_title(f'Agent {agent_num} - Entropy', fontsize=11)
            ax_entropy.set_xlabel('Training Steps')
            ax_entropy.set_ylabel('Entropy')
            ax_entropy.grid(True, alpha=0.3)
            ax_entropy.legend(loc='upper right')

            # 添加统计信息
            final_policy = np.mean(agent_data['policy_loss'][-20:]) if len(agent_data['policy_loss']) > 20 else \
            agent_data['policy_loss'][-1]
            final_value = np.mean(agent_data['value_loss'][-20:]) if len(agent_data['value_loss']) > 20 else \
            agent_data['value_loss'][-1]
            final_entropy = np.mean(agent_data['entropy'][-20:]) if len(agent_data['entropy']) > 20 else \
            agent_data['entropy'][-1]

            ax_policy.text(0.02, 0.98, f'Final: {final_policy:.4f}',
                           transform=ax_policy.transAxes, fontsize=9,
                           verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
            ax_value.text(0.02, 0.98, f'Final: {final_value:.4f}',
                          transform=ax_value.transAxes, fontsize=9,
                          verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
            ax_entropy.text(0.02, 0.98, f'Final: {final_entropy:.4f}',
                            transform=ax_entropy.transAxes, fontsize=9,
                            verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        else:
            for row in range(3):
                axes[row, col_idx].text(0.5, 0.5, f'No training data\nfor Agent {agent_num}',
                                        ha='center', va='center',
                                        transform=axes[row, col_idx].transAxes)
                axes[row, col_idx].set_title(f'Agent {agent_num}', fontsize=11)

    plt.tight_layout()
    plt.savefig('metrics/local_agents_training_curves_separated.png', dpi=300, bbox_inches='tight')
    print("Saved separated local agents training curves to metrics/local_agents_training_curves_separated.png")


def generate_summary_report():
    df_episode, training_metrics = load_metrics()

    report = []
    report.append("=" * 70)
    report.append("PPO GREEN ENERGY SCHEDULING - SUMMARY REPORT")
    report.append("=" * 70)
    report.append("")

    if len(df_episode) > 0:
        report.append("EPISODE STATISTICS:")
        report.append(f"  Total Episodes: {len(df_episode)}")

        if 'total_reward' in df_episode.columns:
            report.append(f"  Average Reward: {df_episode['total_reward'].mean():.3f}")
            report.append(
                f"  Best Reward: {df_episode['total_reward'].max():.3f} (Episode {df_episode['total_reward'].idxmax() + 1})")
            if len(df_episode) > 1:
                report.append(
                    f"  Reward Improvement: {df_episode['total_reward'].iloc[-1] - df_episode['total_reward'].iloc[0]:.3f}")
        else:
            report.append("  No reward data available")
        report.append("")
    else:
        report.append("No episode data available.")
        report.append("")

    if len(df_episode) > 0:
        report.append("GREEN ENERGY METRICS:")
        if 'green_ratio' in df_episode.columns:
            report.append(f"  Average Green Ratio: {df_episode['green_ratio'].mean():.2f}%")
            report.append(f"  Final Green Ratio: {df_episode['green_ratio'].iloc[-1]:.2f}%")

        if 'green_utilization' in df_episode.columns:
            report.append(f"  Average Green Utilization: {df_episode['green_utilization'].mean():.2f}%")
            report.append(f"  Best Green Utilization: {df_episode['green_utilization'].max():.2f}%")

        # 添加能源使用统计
        if 'green_used' in df_episode.columns and 'brown_used' in df_episode.columns:
            total_green_kwh = df_episode['green_used'].sum() / 3600000  # J to kWh
            total_brown_kwh = df_episode['brown_used'].sum() / 3600000  # J to kWh
            total_energy_kwh = total_green_kwh + total_brown_kwh
            if total_energy_kwh > 0:
                report.append(f"  Total Green Energy Used: {total_green_kwh:.2f} kWh")
                report.append(f"  Total Brown Energy Used: {total_brown_kwh:.2f} kWh")
                report.append(f"  Overall Green Percentage: {(total_green_kwh/total_energy_kwh)*100:.2f}%")
        report.append("")

    if len(df_episode) > 0 and 'carbon_emission_kg' in df_episode.columns:
        report.append("CARBON EMISSIONS:")
        report.append(f"  Total Carbon Emissions: {df_episode['carbon_emission_kg'].sum():.3f} kg CO2")
        report.append(f"  Average per Episode: {df_episode['carbon_emission_kg'].mean():.3f} kg CO2")
        if len(df_episode) > 1:
            reduction = df_episode['carbon_emission_kg'].iloc[0] - df_episode['carbon_emission_kg'].iloc[-1]
            report.append(f"  Emission Change (first vs last): {reduction:.3f} kg CO2")
        report.append(f"  Best (lowest) Emission: {df_episode['carbon_emission_kg'].min():.3f} kg CO2")
        report.append(f"  Worst (highest) Emission: {df_episode['carbon_emission_kg'].max():.3f} kg CO2")
        report.append("")

    if len(df_episode) > 0 and 'makespan' in df_episode.columns:
        report.append("PERFORMANCE METRICS:")
        report.append(f"  Average Makespan: {df_episode['makespan'].mean():.2f}s")
        report.append(f"  Best (shortest) Makespan: {df_episode['makespan'].min():.2f}s")
        report.append(f"  Worst (longest) Makespan: {df_episode['makespan'].max():.2f}s")
        if len(df_episode) > 1:
            improvement = df_episode['makespan'].iloc[0] - df_episode['makespan'].iloc[-1]
            report.append(f"  Makespan Improvement (first vs last): {improvement:.2f}s")
        report.append("")

    # 添加训练统计
    if training_metrics:
        report.append("TRAINING STATISTICS:")

        # Global agent
        if 'global' in training_metrics and training_metrics['global']['policy_loss']:
            global_updates = len(training_metrics['global']['policy_loss'])
            final_policy_loss = np.mean(training_metrics['global']['policy_loss'][-20:]) if len(training_metrics['global']['policy_loss']) >= 20 else training_metrics['global']['policy_loss'][-1]
            final_value_loss = np.mean(training_metrics['global']['value_loss'][-20:]) if len(training_metrics['global']['value_loss']) >= 20 else training_metrics['global']['value_loss'][-1]

            report.append(f"  Global Agent:")
            report.append(f"    Training Updates: {global_updates}")
            report.append(f"    Final Policy Loss: {final_policy_loss:.4f}")
            report.append(f"    Final Value Loss: {final_value_loss:.4f}")

        # Local agents
        local_agents = [k for k in training_metrics.keys() if k.startswith('local_')]
        active_locals = sum(1 for agent in local_agents
                            if training_metrics[agent]['policy_loss'])

        if local_agents:
            report.append(f"  Local Agents:")
            report.append(f"    Total Local Agents: {len(local_agents)}")
            report.append(f"    Active Local Agents: {active_locals}")

            if active_locals > 0:
                total_updates = sum(len(training_metrics[agent]['policy_loss'])
                                    for agent in local_agents
                                    if training_metrics[agent]['policy_loss'])
                report.append(f"    Total Local Updates: {total_updates}")
                report.append(f"    Average Updates per Active Agent: {total_updates / active_locals:.1f}")

                # 找出训练最多和最少的agent
                update_counts = [(agent, len(training_metrics[agent]['policy_loss']))
                                for agent in local_agents
                                if training_metrics[agent]['policy_loss']]
                if update_counts:
                    update_counts.sort(key=lambda x: x[1])
                    report.append(f"    Most Trained: {update_counts[-1][0]} ({update_counts[-1][1]} updates)")
                    report.append(f"    Least Trained: {update_counts[0][0]} ({update_counts[0][1]} updates)")

        report.append("")

    # 保存报告
    try:
        with open("metrics/summary_report.txt", "w", encoding='utf-8') as f:
            f.write("\n".join(report))
        print("Summary report saved to metrics/summary_report.txt")
    except Exception as e:
        print(f"Failed to save summary report: {e}")

    # 打印报告
    print("\n".join(report))


if __name__ == "__main__":
    print("Generating comprehensive metrics visualization...")
    _, training_metrics = load_metrics()

    plot_comprehensive_metrics()

    if training_metrics:
        print("\nGenerating local agents training curves...")
        plot_local_agents_training_curves_separated(training_metrics)

        print("\nGenerating agents comparison...")
        plot_agents_comparison_detailed(training_metrics)

    print("\nGenerating comparative analysis...")
    plot_comparative_analysis()

    print("\nGenerating summary report...")
    generate_summary_report()

    print("\nAll visualizations saved in 'metrics/' directory!")