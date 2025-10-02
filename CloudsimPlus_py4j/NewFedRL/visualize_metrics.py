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
        with open("metrics_fedavg/episode_metrics.json", "r") as f:
            episode_metrics = json.load(f)

        with open("metrics_fedavg/training_metrics.json", "r") as f:
            training_metrics = json.load(f)

        return pd.DataFrame(episode_metrics), training_metrics
    except:
        print("No metrics found. Using legacy format...")
        with open("episode_metrics_log.jsonl", "r") as f:
            records = [json.loads(line) for line in f]
        return pd.DataFrame(records), None


def plot_comprehensive_metrics():
    df_episode, training_metrics = load_metrics()

    fig = plt.figure(figsize=(20, 20))
    gs = GridSpec(4, 3, figure=fig, hspace=0.3, wspace=0.25)

    ax1 = fig.add_subplot(gs[0, :])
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

    if training_metrics:
        # Global Agent Losses
        ax2 = fig.add_subplot(gs[1, 0])
        if 'global' in training_metrics and training_metrics['global']['policy_loss']:
            episodes = range(1, len(training_metrics['global']['policy_loss']) + 1)
            ax2.plot(episodes, training_metrics['global']['policy_loss'],
                     label='Policy Loss', linewidth=2)
            ax2.set_title('Global Agent Policy Losses', fontsize=14)
            ax2.set_xlabel('Training Steps', fontsize=12)
            ax2.set_ylabel('Loss', fontsize=12)
            ax2.legend()
            ax2.grid(True, alpha=0.3)

            ax3 = fig.add_subplot(gs[1, 1])
            episodes = range(1, len(training_metrics['global']['value_loss']) + 1)
            ax3.plot(episodes, training_metrics['global']['value_loss'],
                     label='Value Loss', linewidth=2)
            ax3.set_title('Global Agent Value Losses', fontsize=14)
            ax3.set_xlabel('Training Steps', fontsize=12)
            ax3.set_ylabel('Loss', fontsize=12)
            ax3.legend()
            ax3.grid(True, alpha=0.3)

        if 'central' in training_metrics and training_metrics['central']['policy_loss']:
            ax4 = fig.add_subplot(gs[1, 2])
            episodes = range(1, len(training_metrics['central']['policy_loss']) + 1)
            ax4.plot(episodes, training_metrics['central']['policy_loss'],
                     label='Policy Loss', linewidth=2)
            ax4.plot(episodes, training_metrics['central']['value_loss'],
                     label='Value Loss', linewidth=2)
            ax4.set_title('Central Model Training Losses', fontsize=14)
            ax4.set_xlabel('Training Steps', fontsize=12)
            ax4.set_ylabel('Loss', fontsize=12)
            ax4.legend()
            ax4.grid(True, alpha=0.3)

            ax5 = fig.add_subplot(gs[2, 0])
            episodes = range(1, len(training_metrics['central']['value_loss']) + 1)

            ax5.plot(episodes, training_metrics['central']['value_loss'],
                     label='Value Loss', linewidth=2)
            ax5.set_title('Central Model Training Losses', fontsize=14)
            ax5.set_xlabel('Training Steps', fontsize=12)
            ax5.set_ylabel('Loss', fontsize=12)
            ax4.legend()
            ax5.grid(True, alpha=0.3)

    ax6 = fig.add_subplot(gs[2, 1])
    if 'green_utilization' in df_episode.columns:
        ax6.plot(df_episode['episode'], df_episode['green_utilization'],
                 marker='s', linewidth=2, markersize=6, color='green',
                 label='Green Utilization %')
    ax6.plot(df_episode['episode'], df_episode['green_ratio'],
             marker='^', linewidth=2, markersize=6, color='darkgreen',
             label='Green Energy Ratio %')
    ax6.set_title('Green Energy Metrics', fontsize=14)
    ax6.set_xlabel('Episode', fontsize=12)
    ax6.set_ylabel('Percentage (%)', fontsize=12)
    ax6.legend()
    ax6.grid(True, alpha=0.3)
    ax6.set_ylim(0, 105)

    ax7 = fig.add_subplot(gs[2, 2])
    if 'carbon_emission_kg' in df_episode.columns:
        ax7.bar(df_episode['episode'], df_episode['carbon_emission_kg'],
                color='darkred', alpha=0.7)
        ax7.set_title('Carbon Emissions per Episode', fontsize=14)
        ax7.set_xlabel('Episode', fontsize=12)
        ax7.set_ylabel('Carbon Emission (kg CO2)', fontsize=12)
        ax7.grid(True, alpha=0.3, axis='y')

    ax8 = fig.add_subplot(gs[3, 0])
    if 'green_used' in df_episode.columns and 'brown_used' in df_episode.columns:
        width = 0.8
        green_bars = ax8.bar(df_episode['episode'], df_episode['green_used'] / 1000,
                             width, label='Green Energy', color='green', alpha=0.8)
        brown_bars = ax8.bar(df_episode['episode'], df_episode['brown_used'] / 1000,
                             width, bottom=df_episode['green_used'] / 1000,
                             label='Brown Energy', color='brown', alpha=0.8)
        ax8.set_title('Energy Consumption Breakdown', fontsize=14)
        ax8.set_xlabel('Episode', fontsize=12)
        ax8.set_ylabel('Energy (kJ)', fontsize=12)
        ax8.legend()
        ax8.grid(True, alpha=0.3, axis='y')

    ax9 = fig.add_subplot(gs[3, 1])
    if 'makespan' in df_episode.columns:
        ax9.plot(df_episode['episode'], df_episode['makespan'],
                 marker='d', linewidth=2, markersize=6, color='purple')
        ax9.set_title('Workflow Makespan', fontsize=14)
        ax9.set_xlabel('Episode', fontsize=12)
        ax9.set_ylabel('Makespan (seconds)', fontsize=12)
        ax9.grid(True, alpha=0.3)

    plt.suptitle('Federated RL Green Energy Scheduling - Comprehensive Metrics',
                 fontsize=18, fontweight='bold')

    plt.savefig('metrics/comprehensive_metrics.png', dpi=300, bbox_inches='tight')
    plt.show()


def plot_comparative_analysis():
    df_episode, _ = load_metrics()

    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('Comparative Analysis', fontsize=16, fontweight='bold')

    ax1 = axes[0, 0]
    scatter = ax1.scatter(df_episode['green_ratio'], df_episode['total_reward'],
                          c=df_episode['episode'], cmap='viridis', s=100, alpha=0.7)
    ax1.set_xlabel('Green Energy Ratio (%)', fontsize=12)
    ax1.set_ylabel('Total Reward', fontsize=12)
    ax1.set_title('Reward vs Green Energy Ratio', fontsize=14)
    plt.colorbar(scatter, ax=ax1, label='Episode')

    ax2 = axes[0, 1]
    if 'green_utilization' in df_episode.columns:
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

    ax3 = axes[1, 0]
    if 'carbon_emission_kg' in df_episode.columns:
        cumulative_carbon = df_episode['carbon_emission_kg'].cumsum()
        ax3.plot(df_episode['episode'], cumulative_carbon,
                 linewidth=3, color='darkred')
        ax3.fill_between(df_episode['episode'], cumulative_carbon,
                         alpha=0.3, color='red')
        ax3.set_title('Cumulative Carbon Emissions', fontsize=14)
        ax3.set_xlabel('Episode', fontsize=12)
        ax3.set_ylabel('Cumulative CO2 (kg)', fontsize=12)
        ax3.grid(True, alpha=0.3)

    ax4 = axes[1, 1]
    if len(df_episode) > 3:
        metrics_cols = ['total_reward', 'green_ratio']
        if 'green_utilization' in df_episode.columns:
            metrics_cols.append('green_utilization')
        if 'carbon_emission_kg' in df_episode.columns:
            metrics_cols.append('carbon_emission_kg')
        if 'makespan' in df_episode.columns:
            metrics_cols.append('makespan')

        corr_matrix = df_episode[metrics_cols].corr()
        sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0,
                    square=True, linewidths=1, ax=ax4)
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
    for agent in local_agents[:10]:  # 最多显示10个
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


def generate_summary_report():
    df_episode, training_metrics = load_metrics()

    report = []
    report.append("=" * 70)
    report.append("FEDERATED RL GREEN ENERGY SCHEDULING - SUMMARY REPORT")
    report.append("=" * 70)
    report.append("")

    report.append("EPISODE STATISTICS:")
    report.append(f"  Total Episodes: {len(df_episode)}")
    report.append(f"  Average Reward: {df_episode['total_reward'].mean():.3f}")
    report.append(
        f"  Best Reward: {df_episode['total_reward'].max():.3f} (Episode {df_episode['total_reward'].idxmax() + 1})")
    report.append(
        f"  Reward Improvement: {df_episode['total_reward'].iloc[-1] - df_episode['total_reward'].iloc[0]:.3f}")
    report.append("")

    report.append("GREEN ENERGY METRICS:")
    report.append(f"  Average Green Ratio: {df_episode['green_ratio'].mean():.2f}%")
    report.append(f"  Final Green Ratio: {df_episode['green_ratio'].iloc[-1]:.2f}%")
    if 'green_utilization' in df_episode.columns:
        report.append(f"  Average Green Utilization: {df_episode['green_utilization'].mean():.2f}%")
        report.append(f"  Best Green Utilization: {df_episode['green_utilization'].max():.2f}%")
    report.append("")

    if 'carbon_emission_kg' in df_episode.columns:
        report.append("CARBON EMISSIONS:")
        report.append(f"  Total Carbon Emissions: {df_episode['carbon_emission_kg'].sum():.3f} kg CO2")
        report.append(f"  Average per Episode: {df_episode['carbon_emission_kg'].mean():.3f} kg CO2")
        report.append(
            f"  Reduction (first vs last): {(df_episode['carbon_emission_kg'].iloc[0] - df_episode['carbon_emission_kg'].iloc[-1]):.3f} kg CO2")
    report.append("")

    if 'makespan' in df_episode.columns:
        report.append("PERFORMANCE METRICS:")
        report.append(f"  Average Makespan: {df_episode['makespan'].mean():.2f}s")
        report.append(f"  Best Makespan: {df_episode['makespan'].min():.2f}s")
    report.append("")

    # 添加训练统计
    if training_metrics:
        report.append("TRAINING STATISTICS:")

        # Global agent
        if 'global' in training_metrics and training_metrics['global']['policy_loss']:
            global_updates = len(training_metrics['global']['policy_loss'])
            report.append(f"  Global Agent: {global_updates} updates")

        # Local agents
        local_agents = [k for k in training_metrics.keys() if k.startswith('local_')]
        active_locals = sum(1 for agent in local_agents
                            if training_metrics[agent]['policy_loss'])
        report.append(f"  Active Local Agents: {active_locals}/{len(local_agents)}")

        if active_locals > 0:
            total_updates = sum(len(training_metrics[agent]['policy_loss'])
                                for agent in local_agents
                                if training_metrics[agent]['policy_loss'])
            report.append(f"  Total Local Updates: {total_updates}")
            report.append(f"  Average Updates per Active Agent: {total_updates / active_locals:.1f}")

    with open("metrics/summary_report.txt", "w") as f:
        f.write("\n".join(report))

    print("\n".join(report))


if __name__ == "__main__":
    print("Generating comprehensive metrics visualization...")
    _, training_metrics = load_metrics()

    plot_comprehensive_metrics()

    if training_metrics:
        print("\nGenerating local agents training curves...")
        plot_local_agents_training_curves(training_metrics)

        print("\nGenerating agents comparison...")
        plot_agents_comparison_detailed(training_metrics)

    print("\nGenerating comparative analysis...")
    plot_comparative_analysis()

    print("\nGenerating summary report...")
    generate_summary_report()

    print("\nAll visualizations saved in 'metrics/' directory!")