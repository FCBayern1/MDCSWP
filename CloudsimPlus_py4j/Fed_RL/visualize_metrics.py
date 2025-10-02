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
        with open("metrics/episode_metrics.json", "r") as f:
            episode_metrics = json.load(f)

        with open("metrics/training_metrics.json", "r") as f:
            training_metrics = json.load(f)

        return pd.DataFrame(episode_metrics), training_metrics
    except:
        print("No metrics found. Using legacy format...")
        with open("episode_metrics_log.jsonl", "r") as f:
            records = [json.loads(line) for line in f]
        return pd.DataFrame(records), None


def plot_comprehensive_metrics():
    df_episode, training_metrics = load_metrics()

    fig = plt.figure(figsize=(20, 16))
    gs = GridSpec(4, 2, figure=fig, hspace=0.3, wspace=0.25)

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
        episodes = range(1, len(training_metrics['global']['policy_loss']) + 1)
        ax2.plot(episodes, training_metrics['global']['policy_loss'],
                 label='Policy Loss', linewidth=2)
        ax2.plot(episodes, training_metrics['global']['value_loss'],
                 label='Value Loss', linewidth=2)
        ax2.set_title('Global Agent Training Losses', fontsize=14)
        ax2.set_xlabel('Training Steps', fontsize=12)
        ax2.set_ylabel('Loss', fontsize=12)
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        if training_metrics['central']['policy_loss']:
            ax3 = fig.add_subplot(gs[1, 1])
            episodes = range(1, len(training_metrics['central']['policy_loss']) + 1)
            ax3.plot(episodes, training_metrics['central']['policy_loss'],
                     label='Policy Loss', linewidth=2)
            ax3.plot(episodes, training_metrics['central']['value_loss'],
                     label='Value Loss', linewidth=2)
            ax3.set_title('Central Model Training Losses', fontsize=14)
            ax3.set_xlabel('Training Steps', fontsize=12)
            ax3.set_ylabel('Loss', fontsize=12)
            ax3.legend()
            ax3.grid(True, alpha=0.3)

    ax4 = fig.add_subplot(gs[2, 0])
    if 'green_utilization' in df_episode.columns:
        ax4.plot(df_episode['episode'], df_episode['green_utilization'],
                 marker='s', linewidth=2, markersize=6, color='green',
                 label='Green Utilization %')
    ax4.plot(df_episode['episode'], df_episode['green_ratio'],
             marker='^', linewidth=2, markersize=6, color='darkgreen',
             label='Green Energy Ratio %')
    ax4.set_title('Green Energy Metrics', fontsize=14)
    ax4.set_xlabel('Episode', fontsize=12)
    ax4.set_ylabel('Percentage (%)', fontsize=12)
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    ax4.set_ylim(0, 105)

    ax5 = fig.add_subplot(gs[2, 1])
    if 'carbon_emission_kg' in df_episode.columns:
        ax5.bar(df_episode['episode'], df_episode['carbon_emission_kg'],
                color='darkred', alpha=0.7)
        ax5.set_title('Carbon Emissions per Episode', fontsize=14)
        ax5.set_xlabel('Episode', fontsize=12)
        ax5.set_ylabel('Carbon Emission (kg CO2)', fontsize=12)
        ax5.grid(True, alpha=0.3, axis='y')

    ax6 = fig.add_subplot(gs[3, 0])
    if 'green_used' in df_episode.columns and 'brown_used' in df_episode.columns:
        width = 0.8
        green_bars = ax6.bar(df_episode['episode'], df_episode['green_used'] / 1000,
                             width, label='Green Energy', color='green', alpha=0.8)
        brown_bars = ax6.bar(df_episode['episode'], df_episode['brown_used'] / 1000,
                             width, bottom=df_episode['green_used'] / 1000,
                             label='Brown Energy', color='brown', alpha=0.8)
        ax6.set_title('Energy Consumption Breakdown', fontsize=14)
        ax6.set_xlabel('Episode', fontsize=12)
        ax6.set_ylabel('Energy (kJ)', fontsize=12)
        ax6.legend()
        ax6.grid(True, alpha=0.3, axis='y')

    ax7 = fig.add_subplot(gs[3, 1])
    if 'makespan' in df_episode.columns:
        ax7.plot(df_episode['episode'], df_episode['makespan'],
                 marker='d', linewidth=2, markersize=6, color='purple')
        ax7.set_title('Workflow Makespan', fontsize=14)
        ax7.set_xlabel('Episode', fontsize=12)
        ax7.set_ylabel('Makespan (seconds)', fontsize=12)
        ax7.grid(True, alpha=0.3)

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

    with open("metrics/summary_report.txt", "w") as f:
        f.write("\n".join(report))

    print("\n".join(report))


if __name__ == "__main__":
    print("Generating comprehensive metrics visualization...")
    plot_comprehensive_metrics()

    print("\nGenerating comparative analysis...")
    plot_comparative_analysis()

    print("\nGenerating summary report...")
    generate_summary_report()

    print("\nAll visualizations saved in 'metrics/' directory!")