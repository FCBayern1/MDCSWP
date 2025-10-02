"""
Visualization script for Secure Federated Learning metrics
"""

import json
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from pathlib import Path
import pandas as pd
from datetime import datetime

# 设置绘图风格
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

class SecureFedVisualizer:
    def __init__(self, metrics_dir='metrics'):
        self.metrics_dir = Path(metrics_dir)
        self.load_metrics()

    def load_metrics(self):
        """加载所有指标文件"""
        try:
            with open(self.metrics_dir / 'episode_metrics.json', 'r') as f:
                self.episode_metrics = json.load(f)
        except:
            self.episode_metrics = []

        try:
            with open(self.metrics_dir / 'training_metrics.json', 'r') as f:
                self.training_metrics = json.load(f)
        except:
            self.training_metrics = {}

        try:
            with open(self.metrics_dir / 'fed_metrics.json', 'r') as f:
                self.fed_metrics = json.load(f)
        except:
            self.fed_metrics = {}

    def plot_privacy_budget_usage(self):
        """绘制隐私预算使用情况"""
        if 'privacy_budget_used' not in self.fed_metrics:
            print("No privacy budget data available")
            return

        fig, axes = plt.subplots(2, 1, figsize=(12, 8))

        # 累积隐私预算
        rounds = list(range(1, self.fed_metrics['aggregation_rounds'] + 1))
        if rounds:
            # 计算每轮的隐私预算
            epsilon_per_round = self.fed_metrics.get('dp_epsilon', 1.0)
            cumulative_budget = [epsilon_per_round * i for i in rounds]

            axes[0].plot(rounds, cumulative_budget, 'b-', linewidth=2, label='Cumulative Privacy Budget')
            axes[0].fill_between(rounds, 0, cumulative_budget, alpha=0.3)
            axes[0].set_xlabel('Aggregation Round')
            axes[0].set_ylabel('Total ε (Privacy Budget)')
            axes[0].set_title('Privacy Budget Consumption Over Time')
            axes[0].grid(True, alpha=0.3)
            axes[0].legend()

            # 添加隐私级别标注
            max_budget = max(cumulative_budget) if cumulative_budget else 10
            axes[0].axhline(y=1, color='g', linestyle='--', alpha=0.5, label='Strong Privacy')
            axes[0].axhline(y=5, color='y', linestyle='--', alpha=0.5, label='Moderate Privacy')
            axes[0].axhline(y=10, color='r', linestyle='--', alpha=0.5, label='Weak Privacy')

        # 噪声水平
        if 'dp_noise_added' in self.fed_metrics and self.fed_metrics['dp_noise_added']:
            noise_levels = self.fed_metrics['dp_noise_added']
            axes[1].plot(range(1, len(noise_levels) + 1), noise_levels, 'r-', marker='o')
            axes[1].set_xlabel('Aggregation Round')
            axes[1].set_ylabel('Noise Level')
            axes[1].set_title('Differential Privacy Noise Added')
            axes[1].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(self.metrics_dir / 'privacy_budget_usage.png', dpi=300, bbox_inches='tight')
        plt.show()

    def plot_aggregation_comparison(self):
        """比较不同聚合策略的效果"""
        if not self.episode_metrics:
            print("No episode metrics available")
            return

        fig, axes = plt.subplots(2, 2, figsize=(15, 10))

        episodes = [m['episode'] for m in self.episode_metrics]
        rewards = [m['total_reward'] for m in self.episode_metrics]
        green_ratios = [m['green_ratio'] for m in self.episode_metrics]
        carbon_emissions = [m['carbon_emission_kg'] for m in self.episode_metrics]

        # 奖励曲线
        axes[0, 0].plot(episodes, rewards, 'b-', alpha=0.6, label='Episode Reward')
        if len(episodes) > 10:
            # 添加移动平均
            window = min(10, len(episodes) // 5)
            ma_rewards = np.convolve(rewards, np.ones(window)/window, mode='valid')
            axes[0, 0].plot(episodes[window-1:], ma_rewards, 'b-', linewidth=2, label=f'MA({window})')

        # 标记聚合点
        if 'aggregation_rounds' in self.fed_metrics:
            agg_frequency = self.fed_metrics.get('aggregation_frequency', 1)
            for i in range(0, len(episodes), agg_frequency):
                if i < len(episodes):
                    axes[0, 0].axvline(x=episodes[i], color='r', alpha=0.2, linestyle='--')

        axes[0, 0].set_xlabel('Episode')
        axes[0, 0].set_ylabel('Total Reward')
        axes[0, 0].set_title(f'Learning Progress ({self.fed_metrics.get("strategy", "unknown").upper()})')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)

        # 绿色能源利用率
        axes[0, 1].plot(episodes, green_ratios, 'g-', alpha=0.6)
        axes[0, 1].fill_between(episodes, 0, green_ratios, alpha=0.3, color='green')
        axes[0, 1].set_xlabel('Episode')
        axes[0, 1].set_ylabel('Green Energy Ratio (%)')
        axes[0, 1].set_title('Green Energy Utilization')
        axes[0, 1].grid(True, alpha=0.3)

        # 碳排放
        axes[1, 0].plot(episodes, carbon_emissions, 'r-', alpha=0.6)
        axes[1, 0].fill_between(episodes, carbon_emissions, alpha=0.3, color='red')
        axes[1, 0].set_xlabel('Episode')
        axes[1, 0].set_ylabel('Carbon Emission (kg CO2)')
        axes[1, 0].set_title('Carbon Footprint')
        axes[1, 0].grid(True, alpha=0.3)

        # 聚合效率
        if 'aggregation_times' in self.fed_metrics and self.fed_metrics['aggregation_times']:
            agg_times = self.fed_metrics['aggregation_times']
            agg_rounds = list(range(1, len(agg_times) + 1))
            axes[1, 1].bar(agg_rounds, agg_times, color='purple', alpha=0.7)
            axes[1, 1].set_xlabel('Aggregation Round')
            axes[1, 1].set_ylabel('Time (seconds)')
            axes[1, 1].set_title('Aggregation Time Efficiency')
            axes[1, 1].grid(True, alpha=0.3)

            # 添加平均线
            avg_time = np.mean(agg_times)
            axes[1, 1].axhline(y=avg_time, color='r', linestyle='--',
                              label=f'Avg: {avg_time:.2f}s')
            axes[1, 1].legend()

        plt.suptitle(f'Secure Federated Learning Performance\nStrategy: {self.fed_metrics.get("strategy", "Unknown").upper()}',
                    fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig(self.metrics_dir / 'aggregation_comparison.png', dpi=300, bbox_inches='tight')
        plt.show()

    def plot_agent_convergence(self):
        """绘制各agent的收敛情况"""
        fig, axes = plt.subplots(3, 1, figsize=(14, 12))

        # 收集所有agent的损失
        agents_to_plot = ['global', 'central'] + [f'local_{i}' for i in range(min(3, 10))]
        colors = plt.cm.tab10(np.linspace(0, 1, len(agents_to_plot)))

        for idx, metric_type in enumerate(['policy_loss', 'value_loss', 'entropy']):
            for agent_id, color in zip(agents_to_plot, colors):
                if agent_id in self.training_metrics:
                    losses = self.training_metrics[agent_id].get(metric_type, [])
                    if losses:
                        # 绘制原始数据（透明）
                        axes[idx].plot(losses, alpha=0.3, color=color)

                        # 绘制移动平均（实线）
                        if len(losses) > 20:
                            window = min(50, len(losses) // 10)
                            ma_losses = np.convolve(losses, np.ones(window)/window, mode='valid')
                            axes[idx].plot(range(window-1, len(losses)), ma_losses,
                                         color=color, linewidth=2, label=agent_id)

            axes[idx].set_xlabel('Training Iteration')
            axes[idx].set_ylabel(metric_type.replace('_', ' ').title())
            axes[idx].set_title(f'{metric_type.replace("_", " ").title()} Convergence')
            axes[idx].legend(loc='upper right', ncol=3)
            axes[idx].grid(True, alpha=0.3)

        plt.suptitle('Agent Training Convergence Analysis', fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig(self.metrics_dir / 'agent_convergence.png', dpi=300, bbox_inches='tight')
        plt.show()

    def plot_client_participation(self):
        """绘制客户端参与情况"""
        if 'clients_participated' not in self.fed_metrics or not self.fed_metrics['clients_participated']:
            print("No client participation data available")
            return

        fig, axes = plt.subplots(2, 1, figsize=(12, 8))

        participation = self.fed_metrics['clients_participated']
        rounds = list(range(1, len(participation) + 1))

        # 参与客户端数量
        axes[0].bar(rounds, participation, color='teal', alpha=0.7)
        axes[0].set_xlabel('Aggregation Round')
        axes[0].set_ylabel('Number of Clients')
        axes[0].set_title('Client Participation per Round')
        axes[0].grid(True, alpha=0.3)

        # 添加平均线和最小阈值
        avg_participation = np.mean(participation)
        axes[0].axhline(y=avg_participation, color='r', linestyle='--',
                       label=f'Average: {avg_participation:.1f}')

        min_threshold = self.fed_metrics.get('min_clients_for_aggregation', 1)
        axes[0].axhline(y=min_threshold, color='g', linestyle='--',
                       label=f'Min Threshold: {min_threshold}')
        axes[0].legend()

        # 参与率分布
        axes[1].hist(participation, bins=min(10, len(set(participation))),
                    color='skyblue', edgecolor='black', alpha=0.7)
        axes[1].set_xlabel('Number of Participating Clients')
        axes[1].set_ylabel('Frequency')
        axes[1].set_title('Distribution of Client Participation')
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(self.metrics_dir / 'client_participation.png', dpi=300, bbox_inches='tight')
        plt.show()

    def generate_summary_report(self):
        """生成综合报告"""
        report = []
        report.append("=" * 70)
        report.append("SECURE FEDERATED LEARNING SUMMARY REPORT")
        report.append("=" * 70)
        report.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

        # 基础统计
        if self.episode_metrics:
            total_episodes = len(self.episode_metrics)
            avg_reward = np.mean([m['total_reward'] for m in self.episode_metrics])
            avg_green_ratio = np.mean([m['green_ratio'] for m in self.episode_metrics])
            total_carbon = sum([m['carbon_emission_kg'] for m in self.episode_metrics])

            report.append("📊 PERFORMANCE METRICS:")
            report.append(f"  Total Episodes: {total_episodes}")
            report.append(f"  Average Reward: {avg_reward:.3f}")
            report.append(f"  Average Green Energy Ratio: {avg_green_ratio:.2f}%")
            report.append(f"  Total Carbon Emission: {total_carbon:.2f} kg CO2\n")

        # 联邦学习统计
        if self.fed_metrics:
            report.append("🔐 FEDERATED LEARNING STATISTICS:")
            report.append(f"  Strategy: {self.fed_metrics.get('strategy', 'Unknown').upper()}")
            report.append(f"  Total Aggregation Rounds: {self.fed_metrics.get('aggregation_rounds', 0)}")

            if 'clients_participated' in self.fed_metrics and self.fed_metrics['clients_participated']:
                avg_clients = np.mean(self.fed_metrics['clients_participated'])
                report.append(f"  Average Clients per Round: {avg_clients:.1f}")

            if 'aggregation_times' in self.fed_metrics and self.fed_metrics['aggregation_times']:
                avg_time = np.mean(self.fed_metrics['aggregation_times'])
                total_time = sum(self.fed_metrics['aggregation_times'])
                report.append(f"  Average Aggregation Time: {avg_time:.2f}s")
                report.append(f"  Total Aggregation Time: {total_time:.2f}s")

            report.append("")

        # 隐私统计
        if 'privacy_budget_used' in self.fed_metrics:
            report.append("🔒 PRIVACY PROTECTION:")
            report.append(f"  Total Privacy Budget Used: {self.fed_metrics['privacy_budget_used']:.2f}")
            report.append(f"  Differential Privacy Enabled: Yes")

            if 'dp_noise_added' in self.fed_metrics and self.fed_metrics['dp_noise_added']:
                avg_noise = np.mean(self.fed_metrics['dp_noise_added'])
                report.append(f"  Average Noise Level: {avg_noise:.4f}")

        # 训练收敛分析
        if self.training_metrics:
            report.append("\n📈 TRAINING CONVERGENCE:")

            for agent_type in ['global', 'central']:
                if agent_type in self.training_metrics:
                    metrics = self.training_metrics[agent_type]
                    if metrics.get('policy_loss'):
                        last_losses = metrics['policy_loss'][-100:]
                        if last_losses:
                            report.append(f"  {agent_type.capitalize()} Agent:")
                            report.append(f"    Final Policy Loss: {last_losses[-1]:.4f}")
                            report.append(f"    Avg Policy Loss (last 100): {np.mean(last_losses):.4f}")

        # 改进建议
        report.append("\n💡 RECOMMENDATIONS:")

        if self.fed_metrics.get('strategy') == 'fedavg':
            report.append("  - Consider trying FedProx for better handling of system heterogeneity")

        if 'privacy_budget_used' in self.fed_metrics:
            budget = self.fed_metrics['privacy_budget_used']
            if budget > 10:
                report.append("  - High privacy budget consumption detected. Consider increasing epsilon or reducing rounds")

        if self.episode_metrics and len(self.episode_metrics) > 20:
            recent_rewards = [m['total_reward'] for m in self.episode_metrics[-10:]]
            early_rewards = [m['total_reward'] for m in self.episode_metrics[:10]]
            improvement = (np.mean(recent_rewards) - np.mean(early_rewards)) / abs(np.mean(early_rewards)) * 100

            if improvement < 10:
                report.append("  - Low improvement rate. Consider adjusting learning rates or aggregation frequency")

        report.append("\n" + "=" * 70)

        # 保存报告
        report_text = "\n".join(report)
        with open(self.metrics_dir / 'summary_report.txt', 'w') as f:
            f.write(report_text)

        print(report_text)
        return report_text

    def plot_all(self):
        """生成所有可视化图表"""
        print("Generating all visualization plots...")

        self.plot_aggregation_comparison()
        print("✓ Aggregation comparison plot saved")

        self.plot_agent_convergence()
        print("✓ Agent convergence plot saved")

        self.plot_client_participation()
        print("✓ Client participation plot saved")

        if 'privacy_budget_used' in self.fed_metrics:
            self.plot_privacy_budget_usage()
            print("✓ Privacy budget usage plot saved")

        self.generate_summary_report()
        print("\n✓ Summary report generated and saved")

        print(f"\nAll visualizations saved to: {self.metrics_dir}/")


def compare_strategies(metrics_dirs):
    """比较不同策略的性能"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))

    strategies_data = {}

    for dir_path in metrics_dirs:
        dir_name = Path(dir_path).name
        try:
            with open(Path(dir_path) / 'episode_metrics.json', 'r') as f:
                episode_metrics = json.load(f)

            with open(Path(dir_path) / 'fed_metrics.json', 'r') as f:
                fed_metrics = json.load(f)

            strategy = fed_metrics.get('strategy', dir_name)
            strategies_data[strategy] = {
                'episodes': [m['episode'] for m in episode_metrics],
                'rewards': [m['total_reward'] for m in episode_metrics],
                'green_ratios': [m['green_ratio'] for m in episode_metrics],
                'carbon': [m['carbon_emission_kg'] for m in episode_metrics],
                'aggregation_rounds': fed_metrics.get('aggregation_rounds', 0),
                'privacy_budget': fed_metrics.get('privacy_budget_used', 0)
            }
        except Exception as e:
            print(f"Error loading metrics from {dir_path}: {e}")

    # 绘制比较图
    colors = plt.cm.tab10(np.linspace(0, 1, len(strategies_data)))

    for (strategy, data), color in zip(strategies_data.items(), colors):
        # 奖励对比
        axes[0, 0].plot(data['episodes'], data['rewards'], label=strategy.upper(),
                       color=color, linewidth=2, alpha=0.7)

        # 绿色能源利用率对比
        axes[0, 1].plot(data['episodes'], data['green_ratios'], label=strategy.upper(),
                       color=color, linewidth=2, alpha=0.7)

        # 碳排放对比
        axes[1, 0].plot(data['episodes'], data['carbon'], label=strategy.upper(),
                       color=color, linewidth=2, alpha=0.7)

    # 聚合轮数和隐私预算对比（柱状图）
    strategies = list(strategies_data.keys())
    agg_rounds = [strategies_data[s]['aggregation_rounds'] for s in strategies]
    privacy_budgets = [strategies_data[s]['privacy_budget'] for s in strategies]

    x_pos = np.arange(len(strategies))
    width = 0.35

    axes[1, 1].bar(x_pos - width/2, agg_rounds, width, label='Aggregation Rounds',
                  color='teal', alpha=0.7)
    axes[1, 1].bar(x_pos + width/2, privacy_budgets, width, label='Privacy Budget',
                  color='coral', alpha=0.7)
    axes[1, 1].set_xlabel('Strategy')
    axes[1, 1].set_xticks(x_pos)
    axes[1, 1].set_xticklabels([s.upper() for s in strategies])
    axes[1, 1].legend()

    # 设置标题和标签
    axes[0, 0].set_title('Total Reward Comparison')
    axes[0, 0].set_xlabel('Episode')
    axes[0, 0].set_ylabel('Reward')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    axes[0, 1].set_title('Green Energy Ratio Comparison')
    axes[0, 1].set_xlabel('Episode')
    axes[0, 1].set_ylabel('Green Ratio (%)')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)

    axes[1, 0].set_title('Carbon Emission Comparison')
    axes[1, 0].set_xlabel('Episode')
    axes[1, 0].set_ylabel('CO2 (kg)')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)

    axes[1, 1].set_title('Aggregation Efficiency')
    axes[1, 1].grid(True, alpha=0.3)

    plt.suptitle('Federated Learning Strategies Comparison', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig('strategy_comparison.png', dpi=300, bbox_inches='tight')
    plt.show()


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        metrics_dir = sys.argv[1]
    else:
        metrics_dir = 'metrics'

    print(f"Loading metrics from: {metrics_dir}")

    visualizer = SecureFedVisualizer(metrics_dir)
    visualizer.plot_all()

    # 如果要比较多个策略，可以这样运行：
    # python visualize_secure_fed.py
    # 或者比较多个目录：
    # compare_strategies(['metrics_fedavg', 'metrics_fedprox', 'metrics_fednova'])