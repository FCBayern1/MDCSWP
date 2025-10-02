import matplotlib.pyplot as plt
import numpy as np

algorithms = ["Random", "Best Fit", "First Fit", "DRLBTSA", "MARL Scheduling", "Proposed Method"]

green_energy_ratio = [56.88, 64.85, 20.50, 38.43, 81.68, 83.78]
total_exec_time = [5298.41, 4698.88, 4157.63, 4539.18, 4713.17, 3925.52]
makespan = [455.63, 862.77, 815.49, 462.23, 797.59, 470.54]
total_energy = [897545.21, 879534.01, 800568.96, 804710.75, 790229.59, 753170.09]

colors = ['#1f77b4',
          '#ff7f0e',
          '#2ca02c',
          '#d62728',
          '#9467bd',
          '#8c564b']

def plot_metric(metric_values, title, ylabel, colors):
    plt.figure(figsize=(10, 6))
    bars = plt.bar(algorithms, metric_values, color=colors)

    # 添加数值标签
    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2.0, yval + max(metric_values) * 0.01,
                 f'{yval:.2f}', ha='center', va='bottom', fontsize=9)

    plt.title(title, fontsize=14)
    plt.ylabel(ylabel)
    plt.xticks(rotation=15)
    plt.grid(True, axis='y', linestyle='--', linewidth=0.5)
    plt.tight_layout()
    plt.show()

plot_metric(green_energy_ratio, "Green Energy Consumption Ratio", "Percentage (%)", colors)
plot_metric(total_exec_time, "Total Execution Time", "Seconds", colors)
plot_metric(makespan, "Makespan", "Seconds", colors)
plot_metric(total_energy, "Total Energy Consumption", "Joules", colors)

