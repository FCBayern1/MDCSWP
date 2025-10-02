# -*- coding: utf-8 -*-
import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

import numpy as np
import csv

npz_path = 'F:/MDCSWP/JavaEnd/src/main/java/Data/cvitrnn_full_134turbines.npz'
data = np.load(npz_path, allow_pickle=True)

test_frames = data['test_frames']
grid = data['grid']
patv_idx = 15
time_interval = 600
max_power_kw = 2000.0

n_timesteps = test_frames.shape[0]

turbine_ids = list(range(10))

print(f"提取{len(turbine_ids)}个turbines的数据")
print(f"时间步数: {n_timesteps}")
print(f"时间范围: 0 - {(n_timesteps-1) * time_interval} 秒")

csv_filename = 'F:/MDCSWP/JavaEnd/src/main/java/Data/wind_power_10_turbines.csv'

with open(csv_filename, 'w', newline='') as f:
    writer = csv.writer(f)

    header = ['time_seconds'] + [f'turbine_{i}' for i in turbine_ids]
    writer.writerow(header)

    for t in range(n_timesteps):
        time_sec = t * time_interval
        row_data = [time_sec]

        for turbine_id in turbine_ids:
            pos = np.where(grid == turbine_id + 1)
            if len(pos[0]) > 0:
                row, col = pos[0][0], pos[1][0]
                normalized_power = test_frames[t, row, col, patv_idx]
                power_kw = normalized_power * max_power_kw
                row_data.append(power_kw)
            else:
                row_data.append(0.0)

        writer.writerow(row_data)

print(f"CSV文件已创建: {csv_filename}")
print(f"包含 {n_timesteps} 行数据")

print("\n前5行示例数据:")
with open(csv_filename, 'r') as f:
    for i, line in enumerate(f):
        if i < 6:
            print(line.strip())
        else:
            break

print("\n每个turbine的统计信息:")
for turbine_id in turbine_ids:
    pos = np.where(grid == turbine_id + 1)
    if len(pos[0]) > 0:
        row, col = pos[0][0], pos[1][0]
        powers = test_frames[:, row, col, patv_idx] * max_power_kw
        avg_power = np.mean(powers[powers > 0]) if np.any(powers > 0) else 0
        max_power = np.max(powers)
        print(f"  Turbine {turbine_id}: 平均功率={avg_power:.2f} kW, 最大功率={max_power:.2f} kW")