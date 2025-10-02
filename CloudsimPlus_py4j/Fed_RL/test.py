
import pandas as pd
import numpy as np
import ast

df = pd.read_csv("borg_traces_data.csv")

df = df[df["resource_request"].notna()].copy()

def extract_resource_util(req_str, key):
    try:
        req = ast.literal_eval(req_str)
        val = float(req.get(key, 0.01))
        return np.clip(val, 0.01, 1.0)
    except:
        return 0.1

df["utilization_cpu"] = df["resource_request"].apply(lambda x: extract_resource_util(x, "cpus"))
df["utilization_ram"] = df["resource_request"].apply(lambda x: extract_resource_util(x, "memory"))


df = df.sort_values(by="time").reset_index(drop=True)
N = len(df)
dense_count = N // 2
sparse_count = N - dense_count
total_duration = 1000000  # 秒
dense_times = np.linspace(0, 200000, dense_count, endpoint=False)
sparse_times = np.linspace(200000, total_duration, sparse_count)
rescaled_times = np.concatenate([dense_times, sparse_times])
df["rescaled_time"] = rescaled_times
df["duration"] = df["end_time"] - df["start_time"]

# 动态计算 length
df["length"] = (df["utilization_cpu"] * 200000).astype(int)

# 根据 length 分配 pes（处理核心数）
def assign_pes(length):
    if length <= 5000:
        return 1
    elif length <= 15000:
        return 2
    elif length <= 40000:
        return 3
    else:
        return 4

df["pes"] = df["length"].apply(assign_pes)

processed_df = pd.DataFrame({
    "time": df["rescaled_time"],
    "cloudletId": df.index,
    "length": df["length"],
    "pes": df["pes"],
    "fileSize": (df["utilization_ram"] * 100000).astype(int),
    "outputSize": (df["utilization_ram"] * 100000).astype(int),
    "utilization_cpu": df["utilization_cpu"],
    "utilization_ram": df["utilization_ram"]
})

processed_df.to_csv("processed_cloudlet_data.csv", index=False)
print("Cloudlet processed_cloudlet_data.csv")
