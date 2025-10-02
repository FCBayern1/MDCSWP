
import json
import pandas as pd
import matplotlib.pyplot as plt

# 读取 JSON Lines 文件
with open("episode_metrics_log.jsonl", "r") as f:
    records = [json.loads(line) for line in f]

df = pd.DataFrame(records)


fig, axs = plt.subplots(5, 1, figsize=(15, 20), sharex=True)

axs[0].plot(df["episode"], df["greenRatio"], marker='o', label="Green Energy Ratio (%)")
axs[0].set_ylabel("Green Ratio (%)")
axs[0].set_title("Green Energy Ratio per Episode")
axs[0].grid(True)
axs[0].legend()

axs[1].plot(df["episode"], df["greenUsed"], marker='x', color='green', label="Green Energy Used")
axs[1].set_ylabel("Green Used")
axs[1].set_title("Green Energy Used per Episode")
axs[1].grid(True)
axs[1].legend()

axs[2].plot(df["episode"], df["totalReward"], marker='s', color='orange', label="Total Reward")
axs[2].set_ylabel("Total Reward")
axs[2].set_title("Total Global Reward per Episode")
axs[2].grid(True)
axs[2].legend()

axs[3].plot(df["episode"], df["totalInitial"], marker='d', color='purple', label="Initial Green Energy")
axs[3].set_ylabel("Initial Green")
axs[3].set_title("Initial Green Energy per Episode")
axs[3].grid(True)
axs[3].legend()

axs[4].plot(df["episode"], df["totalGreenEnergyResource"], marker='o', color='red', label="Total GreenEnergy")
axs[4].set_ylabel("Total GreenEnergy")
axs[4].set_title("Total GreenEnergy per Episode")
axs[4].set_xlabel("Episode")
axs[4].grid(True)
axs[4].legend()


plt.tight_layout()
plt.show()
