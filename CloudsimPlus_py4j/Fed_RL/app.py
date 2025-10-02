import json
import os
import numpy as np
from datetime import datetime
from flask import Flask, request, jsonify
from .new_ppo_agent import PPOAgent
import threading
import time
import torch

app = Flask(__name__)


class MetricsCollector:
    def __init__(self):
        self.episode_metrics = []
        self.training_metrics = {
            'global': {'policy_loss': [], 'value_loss': [], 'entropy': []},
            'central': {'policy_loss': [], 'value_loss': [], 'entropy': []}
        }
        self.carbon_emission_factor = 0.5  # kg CO2 per kWh

    def add_episode_metric(self, data):
        green_utilization = 0
        if 'totalGreenEnergyResource' in data and data['totalGreenEnergyResource'] > 0:
            green_utilization = (data['greenUsed'] / data['totalGreenEnergyResource']) * 100

        brown_energy_j = data['totalUsed'] - data['greenUsed']
        brown_energy_kwh = brown_energy_j * 2.78e-7
        carbon_emission = brown_energy_kwh * self.carbon_emission_factor

        metric = {
            'episode': data['episode'],
            'total_reward': data['totalReward'],
            'green_ratio': data['greenRatio'],
            'green_utilization': green_utilization,
            'green_used': data['greenUsed'],
            'brown_used': brown_energy_j,
            'total_used': data['totalUsed'],
            'carbon_emission_kg': carbon_emission,
            'makespan': data.get('makespan', 0),
            'timestamp': datetime.now().isoformat()
        }

        self.episode_metrics.append(metric)
        self.save_metrics()

    def add_training_metric(self, agent_type, policy_loss, value_loss, entropy):
        self.training_metrics[agent_type]['policy_loss'].append(policy_loss)
        self.training_metrics[agent_type]['value_loss'].append(value_loss)
        self.training_metrics[agent_type]['entropy'].append(entropy)
        self.save_metrics()

    def save_metrics(self):
        with open("metrics/episode_metrics.json", "w") as f:
            json.dump(self.episode_metrics, f, indent=2)

        with open("metrics/training_metrics.json", "w") as f:
            json.dump(self.training_metrics, f, indent=2)

    def clear_metrics(self):
        self.episode_metrics = []
        self.training_metrics = {
            'global': {'policy_loss': [], 'value_loss': [], 'entropy': []},
            'central': {'policy_loss': [], 'value_loss': [], 'entropy': []}
        }
        self.save_metrics()


metrics_collector = MetricsCollector()

os.makedirs("metrics", exist_ok=True)

DC_NUM = 10
HOSTS = 4

STATE_DIM_GLOBAL = DC_NUM * 6 + 2 + 2  # = 10 * 6 + 2 + 2 = 64
STATE_DIM_LOCAL = HOSTS * 7 + 4 + 2  # = 4 * 7 + 4 + 2 = 34

ACTION_DIM_GLOBAL = DC_NUM
ACTION_DIM_LOCAL = HOSTS

EPISODE_COUNTER = 0
EPISODE_LIMIT = 20

print(f"Configuration:")
print(f"  Global State Dim: {STATE_DIM_GLOBAL}")
print(f"  Local State Dim: {STATE_DIM_LOCAL}")
print(f"  Global Action Dim: {ACTION_DIM_GLOBAL}")
print(f"  Local Action Dim: {ACTION_DIM_LOCAL}")

# Initialise PPO agents
global_agent = PPOAgent(
    name="global_agent",
    state_dim=STATE_DIM_GLOBAL,
    action_dim=ACTION_DIM_GLOBAL,
    lr=1e-4,
    train_threshold=1024
)

local_agents = [
    PPOAgent(
        name=f"local_agent_{n}",
        state_dim=STATE_DIM_LOCAL,
        action_dim=ACTION_DIM_LOCAL,
        lr=1e-4,
        train_threshold=512
    ) for n in range(DC_NUM)
]

central_model = PPOAgent(
    name="central_local_agent",
    state_dim=STATE_DIM_LOCAL,
    action_dim=ACTION_DIM_LOCAL
)

try:
    global_agent.load("model_ppo/global_agent")
    print("Loaded global agent model on startup.")
    for i, agent in enumerate(local_agents):
        agent.load(f"model_ppo/local_agent_{i}")
        print(f"Loaded local agent {i} model on startup.")
except Exception as e:
    print(f"No saved model found or load failed: {e}")


def average_parameters(param_list):
    avg_params = {}
    keys = param_list[0].keys()
    for key in keys:
        shapes = [params[key].shape for params in param_list]
        if not all(s == shapes[0] for s in shapes):
            raise ValueError(f"Shape mismatch in key '{key}': {shapes}")
        avg_params[key] = sum(params[key] for params in param_list) / len(param_list)
    return avg_params


# === Action Interface ===
@app.route("/select_action", methods=["POST"])
def select_action():
    state = request.get_json()

    if len(state) != STATE_DIM_GLOBAL:
        print(f"WARNING: Expected state dim {STATE_DIM_GLOBAL}, got {len(state)}")

    action, log_prob, value = global_agent.select_action(state)
    return jsonify({
        "action": action,
        "log_prob": log_prob,
        "value": value
    })


@app.route("/select_action_local", methods=["POST"])
def select_action_local():
    data = request.get_json()
    broker_id = int(str(data['broker_id']).replace("local_", ""))
    state = data['state']

    if len(state) != STATE_DIM_LOCAL:
        print(f"WARNING: Local state dim expected {STATE_DIM_LOCAL}, got {len(state)}")

    action, log_prob, value = local_agents[broker_id].select_action(state)
    return jsonify({
        "action": action,
        "log_prob": log_prob,
        "value": value
    })


# === Experience Store Interface ===
@app.route("/store_experience", methods=["POST"])
def store_experience():
    data = request.get_json()
    global_agent.store_transition(
        data['state'], data['action'], data['reward'],
        data['nextState'], data['done'], data['log_prob'], data['value']
    )
    return "OK"


@app.route("/store_experience_local", methods=["POST"])
def store_experience_local():
    data = request.get_json()
    broker_id = int(str(data['broker_id']).replace("local_", ""))
    local_agents[broker_id].store_transition(
        data['state'], data['action'], data['reward'],
        data['nextState'], data['done'], data['log_prob'], data['value']
    )
    return "OK"


# === Episode Control ===
@app.route("/start_episode", methods=["POST"])
def start_episode():
    global EPISODE_COUNTER
    print(f"\n{'=' * 70}")
    print(f"Episode {EPISODE_COUNTER + 1} started.")
    print(f"{'=' * 70}")
    return "OK"


@app.route("/end_episode", methods=["POST"])
def end_episode():
    global EPISODE_COUNTER
    EPISODE_COUNTER += 1
    print(f"Episode {EPISODE_COUNTER} ended.")

    with open("episode_counter.txt", "w") as f:
        f.write(str(EPISODE_COUNTER))

    # 记录训练指标
    # Global agent的训练指标
    global_losses = global_agent.get_recent_losses(window=100)
    if global_losses['num_updates'] > 0:
        metrics_collector.add_training_metric(
            'global',
            global_losses['policy_loss'],
            global_losses['value_loss'],
            global_losses['entropy']
        )
        print(f"Global Agent - Recent losses: Policy={global_losses['policy_loss']:.4f}, "
              f"Value={global_losses['value_loss']:.4f}, "
              f"Entropy={global_losses['entropy']:.4f}")

    # 联邦学习聚合
    print("Federated aggregation triggered")
    param_list = [agent.get_parameters() for agent in local_agents]
    avg_param = average_parameters(param_list)

    central_model.policy.load_state_dict(avg_param)

    # 记录每个local agent的训练指标（取平均）
    local_policy_losses = []
    local_value_losses = []
    local_entropies = []

    for i, agent in enumerate(local_agents):
        local_losses = agent.get_recent_losses(window=100)
        if local_losses['num_updates'] > 0:
            local_policy_losses.append(local_losses['policy_loss'])
            local_value_losses.append(local_losses['value_loss'])
            local_entropies.append(local_losses['entropy'])

    if local_policy_losses:
        avg_local_policy = np.mean(local_policy_losses)
        avg_local_value = np.mean(local_value_losses)
        avg_local_entropy = np.mean(local_entropies)

        metrics_collector.add_training_metric(
            'central',
            avg_local_policy,
            avg_local_value,
            avg_local_entropy
        )
        print(f"Local Agents Average - Policy={avg_local_policy:.4f}, "
              f"Value={avg_local_value:.4f}, "
              f"Entropy={avg_local_entropy:.4f}")

    # 更新所有local agents
    for agent in local_agents:
        agent.set_parameters(avg_param)

    print(f"Episode {EPISODE_COUNTER} Aggregation completed. All agents updated.")

    if EPISODE_COUNTER >= EPISODE_LIMIT:
        # 保存最终模型
        central_model.save(f"model_ppo/{central_model.name}")
        global_agent.save(f"model_ppo/{global_agent.name}_final")

        print("\n" + "=" * 70)
        print("All episodes finished!")
        print("Generating visualizations...")
        print("=" * 70)

        # 生成训练曲线
        global_agent.plot_training_curve()
        if len(local_agents) > 0:
            local_agents[0].plot_training_curve()

        # 提示用户运行可视化脚本
        print("\nTo generate comprehensive metrics visualization, run:")
        print("  python visualize_metrics.py")

    return "OK"


# === Model Load Interface ===
@app.route("/load_model", methods=["POST"])
def load_model():
    try:
        data = request.get_json()
        agent_id = data.get("agent_id", "")

        if agent_id == "global":
            global_agent.load("model_ppo/global_agent")
            return jsonify({"status": "Global agent loaded successfully"}), 200

        elif agent_id.startswith("local_"):
            index = int(agent_id.replace("local_", ""))
            if 0 <= index < len(local_agents):
                local_agents[index].load(f"model_ppo/local_agent_{index}")
                return jsonify({"status": f"Local agent {index} loaded successfully"}), 200
            else:
                return jsonify({"error": "Invalid local agent index"}), 400

        else:
            return jsonify({"error": "Invalid agent_id"}), 400

    except Exception as e:
        return jsonify({"error": str(e)}), 500


# === Episode Metrics Logging ===
@app.route("/log_episode_metrics", methods=["POST"])
def log_episode_metrics():
    data = request.get_json()

    # 添加到metrics collector
    metrics_collector.add_episode_metric(data)

    # 打印美化的摘要
    print(f"\n{'=' * 70}")
    print(f"Episode {data['episode']} Summary:")
    print(f"  Total Reward: {data['totalReward']:.3f}")
    print(f"  Green Energy Ratio: {data['greenRatio']:.2f}%")

    # 计算并显示额外指标
    if metrics_collector.episode_metrics:
        latest = metrics_collector.episode_metrics[-1]
        print(f"  Green Utilization: {latest['green_utilization']:.2f}%")
        print(f"  Carbon Emission: {latest['carbon_emission_kg']:.3f} kg CO2")

    print(f"  Makespan: {data.get('makespan', 0):.2f}s")
    print(f"{'=' * 70}\n")

    # 同时保存到旧格式文件（兼容性）
    with open("episode_metrics_log.jsonl", "a") as f:
        f.write(json.dumps(data) + "\n")

    return "OK"


# === Clear Logs ===
@app.route("/clear_log", methods=["POST"])
def clear_log():
    # 清空所有日志
    metrics_collector.clear_metrics()

    # 清空旧格式文件
    with open("episode_metrics_log.jsonl", "w") as f:
        f.truncate(0)

    # 重置episode计数器
    global EPISODE_COUNTER
    EPISODE_COUNTER = 0

    print("All logs and metrics cleared")
    return "OK"


# === Get Metrics API ===
@app.route("/get_metrics", methods=["GET"])
def get_metrics():
    """获取所有指标用于外部分析"""
    return jsonify({
        'episode_metrics': metrics_collector.episode_metrics,
        'training_metrics': metrics_collector.training_metrics,
        'current_episode': EPISODE_COUNTER
    })


# === Background Training (可选) ===
def background_training():
    """后台训练线程"""
    while True:
        # Global agent训练
        if len(global_agent.buffer['rewards']) > 0:
            global_agent.learn()
            global_agent.save("model_ppo/global_agent")

        # Local agents训练
        for i, agent in enumerate(local_agents):
            if len(agent.buffer['rewards']) > 0:
                agent.learn()
                agent.save(f"model_ppo/local_agent_{i}")

        time.sleep(10)  # 每10秒检查一次


# 如果需要启用后台训练，取消下面的注释
# threading.Thread(target=background_training, daemon=True).start()

# === Health Check ===
@app.route("/health", methods=["GET"])
def health():
    """健康检查端点"""
    return jsonify({
        "status": "healthy",
        "episode": EPISODE_COUNTER,
        "agents": {
            "global": "loaded" if hasattr(global_agent, 'policy') else "not loaded",
            "local": len(local_agents),
            "central": "loaded" if hasattr(central_model, 'policy') else "not loaded"
        }
    })


if __name__ == "__main__":
    print("\n" + "=" * 70)
    print("Federated RL Server Started")
    print("=" * 70)
    print(f"Listening on http://localhost:5001")
    print(f"Metrics will be saved to: ./metrics/")
    print(f"Models will be saved to: ./model_ppo/")
    print("\nEndpoints:")
    print("  - /select_action (POST)")
    print("  - /select_action_local (POST)")
    print("  - /store_experience (POST)")
    print("  - /store_experience_local (POST)")
    print("  - /log_episode_metrics (POST)")
    print("  - /get_metrics (GET)")
    print("  - /health (GET)")
    print("=" * 70 + "\n")

    app.run(port=5001, debug=False)