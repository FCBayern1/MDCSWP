import json
import os
import pickle

import numpy as np
import argparse
from datetime import datetime
from flask import Flask, request, jsonify
from new_ppo_agent import PPOAgent
import threading
import time
import torch
from sklearn.preprocessing import RobustScaler
from swf_models.cvitrnn_model import CViTRNNWithFullOutput


def parse_args():
    parser = argparse.ArgumentParser(description='Federated RL Green Energy Scheduling Server')

    parser.add_argument('--port', type=int, default=5001, help='Flask server port (default: 5001)')
    parser.add_argument('--dc-num', type=int, default=10, help='Number of data centers (default: 10)')
    parser.add_argument('--hosts', type=int, default=25, help='Number of hosts per data center (default: 4)')
    parser.add_argument('--episodes', type=int, default=10, help='Number of episodes to run (default: 20)')

    # PPO hyperparameters
    parser.add_argument('--lr', type=float, default=1e-4, help='Learning rate (default: 1e-4)')
    parser.add_argument('--global-lr', type=float, default=None,
                        help='Global agent learning rate (default: same as --lr)')
    parser.add_argument('--local-lr', type=float, default=None,
                        help='Local agents learning rate (default: same as --lr)')
    parser.add_argument('--gamma', type=float, default=0.99, help='Discount factor (default: 0.99)')
    parser.add_argument('--clip-eps', type=float, default=0.1, help='PPO clip epsilon (default: 0.1)')
    parser.add_argument('--update-epochs', type=int, default=10, help='PPO update epochs (default: 10)')
    parser.add_argument('--gae-lambda', type=float, default=0.95, help='GAE lambda (default: 0.95)')
    parser.add_argument('--value-coef', type=float, default=0.1, help='Value loss coefficient (default: 0.5)')
    parser.add_argument('--entropy-coef', type=float, default=0.01, help='Entropy coefficient (default: 0.01)')
    parser.add_argument('--max-grad-norm', type=float, default=0.5, help='Max gradient norm (default: 0.5)')

    # Training Configuration
    parser.add_argument('--global-train-threshold', type=int, default=256,
                        help='Global agent training threshold (default: 1024)')
    parser.add_argument('--local-train-threshold', type=int, default=128,
                        help='Local agents training threshold (default: 512)')

    # Environment Configuration
    parser.add_argument('--carbon-factor', type=float, default=0.5,
                        help='Carbon emission factor kg CO2/kWh (default: 0.5)')

    # Model Management
    parser.add_argument('--load-models', action='store_true', help='Load existing models on startup')
    parser.add_argument('--model-dir', type=str, default='model_ppo', help='Model directory (default: model_ppo)')
    parser.add_argument('--metrics-dir', type=str, default='metrics', help='Metrics directory (default: metrics)')

    # other option
    parser.add_argument('--background-training', action='store_true', help='Enable background training')
    parser.add_argument('--debug', action='store_true', help='Enable debug mode')
    parser.add_argument('--clear-logs', action='store_true', help='Clear logs on startup')
    parser.add_argument('--clear-buffer-on-episode', action='store_true',
                        help='Clear experience buffers at episode start')
    parser.add_argument('--host', type=str, default='0.0.0.0', help='Flask server host (default: 0.0.0.0)')

    # GPU/CPU options
    parser.add_argument('--device', type=str, default='auto',
                        help='Device to use: auto, cpu, cuda, cuda:0, etc. (default: auto)')
    parser.add_argument('--no-gpu', action='store_true', help='Force use CPU even if GPU is available')

    # Network complexity options
    parser.add_argument('--network', type=str, default='simple',
                        choices=['simple', 'medium', 'complex'],
                        help='Network complexity: simple (fast), medium (balanced), complex (LSTM, slow) (default: simple)')

    return parser.parse_args()


# phrase the args
args = parse_args()

# Setup device (GPU/CPU)
def setup_device():
    if args.no_gpu:
        device = torch.device('cpu')
        print("🖥️  Forced to use CPU")
    elif args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        if torch.cuda.is_available():
            print(f"GPU detected: {torch.cuda.get_device_name()}")
            print(f"GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
        else:
            print("🖥️  No GPU available, using CPU")
    else:
        device = torch.device(args.device)
        print(f"Using specified device: {device}")

    print(f"✅ Device set to: {device}")
    return device

DEVICE = setup_device()

# CLI args
DC_NUM = args.dc_num
HOSTS = args.hosts
EPISODE_LIMIT = args.episodes
MODEL_DIR = args.model_dir
METRICS_DIR = args.metrics_dir

# STATE DIM
STATE_DIM_GLOBAL = DC_NUM * 4 + 2
STATE_DIM_LOCAL = HOSTS * 6 + 2
ACTION_DIM_GLOBAL = DC_NUM
ACTION_DIM_LOCAL = HOSTS

# Learning rate
GLOBAL_LR = args.global_lr if args.global_lr is not None else args.lr
LOCAL_LR = args.local_lr if args.local_lr is not None else args.lr

# Create a Flask Application
app = Flask(__name__)


class MetricsCollector:
    def __init__(self, carbon_factor=0.5, num_local_agents=10):
        self.episode_metrics = []
        # Create metrics collector for global agent
        self.training_metrics = {
            'global': {'policy_loss': [], 'value_loss': [], 'entropy': []},
        }
        # Create metrics collector for local agents
        for i in range(num_local_agents):
            self.training_metrics[f'local_{i}'] = {
                'policy_loss': [], 'value_loss': [], 'entropy': []
            }
        self.carbon_emission_factor = carbon_factor
        self.num_local_agents = num_local_agents

    def add_episode_metric(self, metric_dict):
        if 'timestamp' not in metric_dict:
            metric_dict['timestamp'] = datetime.now().isoformat()

        self.episode_metrics.append(metric_dict)
        self.save_metrics()

    def add_training_metric(self, agent_type, policy_loss, value_loss, entropy):
        self.training_metrics[agent_type]['policy_loss'].append(policy_loss)
        self.training_metrics[agent_type]['value_loss'].append(value_loss)
        self.training_metrics[agent_type]['entropy'].append(entropy)
        self.save_metrics()

    def save_metrics(self):
        with open(f"{METRICS_DIR}/episode_metrics.json", "w") as f:
            json.dump(self.episode_metrics, f, indent=2)
        with open(f"{METRICS_DIR}/training_metrics.json", "w") as f:
            json.dump(self.training_metrics, f, indent=2)

    def clear_metrics(self):
        self.episode_metrics = []
        for key in self.training_metrics:
            self.training_metrics[key] = {
                'policy_loss': [], 'value_loss': [], 'entropy': []
            }
        self.save_metrics()

    def get_agent_summary(self):
        summary = {}
        for agent_id, metrics in self.training_metrics.items():
            if metrics['policy_loss']:
                summary[agent_id] = {
                    'total_updates': len(metrics['policy_loss']),
                    'latest_policy_loss': metrics['policy_loss'][-1] if metrics['policy_loss'] else 0,
                    'latest_value_loss': metrics['value_loss'][-1] if metrics['value_loss'] else 0,
                    'latest_entropy': metrics['entropy'][-1] if metrics['entropy'] else 0,
                    'avg_policy_loss': np.mean(metrics['policy_loss'][-100:]) if metrics['policy_loss'] else 0,
                    'avg_value_loss': np.mean(metrics['value_loss'][-100:]) if metrics['value_loss'] else 0,
                    'avg_entropy': np.mean(metrics['entropy'][-100:]) if metrics['entropy'] else 0,
                }
            else:
                summary[agent_id] = {
                    'total_updates': 0,
                    'latest_policy_loss': 0,
                    'latest_value_loss': 0,
                    'latest_entropy': 0,
                    'avg_policy_loss': 0,
                    'avg_value_loss': 0,
                    'avg_entropy': 0,
                }
        return summary


os.makedirs(METRICS_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

metrics_collector = MetricsCollector(
    carbon_factor=args.carbon_factor,
    num_local_agents=DC_NUM
)

if args.clear_logs:
    metrics_collector.clear_metrics()
    legacy_log_file = "episode_metrics_log.jsonl"
    if os.path.exists(legacy_log_file):
        os.remove(legacy_log_file)
    print("Logs cleared")

print("\n" + "=" * 70)
print("FEDERATED RL GREEN ENERGY SCHEDULING SERVER")
print("=" * 70)
print(f"Configuration:")
print(f"  Data Centers: {DC_NUM}")
print(f"  Hosts per DC: {HOSTS}")
print(f"  Episodes: {EPISODE_LIMIT}")
print(f"  Global State Dim: {STATE_DIM_GLOBAL}")
print(f"  Local State Dim: {STATE_DIM_LOCAL}")
print(f"  Global Action Dim: {ACTION_DIM_GLOBAL}")
print(f"  Local Action Dim: {ACTION_DIM_LOCAL}")
print(f"\nPPO Parameters:")
print(f"  Global Learning Rate: {GLOBAL_LR}")
print(f"  Local Learning Rate: {LOCAL_LR}")
print(f"  Gamma: {args.gamma}")
print(f"  Clip Epsilon: {args.clip_eps}")
print(f"  Update Epochs: {args.update_epochs}")
print(f"  GAE Lambda: {args.gae_lambda}")
print(f"  Value Coefficient: {args.value_coef}")
print(f"  Entropy Coefficient: {args.entropy_coef}")
print(f"  Max Gradient Norm: {args.max_grad_norm}")
print(f"\nTraining Configuration:")
print(f"  Global Train Threshold: {args.global_train_threshold}")
print(f"  Local Train Threshold: {args.local_train_threshold}")
print(f"  Background Training: {args.background_training}")
print(f"\nEnvironment:")
print(f"  Carbon Factor: {args.carbon_factor} kg CO2/kWh")
print(f"  Model Directory: {MODEL_DIR}")
print(f"  Metrics Directory: {METRICS_DIR}")
print(f"\nServer:")
print(f"  Host: {args.host}")
print(f"  Port: {args.port}")
print("=" * 70 + "\n")

EPISODE_COUNTER = 0

# 初始化PPO agents
print("Initializing PPO Agents...")
global_agent = PPOAgent(
    name="global_agent",
    state_dim=STATE_DIM_GLOBAL,
    action_dim=ACTION_DIM_GLOBAL,
    lr=GLOBAL_LR,
    gamma=args.gamma,
    clip_eps=args.clip_eps,
    update_epochs=args.update_epochs,
    gae_lambda=args.gae_lambda,
    value_coef=args.value_coef,
    entropy_coef=args.entropy_coef,
    train_threshold=args.global_train_threshold,
    max_grad_norm=args.max_grad_norm,
    device=DEVICE,
    network_type=args.network
)

local_agents = [
    PPOAgent(
        name=f"local_agent_{n}",
        state_dim=STATE_DIM_LOCAL,
        action_dim=ACTION_DIM_LOCAL,
        lr=LOCAL_LR,
        gamma=args.gamma,
        clip_eps=args.clip_eps,
        update_epochs=args.update_epochs,
        gae_lambda=args.gae_lambda,
        value_coef=args.value_coef,
        entropy_coef=args.entropy_coef,
        train_threshold=args.local_train_threshold,
        max_grad_norm=args.max_grad_norm,
        device=DEVICE,
        network_type=args.network
    ) for n in range(DC_NUM)
]

# if previous models exist, then load the old model
if args.load_models:
    try:
        global_agent.load(f"{MODEL_DIR}/global_agent")
        print("Loaded global agent model")
        for i, agent in enumerate(local_agents):
            agent.load(f"{MODEL_DIR}/local_agent_{i}")
            print(f"Loaded local agent {i} model")
    except Exception as e:
        print(f"Failed to load models: {e}")

# Save the experiment configuration
config = {
    'dc_num': DC_NUM,
    'hosts': HOSTS,
    'episodes': EPISODE_LIMIT,
    'state_dim_global': STATE_DIM_GLOBAL,
    'state_dim_local': STATE_DIM_LOCAL,
    'action_dim_global': ACTION_DIM_GLOBAL,
    'action_dim_local': ACTION_DIM_LOCAL,
    'ppo_params': {
        'global_lr': GLOBAL_LR,
        'local_lr': LOCAL_LR,
        'gamma': args.gamma,
        'clip_eps': args.clip_eps,
        'update_epochs': args.update_epochs,
        'gae_lambda': args.gae_lambda,
        'value_coef': args.value_coef,
        'entropy_coef': args.entropy_coef,
        'max_grad_norm': args.max_grad_norm,
        'global_train_threshold': args.global_train_threshold,
        'local_train_threshold': args.local_train_threshold
    },
    'carbon_factor': args.carbon_factor,
    'timestamp': datetime.now().isoformat()
}

with open(f"{METRICS_DIR}/experiment_config.json", "w") as f:
    json.dump(config, f, indent=2)


# === Flask routing ===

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
    """本地代理选择动作"""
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


@app.route("/store_experience", methods=["POST"])
def store_experience():
    """存储全局代理经验"""
    data = request.get_json()
    global_agent.store_transition(
        data['state'], data['action'], data['reward'],
        data['nextState'], data['done'], data['log_prob'], data['value']
    )
    return "OK"


@app.route("/store_experience_local", methods=["POST"])
def store_experience_local():
    """存储本地代理经验"""
    data = request.get_json()
    broker_id = int(str(data['broker_id']).replace("local_", ""))
    local_agents[broker_id].store_transition(
        data['state'], data['action'], data['reward'],
        data['nextState'], data['done'], data['log_prob'], data['value']
    )
    return "OK"


@app.route("/start_episode", methods=["POST"])
def start_episode():
    """start a new episode"""
    global EPISODE_COUNTER
    print(f"\n{'=' * 70}")
    print(f"Episode {EPISODE_COUNTER + 1} started.")
    print(f"{'=' * 70}")

    # Reset LSTM hidden states for all agents
    global_agent.reset_hidden()
    for agent in local_agents:
        agent.reset_hidden()

    # Clear buffers to avoid mixing data from different episodes (if enabled)
    if args.clear_buffer_on_episode:
        print("Clearing agent buffers for new episode...")
        global_agent.reset_buffer()
        for agent in local_agents:
            agent.reset_buffer()
    else:
        print("Buffer clearing disabled - keeping existing data")

    return "OK"


@app.route("/end_episode", methods=["POST"])
def end_episode():
    global EPISODE_COUNTER
    EPISODE_COUNTER += 1
    print(f"\n{'=' * 70}")
    print(f"Episode {EPISODE_COUNTER} ended.")
    print(f"{'=' * 70}")

    # Force training on any remaining buffer data before episode ends
    print("\n=== Forcing final training for episode ===")
    if len(global_agent.buffer['rewards']) > 0:
        print(f"Global agent: Training with {len(global_agent.buffer['rewards'])} remaining transitions")
        try:
            global_agent.learn()
            global_agent.save(f"{MODEL_DIR}/global_agent")
        except Exception as e:
            print(f"Error in global agent final training: {e}")

    for i, agent in enumerate(local_agents):
        if len(agent.buffer['rewards']) > 0:
            print(f"Local agent {i}: Training with {len(agent.buffer['rewards'])} remaining transitions")
            try:
                agent.learn()
                agent.save(f"{MODEL_DIR}/local_agent_{i}")
            except Exception as e:
                print(f"Error in local agent {i} final training: {e}")

    print("\n=== Training Metrics Collection ===")

    # Global agent training metrics
    global_losses = global_agent.get_recent_losses(window=100)
    if global_losses['num_updates'] > 0:
        metrics_collector.add_training_metric(
            'global',
            global_losses['policy_loss'],
            global_losses['value_loss'],
            global_losses['entropy']
        )
        print(f"Global Agent - Updates: {global_losses['num_updates']}, "
              f"Policy: {global_losses['policy_loss']:.4f}, "
              f"Value: {global_losses['value_loss']:.4f}, "
              f"Entropy: {global_losses['entropy']:.4f}")
    else:
        print("Global Agent - No updates yet")

    local_policy_losses = []
    local_value_losses = []
    local_entropies = []

    print("\nLocal Agents:")
    for i, agent in enumerate(local_agents):
        local_losses = agent.get_recent_losses(window=100)
        buffer_size = len(agent.buffer['rewards'])

        if local_losses['num_updates'] > 0:
            # save the individual metrics of each local agent
            metrics_collector.add_training_metric(
                f'local_{i}',
                local_losses['policy_loss'],
                local_losses['value_loss'],
                local_losses['entropy']
            )

            # calculate the average losses of each local agent
            local_policy_losses.append(local_losses['policy_loss'])
            local_value_losses.append(local_losses['value_loss'])
            local_entropies.append(local_losses['entropy'])

            # 打印每个local agent的信息
            print(f"  Agent {i:2d} - Updates: {local_losses['num_updates']:4d}, "
                  f"Buffer: {buffer_size:4d}, "
                  f"Policy: {local_losses['policy_loss']:7.4f}, "
                  f"Value: {local_losses['value_loss']:7.4f}, "
                  f"Entropy: {local_losses['entropy']:7.4f}")
        else:
            print(f"  Agent {i:2d} - No updates yet, Buffer: {buffer_size:4d}")

    if EPISODE_COUNTER % 5 == 0:
        print("\n" + "=" * 70)
        print("TRAINING SUMMARY (Episode {})".format(EPISODE_COUNTER))
        print("=" * 70)
        summary = metrics_collector.get_agent_summary()

        print(f"{'Agent':<12} {'Updates':<10} {'Avg Policy':<12} {'Avg Value':<12} {'Avg Entropy':<12}")
        print("-" * 70)

        for agent_id in ['global'] + [f'local_{i}' for i in range(DC_NUM)]:
            if agent_id in summary:
                s = summary[agent_id]
                print(f"{agent_id:<12} {s['total_updates']:<10} "
                      f"{s['avg_policy_loss']:<12.4f} "
                      f"{s['avg_value_loss']:<12.4f} "
                      f"{s['avg_entropy']:<12.4f}")
        print("=" * 70 + "\n")

    # 检查是否完成所有episodes
    if EPISODE_COUNTER >= EPISODE_LIMIT:

        global_agent.save(f"{MODEL_DIR}/{global_agent.name}")

        # save local agent model
        for i, agent in enumerate(local_agents):
            agent.save(f"{MODEL_DIR}/local_agent_{i}")

        print("\n" + "=" * 70)
        print("All episodes finished!")
        print("Generating visualizations...")
        print("=" * 70)

        # plotting curves
        global_agent.plot_training_curve()
        for i in range(min(3, len(local_agents))):  # 只画前3个local agents
            local_agents[i].plot_training_curve()

        # 保存最终统计
        final_summary = metrics_collector.get_agent_summary()
        with open(f"{METRICS_DIR}/final_summary.json", "w") as f:
            json.dump(final_summary, f, indent=2)

        print("\nFinal models and metrics saved.")
        print("To generate comprehensive metrics visualization, run:")
        print("  python visualize_metrics.py")
        print("  python visualize_individual_agents.py")

    return "OK"


@app.route("/load_model", methods=["POST"])
def load_model():
    """loading the model"""
    try:
        data = request.get_json()
        agent_id = data.get("agent_id", "")

        if agent_id == "global":
            global_agent.load(f"{MODEL_DIR}/global_agent")
            return jsonify({"status": "Global agent loaded successfully"}), 200

        elif agent_id.startswith("local_"):
            index = int(agent_id.replace("local_", ""))
            if 0 <= index < len(local_agents):
                local_agents[index].load(f"{MODEL_DIR}/local_agent_{index}")
                return jsonify({"status": f"Local agent {index} loaded successfully"}), 200
            else:
                return jsonify({"error": "Invalid local agent index"}), 400

        else:
            return jsonify({"error": "Invalid agent_id"}), 400

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/log_episode_metrics", methods=["POST"])
def log_episode_metrics():
    data = request.get_json()

    # 检测数据格式并相应处理
    if 'energy_metrics' in data:
        # 新格式：带有嵌套结构的数据
        episode = data['episode']

        # 提取能源指标
        energy = data['energy_metrics']
        green_used = energy['green_energy_used']
        total_used = energy['total_energy_used']
        green_ratio = energy['green_energy_ratio']
        green_utilization = energy['green_utilization_ratio']

        # 提取性能指标
        performance = data.get('performance_metrics', {})
        makespan = performance.get('makespan', 0)

        # 提取学习指标
        learning = data.get('learning_metrics', {})
        total_reward = learning.get('total_reward', 0)

    else:
        # 旧格式：平铺的数据（向后兼容）
        episode = data.get('episode', 0)
        green_used = data.get('greenUsed', 0)
        total_used = data.get('totalUsed', 0)
        green_ratio = data.get('greenRatio', 0)
        green_utilization = data.get('ratio', 0)
        total_reward = data.get('totalReward', 0)
        makespan = data.get('makespan', 0)

    # 计算衍生指标
    brown_used = total_used - green_used

    # 转换能源单位并计算碳排放
    # 假设能源单位是焦耳，转换为千瓦时：1 kWh = 3.6e6 J
    brown_energy_kwh = brown_used / 3.6e6
    carbon_emission = brown_energy_kwh * args.carbon_factor

    # 构建统一格式的指标字典
    metric = {
        'episode': episode,
        'total_reward': total_reward,
        'green_ratio': green_ratio,
        'green_utilization': green_utilization,
        'green_used': green_used,
        'brown_used': brown_used,
        'total_used': total_used,
        'carbon_emission_kg': carbon_emission,
        'makespan': makespan,
        'timestamp': data.get('timestamp', datetime.now().isoformat())
    }

    # 添加到metrics collector
    metrics_collector.add_episode_metric(metric)

    # 打印美化的摘要
    print(f"\n{'=' * 70}")
    print(f"Episode {episode} Summary:")
    print(f"  Total Reward: {total_reward:.3f}")
    print(f"  Green Energy Ratio: {green_ratio:.2f}%")
    print(f"  Green Utilization: {green_utilization:.2f}%")
    print(f"  Carbon Emission: {carbon_emission:.3f} kg CO2")
    print(f"  Makespan: {makespan:.2f}s")

    # 显示能源使用细节
    print(f"\nEnergy Details:")
    print(f"  Green Energy: {green_used:.2f} J ({green_used / 3.6e6:.4f} kWh)")
    print(f"  Brown Energy: {brown_used:.2f} J ({brown_used / 3.6e6:.4f} kWh)")
    print(f"  Total Energy: {total_used:.2f} J ({total_used / 3.6e6:.4f} kWh)")

    # 如果有历史数据，显示改进情况
    if len(metrics_collector.episode_metrics) > 1:
        prev = metrics_collector.episode_metrics[-2]
        reward_diff = total_reward - prev['total_reward']
        ratio_diff = green_ratio - prev['green_ratio']

        print(f"\nImprovement from Last Episode:")
        print(f"  Reward Change: {reward_diff:+.3f}")
        print(f"  Green Ratio Change: {ratio_diff:+.2f}%")

    print(f"{'=' * 70}\n")

    # 保存到JSONL文件（保持向后兼容）
    with open("episode_metrics_log.jsonl", "a") as f:
        f.write(json.dumps(metric) + "\n")

    return "OK"


@app.route("/clear_log", methods=["POST"])
def clear_log():
    """清空日志"""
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


@app.route("/trigger_train", methods=["POST"])
def trigger_train():
    """手动触发训练（用于测试）"""
    try:
        # 训练全局代理
        if len(global_agent.buffer['rewards']) > 0:
            global_agent.learn()
            print("Global agent training triggered")

        # 训练本地代理
        for i, agent in enumerate(local_agents):
            if len(agent.buffer['rewards']) > 0:
                agent.learn()
                print(f"Local agent {i} training triggered")

        return "Training triggered", 200
    except Exception as e:
        return f"Training error: {str(e)}", 500


@app.route("/get_metrics", methods=["GET"])
def get_metrics():
    """获取所有指标用于外部分析"""
    return jsonify({
        'episode_metrics': metrics_collector.episode_metrics,
        'training_metrics': metrics_collector.training_metrics,
        'current_episode': EPISODE_COUNTER,
        'config': config
    })

@app.route("/predict_wind_power", methods=["POST"])
def predict_wind_power():
    """
    Predict wind power for next time steps

    Request body (optional):
    {
        "turbine_id": 1,  # Optional: specific turbine ID
        "hours_ahead": 1.5,  # Optional: hours to predict (default 1.5)
        "historical_data": [...],  # Optional: custom historical data
    }
    """
    try:
        from wind_power_predictor import get_predictor

        # Get predictor instance
        predictor = get_predictor(device=str(DEVICE))

        # Parse request data
        data = request.get_json() if request.is_json else {}

        turbine_id = data.get('turbine_id', None)
        hours_ahead = data.get('hours_ahead', 1.5)
        historical_data = data.get('historical_data', None)

        # Make predictions
        if historical_data is not None:
            # Use provided historical data
            historical_array = np.array(historical_data, dtype=np.float32)
            result = predictor.predict_from_history(historical_array, turbine_id)
        else:
            # Use sample data for demo
            result = predictor.predict_next_hours(hours_ahead)

            # Add specific turbine if requested
            if turbine_id:
                if turbine_id in result['turbine_predictions']:
                    result['requested_turbine'] = {
                        'id': turbine_id,
                        'predictions_kw': result['turbine_predictions'][turbine_id]['power_kw']
                    }

        # Simplify response for specific turbine request
        if turbine_id and 'requested_turbine' in result:
            simplified_result = {
                'turbine_id': turbine_id,
                'predictions_kw': result['requested_turbine']['predictions_kw'],
                'prediction_times': result.get('prediction_times', []),
                'timestamp': result['timestamp']
            }
            return jsonify(simplified_result), 200

        # Return full result
        return jsonify(result), 200

    except FileNotFoundError as e:
        return jsonify({'error': f'Model files not found: {str(e)}'}), 404
    except Exception as e:
        print(f"Prediction error: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500


@app.route("/predict_for_datacenter", methods=["POST"])
def predict_for_datacenter():
    """
    Predict if wind farm can supply datacenter demand

    Request body:
    {
        "datacenter_power_mw": 5.0,  # Required: datacenter power demand in MW
        "hours_ahead": 1.5  # Optional: hours to predict ahead
    }
    """
    try:
        from wind_power_predictor import get_predictor

        # Get predictor instance
        predictor = get_predictor(device=str(DEVICE))

        # Parse request
        data = request.get_json()

        if not data or 'datacenter_power_mw' not in data:
            return jsonify({'error': 'datacenter_power_mw is required'}), 400

        datacenter_power_mw = float(data['datacenter_power_mw'])
        hours_ahead = float(data.get('hours_ahead', 1.5))

        # Get supply analysis
        result = predictor.predict_for_datacenter(
            datacenter_power_demand_mw=datacenter_power_mw,
            hours_ahead=hours_ahead
        )

        return jsonify(result), 200

    except Exception as e:
        print(f"Datacenter prediction error: {e}")
        return jsonify({'error': str(e)}), 500


@app.route("/wind_turbine_status", methods=["GET"])
def wind_turbine_status():
    """Get status of wind turbines"""
    try:
        from wind_power_predictor import get_predictor

        predictor = get_predictor(device=str(DEVICE))
        status = predictor.get_turbine_status()

        return jsonify(status), 200

    except Exception as e:
        return jsonify({'error': str(e)}), 500




@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "healthy",
        "episode": EPISODE_COUNTER,
        "agents": {
            "global": "loaded" if hasattr(global_agent, 'policy') else "not loaded",
            "local": len(local_agents),
        },
        "config": {
            "dc_num": DC_NUM,
            "hosts": HOSTS,
            "episodes": EPISODE_LIMIT
        }
    })


def background_training():
    """后台训练线程"""
    while True:
        try:
            # Global agent训练
            if len(global_agent.buffer['rewards']) > 0:
                global_agent.learn()
                global_agent.save(f"{MODEL_DIR}/global_agent")
                print(f"[Background] Global agent trained and saved")

            # Local agents训练
            for i, agent in enumerate(local_agents):
                if len(agent.buffer['rewards']) > 0:
                    agent.learn()
                    agent.save(f"{MODEL_DIR}/local_agent_{i}")
                    print(f"[Background] Local agent {i} trained and saved")

            time.sleep(10)  # 每10秒检查一次
        except Exception as e:
            print(f"[Background] Training error: {e}")
            time.sleep(30)  # 错误后等待更长时间




def load_scalers(scaler_path='Data/improved_scalers.pkl'):
    """load the scalers"""
    with open(scaler_path, 'rb') as f:
        scalers = pickle.load(f)
    return scalers


def preprocess_raw_data(raw_data, scalers, feature_columns, turbine_ids, grid_shape=(7, 8)):
    H, W = grid_shape
    C = len(feature_columns)

    processed_data = {}
    for tid in turbine_ids:
        if f'turbine_{tid}' in scalers:
            turbine_data = raw_data[raw_data['TurbID'] == tid][feature_columns].values

            scaler = scalers[f'turbine_{tid}']
            normalized_data = scaler.transform(turbine_data)

            processed_data[tid] = normalized_data
        else:
            print(f"Warning: Scaler does not exist for Turbine {tid}")

    if not processed_data:
        raise ValueError("No Turbine data found")

    T = min(len(data) for data in processed_data.values())
    frames = np.zeros((T, H, W, C), dtype=np.float32)

    positions = {}
    for idx, tid in enumerate(turbine_ids):
        if tid in processed_data:
            row = idx // W
            col = idx % W
            if row < H:
                positions[tid] = (row, col)
                frames[:, row, col, :] = processed_data[tid][:T]
    return frames, positions


def create_inference_dataset(frames, lookback=10):
    """
    Args:
        frames: (T, H, W, C) 预处理后的数据帧
        lookback: 历史窗口长度

    Returns:
        input_sequence: (lookback, H, W, C) 输入序列
    """
    if len(frames) < lookback:
        raise ValueError(f"length of frame {len(frames)} is smaller than the {lookback}")

    # 取最后lookback个时间步作为输入
    input_sequence = frames[-lookback:]

    return input_sequence


def load_trained_model(model_path, device='cpu'):
    print(f"加载模型: {model_path}")

    # load checkpoint
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)

    # extract the configuration from checkpoint
    if 'args' in checkpoint:
        args = checkpoint['args']
        embedding_dim = args.get('embedding_dim', 128)
        num_cells = args.get('num_cells', 2)
        num_heads = args.get('num_heads', 8)
        num_encoder_layers = args.get('num_encoder_layers', 3)

        # Infer the space dim from checkpoint
        # Determine the configuration according to the model weights
        state_dict = checkpoint['model_state_dict']

        if 'hybrid_embedding.linear_projection.weight' in state_dict:
            weight_shape = state_dict['hybrid_embedding.linear_projection.weight'].shape
            spatial_size = weight_shape[1]  # Input Dim is H*W*C

            # Get the channels number from spatial embeddings
            if 'hybrid_embedding.spatial_embeddings' in state_dict:
                input_channels = state_dict['hybrid_embedding.spatial_embeddings'].shape[0]
                print(f"get input channels from spatial_embeddings : {input_channels}")
            else:
                input_channels = 16

            # Spatial configuration
            # spatial_size = H*W*C. We need H*W
            if spatial_size == 168:  # 168 = 7*8*3 or other combination
                if input_channels == 16:
                    H, W = 7, 8
                else:
                    H, W = 7, 8
            elif spatial_size == 56:  # 56 = 7*8
                H, W = 7, 8
            else:
                spatial_pixels = spatial_size // input_channels
                print(f"Spatial pixels: {spatial_pixels}")
                H, W = 7, 8
                for h in range(1, 20):
                    for w in range(1, 20):
                        if h * w == spatial_pixels:
                            H, W = h, w
                            break

        else:
            H, W = 7, 8
            input_channels = 16

        spatial_dims = (H, W)

        print(f"H={H}, W={W}, C={input_channels}")

    else:
        embedding_dim = 128
        num_cells = 2
        num_heads = 8
        num_encoder_layers = 3
        spatial_dims = (7, 8)
        input_channels = 16

    # Create Model
    model = CViTRNNWithFullOutput(
        input_channels=input_channels,
        embedding_dim=embedding_dim,
        num_cells=num_cells,
        num_heads=num_heads,
        num_encoder_layers=num_encoder_layers,
        spatial_dims=spatial_dims,
        dropout=0
    )

    # 加载权重
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()

    print("Successful Model Loading")
    return model, args


def inference_predict(model, input_sequence, horizon=6, device='cpu'):
    """
    Args:
        model: Trained CViTRNN model
        input_sequence: (lookback, H, W, C) Input sequence
        horizon: prediction horizon (steps)

    Returns:
        predictions: (horizon, H, W, C) results
    """

    # 转换为张量并添加批次维度
    input_tensor = torch.FloatTensor(input_sequence).unsqueeze(0).to(device)

    with torch.no_grad():
        # 模型预测
        warm_up_outputs, predictions = model(input_tensor, target_len=horizon)

        # 只返回预测结果
        predictions = predictions.squeeze(0).cpu().numpy()  # (horizon, H, W, C)

    print(f"{predictions.shape}")
    return predictions


def postprocess_predictions(predictions, scalers, feature_columns, positions, power_channel_idx=-1):

    print("后处理预测结果...")

    horizon, H, W, C = predictions.shape

    # 提取功率预测
    power_preds_norm = predictions[:, :, :, power_channel_idx]  # (horizon, H, W)

    # 反归一化功率预测
    power_predictions = []
    turbine_ids = list(positions.keys())

    for tid in turbine_ids:
        row, col = positions[tid]
        if f'turbine_{tid}' in scalers:
            scaler = scalers[f'turbine_{tid}']

            # 获取该涡轮机的功率归一化参数
            power_scaler = RobustScaler()
            # 这里需要原始功率数据来计算反归一化参数
            # 简化处理：假设功率在[0, 1500]范围内
            power_scaler.fit(np.array([[0], [1500]]))

            # 反归一化
            turbine_power_preds = []
            for h in range(horizon):
                norm_power = power_preds_norm[h, row, col]
                # 简单的线性反归一化（实际应该使用训练时的scaler）
                denorm_power = max(0, min(1500, norm_power * 750 + 750))  # 假设归一化范围
                turbine_power_preds.append(denorm_power)

            power_predictions.append(turbine_power_preds)

    power_predictions = np.array(power_predictions).T  # (horizon, n_turbines)

    print(f"后处理完成，功率预测形状: {power_predictions.shape}")
    return power_predictions, turbine_ids

if args.background_training:
    print("Starting background training thread...")
    threading.Thread(target=background_training, daemon=True).start()

if __name__ == "__main__":
    print("\n" + "=" * 70)
    print("Federated RL Server Started")
    print("=" * 70)
    print(f"Listening on http://{args.host}:{args.port}")
    print(f"Metrics will be saved to: ./{METRICS_DIR}/")
    print(f"Models will be saved to: ./{MODEL_DIR}/")
    print("\nEndpoints:")
    print("  - /select_action (POST)")
    print("  - /select_action_local (POST)")
    print("  - /store_experience (POST)")
    print("  - /store_experience_local (POST)")
    print("  - /log_episode_metrics (POST)")
    print("  - /get_metrics (GET)")
    print("  - /health (GET)")
    print("  - /trigger_train (POST)")
    print("  - /clear_log (POST)")
    print("=" * 70 + "\n")

    app.run(host=args.host, port=args.port, debug=args.debug)