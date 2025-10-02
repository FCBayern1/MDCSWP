import json
import os
import numpy as np
import argparse
from datetime import datetime
from flask import Flask, request, jsonify
from new_ppo_agent import PPOAgent
import threading
import time

try:
    from secure_fed_learning import (
        SecureFederatedLearning,
        FederatedConfig,
        create_secure_federated_learning
    )

    HAS_SECURE_FED = True
except ImportError:
    print("Warning: secure_fed_learning module not found, running without security features")
    HAS_SECURE_FED = False


def parse_args():
    parser = argparse.ArgumentParser(description='Secure Federated RL Green Energy Scheduling Server')

    parser.add_argument('--port', type=int, default=5001, help='Flask server port')
    parser.add_argument('--dc-num', type=int, default=10, help='Number of data centers')
    parser.add_argument('--hosts', type=int, default=25, help='Number of hosts per data center')
    parser.add_argument('--episodes', type=int, default=50, help='Number of episodes to run')

    parser.add_argument('--lr', type=float, default=1e-4, help='Learning rate')
    parser.add_argument('--global-lr', type=float, default=None, help='Global agent learning rate')
    parser.add_argument('--local-lr', type=float, default=None, help='Local agents learning rate')
    parser.add_argument('--gamma', type=float, default=0.99, help='Discount factor')
    parser.add_argument('--clip-eps', type=float, default=0.1, help='PPO clip epsilon')
    parser.add_argument('--update-epochs', type=int, default=10, help='PPO update epochs')
    parser.add_argument('--gae-lambda', type=float, default=0.95, help='GAE lambda')
    parser.add_argument('--value-coef', type=float, default=0.5, help='Value loss coefficient')
    parser.add_argument('--entropy-coef', type=float, default=0.01, help='Entropy coefficient')
    parser.add_argument('--max-grad-norm', type=float, default=0.5, help='Max gradient norm')

    parser.add_argument('--global-train-threshold', type=int, default=1024, help='Global training threshold')
    parser.add_argument('--local-train-threshold', type=int, default=512, help='Local training threshold')

    parser.add_argument('--clear-buffer-on-episode', action='store_true',
                        help='Clear experience buffers at episode start')
    parser.add_argument('--agg-frequency', type=int, default=1,
                        help='Aggregation frequency (episodes)')

    parser.add_argument('--fed-strategy', type=str, default='fedavg',
                        choices=['fedavg', 'fedprox', 'fednova', 'scaffold', 'fedopt'],
                        help='Federated aggregation strategy')
    parser.add_argument('--use-dp', action='store_true', help='Enable differential privacy')
    parser.add_argument('--dp-epsilon', type=float, default=1.0, help='DP epsilon parameter')
    parser.add_argument('--dp-delta', type=float, default=1e-5, help='DP delta parameter')
    parser.add_argument('--dp-clip-norm', type=float, default=1.0, help='DP gradient clipping norm')
    parser.add_argument('--use-secure-agg', action='store_true', help='Enable secure aggregation')
    parser.add_argument('--use-homomorphic', action='store_true', help='Enable homomorphic encryption (slow)')
    parser.add_argument('--fedprox-mu', type=float, default=0.01, help='FedProx mu parameter')
    parser.add_argument('--fedopt-optimizer', type=str, default='adam',
                        choices=['sgd', 'adam', 'yogi'], help='FedOpt optimizer type')
    parser.add_argument('--fedopt-lr', type=float, default=0.01, help='FedOpt server learning rate')
    parser.add_argument('--min-clients-agg', type=int, default=None, help='Minimum clients for aggregation')

    parser.add_argument('--carbon-factor', type=float, default=0.5, help='Carbon emission factor')

    parser.add_argument('--load-models', action='store_true', help='Load existing models')
    parser.add_argument('--model-dir', type=str, default='model_ppo', help='Model directory')
    parser.add_argument('--metrics-dir', type=str, default='metrics', help='Metrics directory')

    parser.add_argument('--background-training', action='store_true', help='Enable background training')
    parser.add_argument('--debug', action='store_true', help='Enable debug mode')
    parser.add_argument('--clear-logs', action='store_true', help='Clear logs on startup')
    parser.add_argument('--host', type=str, default='0.0.0.0', help='Flask server host')

    return parser.parse_args()

args = parse_args()

if args.model_dir == 'model_ppo':
    args.model_dir = f'model_ppo_{args.fed_strategy}'
    if args.use_dp:
        args.model_dir += '_dp'
    if args.use_secure_agg:
        args.model_dir += '_secure'

if args.metrics_dir == 'metrics':
    args.metrics_dir = f'metrics_{args.fed_strategy}'


# 基础配置
DC_NUM = args.dc_num
HOSTS = args.hosts
EPISODE_LIMIT = args.episodes
MODEL_DIR = args.model_dir
METRICS_DIR = args.metrics_dir

STATE_DIM_GLOBAL = DC_NUM * 5 + 3
STATE_DIM_LOCAL = HOSTS * 5 + 3
ACTION_DIM_GLOBAL = DC_NUM
ACTION_DIM_LOCAL = HOSTS

GLOBAL_LR = args.global_lr if args.global_lr is not None else args.lr
LOCAL_LR = args.local_lr if args.local_lr is not None else args.lr

app = Flask(__name__)


class EnhancedMetricsCollector:
    def __init__(self, carbon_factor=0.5, num_local_agents=10):
        self.episode_metrics = []
        self.training_metrics = {
            'global': {'policy_loss': [], 'value_loss': [], 'entropy': [], 'updates': []},
        }
        for i in range(num_local_agents):
            self.training_metrics[f'local_{i}'] = {
                'policy_loss': [], 'value_loss': [], 'entropy': [], 'updates': []
            }
        self.training_metrics['central'] = {
            'policy_loss': [], 'value_loss': [], 'entropy': [], 'updates': []
        }

        self.fed_metrics = {
            'aggregation_rounds': 0,
            'strategy': args.fed_strategy,
            'privacy_budget_used': 0.0,
            'clients_participated': [],
            'aggregation_times': [],
            'dp_noise_added': [],
        }

        self.carbon_emission_factor = carbon_factor
        self.num_local_agents = num_local_agents

    def add_training_metric(self, agent_type, policy_loss, value_loss, entropy, num_updates=None):
        self.training_metrics[agent_type]['policy_loss'].append(policy_loss)
        self.training_metrics[agent_type]['value_loss'].append(value_loss)
        self.training_metrics[agent_type]['entropy'].append(entropy)
        if num_updates is not None:
            self.training_metrics[agent_type]['updates'].append(num_updates)
        self.save_metrics()

    def add_fed_aggregation_metric(self, num_clients: int, aggregation_time: float,
                                   dp_noise: float = 0.0):
        self.fed_metrics['aggregation_rounds'] += 1
        self.fed_metrics['clients_participated'].append(num_clients)
        self.fed_metrics['aggregation_times'].append(aggregation_time)
        if dp_noise > 0:
            self.fed_metrics['dp_noise_added'].append(dp_noise)
            self.fed_metrics['privacy_budget_used'] += args.dp_epsilon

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
            'total_green': data.get('totalGreenEnergyResource', 0),
            'carbon_emission_kg': carbon_emission,
            'makespan': data.get('makespan', 0),
            'timestamp': datetime.now().isoformat(),
            'fed_strategy': args.fed_strategy,
            'privacy_enabled': args.use_dp,
        }

        self.episode_metrics.append(metric)
        self.save_metrics()

    def clear_metrics(self):
        self.episode_metrics = []
        for key in self.training_metrics:
            self.training_metrics[key] = {
                'policy_loss': [], 'value_loss': [], 'entropy': [], 'updates': []
            }
        self.fed_metrics = {
            'aggregation_rounds': 0,
            'strategy': args.fed_strategy,
            'privacy_budget_used': 0.0,
            'clients_participated': [],
            'aggregation_times': [],
            'dp_noise_added': [],
        }
        self.save_metrics()

    def save_metrics(self):
        with open(f"{METRICS_DIR}/episode_metrics.json", "w") as f:
            json.dump(self.episode_metrics, f, indent=2)
        with open(f"{METRICS_DIR}/training_metrics.json", "w") as f:
            json.dump(self.training_metrics, f, indent=2)
        with open(f"{METRICS_DIR}/fed_metrics.json", "w") as f:
            json.dump(self.fed_metrics, f, indent=2)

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

        summary['federated'] = {
            'aggregation_rounds': self.fed_metrics['aggregation_rounds'],
            'strategy': self.fed_metrics['strategy'],
            'privacy_budget_used': self.fed_metrics['privacy_budget_used'],
            'avg_clients_per_round': np.mean(self.fed_metrics['clients_participated'])
            if self.fed_metrics['clients_participated'] else 0,
        }

        return summary

os.makedirs(METRICS_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

metrics_collector = EnhancedMetricsCollector(
    carbon_factor=args.carbon_factor,
    num_local_agents=DC_NUM
)

if args.clear_logs:
    metrics_collector.clear_metrics()
    legacy_log_file = "episode_metrics_log.jsonl"
    if os.path.exists(legacy_log_file):
        os.remove(legacy_log_file)
    print("Logs cleared")

if HAS_SECURE_FED:
    fed_config = FederatedConfig(
        aggregation_strategy=args.fed_strategy,
        use_homomorphic=args.use_homomorphic,
        use_differential_privacy=args.use_dp,
        use_secure_aggregation=args.use_secure_agg,
        dp_epsilon=args.dp_epsilon,
        dp_delta=args.dp_delta,
        dp_clip_norm=args.dp_clip_norm,
        fedprox_mu=args.fedprox_mu,
        fedopt_optimizer=args.fedopt_optimizer,
        fedopt_lr=args.fedopt_lr,
        aggregation_frequency=args.agg_frequency,
        min_clients_for_aggregation=args.min_clients_agg or max(1, DC_NUM // 2)
    )
    secure_fed_learning = SecureFederatedLearning(DC_NUM, fed_config)
else:
    secure_fed_learning = None

print("\n" + "=" * 70)
print("FEDERATED RL GREEN ENERGY SCHEDULING SERVER")
print("=" * 70)
print(f"Configuration:")
print(f"  Data Centers: {DC_NUM}")
print(f"  Hosts per DC: {HOSTS}")
print(f"  Episodes: {EPISODE_LIMIT}")
print(f"  State Dimensions: Global={STATE_DIM_GLOBAL}, Local={STATE_DIM_LOCAL}")
print(f"  Action Dimensions: Global={ACTION_DIM_GLOBAL}, Local={ACTION_DIM_LOCAL}")

if HAS_SECURE_FED:
    print(f"\n🔒 Security & Privacy Features:")
    print(f"  Aggregation Strategy: {args.fed_strategy.upper()}")
    print(f"  Differential Privacy: {'✔' if args.use_dp else '✗'}")
    if args.use_dp:
        print(f"    - Epsilon: {args.dp_epsilon}")
        print(f"    - Delta: {args.dp_delta}")
        print(f"    - Clip Norm: {args.dp_clip_norm}")
    print(f"  Secure Aggregation: {'✔' if args.use_secure_agg else '✗'}")
    print(f"  Homomorphic Encryption: {'✔' if args.use_homomorphic else '✗'}")
else:
    print("\n⚠️  Running without security features (secure_fed_learning module not found)")

print("\nPPO Parameters:")
print(f"  Global LR: {GLOBAL_LR}, Local LR: {LOCAL_LR}")
print(f"  Gamma: {args.gamma}, Clip: {args.clip_eps}")
print(f"  GAE Lambda: {args.gae_lambda}")
print(f"  Training Thresholds: Global={args.global_train_threshold}, Local={args.local_train_threshold}")
print(f"  Clear Buffer on Episode: {args.clear_buffer_on_episode}")
print(f"  Aggregation Frequency: Every {args.agg_frequency} episode(s)")
print("=" * 70 + "\n")

EPISODE_COUNTER = 0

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
    max_grad_norm=args.max_grad_norm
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
        max_grad_norm=args.max_grad_norm
    ) for n in range(DC_NUM)
]

central_model = PPOAgent(
    name="central_local_agent",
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
    max_grad_norm=args.max_grad_norm
)

# 用于跟踪每个agent的训练步数（FedNova需要）
agent_training_steps = {i: 0 for i in range(DC_NUM)}

# 加载模型（如果指定）
if args.load_models:
    try:
        global_agent.load(f"{MODEL_DIR}/global_agent")
        print("Loaded global agent model")
        for i, agent in enumerate(local_agents):
            agent.load(f"{MODEL_DIR}/local_agent_{i}")
            print(f"Loaded local agent {i} model")
    except Exception as e:
        print(f"Failed to load models: {e}")

# 保存实验配置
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
    'federated_params': {
        'strategy': args.fed_strategy,
        'use_dp': args.use_dp,
        'use_secure_agg': args.use_secure_agg,
        'use_homomorphic': args.use_homomorphic,
    },
    'carbon_factor': args.carbon_factor,
    'timestamp': datetime.now().isoformat()
}

with open(f"{METRICS_DIR}/experiment_config.json", "w") as f:
    json.dump(config, f, indent=2)


# === Helper Functions ===
def average_parameters(param_list):
    """联邦学习参数平均"""
    avg_params = {}
    keys = param_list[0].keys()
    for key in keys:
        shapes = [params[key].shape for params in param_list]
        if not all(s == shapes[0] for s in shapes):
            raise ValueError(f"Shape mismatch in key '{key}': {shapes}")
        avg_params[key] = sum(params[key] for params in param_list) / len(param_list)
    return avg_params


def secure_federated_aggregation():
    """执行安全联邦聚合"""
    start_time = time.time()

    print("\n" + "=" * 60)
    print(f"FEDERATED AGGREGATION (Strategy: {args.fed_strategy.upper()})")
    print("=" * 60)

    # 收集有更新的agents
    trained_agents = []
    trained_params = []
    trained_weights = []
    trained_steps = []

    for i, agent in enumerate(local_agents):
        if agent.get_recent_losses()['num_updates'] > 0:
            trained_agents.append(i)
            params = agent.get_parameters()

            if HAS_SECURE_FED and secure_fed_learning and (args.use_dp or args.use_secure_agg or args.use_homomorphic):
                try:
                    print(f"  Processing Agent {i} with privacy protection...")
                    params = secure_fed_learning.process_client_update(i, params)
                except RuntimeError as e:
                    print(f"  ⚠️  Privacy processing failed for Agent {i}: {e}")
                    print(f"  ⚠️  Falling back to standard processing")
                    # Keep original params without privacy processing
                except Exception as e:
                    print(f"  ⚠️  Unexpected error in privacy processing for Agent {i}: {e}")
                    # Keep original params

            trained_params.append(params)
            trained_weights.append(1.0 / len(local_agents))
            trained_steps.append(agent_training_steps.get(i, 1))

    if not trained_params:
        print("  ⚠️  No trained agents available for aggregation")
        return False

    print(f"  📊 Aggregating {len(trained_agents)} agents: {trained_agents}")

    # 执行聚合
    aggregated = None
    aggregation_method = "unknown"

    try:
        if HAS_SECURE_FED and secure_fed_learning:
            try:
                if args.fed_strategy == 'fednova':
                    aggregated = secure_fed_learning.aggregate_parameters(
                        trained_params, trained_weights, trained_steps
                    )
                    aggregation_method = "secure_fednova"
                else:
                    aggregated = secure_fed_learning.aggregate_parameters(
                        trained_params, trained_weights
                    )
                    aggregation_method = f"secure_{args.fed_strategy}"
            except Exception as e:
                print(f"  ⚠️  Secure aggregation failed: {e}")
                print(f"  ⚠️  Falling back to standard averaging")
                aggregated = average_parameters(trained_params)
                aggregation_method = "standard_averaging"
        else:
            # 标准平均
            aggregated = average_parameters(trained_params)
            aggregation_method = "standard_averaging"

        if aggregated is None:
            print("  ❌ Aggregation completely failed, skipping parameter update")
            return False

        print(f"  ℹ️  Using aggregation method: {aggregation_method}")

        # 更新中心模型
        central_model.policy.load_state_dict(aggregated)

        # 分发更新后的参数
        for i, agent in enumerate(local_agents):
            if i in trained_agents:
                # 已训练的agents使用软更新
                if args.fed_strategy == 'fedprox':
                    tau = 0.9
                else:
                    tau = 0.95

                old_params = agent.get_parameters()
                new_params = {}
                for key in old_params.keys():
                    new_params[key] = tau * old_params[key] + (1 - tau) * aggregated[key]
                agent.set_parameters(new_params)
            else:
                # 未训练的agents直接使用聚合参数
                agent.set_parameters(aggregated)

        # 记录指标
        aggregation_time = time.time() - start_time
        dp_noise = args.dp_epsilon if args.use_dp else 0.0
        metrics_collector.add_fed_aggregation_metric(
            len(trained_agents), aggregation_time, dp_noise
        )

        print(f"  ✅ Aggregation completed in {aggregation_time:.2f}s")

        if args.use_dp and aggregation_method.startswith("secure"):
            budget_used = metrics_collector.fed_metrics['privacy_budget_used']
            print(f"  🔒 Privacy budget used: {budget_used:.2f}")

        if HAS_SECURE_FED and secure_fed_learning and aggregation_method.startswith("secure"):
            try:
                stats = secure_fed_learning.get_statistics()
                print(f"  📈 Aggregation round: {stats['aggregation_round']}")
            except:
                pass

        return True

    except Exception as e:
        print(f"  ❌ Aggregation failed: {e}")
        import traceback
        traceback.print_exc()
        return False


# === Flask Routes ===

@app.route("/start_episode", methods=["POST"])
def start_episode():
    """Start new episode and reset agent states"""
    global EPISODE_COUNTER

    print(f"\n{'=' * 70}")
    print(f"Episode {EPISODE_COUNTER + 1} starting...")
    print(f"{'=' * 70}")

    # Reset LSTM hidden states for all agents
    print("Resetting LSTM hidden states for all agents...")
    global_agent.reset_hidden()
    for i, agent in enumerate(local_agents):
        agent.reset_hidden()
        # Reset tracking steps for FedNova
        agent_training_steps[i] = 0

    # Optional: Clear any remaining experiences from previous episode
    if args.clear_buffer_on_episode:
        print("Clearing experience buffers...")
        global_agent.reset_buffer()
        for agent in local_agents:
            agent.reset_buffer()

    print(f"Episode {EPISODE_COUNTER + 1} initialized successfully")
    print(f"  - LSTM states reset")
    print(f"  - Ready to receive experiences")
    print(f"{'=' * 70}")

    return jsonify({"status": "OK", "episode": EPISODE_COUNTER + 1})


@app.route("/end_episode", methods=["POST"])
def end_episode():
    """End episode, ensure proper done flags, and execute federated learning"""
    global EPISODE_COUNTER
    EPISODE_COUNTER += 1

    print(f"\n{'=' * 70}")
    print(f"Episode {EPISODE_COUNTER} ending...")
    print(f"{'=' * 70}")

    # Save episode counter
    with open(f"{METRICS_DIR}/episode_counter.txt", "w") as f:
        f.write(str(EPISODE_COUNTER))

    # === Ensure last experiences have done=True ===
    print("\n=== Finalizing Episode Experiences ===")

    # Check and fix done flags for global agent
    if len(global_agent.buffer['dones']) > 0:
        last_done_count = sum(global_agent.buffer['dones'][-10:])
        if last_done_count == 0:
            print(f"WARNING: No done flags in last 10 global experiences, marking last as done")
            global_agent.buffer['dones'][-1] = True
        else:
            print(f"Global agent: {last_done_count} done flags in last 10 experiences")

    # Check and fix done flags for local agents
    for i, agent in enumerate(local_agents):
        if len(agent.buffer['dones']) > 0:
            last_done_count = sum(agent.buffer['dones'][-10:])
            if last_done_count == 0:
                print(f"WARNING: No done flags in last 10 experiences for local_{i}, marking last as done")
                agent.buffer['dones'][-1] = True

    # === NEW: Trigger Episode-End Training ===
    print("\n=== Triggering Episode-End Training ===")

    # Global agent training
    global_trained = False
    if len(global_agent.buffer['rewards']) > 0:
        print(f"Global agent: triggering training with {len(global_agent.buffer['rewards'])} experiences")
        try:
            global_agent.episode_ended()  # This calls learn() and clears buffer
            global_trained = True
        except Exception as e:
            print(f"ERROR: Global agent training failed: {e}")
            import traceback
            traceback.print_exc()
    else:
        print("Global agent: no experiences to train")

    # Local agents training
    local_trained_count = 0
    for i, agent in enumerate(local_agents):
        if len(agent.buffer['rewards']) > 0:
            print(f"Local agent {i}: triggering training with {len(agent.buffer['rewards'])} experiences")
            try:
                agent.episode_ended()
                local_trained_count += 1
            except Exception as e:
                print(f"ERROR: Local agent {i} training failed: {e}")
                import traceback
                traceback.print_exc()
        else:
            print(f"Local agent {i}: no experiences to train")

    print(
        f"\nTraining summary: Global={'YES' if global_trained else 'NO'}, Local={local_trained_count}/{len(local_agents)}")
    print("=" * 70 + "\n")

    # === Training Metrics Collection (AFTER training) ===
    print("\n=== Training Metrics Collection ===")

    # Global agent training metrics
    global_losses = global_agent.get_recent_losses(window=100)
    if global_losses['num_updates'] > 0:
        metrics_collector.add_training_metric(
            'global',
            global_losses['policy_loss'],
            global_losses['value_loss'],
            global_losses['entropy'],
            global_losses['num_updates']
        )
        print(f"Global Agent - Updates: {global_losses['num_updates']}, "
              f"Policy: {global_losses['policy_loss']:.4f}, "
              f"Value: {global_losses['value_loss']:.4f}, "
              f"Entropy: {global_losses['entropy']:.4f}")
    else:
        print(f"Global Agent - No updates yet")

    # Local agents metrics
    local_policy_losses = []
    local_value_losses = []
    local_entropies = []
    active_agents = 0

    print("\nLocal Agents:")
    for i, agent in enumerate(local_agents):
        local_losses = agent.get_recent_losses(window=100)

        if local_losses['num_updates'] > 0:
            metrics_collector.add_training_metric(
                f'local_{i}',
                local_losses['policy_loss'],
                local_losses['value_loss'],
                local_losses['entropy'],
                local_losses['num_updates']
            )

            local_policy_losses.append(local_losses['policy_loss'])
            local_value_losses.append(local_losses['value_loss'])
            local_entropies.append(local_losses['entropy'])
            active_agents += 1

            print(f"  Agent {i:2d} - Updates: {local_losses['num_updates']:4d}, "
                  f"Policy: {local_losses['policy_loss']:7.4f}, "
                  f"Value: {local_losses['value_loss']:7.4f}, "
                  f"Entropy: {local_losses['entropy']:7.4f}")
        else:
            print(f"  Agent {i:2d} - No updates yet")

    # Calculate and save averages
    if local_policy_losses:
        avg_local_policy = np.mean(local_policy_losses)
        avg_local_value = np.mean(local_value_losses)
        avg_local_entropy = np.mean(local_entropies)

        metrics_collector.add_training_metric(
            'central',
            avg_local_policy,
            avg_local_value,
            avg_local_entropy,
            active_agents
        )
        print(f"\nLocal Agents Average ({active_agents} active) - "
              f"Policy: {avg_local_policy:.4f}, "
              f"Value: {avg_local_value:.4f}, "
              f"Entropy: {avg_local_entropy:.4f}")
    else:
        print("\nNo local agents have been trained yet")

    print("=" * 70 + "\n")

    # === Federated Learning Aggregation ===
    should_aggregate = False
    if HAS_SECURE_FED and secure_fed_learning:
        should_aggregate = secure_fed_learning.should_aggregate(EPISODE_COUNTER, active_agents)
    else:
        should_aggregate = (EPISODE_COUNTER % args.agg_frequency == 0) and (active_agents > 0)

    if should_aggregate:
        secure_federated_aggregation()
    else:
        print(f"\n📋 Skipping aggregation (Episode {EPISODE_COUNTER}, Active agents: {active_agents})")

    # Periodic detailed statistics
    if EPISODE_COUNTER % 5 == 0:
        print("\n" + "=" * 70)
        print(f"TRAINING SUMMARY (Episode {EPISODE_COUNTER})")
        print("=" * 70)
        summary = metrics_collector.get_agent_summary()

        print(f"{'Agent':<12} {'Updates':<10} {'Avg Policy':<12} {'Avg Value':<12} {'Avg Entropy':<12}")
        print("-" * 70)

        for agent_id in ['global'] + [f'local_{i}' for i in range(DC_NUM)] + ['central']:
            if agent_id in summary:
                s = summary[agent_id]
                print(f"{agent_id:<12} {s['total_updates']:<10} "
                      f"{s['avg_policy_loss']:<12.4f} "
                      f"{s['avg_value_loss']:<12.4f} "
                      f"{s['avg_entropy']:<12.4f}")

        # Print federated learning statistics
        if 'federated' in summary:
            fed = summary['federated']
            print("\n" + "-" * 70)
            print(f"Federated Learning Statistics:")
            print(f"  Strategy: {fed['strategy']}")
            print(f"  Aggregation Rounds: {fed['aggregation_rounds']}")
            print(f"  Avg Clients/Round: {fed['avg_clients_per_round']:.1f}")
            if args.use_dp:
                print(f"  Privacy Budget Used: {fed['privacy_budget_used']:.2f}")

        print("=" * 70 + "\n")

    # Check if all episodes complete
    if EPISODE_COUNTER >= EPISODE_LIMIT:
        # Save final models
        central_model.save(f"{MODEL_DIR}/{central_model.name}")
        global_agent.save(f"{MODEL_DIR}/{global_agent.name}_final")

        for i, agent in enumerate(local_agents):
            agent.save(f"{MODEL_DIR}/local_agent_{i}_final")

        print("\n" + "=" * 70)
        print("All episodes finished!")
        print("Generating visualizations...")
        print("=" * 70)

        # Generate training curves
        try:
            global_agent.plot_training_curve()
            for i in range(min(3, len(local_agents))):
                local_agents[i].plot_training_curve()
        except Exception as e:
            print(f"Failed to generate training curves: {e}")

        # Save final summary
        final_summary = metrics_collector.get_agent_summary()
        with open(f"{METRICS_DIR}/final_summary.json", "w") as f:
            json.dump(final_summary, f, indent=2)

        # Print final security report
        if HAS_SECURE_FED and secure_fed_learning:
            print("\n🔒 Final Security & Privacy Report:")
            print(f"  Total Aggregation Rounds: {secure_fed_learning.aggregation_round}")
            if args.use_dp:
                print(f"  Total Privacy Budget Used: {metrics_collector.fed_metrics['privacy_budget_used']:.2f}")
            if metrics_collector.fed_metrics['aggregation_times']:
                print(f"  Average Aggregation Time: {np.mean(metrics_collector.fed_metrics['aggregation_times']):.2f}s")

        print("\nFinal models and metrics saved.")
        print("To generate comprehensive metrics visualization, run:")
        print("  python visualize_metrics.py")

    return jsonify({"status": "OK", "episode": EPISODE_COUNTER})


@app.route("/select_action", methods=["POST"])
def select_action():
    """全局代理选择动作"""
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

    # 更新训练步数（用于FedNova）
    agent_training_steps[broker_id] = agent_training_steps.get(broker_id, 0) + 1

    local_agents[broker_id].store_transition(
        data['state'], data['action'], data['reward'],
        data['nextState'], data['done'], data['log_prob'], data['value']
    )
    return "OK"


@app.route("/log_episode_metrics", methods=["POST"])
def log_episode_metrics():
    """记录episode指标"""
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

    with open("episode_metrics_log.jsonl", "a") as f:
        f.write(json.dumps(data) + "\n")

    return "OK"


@app.route("/clear_log", methods=["POST"])
def clear_log():
    """清空日志"""
    metrics_collector.clear_metrics()

    with open("episode_metrics_log.jsonl", "w") as f:
        f.truncate(0)

    global EPISODE_COUNTER
    EPISODE_COUNTER = 0

    print("All logs and metrics cleared")
    return "OK"


@app.route("/trigger_train", methods=["POST"])
def trigger_train():
    """手动触发训练（用于测试）"""
    try:
        if len(global_agent.buffer['rewards']) > 0:
            global_agent.learn()
            print("Global agent training triggered")

        for i, agent in enumerate(local_agents):
            if len(agent.buffer['rewards']) > 0:
                agent.learn()
                print(f"Local agent {i} training triggered")

        return "Training triggered", 200
    except Exception as e:
        return f"Training error: {str(e)}", 500


@app.route("/load_model", methods=["POST"])
def load_model():
    """加载模型"""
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


@app.route("/get_metrics", methods=["GET"])
def get_metrics():
    """获取所有指标用于外部分析"""
    return jsonify({
        'episode_metrics': metrics_collector.episode_metrics,
        'training_metrics': metrics_collector.training_metrics,
        'fed_metrics': metrics_collector.fed_metrics,
        'current_episode': EPISODE_COUNTER,
        'config': config
    })


@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "healthy",
        "episode": EPISODE_COUNTER,
        "agents": {
            "global": "loaded" if hasattr(global_agent, 'policy') else "not loaded",
            "local": len(local_agents),
            "central": "loaded" if hasattr(central_model, 'policy') else "not loaded"
        },
        "security": {
            "strategy": args.fed_strategy,
            "dp_enabled": args.use_dp,
            "secure_agg": args.use_secure_agg,
            "homomorphic": args.use_homomorphic,
            "module_available": HAS_SECURE_FED
        }
    })


def background_training():
    while True:
        try:
            if len(global_agent.buffer['rewards']) > 0:
                global_agent.learn()
                global_agent.save(f"{MODEL_DIR}/global_agent")
                print(f"[Background] Global agent trained and saved")

            for i, agent in enumerate(local_agents):
                if len(agent.buffer['rewards']) > 0:
                    agent.learn()
                    agent.save(f"{MODEL_DIR}/local_agent_{i}")
                    print(f"[Background] Local agent {i} trained and saved")

            time.sleep(10)
        except Exception as e:
            print(f"[Background] Training error: {e}")
            time.sleep(30)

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
    print("  - /start_episode (POST)")
    print("  - /end_episode (POST)")
    print("  - /log_episode_metrics (POST)")
    print("  - /get_metrics (GET)")
    print("  - /health (GET)")
    print("  - /trigger_train (POST)")
    print("  - /clear_log (POST)")
    print("\nKey Features:")
    print(f"  ✔ Episode boundary tracking")
    print(f"  ✔ LSTM state management")
    print(f"  ✔ Proper done flag handling")
    if args.clear_buffer_on_episode:
        print(f"  ✔ Buffer clearing on episode start")
    if HAS_SECURE_FED:
        if args.use_dp:
            print(f"  ✔ Differential Privacy (ε={args.dp_epsilon})")
        if args.use_secure_agg:
            print("  ✔ Secure Aggregation")
        if args.use_homomorphic:
            print("  ✔ Homomorphic Encryption")
    print("=" * 70 + "\n")

    app.run(host=args.host, port=args.port, debug=args.debug)