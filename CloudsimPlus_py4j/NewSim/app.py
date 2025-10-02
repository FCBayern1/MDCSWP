import json
import os
import numpy as np
import argparse
from datetime import datetime
from flask import Flask, request, jsonify
from Agent import Agent
import threading
import time
import torch

def parse_args():
    parser = argparse.ArgumentParser(description='Single Global RL Green Energy Scheduling Server')
    parser.add_argument('--port', type=int, default=5001, help='Flask server port (default: 5001)')
    parser.add_argument('--dc-num', type=int, default=10, help='Number of data centers (default: 10)')
    parser.add_argument('--hosts', type=int, default=25, help='Number of hosts per data center (default: 4)')
    parser.add_argument('--episodes', type=int, default=10, help='Number of episodes to run (default: 20)')


    parser.add_argument('--lr', type=float, default=1e-4, help='Learning rate (default: 1e-4)')
    parser.add_argument('--global-lr', type=float, default=None,
                        help='Agent learning rate (default: same as --lr)')
    parser.add_argument('--gamma', type=float, default=0.99, help='Discount factor (default: 0.99)')
    parser.add_argument('--clip-eps', type=float, default=0.1, help='PPO clip epsilon (default: 0.1)')
    parser.add_argument('--update-epochs', type=int, default=10, help='PPO update epochs (default: 10)')
    parser.add_argument('--gae-lambda', type=float, default=0.95, help='GAE lambda (default: 0.95)')
    parser.add_argument('--value-coef', type=float, default=0.1, help='Value loss coefficient (default: 0.5)')
    parser.add_argument('--entropy-coef', type=float, default=0.01, help='Entropy coefficient (default: 0.01)')
    parser.add_argument('--max-grad-norm', type=float, default=0.5, help='Max gradient norm (default: 0.5)')

    parser.add_argument('--train-threshold', type=int, default=256,
                        help='Agent training threshold (default: 256)')

    parser.add_argument('--load-models', action='store_true', help='Load existing models on startup')
    parser.add_argument('--model-dir', type=str, default='model_ppo', help='Model directory (default: model_ppo)')
    parser.add_argument('--metrics-dir', type=str, default='metrics', help='Metrics directory (default: metrics)')

    parser.add_argument('--carbon-factor', type=float, default=0.5,
                        help='Carbon emission factor kg CO2/kWh (default: 0.5)')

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

STATE_DIM = DC_NUM * 5 + 5
ACTION_DIM = DC_NUM

LR = args.lr

app = Flask(__name__)

class MetricsCollector:
    def __init__(self, carbon_factor=0.5):
        self.episode_metrics = []
        self.training_metrics = {
            'policy_loss': [],
            'value_loss': [],
            'entropy': []
        }
        self.carbon_emission_factor = carbon_factor

    def add_episode_metric(self, metric_dict):
        """Add episode metrics with timestamp"""
        if 'timestamp' not in metric_dict:
            metric_dict['timestamp'] = datetime.now().isoformat()
        
        self.episode_metrics.append(metric_dict)
        self.save_metrics()

    def add_training_metric(self, policy_loss, value_loss, entropy):
        """Add training metrics"""
        self.training_metrics['policy_loss'].append(policy_loss)
        self.training_metrics['value_loss'].append(value_loss)
        self.training_metrics['entropy'].append(entropy)
        self.save_metrics()

    def save_metrics(self):
        """Save metrics to JSON files"""
        with open(f"{METRICS_DIR}/episode_metrics.json", "w") as f:
            json.dump(self.episode_metrics, f, indent=2)
        with open(f"{METRICS_DIR}/training_metrics.json", "w") as f:
            json.dump(self.training_metrics, f, indent=2)

    def clear_metrics(self):
        """Clear all metrics"""
        self.episode_metrics = []
        self.training_metrics = {
            'policy_loss': [],
            'value_loss': [],
            'entropy': []
            }
        self.save_metrics()

    def get_agent_summary(self):
        """Get summary statistics"""
        if self.training_metrics['policy_loss']:
            return {
                'total_updates': len(self.training_metrics['policy_loss']),
                'latest_policy_loss': self.training_metrics['policy_loss'][-1] if self.training_metrics['policy_loss'] else 0,
                'latest_value_loss': self.training_metrics['value_loss'][-1] if self.training_metrics['value_loss'] else 0,
                'latest_entropy': self.training_metrics['entropy'][-1] if self.training_metrics['entropy'] else 0,
                'avg_policy_loss': np.mean(self.training_metrics['policy_loss'][-100:]) if self.training_metrics['policy_loss'] else 0,
                'avg_value_loss': np.mean(self.training_metrics['value_loss'][-100:]) if self.training_metrics['value_loss'] else 0,
                'avg_entropy': np.mean(self.training_metrics['entropy'][-100:]) if self.training_metrics['entropy'] else 0,
            }
        else:
            return {
                'total_updates': 0,
                'latest_policy_loss': 0,
                'latest_value_loss': 0,
                'latest_entropy': 0,
                'avg_policy_loss': 0,
                'avg_value_loss': 0,
                'avg_entropy': 0,
            }


# Create directories and initialize metrics collector
os.makedirs(METRICS_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

metrics_collector = MetricsCollector(carbon_factor=args.carbon_factor)

if args.clear_logs:
    metrics_collector.clear_metrics()
    legacy_log_file = "episode_metrics_log.jsonl"
    if os.path.exists(legacy_log_file):
        os.remove(legacy_log_file)
    print("Logs cleared")

print("\n" + "=" * 70)
print("Single Global RL GREEN ENERGY SCHEDULING SERVER")
print("=" * 70)
print(f"Configuration:")
print(f"  Data Centers: {DC_NUM}")
print(f"  Hosts per DC: {HOSTS}")
print(f"  Episodes: {EPISODE_LIMIT}")
print(f"  State Dimension: {STATE_DIM}")
print(f"  Action Dimension: {ACTION_DIM}")
print(f"\nPPO Parameters:")
print(f"  Learning Rate: {LR}")
print(f"  Gamma: {args.gamma}")
print(f"  Clip Epsilon: {args.clip_eps}")
print(f"  Update Epochs: {args.update_epochs}")
print(f"  GAE Lambda: {args.gae_lambda}")
print(f"  Value Coefficient: {args.value_coef}")
print(f"  Entropy Coefficient: {args.entropy_coef}")
print(f"  Max Gradient Norm: {args.max_grad_norm}")
print(f"\nTraining Configuration:")
print(f"  Train Threshold: {args.train_threshold}")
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

# Initialize PPO agent
print("Initialising PPO Agent...")
agent = Agent(
    name="agent",
    state_dim=STATE_DIM,
    action_dim=ACTION_DIM,
    lr=LR,
    gamma=args.gamma,
    clip_eps=args.clip_eps,
    update_epochs=args.update_epochs,
    gae_lambda=args.gae_lambda,
    value_coef=args.value_coef,
    entropy_coef=args.entropy_coef,
    train_threshold=args.train_threshold,
    max_grad_norm=args.max_grad_norm,
    device=DEVICE
)

# Load existing model if requested
if args.load_models:
    try:
        agent.load(f"{MODEL_DIR}/agent")
        print("Loaded agent model")
    except Exception as e:
        print(f"Failed to load models: {e}")

# Save the experiment configuration
config = {
    'dc_num': DC_NUM,
    'hosts': HOSTS,
    'episodes': EPISODE_LIMIT,
    'state_dim': STATE_DIM,
    'action_dim': ACTION_DIM,
    'ppo_params': {
        'lr': LR,
        'gamma': args.gamma,
        'clip_eps': args.clip_eps,
        'update_epochs': args.update_epochs,
        'gae_lambda': args.gae_lambda,
        'value_coef': args.value_coef,
        'entropy_coef': args.entropy_coef,
        'max_grad_norm': args.max_grad_norm,
        'train_threshold': args.train_threshold
    },
    'carbon_factor': args.carbon_factor,
    'timestamp': datetime.now().isoformat()
}

with open(f"{METRICS_DIR}/experiment_config.json", "w") as f:
    json.dump(config, f, indent=2)


# === Flask routing ===

@app.route("/select_action", methods=["POST"])
def select_action():
    """Agent selects action"""
    state = request.get_json()
    if len(state) != STATE_DIM:
        print(f"WARNING: Expected state dim {STATE_DIM}, got {len(state)}")
    action, log_prob, value = agent.select_action(state)
    return jsonify({
        "action": action,
        "log_prob": log_prob,
        "value": value
    })


@app.route("/store_experience", methods=["POST"])
def store_experience():
    """Store agent experience"""
    data = request.get_json()
    agent.store_transition(
        data['state'], data['action'], data['reward'],
        data['nextState'], data['done'], data['log_prob'], data['value']
    )
    return "OK"


@app.route("/start_episode", methods=["POST"])
def start_episode():
    """Start a new episode"""
    global EPISODE_COUNTER
    print(f"\n{'=' * 70}")
    print(f"Episode {EPISODE_COUNTER + 1} started.")
    print(f"{'=' * 70}")

    # Reset LSTM hidden state for agent
    agent.reset_hidden()

    # Clear buffers to avoid mixing data from different episodes (if enabled)
    if args.clear_buffer_on_episode:
        print("Clearing agent buffers for new episode...")
        agent.reset_buffer()
    else:
        print("Buffer clearing disabled - keeping existing data")

    return "OK"


@app.route("/end_episode", methods=["POST"])
def end_episode():
    """End episode and perform training"""
    global EPISODE_COUNTER
    EPISODE_COUNTER += 1
    print(f"\n{'=' * 70}")
    print(f"Episode {EPISODE_COUNTER} ended.")
    print(f"{'=' * 70}")

    # Force training on any remaining buffer data before episode ends
    print("\n=== Forcing final training for episode ===")
    if len(agent.buffer['rewards']) > 0:
        print(f"Agent: Training with {len(agent.buffer['rewards'])} remaining transitions")
        try:
            agent.learn()
            agent.save(f"{MODEL_DIR}/agent")
        except Exception as e:
            print(f"Error in agent final training: {e}")

    print("\n=== Training Metrics Collection ===")

    # Agent training metrics
    agent_losses = agent.get_recent_losses(window=100)
    if agent_losses['num_updates'] > 0:
        metrics_collector.add_training_metric(
            agent_losses['policy_loss'],
            agent_losses['value_loss'],
            agent_losses['entropy']
        )
        print(f"Agent - Updates: {agent_losses['num_updates']}, "
              f"Policy: {agent_losses['policy_loss']:.4f}, "
              f"Value: {agent_losses['value_loss']:.4f}, "
              f"Entropy: {agent_losses['entropy']:.4f}")
    else:
        print("Agent - No updates yet")

    if EPISODE_COUNTER % 5 == 0:
        print("\n" + "=" * 70)
        print("TRAINING SUMMARY (Episode {})".format(EPISODE_COUNTER))
        print("=" * 70)
        summary = metrics_collector.get_agent_summary()

        print(f"{'Updates':<10} {'Avg Policy':<12} {'Avg Value':<12} {'Avg Entropy':<12}")
        print("-" * 50)
        print(f"{summary['total_updates']:<10} "
              f"{summary['avg_policy_loss']:<12.4f} "
              f"{summary['avg_value_loss']:<12.4f} "
              f"{summary['avg_entropy']:<12.4f}")
        print("=" * 70 + "\n")

    # Check if all episodes are completed
    if EPISODE_COUNTER >= EPISODE_LIMIT:
        agent.save(f"{MODEL_DIR}/agent")

        print("\n" + "=" * 70)
        print("All episodes finished!")
        print("Generating visualizations...")
        print("=" * 70)

        # Save final statistics
        final_summary = metrics_collector.get_agent_summary()
        with open(f"{METRICS_DIR}/final_summary.json", "w") as f:
            json.dump(final_summary, f, indent=2)

        print("\nFinal models and metrics saved.")
        print("To generate comprehensive metrics visualization, run:")
        print("  python visualize_metrics.py")

    return "OK"


@app.route("/load_model", methods=["POST"])
def load_model():
    """Load the agent model"""
    try:
        data = request.get_json()
        agent_id = data.get("agent_id", "agent")

        if agent_id == "agent":
            agent.load(f"{MODEL_DIR}/agent")
            return jsonify({"status": "Agent loaded successfully"}), 200
        else:
            return jsonify({"error": "Invalid agent_id"}), 400

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/log_episode_metrics", methods=["POST"])
def log_episode_metrics():
    """Handle episode metrics from Java side"""
    data = request.get_json()

    # Detect data format and handle accordingly
    if 'energy_metrics' in data:
        # New format: nested JSON structure
        episode = data['episode']

        # Extract energy metrics
        energy = data['energy_metrics']
        green_used = energy['green_energy_used']
        total_used = energy['total_energy_used']
        green_ratio = energy['green_energy_ratio']
        green_utilization = energy['green_utilization_ratio']

        # Extract performance metrics
        performance = data.get('performance_metrics', {})
        makespan = performance.get('makespan', 0)

        # Extract learning metrics
        learning = data.get('learning_metrics', {})
        total_reward = learning.get('total_reward', 0)

    else:
        # Old format: flat data (backward compatibility)
        episode = data.get('episode', 0)
        green_used = data.get('greenUsed', 0)
        total_used = data.get('totalUsed', 0)
        green_ratio = data.get('greenRatio', 0)
        green_utilization = data.get('ratio', 0)
        total_reward = data.get('totalReward', 0)
        makespan = data.get('makespan', 0)

    # Calculate derived metrics
    brown_used = total_used - green_used

    # Convert energy units and calculate carbon emissions
    # Assume energy unit is Joules, convert to kWh: 1 kWh = 3.6e6 J
    brown_energy_kwh = brown_used / 3.6e6
    carbon_emission = brown_energy_kwh * args.carbon_factor

    # Build unified format metrics dictionary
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

    # Add to metrics collector
    metrics_collector.add_episode_metric(metric)

    # Print formatted summary
    print(f"\n{'=' * 70}")
    print(f"Episode {episode} Summary:")
    print(f"  Total Reward: {total_reward:.3f}")
    print(f"  Green Energy Ratio: {green_ratio:.2f}%")
    print(f"  Green Utilization: {green_utilization:.2f}%")
    print(f"  Carbon Emission: {carbon_emission:.3f} kg CO2")
    print(f"  Makespan: {makespan:.2f}s")

    # Show energy usage details
    print(f"\nEnergy Details:")
    print(f"  Green Energy: {green_used:.2f} J ({green_used / 3.6e6:.4f} kWh)")
    print(f"  Brown Energy: {brown_used:.2f} J ({brown_used / 3.6e6:.4f} kWh)")
    print(f"  Total Energy: {total_used:.2f} J ({total_used / 3.6e6:.4f} kWh)")

    # If there's historical data, show improvement
    if len(metrics_collector.episode_metrics) > 1:
        prev = metrics_collector.episode_metrics[-2]
        reward_diff = total_reward - prev['total_reward']
        ratio_diff = green_ratio - prev['green_ratio']

        print(f"\nImprovement from Last Episode:")
        print(f"  Reward Change: {reward_diff:+.3f}")
        print(f"  Green Ratio Change: {ratio_diff:+.2f}%")

    print(f"{'=' * 70}\n")

    # Save to JSONL file (maintain backward compatibility)
    with open("episode_metrics_log.jsonl", "a") as f:
        f.write(json.dumps(metric) + "\n")

    return "OK"


@app.route("/clear_log", methods=["POST"])
def clear_log():
    """Clear all logs"""
    # Clear all logs
    metrics_collector.clear_metrics()

    # Clear legacy format file
    with open("episode_metrics_log.jsonl", "w") as f:
        f.truncate(0)

    # Reset episode counter
    global EPISODE_COUNTER
    EPISODE_COUNTER = 0

    print("All logs and metrics cleared")
    return "OK"


@app.route("/trigger_train", methods=["POST"])
def trigger_train():
    """Manually trigger training (for testing)"""
    try:
        # Train agent
        if len(agent.buffer['rewards']) > 0:
            agent.learn()
            print("Agent training triggered")

        return "Training triggered", 200
    except Exception as e:
        return f"Training error: {str(e)}", 500


@app.route("/get_metrics", methods=["GET"])
def get_metrics():
    """Get all metrics for external analysis"""
    return jsonify({
        'episode_metrics': metrics_collector.episode_metrics,
        'training_metrics': metrics_collector.training_metrics,
        'current_episode': EPISODE_COUNTER,
        'config': config
    })


@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "healthy",
        "episode": EPISODE_COUNTER,
        "agent": "loaded" if hasattr(agent, 'policy') else "not loaded",
        "config": {
            "dc_num": DC_NUM,
            "hosts": HOSTS,
            "episodes": EPISODE_LIMIT
        }
    })


def background_training():
    """Background training thread"""
    while True:
        try:
            # Agent training
            if len(agent.buffer['rewards']) > 0:
                agent.learn()
                agent.save(f"{MODEL_DIR}/agent")
                print(f"[Background] Agent trained and saved")

            time.sleep(10)  # Check every 10 seconds
        except Exception as e:
            print(f"[Background] Training error: {e}")
            time.sleep(30)  # Wait longer after error


if args.background_training:
    print("Starting background training thread...")
    threading.Thread(target=background_training, daemon=True).start()

if __name__ == "__main__":
    print("\n" + "=" * 70)
    print("RL Server Started")
    print("=" * 70)
    print(f"Listening on http://{args.host}:{args.port}")
    print(f"Metrics will be saved to: ./{METRICS_DIR}/")
    print(f"Models will be saved to: ./{MODEL_DIR}/")
    print("\nEndpoints:")
    print("  - /select_action (POST)")
    print("  - /store_experience (POST)")
    print("  - /log_episode_metrics (POST)")
    print("  - /get_metrics (GET)")
    print("  - /health (GET)")
    print("  - /trigger_train (POST)")
    print("  - /clear_log (POST)")
    print("  - /start_episode (POST)")
    print("  - /end_episode (POST)")
    print("  - /load_model (POST)")
    print("=" * 70 + "\n")

    app.run(host=args.host, port=args.port, debug=args.debug)

