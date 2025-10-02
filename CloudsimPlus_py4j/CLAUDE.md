# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a research project for **Federated Reinforcement Learning in Green Energy-Aware Cloud Computing**. The project uses CloudSim Plus (Java) integrated with Python RL agents via py4j bridge for energy-efficient datacenter scheduling and resource allocation.

## Architecture

### Core Components

1. **NewFedRL/** - Main federated RL implementation with security features
   - `app_cli.py` - CLI server with extensive configuration options
   - `new_ppo_agent.py` - PPO agent implementation with normalization
   - `secure_fed_learning.py` - Secure federated learning with differential privacy
   - `PPOActorCritic.py` - Neural network architecture

2. **Fed_RL/** - Original federated RL implementation
3. **DQN/** - Deep Q-Network baseline implementation
4. **PPO/** - Standalone PPO implementation
5. **NewPPO/** - Enhanced PPO with additional features

### Key Integrations

- **CloudSim Plus (Java)** ↔ **Python RL Agents** via Flask HTTP APIs
- Java simulation sends state vectors to Python Flask servers
- Python agents return action decisions back to Java
- Support for both single-agent and federated multi-agent scenarios

## Development Commands

### Running the Main Application

```bash
# Basic federated RL server (NewFedRL)
python NewFedRL/app_cli.py --port 5001 --episodes 50

# With custom parameters
python NewFedRL/app_cli.py --port 5001 --dc-num 10 --hosts 25 --episodes 100 --lr 1e-4

# Enable secure federated learning with differential privacy
python NewFedRL/app_cli.py --port 5001 --enable-dp --dp-noise-multiplier 1.0 --dp-l2-norm-clip 1.0

# Load existing models and enable background training
python NewFedRL/app_cli.py --load-models --background-training --model-dir model_ppo
```

### Testing and Inference

```bash
# Run inference tests
python NewFedRL/inference_test.py

# Visualize training metrics
python NewFedRL/visualize_metrics.py

# Plot secure federated learning results
python NewFedRL/visualize_secure_fed.py
```

### Alternative Implementations

```bash
# Basic DQN agent
python DQN/app.py

# Simple PPO
python NewPPO/app_cli.py

# Original Fed_RL
python Fed_RL/app_cli.py
```

## Key Configuration Parameters

### Core Settings
- `--port`: Flask server port (default: 5001)
- `--dc-num`: Number of datacenters (default: 10)
- `--hosts`: Hosts per datacenter (default: 25)
- `--episodes`: Training episodes (default: 50)

### RL Hyperparameters
- `--lr`: Learning rate (default: 1e-4)
- `--gamma`: Discount factor (default: 0.99)
- `--clip-eps`: PPO clipping (default: 0.1)
- `--update-epochs`: PPO update epochs (default: 10)

### Federated Learning
- `--agg-frequency`: Aggregation frequency in episodes (default: 1)
- `--global-train-threshold`: Global agent training threshold (default: 1024)
- `--local-train-threshold`: Local agent training threshold (default: 512)

### Security Features (NewFedRL only)
- `--enable-dp`: Enable differential privacy
- `--dp-noise-multiplier`: DP noise multiplier (default: 1.0)
- `--dp-l2-norm-clip`: DP L2 norm clipping (default: 1.0)

## File Structure

### Model Storage
- `model_ppo/` - Standard PPO models
- `model_ppo_fedavg/` - FedAvg models
- `model_ppo_fedavg_dp/` - FedAvg with differential privacy
- `model_ppo_*_secure/` - Secure federated models

### Metrics and Logs
- `metrics/` - Training metrics and plots
- `episode_metrics_log.jsonl` - Episode-by-episode metrics
- Generated PNG plots for training curves and comparisons

## Dependencies

Install requirements:
```bash
pip install -r requirements.txt
```

Core dependencies:
- `torch` - PyTorch for neural networks
- `flask` - HTTP API server
- `numpy` - Numerical computations

## Development Notes

### Agent Communication
- Java CloudSim Plus sends HTTP POST requests to `/get_action` endpoint
- State vector format: [datacenter_features, host_features, cloudlet_features]
- Action: integer index representing chosen broker/host

### Model Architecture
- Actor-Critic PPO networks in `PPOActorCritic.py`
- Support for both discrete and continuous action spaces
- Built-in reward normalization and gradient clipping

### Federated Learning
- Multiple local agents per datacenter
- Periodic model aggregation using FedAvg or FedNova
- Optional differential privacy for enhanced security
- Configurable aggregation frequencies and training thresholds