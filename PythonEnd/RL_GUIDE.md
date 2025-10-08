# Reinforcement Learning Guide for PythonEnd

A hands-on guide to understanding the Deep Reinforcement Learning (DRL) framework for renewable energy-aware workflow scheduling in cloud datacenters.

---

## 📚 Table of Contents

1. [Overview](#overview)
2. [Project Architecture](#project-architecture)
3. [Core Concepts](#core-concepts)
4. [Code Structure](#code-structure)
5. [How to Get Started](#how-to-get-started)
6. [Deep Dive: Key Components](#deep-dive-key-components)
7. [Training Your First Agent](#training-your-first-agent)
8. [Understanding the Workflow](#understanding-the-workflow)
9. [Troubleshooting](#troubleshooting)

---

## Overview

This project uses **Deep Reinforcement Learning** to optimise how tasks (cloudlets) are assigned to virtual machines (VMs) in a cloud datacenter. The goal is to minimize waiting times, maximize resource utilization, and make decisions that are aware of renewable energy availability.

### What is Reinforcement Learning?

Reinforcement Learning is a type of machine learning where an **agent** learns to make decisions by interacting with an **environment**:

- **Agent**: The decision-maker (your RL algorithm like PPO)
- **Environment**: The simulated datacenter (CloudSim Plus via Java)
- **Action**: Choosing which VM to assign a cloudlet to
- **State/Observation**: Current state of VMs, waiting cloudlets, etc.
- **Reward**: Feedback signal (positive for good decisions, negative for bad ones)

The agent learns a **policy** (strategy) that maps observations to actions to maximize cumulative reward over time.

---

## Project Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                     PythonEnd (RL Side)                     │
├─────────────────────────────────────────────────────────────┤
│  ┌──────────────┐    ┌──────────────┐   ┌───────────────┐   │
│  │   Training   │    │   Testing    │   │  Entrypoint   │   │
│  │   (train.py) │    │   (test.py)  │   │(entrypoint.py)│   │
│  └──────┬───────┘    └──────┬───────┘   └──────┬────────┘   │
│         │                   │                  │            │
│         └───────────────────┴──────────────────┘            │
│                             │                               │
│              ┌──────────────▼───────────────┐               │
│              │  LoadBalancingEnv (Gym Env)  │               │
│              │  (loadbalancing_env.py)      │               │
│              └──────────────┬───────────────┘               │
└─────────────────────────────┼───────────────────────────────┘
                              │ Py4J Gateway
                              │ (Java ↔ Python Bridge)
┌─────────────────────────────▼───────────────────────────────┐
│                    Java Side (Simulation)                   │
├─────────────────────────────────────────────────────────────┤
│  ┌──────────────────────────────────────────────────────┐   │
│  │         CloudSim Plus Simulation Engine              │   │
│  │  - Manages VMs, Hosts, Cloudlets                     │   │
│  │  - Simulates datacenter operations                   │   │
│  │  - Returns observations & rewards via Py4J           │   │
│  └──────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────┘
```

---

## Core Concepts

### 1. **Gymnasium Environment** (`gym_cloudsimplus/envs/loadbalancing_env.py`)

This is the bridge between your RL agent and the datacenter simulation. It implements the standard Gymnasium (formerly OpenAI Gym) interface:

- **`reset()`**: Starts a new episode (new simulation run)
- **`step(action)`**: Executes an action and returns the new state, reward, and whether the episode is done
- **`action_masks()`**: Returns valid actions (which VMs can accept the current cloudlet)

### 2. **Observation Space** (What the agent sees)

The agent observes the datacenter state as a dictionary:

```python
{
    "vm_loads": [0.2, 0.8, 0.5, ...],      # CPU load of each VM (0-1)
    "vm_available_pes": [4, 1, 6, ...],    # Available CPU cores per VM
    "waiting_cloudlets": [12],             # Number of tasks in queue
    "next_cloudlet_pes": [2]               # CPU cores needed by next task
}
```

**Location**: `loadbalancing_env.py:95-101`

### 3. **Action Space** (What the agent can do)

The agent chooses an integer action:
- `0` → Don't assign (action -1 in Java)
- `1` → Assign to VM 0
- `2` → Assign to VM 1
- ... and so on

**Location**: `loadbalancing_env.py:91-92`

### 4. **Reward Function** (How the agent is scored)

The reward is calculated in Java and sent back to Python. It typically includes:
- **Negative reward** for long waiting times
- **Negative reward** for underutilized resources
- **Penalty** for invalid actions (assigning to a VM that can't handle the task)

### 5. **Py4J Gateway** (Java-Python Communication)

Py4J is a library that allows Python to call Java methods directly. The environment connects to a Java gateway server to:
- Send actions
- Receive observations and rewards
- Control the simulation

**Connection setup**: `loadbalancing_env.py:42-66`

---

## Code Structure

```
PythonEnd/
├── gym_cloudsimplus/              # Custom Gymnasium environment
│   ├── __init__.py                # Registers the environment
│   └── envs/
│       ├── __init__.py
│       └── loadbalancing_env.py   # Main environment implementation ⭐
│
├── mnt/                           # Training/testing modules
│   ├── utils/
│   │   ├── entrypoint.py         # Main entry point ⭐
│   │   ├── train.py              # Training script ⭐
│   │   └── test.py               # Evaluation script ⭐
│   │
│   └── callbacks/
│       └── save_on_best_training_reward_callback.py  # Auto-save best model ⭐
│
└── tests/                         # Connection tests
    ├── gateway_test.py
    └── cuda_test.py
```

### ⭐ Key Files Explained

#### 1. **`entrypoint.py`** - The Main Entry Point

**What it does:**
- Loads configuration from `config.yml`
- Sets random seeds for reproducibility
- Decides whether to train or test
- Sets up logging directories

**Key functions:**
- `main()`: Orchestrates the whole process (line 91)
- `set_seed_globally()`: Ensures reproducible results (line 31)
- `setup_logging()`: Configures file and console logging (line 47)

**How to use:**
```bash
# Set environment variables and run
export EXPERIMENT_ID=experiment_1
export CONFIG_FILE=config.yml
python entrypoint.py
```

---

#### 2. **`loadbalancing_env.py`** - The Gymnasium Environment

**What it does:**
- Connects to Java simulation via Py4J
- Translates Python actions to Java method calls
- Converts Java observations to NumPy arrays
- Implements action masking (prevents invalid actions)

**Key methods:**

| Method | Purpose | Line |
|--------|---------|------|
| `__init__()` | Connect to Java gateway, define spaces | 30 |
| `reset()` | Start new episode | 103 |
| `step(action)` | Execute action, get reward | 181 |
| `_get_obs()` | Convert Java observations to Python dict | 133 |
| `action_masks()` | Return valid actions for current state | 285 |
| `close()` | Cleanup and shutdown gateway | 271 |

**Important concept - Action Masking** (line 285):
```python
def action_masks(self) -> list[bool]:
    # Returns [True, False, True, ...] indicating which actions are valid
    # Prevents the agent from choosing impossible actions
    # Example: Can't assign a 4-core task to a VM with only 2 cores
```

---

#### 3. **`train.py`** - The Training Script

**What it does:**
- Creates the environment
- Initializes the RL algorithm (PPO, A2C, DQN, etc.)
- Trains the agent for a specified number of timesteps
- Saves the best model

**Training flow:**
```python
1. Setup device (CPU/GPU)                    → Line 29
2. Create Gym environment                    → Line 38
3. Wrap with Monitor (for logging)           → Line 65
4. Wrap with VecEnv (vectorization)          → Line 89
5. Choose RL algorithm (PPO, MaskablePPO)    → Line 100
6. Set hyperparameters                       → Line 127
7. Create model                              → Line 175
8. Train with model.learn()                  → Line 194
9. Save final model                          → Line 206
```

**Supported Algorithms:**
- **MaskablePPO** (recommended) - PPO with action masking
- **PPO** - Proximal Policy Optimization
- **A2C** - Advantage Actor-Critic
- **DQN** - Deep Q-Network (discrete actions)
- **SAC/TD3** - For continuous actions (not applicable here)

**Key hyperparameters** (line 146-157):
```python
n_steps: 2048        # Steps per update
batch_size: 64       # Minibatch size
learning_rate: 3e-4  # How fast to learn
gamma: 0.99          # Discount factor (future rewards)
```

---

#### 4. **`test.py`** - The Evaluation Script

**What it does:**
- Loads a trained model
- Runs evaluation episodes
- Collects statistics (rewards, episode lengths)
- Saves results to CSV

**Evaluation flow:**
```python
1. Load trained model from checkpoint         → Line 84
2. Reset environment                          → Line 101
3. For each timestep:
   - Get action from model (deterministic)    → Line 114
   - Apply action masking if needed           → Line 112
   - Step environment                         → Line 116
   - Collect rewards and info                 → Line 118
4. Save evaluation results                    → Line 141
```

**Deterministic vs. Stochastic:**
- `deterministic=True`: Agent always picks the best action (used for evaluation)
- `deterministic=False`: Agent explores (adds randomness, used during training)

---

#### 5. **`save_on_best_training_reward_callback.py`** - Auto-Save Callback

**What it does:**
- Monitors training progress
- Saves the model when it achieves a new best reward
- Logs detailed episode information

**How it works:**
```python
1. After each step, save details              → Line 169
2. When episode ends, check reward            → Line 172
3. Compare to best reward so far              → Line 199
4. If better, save model                      → Line 203
5. Clear episode buffer for next episode      → Line 211
```

**Saved files:**
- `best_model.zip` - The best model found
- `best_episode_details_N.csv` - Detailed logs of best episode
- `progress.csv` - Overall training progress

---

## How to Get Started

### Prerequisites

1. **Python packages** (install via pip):
```bash
pip install gymnasium numpy pandas torch stable-baselines3 sb3-contrib py4j
```

2. **Java simulation** must be running and listening on Py4J gateway (typically port 25333)

### Step-by-Step Tutorial

#### 1. **Understand the Configuration**

Create/edit `config.yml`:
```yaml
# Environment settings
env_id: "LoadBalancingScaling-v0"
gateway_host: "0.0.0.0"
gateway_port: 25333

# Simulation parameters
initial_s_vm_count: 5    # Small VMs
initial_m_vm_count: 3    # Medium VMs
initial_l_vm__count: 2   # Large VMs (note: typo in code)
large_vm_pes: 8          # Max CPU cores

# Training settings
mode: "train"            # or "test"
algorithm: "MaskablePPO"
timesteps: 100000
learning_rate: 0.0003
n_steps: 2048
batch_size: 64

# Logging
save_experiment: true
base_log_dir: "logs"
seed: 42                 # For reproducibility
```

#### 2. **Run Your First Training Session**

```bash
# Make sure Java simulation is running first!
cd PythonEnd
python mnt/utils/entrypoint.py
```

You'll see output like:
```
[INFO] Initializing LoadBalancingEnv...
[INFO] Connected to Java Gateway
[INFO] Starting training for 100000 timesteps...
[INFO] New best mean reward: -142.5
[INFO] Saving new best model to logs/.../best_model.zip
```

#### 3. **Monitor Training Progress**

Check the log directory:
```
logs/
└── experiment_1/
    ├── best_model.zip                    # Load this for inference
    ├── best_episode_details_X.csv        # Detailed episode logs
    ├── progress.csv                      # Reward/length over time
    ├── config_used.yml                   # Configuration snapshot
    └── seed_used.txt                     # Random seed used
```

#### 4. **Evaluate Your Trained Model**

Update `config.yml`:
```yaml
mode: "test"
train_model_dir: "experiment_1"  # Directory containing best_model.zip
num_eval_episodes: 10
```

Run:
```bash
python mnt/utils/entrypoint.py
```

Check results:
```
logs/
└── experiment_1_eval/
    ├── evaluation_summary.csv      # Per-episode rewards
    └── evaluation_details.csv      # Step-by-step details
```

---

## Deep Dive: Key Components

### Understanding the Training Loop

```python
# From train.py, simplified

# 1. Create environment
env = gym.make('LoadBalancingScaling-v0', config_params=params)

# 2. Wrap for monitoring
env = Monitor(env, log_dir)

# 3. Vectorize (required by Stable-Baselines3)
env = DummyVecEnv([lambda: env])

# 4. Create agent
model = MaskablePPO("MultiInputPolicy", env, learning_rate=3e-4)

# 5. Train
model.learn(total_timesteps=100000)

# 6. Save
model.save("best_model")
```

### How Action Masking Works

**Problem**: Without masking, the agent might try to assign a 4-core task to a 2-core VM (invalid action).

**Solution**: Action masking tells the agent which actions are valid:

```python
# In loadbalancing_env.py:285

def action_masks(self) -> list[bool]:
    mask = [False] * (num_vms + 1)  # All actions initially invalid

    # Check each VM
    for vm_id in range(num_vms):
        if vm_available_pes[vm_id] >= next_cloudlet_pes:
            mask[vm_id + 1] = True  # Mark this action as valid

    return mask
    # Example return: [False, True, False, True, True]
    #                  ↑      ↑     ↑      ↑     ↑
    #              No assign  VM0   VM1    VM2   VM3
```

The agent can only choose from valid actions, making training faster and more stable.

### Understanding Observations

```python
# Example observation from _get_obs() at step 133

observation = {
    "vm_loads": np.array([0.2, 0.8, 0.5], dtype=np.float32),
    #                     ↑    ↑    ↑
    #                    VM0  VM1  VM2
    #                   20%  80%  50% CPU usage

    "vm_available_pes": np.array([6, 2, 4], dtype=np.int32),
    #                            6   2   4 cores available

    "waiting_cloudlets": np.array([12], dtype=np.float32),
    #                             12 tasks waiting in queue

    "next_cloudlet_pes": np.array([3], dtype=np.float32)
    #                             Next task needs 3 cores
}
```

The agent uses this information to decide: "VM0 has low load and 6 cores available, so let's assign the 3-core task there!"

---

## Training Your First Agent

### Complete Example Workflow

**Step 1: Start Java Simulation**
```bash
# In your Java project directory
mvn compile exec:java -Dexec.mainClass="test.TestGreenDatacenter"
```

**Step 2: Configure Python**

Create `config.yml`:
```yaml
mode: "train"
env_id: "LoadBalancingScaling-v0"
algorithm: "MaskablePPO"
timesteps: 50000
learning_rate: 0.0003
save_experiment: true
base_log_dir: "logs"
experiment_name: "my_first_training"
seed: 42
```

**Step 3: Train**
```bash
cd PythonEnd
python mnt/utils/entrypoint.py
```

**Step 4: Monitor Progress**

Open `logs/my_first_training/progress.csv`:
```csv
r,l,t
-523.4,45,1024
-412.8,43,2048
-298.5,41,3072
...
```
- `r`: Episode reward (higher is better)
- `l`: Episode length (number of steps)
- `t`: Total timesteps

**Step 5: Evaluate**

Update config:
```yaml
mode: "test"
train_model_dir: "my_first_training"
num_eval_episodes: 5
```

Run:
```bash
python mnt/utils/entrypoint.py
```

**Step 6: Analyze Results**

Check `evaluation_summary.csv`:
```csv
episode,reward,length
1,-189.2,38
2,-201.5,42
3,-175.8,36
...
```

Lower (less negative) rewards = better performance!

---

## Understanding the Workflow

### What Happens During Training?

```
┌─────────────────────────────────────────────────────────┐
│ Episode 1 (one simulation run)                          │
├─────────────────────────────────────────────────────────┤
│                                                          │
│  1. env.reset()                                          │
│     ↓                                                    │
│     Java: Create new simulation, return initial state   │
│     ↓                                                    │
│     Python: Receive observation                         │
│                                                          │
│  2. For each timestep:                                   │
│     ┌─────────────────────────────────────────┐         │
│     │ Agent sees observation                  │         │
│     │  ↓                                       │         │
│     │ Get action masks (valid actions)        │         │
│     │  ↓                                       │         │
│     │ Agent picks action (which VM to use)    │         │
│     │  ↓                                       │         │
│     │ env.step(action)                        │         │
│     │  ↓                                       │         │
│     │ Java: Assign cloudlet, advance sim      │         │
│     │  ↓                                       │         │
│     │ Java: Calculate reward                  │         │
│     │  ↓                                       │         │
│     │ Python: Receive (obs, reward, done)     │         │
│     │  ↓                                       │         │
│     │ Store experience in buffer              │         │
│     └─────────────────────────────────────────┘         │
│                                                          │
│  3. Episode ends when:                                   │
│     - All cloudlets processed (terminated=True)         │
│     - Or max steps reached (truncated=True)             │
│                                                          │
│  4. Update policy:                                       │
│     - Use collected experiences                         │
│     - Adjust neural network weights                     │
│     - Improve future decision-making                    │
│                                                          │
└─────────────────────────────────────────────────────────┘
```

### The Neural Network

The agent's "brain" is a neural network that learns to map observations to actions:

```
Input Layer                Hidden Layers           Output Layer
(Observation)              (learned features)      (Action probabilities)

[VM loads]     ─┐
[Available PEs] ─┼─→ [128 neurons] → [128 neurons] → [Prob(VM0)] → 0.1
[Queue size]   ─┤                                   → [Prob(VM1)] → 0.7
[Next task PEs]─┘                                   → [Prob(VM2)] → 0.2
                                                     ↑
                                                  Pick VM1!
```

During training, the network adjusts its weights to maximize expected reward.

---

## Troubleshooting

### Common Issues

#### 1. **"Could not connect to Gateway"**

**Problem**: Python can't reach Java simulation

**Solutions:**
- Ensure Java simulation is running first
- Check gateway port matches (default: 25333)
- Verify firewall isn't blocking connection
- Check `gateway_host` in config (use `"127.0.0.1"` for localhost)

**Debug:**
```python
# In loadbalancing_env.py:55
# Connection test is printed to Java console
self.gateway.jvm.System.out.println("Python Env connected!")
```

#### 2. **"ValueError: Config 'num_vms' must be positive"**

**Problem**: VM count calculation failed

**Check config:**
```yaml
initial_s_vm_count: 5
initial_m_vm_count: 3
initial_l_vm__count: 2  # Note: There's a typo (double underscore) in the code!
```

**Location**: `loadbalancing_env.py:85`

#### 3. **Observation shape mismatch**

**Problem**: Java returns wrong-sized arrays

**Debug:**
```python
# Add logging in _get_obs() at line 162
logger.debug(f"Processed Observation: {obs_dict}")
```

Check that VM count matches between Java and Python.

#### 4. **Training is too slow**

**Solutions:**
- Use GPU if available: Set `device: "cuda"` in config
- Reduce `n_steps`: Try 1024 instead of 2048
- Use simpler algorithm: Try A2C instead of PPO
- Reduce network size: Add to config:
  ```yaml
  policy_kwargs:
    net_arch: [64, 64]  # Smaller network
  ```

#### 5. **Rewards not improving**

**Possible causes:**
- Learning rate too high/low: Try `1e-4` to `1e-3`
- Reward function issues (check Java side)
- Not enough training: Increase `timesteps`
- Action masking not working properly

**Debug steps:**
1. Check `best_episode_details_N.csv` for reward breakdown
2. Verify valid actions using action_masks()
3. Monitor `progress.csv` - should show upward trend

---

## Next Steps

### 1. **Experiment with Hyperparameters**

Try different values in `config.yml`:
```yaml
learning_rate: [1e-5, 3e-4, 1e-3]
n_steps: [512, 1024, 2048, 4096]
batch_size: [32, 64, 128]
gamma: [0.95, 0.99, 0.999]
```

### 2. **Visualize Training**

Install TensorBoard:
```bash
pip install tensorboard
tensorboard --logdir=logs
```

Open browser to `http://localhost:6006`

### 3. **Modify the Reward Function**

Edit the Java side to include:
- Energy efficiency metrics
- Renewable energy usage
- SLA violations
- Carbon footprint

### 4. **Try Different Algorithms**

Compare performance:
```yaml
algorithm: "PPO"         # Standard, stable
algorithm: "A2C"         # Faster, less stable
algorithm: "MaskablePPO" # Best for discrete + masking
```

### 5. **Add Custom Observations**

Extend observation space in `loadbalancing_env.py`:
```python
self.observation_space = spaces.Dict({
    # ... existing observations ...
    "renewable_energy_available": spaces.Box(0, 1, shape=(1,)),
    "carbon_intensity": spaces.Box(0, np.inf, shape=(1,))
})
```

---

## Key Takeaways

1. **Reinforcement Learning** learns through trial and error
2. **Gymnasium** provides the interface between agent and environment
3. **Py4J** connects Python RL to Java simulation
4. **Action masking** prevents invalid decisions
5. **Training** requires many episodes to converge
6. **Evaluation** should use deterministic actions
7. **Hyperparameters** significantly affect performance

---

## Additional Resources

- **Stable-Baselines3 Docs**: https://stable-baselines3.readthedocs.io/
- **Gymnasium Docs**: https://gymnasium.farama.org/
- **PPO Paper**: https://arxiv.org/abs/1707.06347
- **RL Book (Sutton & Barto)**: http://incompleteideas.net/book/

---

## Quick Reference

### File Locations
- Environment: `gym_cloudsimplus/envs/loadbalancing_env.py`
- Training: `mnt/utils/train.py`
- Testing: `mnt/utils/test.py`
- Entry: `mnt/utils/entrypoint.py`
- Callback: `mnt/callbacks/save_on_best_training_reward_callback.py`

### Important Line Numbers
- Observation space definition: `loadbalancing_env.py:95`
- Action space definition: `loadbalancing_env.py:91`
- Action masking logic: `loadbalancing_env.py:285`
- Py4J connection: `loadbalancing_env.py:51`
- Training loop: `train.py:194`
- Model saving: `train.py:206`
- Evaluation loop: `test.py:100`

### Common Commands
```bash
# Train
python mnt/utils/entrypoint.py  # Reads config.yml

# Evaluate
# (Set mode: "test" in config first)
python mnt/utils/entrypoint.py

# View logs
cat logs/experiment_1/progress.csv
```

---

**Happy Learning! 🚀**

*Remember: RL is all about trial and error. Don't get discouraged if your first agent doesn't perform well—it's all part of the learning process (for both you and the agent)!*
