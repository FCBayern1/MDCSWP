# 🚀 Complete Experiment Guide

A step-by-step guide to run reinforcement learning experiments for renewable energy-aware datacenter scheduling.

---

## 📋 Table of Contents

1. [Quick Start](#quick-start)
2. [Prerequisites](#prerequisites)
3. [Experiment Configuration](#experiment-configuration)
4. [Running Experiments](#running-experiments)
5. [Monitoring Progress](#monitoring-progress)
6. [Understanding Results](#understanding-results)
7. [Advanced Usage](#advanced-usage)
8. [Troubleshooting](#troubleshooting)

---

## Quick Start

### 🎯 30-Second Setup

**Terminal 1 (Java Server):**
```powershell
cd F:\MDCSWP\JavaEnd
mvn compile exec:java "-Dexec.mainClass=com.mdcswp.josh.Main"
```

**Terminal 2 (Python Training):**
```powershell
cd F:\MDCSWP\PythonEnd
.\.venv\Scripts\Activate.ps1
python mnt/utils/entrypoint.py
```

That's it! Your training will start automatically. 🎉

---

## Prerequisites

### ✅ Software Requirements

1. **Java 17+**
   ```powershell
   java -version  # Should show version 17 or higher
   ```

2. **Maven 3.6+**
   ```powershell
   mvn -version
   ```

3. **Python 3.10+**
   ```powershell
   python --version
   ```

4. **CUDA (Optional - for GPU acceleration)**
   ```powershell
   nvidia-smi  # Check if CUDA is available
   ```

### 📦 Installing Python Dependencies

```powershell
cd F:\MDCSWP\PythonEnd

# Create virtual environment if not exists
python -m venv .venv

# Activate it
.\.venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt
```

**Dependencies installed:**
- `gymnasium` - RL environment framework
- `stable-baselines3` - RL algorithms (PPO, A2C, etc.)
- `sb3-contrib` - MaskablePPO
- `torch` - Deep learning
- `numpy`, `pandas` - Data processing
- `py4j` - Java-Python bridge

---

## Experiment Configuration

### 📝 Understanding `config.yml`

The configuration file has two main sections:

#### 1. **Common Settings** (shared by all experiments)

```yaml
common:
  # Infrastructure
  hosts_count: 32                    # Physical servers
  host_pes: 16                       # CPU cores per host
  host_pe_mips: 50000               # Processing power per core

  # VM Configuration
  initial_s_vm_count: 20            # Small VMs (2 cores)
  initial_m_vm_count: 10            # Medium VMs (4 cores)
  initial_l_vm_count: 5             # Large VMs (8 cores)

  # Workload
  workload_mode: "CSV"              # or "SWF"
  cloudlet_trace_file: "traces/three_60max_8maxcores.csv"

  # Training Hyperparameters
  algorithm: "PPO"                  # RL algorithm
  timesteps: 100000                 # Total training steps
  learning_rate: 0.0003
  n_steps: 2048                     # Steps before policy update
  batch_size: 64

  # Reward Weights (tune these!)
  reward_wait_time_coef: 0.75       # Penalize waiting
  reward_throughput_coef: 0.85      # Reward completed tasks
  reward_unutilization_coef: 0.25   # Penalize idle resources
  reward_cost_coef: 0.35            # Penalize high costs
```

#### 2. **Experiment-Specific Settings** (override common)

```yaml
experiment_1:
  simulation_name: "Exp1_CSVSimple_Ent_0_01"
  experiment_name: "Exp1_CSVSimple_Ent_0_01"
  experiment_type_dir: "CSV_Train"
  workload_mode: "CSV"
  cloudlet_trace_file: "traces/three_60max_8maxcores.csv"
  ent_coef: 0.01  # Override entropy coefficient
```

### 🎨 Creating Your Own Experiment

Add a new section to `config.yml`:

```yaml
experiment_2:
  simulation_name: "MyCustomExperiment"
  experiment_name: "MyCustomExperiment"
  experiment_type_dir: "MyExperiments"

  # Override any common settings
  algorithm: "MaskablePPO"
  timesteps: 200000
  learning_rate: 0.0001

  # Use different workload
  workload_mode: "SWF"
  cloudlet_trace_file: "traces/LLNL-Atlas-2006-2.1-cln.swf"

  # Adjust rewards
  reward_wait_time_coef: 1.0
  reward_cost_coef: 0.5
```

---

## Running Experiments

### 🔧 Method 1: Using Environment Variables (Recommended)

**Windows PowerShell:**
```powershell
# Terminal 1: Start Java server
cd F:\MDCSWP\JavaEnd
mvn compile exec:java "-Dexec.mainClass=com.mdcswp.josh.Main"

# Terminal 2: Run specific experiment
cd F:\MDCSWP\PythonEnd
.\.venv\Scripts\Activate.ps1

$env:EXPERIMENT_ID = "experiment_2"
python mnt/utils/entrypoint.py
```

**Linux/Mac:**
```bash
# Terminal 1: Java server
cd JavaEnd
mvn compile exec:java -Dexec.mainClass="com.mdcswp.josh.Main"

# Terminal 2: Python training
cd PythonEnd
source .venv/bin/activate

export EXPERIMENT_ID="experiment_2"
python mnt/utils/entrypoint.py
```

### 🔧 Method 2: Direct Python Execution

```powershell
cd PythonEnd
.\.venv\Scripts\Activate.ps1

# Run specific experiment
python -c "from mnt.utils.train import train; import yaml; config = yaml.safe_load(open('../config.yml'))['experiment_2']; train(config)"
```

### 🔧 Method 3: Batch Script (Run Multiple Experiments)

Create `run_experiments.ps1`:

```powershell
# Start Java server in background (manual start recommended)
# Start-Process -FilePath "mvn" -ArgumentList "compile", "exec:java", "-Dexec.mainClass=com.mdcswp.josh.Main" -WorkingDirectory "F:\MDCSWP\JavaEnd"

# Wait for Java to start
Start-Sleep -Seconds 15

# Activate Python environment
cd F:\MDCSWP\PythonEnd
.\.venv\Scripts\Activate.ps1

# Run experiments sequentially
$experiments = @("experiment_1", "experiment_2", "experiment_3")

foreach ($exp in $experiments) {
    Write-Host "Starting $exp..." -ForegroundColor Green
    $env:EXPERIMENT_ID = $exp
    python mnt/utils/entrypoint.py
    Write-Host "$exp completed!" -ForegroundColor Green
}
```

Run it:
```powershell
.\run_experiments.ps1
```

---

## Monitoring Progress

### 📊 Real-Time Monitoring

#### 1. **Console Output**

Watch for these key indicators:

```
Episode 1 finished. Reward: -11.141
Episode 2 finished. Reward: -11.641
Episode 10 finished. Best mean reward: -11.141 → Last mean reward: -12.908
New best mean reward: -10.523  ← Agent improving!
Saving new best model to logs/.../best_model.zip
```

#### 2. **TensorBoard Visualization**

```powershell
# In a new terminal
cd F:\MDCSWP\PythonEnd
tensorboard --logdir=logs

# Open browser to: http://localhost:6006
```

**What to watch:**
- `rollout/ep_rew_mean` - Average reward per episode (should increase)
- `train/policy_loss` - Policy network loss
- `train/value_loss` - Value network loss
- `train/learning_rate` - Current learning rate

#### 3. **Log Files**

```
logs/
└── CSV_Train/
    └── Exp1_CSVSimple_Ent_0_01/
        ├── current_run.log              # Latest training log
        ├── 2025-10-07_14-07/
        │   └── run.log                  # Timestamped log
        ├── best_model.zip               # Best model weights ⭐
        ├── best_episode_details_1.csv   # Detailed episode data
        ├── progress.csv                 # Episode rewards/lengths
        ├── config_used.yml              # Config snapshot
        └── seed_used.txt                # Random seed
```

#### 4. **Progress CSV Analysis**

```powershell
# Quick check in PowerShell
cd F:\MDCSWP\PythonEnd\logs\CSV_Train\Exp1_CSVSimple_Ent_0_01
Get-Content progress.csv | Select-Object -Last 10
```

Or use Python:
```python
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv('logs/CSV_Train/Exp1_CSVSimple_Ent_0_01/progress.csv')
df['r'].rolling(window=100).mean().plot()
plt.xlabel('Episode')
plt.ylabel('Mean Reward (100-ep rolling)')
plt.title('Training Progress')
plt.show()
```

---

## Understanding Results

### 📈 Interpreting Metrics

#### **Reward Components**

Your total reward is composed of:

```python
total_reward = (
    -0.75 * avg_wait_time +        # Minimize waiting
    +0.85 * throughput +            # Maximize completed tasks
    -0.25 * unutilization +         # Minimize idle resources
    -0.35 * cost +                  # Minimize infrastructure cost
    -0.55 * queue_length +          # Minimize backlog
    -1.00 * invalid_actions         # Penalize mistakes
)
```

**Good training signs:**
- Total reward increasing (less negative)
- `reward_wait_time` decreasing
- `reward_invalid_action` decreasing (agent learning constraints)
- Episode length stable or increasing

#### **Episode Details CSV**

`best_episode_details_1.csv` contains:

| Column | Meaning |
|--------|---------|
| `timestep` | Simulation step number |
| `clock` | Simulation time (seconds) |
| `target_vm_id` | Which VM the agent chose |
| `reward_total` | Total reward this step |
| `reward_wait_time` | Wait time component |
| `reward_unutilization` | Utilization component |
| `assignment_success` | Was assignment valid? |
| `invalid_action_taken` | Did agent make mistake? |

#### **Model Performance**

```powershell
# Check final model
cd logs/CSV_Train/Exp1_CSVSimple_Ent_0_01
ls best_model.zip  # This is your trained agent!
```

---

## Advanced Usage

### 🎯 Hyperparameter Tuning

Create experiments with different hyperparameters:

```yaml
experiment_lr_0001:
  experiment_name: "LR_0001_PPO"
  learning_rate: 0.0001

experiment_lr_001:
  experiment_name: "LR_001_PPO"
  learning_rate: 0.001

experiment_large_batch:
  experiment_name: "Batch_256"
  batch_size: 256
  n_steps: 4096
```

Run them all and compare results in TensorBoard!

### 🧪 Testing Different Algorithms

```yaml
experiment_ppo:
  algorithm: "PPO"
  experiment_name: "PPO_baseline"

experiment_maskable_ppo:
  algorithm: "MaskablePPO"
  experiment_name: "MaskablePPO_test"

experiment_a2c:
  algorithm: "A2C"
  experiment_name: "A2C_test"
  n_steps: 5  # A2C uses smaller n_steps
```

### 📊 Different Workloads

#### Create Custom CSV Workload

`JavaEnd/src/main/resources/traces/my_workload.csv`:
```csv
job_id,arrival_time,mi,allocated_cores
1,0,50000,2
2,5,100000,4
3,10,25000,1
4,15,150000,8
5,20,75000,4
```

Update config:
```yaml
experiment_custom_workload:
  cloudlet_trace_file: "traces/my_workload.csv"
  workload_mode: "CSV"
```

#### Use SWF Workload (Real datacenter traces)

```yaml
experiment_swf:
  workload_mode: "SWF"
  cloudlet_trace_file: "Data/LLNL-Atlas-2006-2.1-cln.swf"
  max_cloudlets_to_create_from_workload_file: 1000  # Limit for testing
```

### 🔬 Ablation Studies

Test reward component importance:

```yaml
experiment_no_wait_penalty:
  experiment_name: "Ablation_NoWait"
  reward_wait_time_coef: 0.0  # Turn off wait time penalty

experiment_no_cost:
  experiment_name: "Ablation_NoCost"
  reward_cost_coef: 0.0  # Ignore cost

experiment_high_throughput:
  experiment_name: "Ablation_HighThroughput"
  reward_throughput_coef: 2.0  # Double throughput reward
```

### 🎮 Evaluation Mode

After training, evaluate your model:

```yaml
experiment_eval:
  mode: "test"  # Switch to test mode
  train_model_dir: "Exp1_CSVSimple_Ent_0_01"  # Point to training logs
  num_eval_episodes: 50
  experiment_name: "Eval_Exp1"
```

Run:
```powershell
$env:EXPERIMENT_ID = "experiment_eval"
python mnt/utils/entrypoint.py
```

Results saved to `logs/experiment_eval/evaluation_summary.csv`

---

## Troubleshooting

### ❌ Common Issues

#### 1. **Java Server Not Starting**

**Problem**: `mvn compile exec:java` fails

**Solutions:**
```powershell
# Check Java version
java -version  # Must be 17+

# Clean and rebuild
cd JavaEnd
mvn clean compile

# Check for port conflicts
netstat -ano | findstr :25333  # Should be empty
```

#### 2. **Python Can't Connect to Java**

**Problem**: `Failed to connect to Gateway after 10 attempts`

**Solutions:**
```powershell
# Check if Java server is running
# Look for: "Starting server: /0.0.0.0 25333"

# Test connection manually
cd PythonEnd
.\.venv\Scripts\python.exe -c "from py4j.java_gateway import JavaGateway; g = JavaGateway(); print('Connected!')"

# Check firewall (Windows)
# Allow Java through firewall for port 25333
```

#### 3. **Module Not Found Errors**

**Problem**: `ModuleNotFoundError: No module named 'gymnasium'`

**Solution:**
```powershell
cd PythonEnd
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Verify installation
python -c "import gymnasium; import torch; import stable_baselines3; print('All packages OK')"
```

#### 4. **Trace File Not Found**

**Problem**: `NoSuchFileException: traces/my_file.csv`

**Solutions:**
```powershell
# Place trace file in correct location
cd JavaEnd/src/main/resources/traces
# Add your CSV file here

# Recompile to include resource
cd JavaEnd
mvn compile
```

#### 5. **Training Too Slow**

**Solutions:**
- Use GPU: `device: "cuda"` in config
- Reduce network size:
  ```yaml
  policy_kwargs:
    net_arch: [64, 64]  # Smaller network
  ```
- Reduce steps: `timesteps: 10000` for quick tests
- Use simpler algorithm: `algorithm: "A2C"`

#### 6. **Out of Memory**

**Solutions:**
```yaml
# Reduce batch size
batch_size: 32
n_steps: 1024

# Limit workload
max_cloudlets_to_create_from_workload_file: 100
```

#### 7. **Rewards Not Improving**

**Diagnostics:**
```powershell
# Check episode details
cd logs/.../
Import-Csv best_episode_details_1.csv | Format-Table -AutoSize

# Look for patterns:
# - High invalid_action_taken? → Action masking issue
# - Constant reward? → Reward function not sensitive
# - Wildly varying? → Learning rate too high
```

**Solutions:**
- Tune reward coefficients
- Try different `learning_rate`: `[1e-5, 3e-4, 1e-3]`
- Increase training time: `timesteps: 500000`
- Check if using `MaskablePPO` for action masking

---

## 📋 Experiment Checklist

Before starting a new experiment:

- [ ] Java server is running and shows "Starting server: /0.0.0.0 25333"
- [ ] Python virtual environment is activated
- [ ] Trace file exists in `JavaEnd/src/main/resources/traces/`
- [ ] Config has unique `experiment_name` for this run
- [ ] Log directory has space (training can generate GBs)
- [ ] `seed` is set for reproducibility
- [ ] TensorBoard ready if using: `tensorboard --logdir=logs`

---

## 🎯 Recommended Experiment Workflow

### Phase 1: Quick Validation (1-2 hours)
```yaml
timesteps: 10000
workload: "traces/three_60max_8maxcores.csv"  # Small, 3 tasks
```
**Goal**: Verify setup works end-to-end

### Phase 2: Hyperparameter Search (1 day)
```yaml
timesteps: 50000
# Try different learning_rates, batch_sizes, reward_coefs
```
**Goal**: Find best hyperparameters

### Phase 3: Full Training (2-3 days)
```yaml
timesteps: 500000
workload: "Data/LLNL-Atlas-2006-2.1-cln.swf"  # Real workload
```
**Goal**: Train production model

### Phase 4: Evaluation (2 hours)
```yaml
mode: "test"
num_eval_episodes: 100
```
**Goal**: Assess generalization

---

## 📚 Additional Resources

- **RL Guide**: See `PythonEnd/RL_GUIDE.md` for deep learning concepts
- **Stable-Baselines3 Docs**: https://stable-baselines3.readthedocs.io/
- **Gymnasium Docs**: https://gymnasium.farama.org/
- **CloudSim Plus**: https://cloudsimplus.org/

---

## 🎓 Example Research Questions

Your experiments can answer:

1. **Algorithm Comparison**: Is PPO or MaskablePPO better for this task?
2. **Reward Engineering**: Which reward components matter most?
3. **Workload Sensitivity**: How does performance vary with different workloads?
4. **Infrastructure Sizing**: Optimal VM fleet composition?
5. **Energy Awareness**: Impact of renewable energy considerations?

---

## 💡 Pro Tips

1. **Always run Java server first** - Python will wait and retry
2. **Use unique experiment names** - Avoid overwriting results
3. **Set seeds for reproducibility** - `seed: 42`
4. **Start small** - Test with `timesteps: 1000` first
5. **Monitor GPU usage** - `nvidia-smi` in separate terminal
6. **Save your configs** - Git commit after each experiment
7. **Use TensorBoard** - Visualize training in real-time
8. **Check logs early** - Catch errors in first few episodes

---

## 🚀 Ready to Go!

You now have everything needed to run sophisticated RL experiments for datacenter scheduling!

**Start your first experiment:**
```powershell
# Terminal 1
cd F:\MDCSWP\JavaEnd
mvn compile exec:java "-Dexec.mainClass=com.mdcswp.josh.Main"

# Terminal 2
cd F:\MDCSWP\PythonEnd
.\.venv\Scripts\Activate.ps1
python mnt/utils/entrypoint.py
```

Good luck with your research! 🎉
