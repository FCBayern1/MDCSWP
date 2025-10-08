# 🚀 Quick Reference Card

## 🎯 Running Experiments in 3 Steps

### 1️⃣ Start Java Server (Keep Running)
```powershell
.\start_java_server.ps1
```
✅ **Success indicator**: `Starting server: /0.0.0.0 25333`

### 2️⃣ Start Python Training (New Terminal)
```powershell
.\start_training.ps1
```
Or with specific experiment:
```powershell
.\start_training.ps1 -ExperimentId "experiment_2"
```

### 3️⃣ Monitor & View Results
```powershell
.\view_results.ps1
```

---

## 📂 Key Files & Directories

| Path | Description |
|------|-------------|
| `config.yml` | 🎛️ Experiment configurations |
| `JavaEnd/src/main/resources/traces/` | 📊 Workload files (CSV/SWF) |
| `PythonEnd/logs/` | 💾 Training results & models |
| `PythonEnd/RL_GUIDE.md` | 📚 Learn RL concepts |
| `EXPERIMENT_GUIDE.md` | 📖 Full documentation |

---

## ⚙️ Common Configuration Changes

### Change Workload
```yaml
# In config.yml
experiment_X:
  cloudlet_trace_file: "traces/your_file.csv"
  workload_mode: "CSV"  # or "SWF"
```

### Change Algorithm
```yaml
algorithm: "PPO"         # Proximal Policy Optimization
# or
algorithm: "MaskablePPO" # PPO with action masking
# or
algorithm: "A2C"         # Advantage Actor-Critic
```

### Change Training Duration
```yaml
timesteps: 100000   # Short training
timesteps: 500000   # Medium training
timesteps: 2000000  # Long training
```

### Adjust VM Fleet
```yaml
initial_s_vm_count: 20  # Small VMs (2 cores)
initial_m_vm_count: 10  # Medium VMs (4 cores)
initial_l_vm_count: 5   # Large VMs (8 cores)
```

### Tune Learning
```yaml
learning_rate: 0.0003   # Default
learning_rate: 0.0001   # Slower, more stable
learning_rate: 0.001    # Faster, less stable
```

---

## 📊 Monitoring Training

### Console Output
```
Episode 1: Reward = -11.141 ✅ Best!
Episode 10: Reward = -12.908
Episode 50: Reward = -8.523 ✅ New best!
```
**Goal**: Reward increasing (less negative)

### TensorBoard
```powershell
cd PythonEnd
tensorboard --logdir=logs
```
📈 Open: http://localhost:6006

### Log Files
```
PythonEnd/logs/
└── CSV_Train/
    └── Exp1_CSVSimple_Ent_0_01/
        ├── best_model.zip ⭐ Your trained model
        ├── progress.csv 📊 Episode data
        └── current_run.log 📝 Detailed logs
```

---

## 🎨 Creating New Experiments

1. **Add to `config.yml`**:
```yaml
experiment_my_test:
  simulation_name: "MyExperiment"
  experiment_name: "MyExperiment"
  experiment_type_dir: "MyTests"

  # Override any settings
  algorithm: "PPO"
  timesteps: 50000
  cloudlet_trace_file: "traces/my_workload.csv"
```

2. **Run it**:
```powershell
.\start_training.ps1 -ExperimentId "experiment_my_test"
```

---

## 🔍 Troubleshooting Flowchart

```
Problem?
│
├─ Java won't start
│  └─ Solution: cd JavaEnd && mvn clean compile
│
├─ Python can't connect
│  └─ Check: Java server running? (see "Starting server" message)
│
├─ Module not found
│  └─ Solution: cd PythonEnd && pip install -r requirements.txt
│
├─ Trace file not found
│  └─ Solution: Copy to JavaEnd/src/main/resources/traces/
│     Then: cd JavaEnd && mvn compile
│
└─ Training too slow
   └─ Try: device: "cuda" in config.yml (requires GPU)
```

---

## 📈 Understanding Rewards

Your agent learns to maximize total reward:

| Component | Weight | Goal |
|-----------|--------|------|
| Wait Time | -0.75 | Minimize task waiting |
| Throughput | +0.85 | Maximize completions |
| Utilization | -0.25 | Keep VMs busy |
| Cost | -0.35 | Minimize resource usage |
| Queue Length | -0.55 | Clear backlog |
| Invalid Actions | -1.00 | Learn constraints |

**Good training**: Reward goes from -15 → -5 → +2

---

## 🎓 Experiment Ideas

### 🔬 Compare Algorithms
```yaml
experiment_ppo: { algorithm: "PPO" }
experiment_a2c: { algorithm: "A2C" }
experiment_maskable: { algorithm: "MaskablePPO" }
```

### 🎚️ Hyperparameter Sweep
```yaml
experiment_lr_low:  { learning_rate: 0.0001 }
experiment_lr_mid:  { learning_rate: 0.0003 }
experiment_lr_high: { learning_rate: 0.001 }
```

### 📊 Workload Comparison
```yaml
experiment_small: { cloudlet_trace_file: "traces/three_60max_8maxcores.csv" }
experiment_large: { cloudlet_trace_file: "Data/LLNL-Atlas-2006-2.1-cln.swf" }
```

### 🎯 Reward Tuning
```yaml
experiment_wait_focus: { reward_wait_time_coef: 2.0 }
experiment_cost_focus: { reward_cost_coef: 2.0 }
```

---

## 💻 Command Cheat Sheet

| Task | Command |
|------|---------|
| Start Java | `.\start_java_server.ps1` |
| Start training | `.\start_training.ps1` |
| View results | `.\view_results.ps1` |
| Custom experiment | `.\start_training.ps1 -ExperimentId "experiment_X"` |
| TensorBoard | `cd PythonEnd && tensorboard --logdir=logs` |
| Check GPU | `nvidia-smi` |
| Clean rebuild | `cd JavaEnd && mvn clean compile` |
| Reinstall Python | `cd PythonEnd && pip install -r requirements.txt` |

---

## 📞 Getting Help

1. **Check logs**:
   - Java: Look at Terminal 1 output
   - Python: `PythonEnd/logs/.../current_run.log`

2. **Read documentation**:
   - `EXPERIMENT_GUIDE.md` - Full guide
   - `PythonEnd/RL_GUIDE.md` - RL concepts

3. **Common fixes**:
   - 90% of issues: Restart Java server
   - Trace file errors: Check file path & recompile
   - Connection errors: Ensure Java started first

---

## ✅ Quick Validation Test

Run a 30-second test:

```yaml
# Add to config.yml
experiment_quick_test:
  simulation_name: "QuickTest"
  experiment_name: "QuickTest"
  timesteps: 1000  # Very short
  cloudlet_trace_file: "traces/three_60max_8maxcores.csv"
```

```powershell
.\start_training.ps1 -ExperimentId "experiment_quick_test"
```

If this works, your setup is perfect! 🎉

---

## 🎯 Best Practices

1. ✅ **Always run Java first** - Python will wait for it
2. ✅ **Use unique experiment names** - Avoid overwriting results
3. ✅ **Set seeds** - For reproducible experiments
4. ✅ **Start small** - Test with low timesteps first
5. ✅ **Monitor early** - Check first 10 episodes for errors
6. ✅ **Save configs** - Git commit your config.yml changes
7. ✅ **Use TensorBoard** - Visualize training progress

---

## 🚀 Ready to Go!

**Terminal 1:**
```powershell
.\start_java_server.ps1
```

**Terminal 2:**
```powershell
.\start_training.ps1
```

**Monitor:**
```powershell
.\view_results.ps1
```

**That's it!** Your RL agent will learn to schedule datacenter workloads! 🎉

---

*For detailed explanations, see: `EXPERIMENT_GUIDE.md` and `PythonEnd/RL_GUIDE.md`*
