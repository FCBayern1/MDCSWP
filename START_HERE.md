# 🎯 START HERE - Complete Setup Guide

Welcome! This guide will get your RL datacenter scheduling experiments running in minutes.

---

## 📚 Documentation Overview

We've created several guides for different needs:

| Document | Purpose | Read Time |
|----------|---------|-----------|
| **START_HERE.md** ← You are here | First-time setup & overview | 5 min |
| **QUICK_REFERENCE.md** | Command cheat sheet | 2 min |
| **README_EXPERIMENTS.md** | Quick start for experiments | 3 min |
| **EXPERIMENT_GUIDE.md** | Comprehensive experiment guide | 30 min |
| **PythonEnd/RL_GUIDE.md** | Deep dive into RL concepts | 60 min |

**📌 Recommendation**:
1. Read this file first (you're doing it!)
2. Run your first experiment (below)
3. Come back to other docs as needed

---

## ⚡ Your First Experiment (5 Minutes)

### Prerequisites Check

Run these commands to verify your setup:

```powershell
# Check Java
java -version    # Should show version 17+

# Check Maven
mvn -version     # Should show version 3.6+

# Check Python
python --version # Should show version 3.10+
```

All good? ✅ Let's continue!

### Step 1: Install Python Dependencies

```powershell
cd F:\MDCSWP\PythonEnd

# Create virtual environment (if not exists)
python -m venv .venv

# Activate it
.\.venv\Scripts\Activate.ps1

# Install packages
pip install -r requirements.txt
```

**Expected output**: Packages installing for ~2 minutes

### Step 2: Start Java Server

**Open a NEW PowerShell window** (Terminal 1):

```powershell
cd F:\MDCSWP
.\start_java_server.ps1
```

**Wait for this message:**
```
INFO  Starting server: /0.0.0.0 25333
```

✅ **Success!** Java is ready. Keep this terminal open.

### Step 3: Start Training

**Open ANOTHER PowerShell window** (Terminal 2):

```powershell
cd F:\MDCSWP
.\start_training.ps1
```

**What you'll see:**
```
================================================
  Starting RL Training - Experiment: experiment_1
================================================

Activating virtual environment...
Environment: experiment_1
Starting training...

2025-10-07 [INFO] --- DRL Manager Entrypoint Starting ---
2025-10-07 [INFO] Connected to Java Gateway
2025-10-07 [INFO] Starting training for 100000 timesteps...

Episode 1 finished. Reward: -11.141
Episode 2 finished. Reward: -11.641
...
```

🎉 **Congratulations!** Your first RL training is running!

### Step 4: View Results

**After training completes** (or in a 3rd terminal):

```powershell
cd F:\MDCSWP
.\view_results.ps1 -ExperimentName "CSV_Train\Exp1_CSVSimple_Ent_0_01"
```

---

## 🎨 What Just Happened?

Your system just:

1. ✅ **Started a CloudSim Plus datacenter simulation** (Java)
   - 32 physical hosts
   - 35 virtual machines (20 small, 10 medium, 5 large)

2. ✅ **Connected Python RL agent to Java simulation** (Py4J)
   - Real-time bidirectional communication

3. ✅ **Trained a PPO agent** (Deep RL)
   - Learning to schedule cloudlets across VMs
   - Minimizing wait times and maximizing throughput

4. ✅ **Saved results and models**
   - Best model: `logs/.../best_model.zip`
   - Training data: `logs/.../progress.csv`
   - Episode details: `logs/.../best_episode_details_1.csv`

---

## 📁 Understanding Your Project

```
F:\MDCSWP\
│
├── 📘 START_HERE.md              ← You are here
├── 📘 QUICK_REFERENCE.md         ← Command cheat sheet
├── 📘 EXPERIMENT_GUIDE.md        ← Full documentation
├── 📘 README_EXPERIMENTS.md      ← Quick experiment guide
│
├── ⚙️ config.yml                  ← Configure experiments here
│
├── 🚀 start_java_server.ps1      ← Script: Start Java
├── 🚀 start_training.ps1         ← Script: Start training
├── 🚀 view_results.ps1           ← Script: View results
│
├── JavaEnd/                      ← Java simulation backend
│   ├── src/main/java/            ← Java source code
│   └── src/main/resources/
│       └── traces/               ← Put workload files here
│           └── three_60max_8maxcores.csv
│
└── PythonEnd/                    ← Python RL frontend
    ├── 📘 RL_GUIDE.md             ← Learn RL concepts
    ├── gym_cloudsimplus/         ← Custom Gym environment
    ├── mnt/
    │   ├── utils/
    │   │   ├── entrypoint.py     ← Main entry point
    │   │   ├── train.py          ← Training logic
    │   │   ├── test.py           ← Evaluation logic
    │   │   └── config_loader.py
    │   └── callbacks/
    │       └── save_on_best_training_reward_callback.py
    └── logs/                     ← Results saved here
        └── CSV_Train/
            └── Exp1_CSVSimple_Ent_0_01/
                ├── best_model.zip          ⭐ Trained model
                ├── progress.csv            📊 Training data
                ├── current_run.log         📝 Logs
                └── best_episode_details_1.csv
```

---

## 🎓 Next Steps

Now that you've run your first experiment, here's what to do next:

### 🔰 Beginner Track

1. **Understand what's happening**: Read `PythonEnd/RL_GUIDE.md`
2. **Try different parameters**: Edit `config.yml` and rerun
3. **View training progress**: Use TensorBoard (see below)

### 🚀 Intermediate Track

1. **Create custom workloads**: Add CSV files to `JavaEnd/src/main/resources/traces/`
2. **Run multiple experiments**: Use `.\start_training.ps1 -ExperimentId "experiment_2"`
3. **Compare algorithms**: Try PPO vs MaskablePPO vs A2C

### 🎯 Advanced Track

1. **Hyperparameter tuning**: Read `EXPERIMENT_GUIDE.md` → Hyperparameter section
2. **Custom reward functions**: Modify Java code
3. **Real workload traces**: Use SWF format datacenter traces

---

## 📊 Monitoring Training with TensorBoard

TensorBoard provides real-time visualizations:

```powershell
# In a new terminal
cd F:\MDCSWP\PythonEnd
.\.venv\Scripts\Activate.ps1
tensorboard --logdir=logs
```

**Then open**: http://localhost:6006

**What to watch:**
- `rollout/ep_rew_mean` - Should increase over time
- `train/policy_loss` - Should decrease
- `rollout/ep_len_mean` - Episode length

---

## ⚙️ Configuring Your Experiments

The main configuration file is `config.yml`.

### Example: Change Training Duration

```yaml
# In config.yml
experiment_1:
  timesteps: 10000  # Change from 100000 to 10000 for faster testing
```

### Example: Use Different Algorithm

```yaml
experiment_2:
  simulation_name: "Test_MaskablePPO"
  experiment_name: "Test_MaskablePPO"
  algorithm: "MaskablePPO"  # Try MaskablePPO instead of PPO
```

### Example: Adjust VM Fleet

```yaml
experiment_3:
  simulation_name: "LargeFleet"
  experiment_name: "LargeFleet"
  initial_s_vm_count: 50   # More small VMs
  initial_m_vm_count: 20   # More medium VMs
  initial_l_vm_count: 10   # More large VMs
```

**Then run**:
```powershell
.\start_training.ps1 -ExperimentId "experiment_2"
```

---

## 🔍 Understanding Training Output

When training runs, you'll see:

```
Episode 1 finished. Reward: -11.141
New best mean reward: -11.141
Saving new best model to logs/.../best_model.zip
```

**What this means:**
- **Reward**: Higher (less negative) is better
- **Best mean reward**: Best performance so far
- **Model saved**: Your agent's "brain" is saved

**Good progress looks like:**
```
Episode 1:  Reward = -15.2
Episode 10: Reward = -12.3  ← Improving
Episode 50: Reward = -8.7   ← Getting better
Episode 100: Reward = -5.1  ← Much better!
```

---

## 🆘 Common Issues & Solutions

### ❌ "Connection refused"

**Problem**: Python can't connect to Java

**Solution**:
1. Make sure Java server is running (Terminal 1)
2. Look for "Starting server: /0.0.0.0 25333"
3. If not there, restart Java: `.\start_java_server.ps1`

### ❌ "Module not found"

**Problem**: Python packages not installed

**Solution**:
```powershell
cd PythonEnd
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### ❌ "Trace file not found"

**Problem**: Workload file missing

**Solution**:
1. Check file exists: `JavaEnd/src/main/resources/traces/your_file.csv`
2. Recompile: `cd JavaEnd && mvn compile`

### ❌ Training is very slow

**Solution**:
- Use GPU: Set `device: "cuda"` in config.yml (requires NVIDIA GPU)
- Reduce timesteps: Set `timesteps: 10000` for testing
- Use simpler algorithm: Try `algorithm: "A2C"`

### ❌ Rewards not improving

**Solutions**:
1. Train longer: Increase `timesteps: 500000`
2. Adjust learning rate: Try `learning_rate: 0.0001` or `0.001`
3. Use action masking: Try `algorithm: "MaskablePPO"`

---

## 📖 Additional Resources

### Documentation (This Project)
- `QUICK_REFERENCE.md` - Command cheat sheet
- `EXPERIMENT_GUIDE.md` - Comprehensive guide
- `PythonEnd/RL_GUIDE.md` - Learn RL from scratch

### External Resources
- **Stable-Baselines3**: https://stable-baselines3.readthedocs.io/
- **Gymnasium**: https://gymnasium.farama.org/
- **CloudSim Plus**: https://cloudsimplus.org/
- **PPO Paper**: https://arxiv.org/abs/1707.06347

---

## ✅ Verification Checklist

Before considering yourself "set up", verify:

- [ ] Java server starts successfully
- [ ] Python training connects to Java
- [ ] First episode completes without errors
- [ ] Model is saved to logs directory
- [ ] Can view results with `.\view_results.ps1`
- [ ] TensorBoard shows training curves

If all checked ✅, you're ready to run real experiments!

---

## 🎯 Typical Workflow

### For Daily Use:

**Morning:**
1. Start Java server: `.\start_java_server.ps1`
2. Leave it running all day

**Running Experiments:**
1. Edit `config.yml` to add new experiment
2. Run: `.\start_training.ps1 -ExperimentId "experiment_X"`
3. Monitor with TensorBoard
4. View results: `.\view_results.ps1`

**Evening:**
- Stop Java server (Ctrl+C in Terminal 1)
- Review results
- Plan next experiments

---

## 🚀 You're Ready!

You now have:
- ✅ A working RL training system
- ✅ Example experiments that run successfully
- ✅ Scripts to make running experiments easy
- ✅ Documentation for every level of detail
- ✅ Tools to monitor and analyze results

**Next action**: Run your first experiment!

```powershell
# Terminal 1
.\start_java_server.ps1

# Terminal 2
.\start_training.ps1
```

**Questions?**
- Quick answers: `QUICK_REFERENCE.md`
- Detailed explanations: `EXPERIMENT_GUIDE.md`
- RL concepts: `PythonEnd/RL_GUIDE.md`

---

## 🎓 Learning Path

Recommended order:

1. **Day 1**: Run first experiment (this guide)
2. **Day 2**: Read `PythonEnd/RL_GUIDE.md` to understand RL
3. **Day 3**: Experiment with different configs
4. **Week 2**: Read `EXPERIMENT_GUIDE.md` for advanced topics
5. **Ongoing**: Iterate on experiments, tune hyperparameters

---

**Happy experimenting! 🎉**

*Your RL agent is learning to optimize datacenter scheduling!*

---

**Pro Tip**: Bookmark these pages in your browser:
- TensorBoard: http://localhost:6006
- Stable-Baselines3 Docs: https://stable-baselines3.readthedocs.io/

**File Locations to Remember**:
- Config: `F:\MDCSWP\config.yml`
- Results: `F:\MDCSWP\PythonEnd\logs\`
- Workloads: `F:\MDCSWP\JavaEnd\src\main\resources\traces\`
