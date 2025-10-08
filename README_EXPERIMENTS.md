# 🎯 Quick Start Guide for Running Experiments

## ⚡ Fastest Way to Get Started

### Step 1: Start Java Server (Terminal 1)
```powershell
.\start_java_server.ps1
```
**Wait for**: `Starting server: /0.0.0.0 25333`

### Step 2: Start Training (Terminal 2)
```powershell
.\start_training.ps1
```

**Or specify experiment:**
```powershell
.\start_training.ps1 -ExperimentId "experiment_2"
```

### Step 3: View Results
```powershell
.\view_results.ps1
```

**Or view specific experiment:**
```powershell
.\view_results.ps1 -ExperimentName "CSV_Train\Exp1_CSVSimple_Ent_0_01"
```

---

## 📁 Project Structure

```
F:\MDCSWP\
├── JavaEnd/                       # Java simulation backend
│   └── src/main/resources/traces/ # Put CSV/SWF workload files here
│
├── PythonEnd/                     # Python RL frontend
│   ├── mnt/utils/
│   │   ├── entrypoint.py         # Main entry point
│   │   ├── train.py              # Training logic
│   │   └── test.py               # Evaluation logic
│   ├── gym_cloudsimplus/         # Custom Gym environment
│   └── logs/                      # Training results saved here
│
├── config.yml                     # Experiment configurations
│
├── start_java_server.ps1         # Quick start Java ✅
├── start_training.ps1            # Quick start Python ✅
├── view_results.ps1              # View results ✅
│
├── EXPERIMENT_GUIDE.md           # Full documentation
└── PythonEnd/RL_GUIDE.md         # RL concepts explained
```

---

## 🎨 Configuring Experiments

Edit `config.yml`:

```yaml
experiment_my_test:
  simulation_name: "MyTest"
  experiment_name: "MyTest"

  # Workload
  cloudlet_trace_file: "traces/my_workload.csv"

  # Training
  algorithm: "PPO"
  timesteps: 50000
  learning_rate: 0.0003

  # Infrastructure
  initial_s_vm_count: 10
  initial_m_vm_count: 5
  initial_l_vm_count: 3
```

Run it:
```powershell
.\start_training.ps1 -ExperimentId "experiment_my_test"
```

---

## 📊 Monitoring Training

### Option 1: Console Output
Watch Terminal 2 for:
```
Episode 10 finished. Reward: -12.908
New best mean reward: -10.523
Saving new best model...
```

### Option 2: TensorBoard
```powershell
cd PythonEnd
.\.venv\Scripts\Activate.ps1
tensorboard --logdir=logs
```
Open: http://localhost:6006

### Option 3: Log Files
```powershell
cd PythonEnd\logs\CSV_Train\Exp1_CSVSimple_Ent_0_01
notepad current_run.log
```

---

## 🎓 Available Experiments (in config.yml)

Currently configured:
- **experiment_1**: CSV workload, PPO, entropy 0.01

To add more, edit `config.yml` and add new sections.

---

## 🆘 Troubleshooting

### Java won't start?
```powershell
cd JavaEnd
mvn clean compile
```

### Python can't connect?
- Make sure Java server is running (Terminal 1)
- Check for: "Starting server: /0.0.0.0 25333"

### Module not found?
```powershell
cd PythonEnd
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Want to use GPU?
In `config.yml`:
```yaml
device: "cuda"  # Instead of "auto"
```

---

## 📚 Full Documentation

- **Comprehensive Guide**: `EXPERIMENT_GUIDE.md`
- **RL Concepts**: `PythonEnd/RL_GUIDE.md`
- **Stable-Baselines3**: https://stable-baselines3.readthedocs.io/

---

## ✅ Pre-flight Checklist

Before running experiments:
- [ ] Java 17+ installed (`java -version`)
- [ ] Maven installed (`mvn -version`)
- [ ] Python 3.10+ installed (`python --version`)
- [ ] Python packages installed (`pip install -r PythonEnd/requirements.txt`)
- [ ] Trace file exists in `JavaEnd/src/main/resources/traces/`
- [ ] Config has unique experiment name

---

**Ready to train!** 🚀

Run:
```powershell
.\start_java_server.ps1    # Terminal 1
.\start_training.ps1       # Terminal 2
```
