# 🎓 深度强化学习数据中心调度实验设计详解

> 本文档详细讲解整个实验系统的设计，从每一个 Python 脚本开始，帮助你深入理解这个基于深度强化学习的数据中心工作负载调度系统。

---

## 📚 目录

1. [系统整体架构](#系统整体架构)
2. [Python 端代码详解](#python-端代码详解)
   - [入口模块 (entrypoint.py)](#1-入口模块-entrypointpy)
   - [配置加载 (config_loader.py)](#2-配置加载-config_loaderpy)
   - [训练模块 (train.py)](#3-训练模块-trainpy)
   - [测试模块 (test.py)](#4-测试模块-testpy)
   - [Gym 环境 (loadbalancing_env.py)](#5-gym-环境-loadbalancing_envpy)
   - [回调函数 (save_on_best_training_reward_callback.py)](#6-回调函数-save_on_best_training_reward_callbackpy)
3. [数据流详解](#数据流详解)
4. [实验流程](#实验流程)
5. [关键概念](#关键概念)

---

## 系统整体架构

### 🏗️ 三层架构

```
┌─────────────────────────────────────────────────────┐
│                  配置层 (config.yml)                 │
│  - 实验参数                                           │
│  - 超参数设置                                         │
│  - 环境配置                                           │
└─────────────────────────────────────────────────────┘
                          ↓
┌─────────────────────────────────────────────────────┐
│              Python 端 (强化学习层)                   │
│  ┌─────────────────────────────────────────────┐   │
│  │  entrypoint.py (主入口)                      │   │
│  │    ↓                                         │   │
│  │  train.py / test.py (训练/测试逻辑)          │   │
│  │    ↓                                         │   │
│  │  LoadBalancingEnv (Gym 环境)                │   │
│  │    ↓                                         │   │
│  │  Stable-Baselines3 (PPO/A2C 算法)           │   │
│  └─────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────┘
                          ↓ Py4J (网络通信)
┌─────────────────────────────────────────────────────┐
│              Java 端 (模拟层)                        │
│  ┌─────────────────────────────────────────────┐   │
│  │  RLGateway (接口)                            │   │
│  │    ↓                                         │   │
│  │  SimulationCore (模拟核心)                   │   │
│  │    ↓                                         │   │
│  │  CloudSim Plus (数据中心模拟器)              │   │
│  └─────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────┘
```

### 🔄 工作流程

```
用户启动 → entrypoint.py → 加载配置 → 创建环境 → 连接 Java
    ↓
训练循环开始
    ↓
Agent 选择动作 → Python 环境 → Java 模拟器 → 执行动作
    ↓
Java 返回状态 → Python 计算奖励 → Agent 学习 → 更新策略
    ↓
重复 100,000 步
    ↓
保存最佳模型 → 训练完成
```

---

## Python 端代码详解

### 1. 入口模块 (entrypoint.py)

**位置**: `F:\MDCSWP\PythonEnd\mnt\utils\entrypoint.py`

**作用**: 🎯 **整个实验的启动入口，统筹全局**

#### 📖 详细功能

##### 1.1 初始化和配置加载

```python
def main():
    # 第 1 步：读取环境变量
    config_file = os.getenv("CONFIG_FILE", DEFAULT_CONFIG_FILE)
    experiment_id = os.getenv("EXPERIMENT_ID", DEFAULT_EXPERIMENT_ID)

    # 第 2 步：加载配置文件
    params = load_config(config_file=config_file, experiment_id=experiment_id)
```

**作用**:
- 从环境变量或默认值获取配置文件路径
- 调用 `config_loader.py` 加载 YAML 配置
- 支持多实验管理（experiment_1, experiment_2...）

**示例**:
```powershell
# 设置实验 ID
$env:EXPERIMENT_ID = "experiment_1"
# 运行 entrypoint
python mnt/utils/entrypoint.py
```

##### 1.2 随机种子设置

```python
# 第 3 步：设置全局随机种子
seed_value = params.get("seed", "random")
if isinstance(seed_value, str) and seed_value.lower() == "random":
    seed = random.randint(0, 2**32 - 1)
else:
    seed = int(seed_value)

params['seed'] = seed
set_seed_globally(seed)  # 设置 Python, NumPy, PyTorch 的随机种子
```

**作用**:
- 确保实验可重现性
- 支持随机种子或固定种子
- 设置所有随机数生成器（Python/NumPy/PyTorch/CUDA）

**为什么重要**?
- 🔬 科学实验需要可重现性
- 📊 相同种子 = 相同结果
- 🐛 方便调试和比较

##### 1.3 日志系统设置

```python
# 第 4 步：设置日志
if params.get("save_experiment", False):
    log_dir = os.path.join(base_log_dir, exp_type_dir, exp_name)
    setup_logging(log_dir)

    # 保存配置和种子
    shutil.copy(config_file, os.path.join(log_dir, "config_used.yml"))
    with open(os.path.join(log_dir, "seed_used.txt"), 'w') as f:
        f.write(str(seed))
```

**作用**:
- 创建实验目录结构
- 配置文件和控制台双重日志
- 保存配置快照和种子值

**目录结构**:
```
logs/
└── CSV_Train/                    # experiment_type_dir
    └── Exp1_CSVSimple_Ent_0_01/  # experiment_name
        ├── config_used.yml        # 配置快照
        ├── seed_used.txt          # 随机种子
        ├── current_run.log        # 当前运行日志
        └── 2025-10-07_14-10/      # 时间戳子目录
            └── run.log            # 详细日志
```

##### 1.4 模式路由

```python
# 第 5 步：根据模式选择执行路径
mode = params.get("mode", "train")  # train 或 test

# 动态导入对应模块
module = importlib.import_module(f"mnt.utils.{mode}")
func = getattr(module, mode)

# 执行训练或测试
func(params)  # 调用 train.py 的 train() 或 test.py 的 test()
```

**作用**:
- 统一的入口点，支持多种模式
- 动态导入避免硬编码
- 传递完整配置参数

**支持的模式**:
- `train`: 训练新模型
- `test`: 测试已训练模型

---

### 2. 配置加载 (config_loader.py)

**位置**: `F:\MDCSWP\PythonEnd\mnt\utils\config_loader.py`

**作用**: 📄 **解析 YAML 配置文件，合并通用和实验特定参数**

#### 📖 详细功能

##### 2.1 YAML 解析

```python
def load_config(config_file="config.yml", experiment_id="experiment_1"):
    # 第 1 步：读取 YAML 文件
    with open(config_file, "r") as file:
        full_config = yaml.safe_load(file)
```

**作用**:
- 使用 `yaml.safe_load()` 安全解析
- 防止代码注入攻击
- 支持 YAML 所有数据类型

##### 2.2 配置合并策略

```python
# 第 2 步：提取通用和实验配置
common_params = full_config.get("common", {})
experiment_params = full_config.get(experiment_id, {})

# 第 3 步：合并配置（实验配置覆盖通用配置）
merged_params = {**common_params, **experiment_params}
```

**合并规则**:

```yaml
# config.yml
common:
  hosts_count: 32           # 所有实验共享
  algorithm: "PPO"

experiment_1:
  hosts_count: 64           # 覆盖 common
  experiment_name: "Exp1"   # 新增

# 最终 experiment_1 的配置:
# {
#   hosts_count: 64,         ← 来自 experiment_1（覆盖）
#   algorithm: "PPO",        ← 来自 common
#   experiment_name: "Exp1"  ← 来自 experiment_1
# }
```

**设计优点**:
- ✅ 避免重复配置
- ✅ 实验间共享通用参数
- ✅ 灵活覆盖特定参数

##### 2.3 容错处理

```python
except yaml.YAMLError as e:
    logger.error(f"Error parsing YAML file {config_file}: {e}")
    return None
except Exception as e:
    logger.error(f"An unexpected error occurred: {e}")
    return None
```

**作用**:
- 捕获 YAML 语法错误
- 提供友好的错误信息
- 防止程序崩溃

---

### 3. 训练模块 (train.py)

**位置**: `F:\MDCSWP\PythonEnd\mnt\utils\train.py`

**作用**: 🏋️ **实现强化学习训练的核心逻辑**

#### 📖 详细功能

##### 3.1 环境创建

```python
def train(params):
    # 第 1 步：创建 Gym 环境
    env_id = params.get("env_id", "LoadBalancingScaling-v0")
    env = gym.make(env_id, config_params=params)
```

**作用**:
- 使用 Gymnasium 框架创建环境
- 传递配置参数到环境
- 自动注册自定义环境

**环境注册** (在 `gym_cloudsimplus/__init__.py`):
```python
register(
    id='LoadBalancingScaling-v0',
    entry_point='gym_cloudsimplus.envs:LoadBalancingEnv',
    max_episode_steps=1000,
)
```

##### 3.2 Monitor 包装器

```python
# 第 2 步：添加 Monitor 包装器（记录每个 episode）
if params.get("save_experiment", False):
    info_keywords_to_log = (
        "reward_wait_time", "reward_unutilization",
        "reward_queue_penalty", "reward_invalid_action",
        "assignment_success", "invalid_action_taken",
        "actual_vm_count", "current_clock"
    )
    env = Monitor(env, log_dir, info_keywords=info_keywords_to_log)
```

**作用**:
- 自动记录每个 episode 的统计信息
- 保存到 `monitor.csv` 文件
- 提取 info 字典中的特定键

**输出文件**: `logs/.../monitor.csv`
```csv
r,l,t,reward_wait_time,reward_unutilization,reward_queue_penalty,...
-11.14,11,1.82,-0.0,-0.2375,-0.0,...
-12.14,11,2.12,-0.0,-0.2375,-0.0,...
```

##### 3.3 向量化环境

```python
# 第 3 步：向量化环境（提高效率）
env = DummyVecEnv([lambda: env])
```

**作用**:
- Stable-Baselines3 要求向量化环境
- `DummyVecEnv`: 单环境，顺序执行
- `SubprocVecEnv`: 多环境，并行执行（适合 CPU 密集任务）

**为什么需要**?
- 统一接口
- 支持批量采样
- 提高数据效率

##### 3.4 算法选择

```python
# 第 4 步：选择 RL 算法
algorithm_name = params.get("algorithm", "PPO")

if algorithm_name == "PPO":
    ModelClass = sb3.PPO
elif algorithm_name == "MaskablePPO":
    ModelClass = MaskablePPO  # 支持动作掩码
elif algorithm_name == "A2C":
    ModelClass = sb3.A2C
```

**支持的算法**:
- **PPO** (Proximal Policy Optimization): 默认推荐
- **MaskablePPO**: 支持动作掩码的 PPO
- **A2C** (Advantage Actor-Critic): 更快但不稳定
- **DQN, SAC, TD3**: 离线策略算法

##### 3.5 模型实例化

```python
# 第 5 步：创建模型
model = ModelClass(
    policy="MultiInputPolicy",      # 字典观察空间
    env=env,
    learning_rate=params.get("learning_rate", 0.0003),
    n_steps=params.get("n_steps", 2048),
    batch_size=params.get("batch_size", 64),
    n_epochs=params.get("n_epochs", 10),
    gamma=params.get("gamma", 0.99),
    gae_lambda=params.get("gae_lambda", 0.95),
    clip_range=params.get("clip_range", 0.2),
    ent_coef=params.get("ent_coef", 0.01),
    vf_coef=params.get("vf_coef", 0.5),
    max_grad_norm=params.get("max_grad_norm", 0.5),
    verbose=params.get("verbose", 0),
    device=params.get("device", "auto"),
    tensorboard_log=log_dir,
)
```

**关键超参数解释**:

| 参数 | 作用 | 典型值 |
|------|------|--------|
| `learning_rate` | 学习率，控制更新步长 | 0.0003 |
| `n_steps` | 每次更新前收集的步数 | 2048 |
| `batch_size` | 每个训练批次的样本数 | 64 |
| `n_epochs` | 每次更新的训练轮数 | 10 |
| `gamma` | 折扣因子，未来奖励的重要性 | 0.99 |
| `gae_lambda` | GAE 参数，平衡偏差和方差 | 0.95 |
| `clip_range` | PPO 裁剪范围 | 0.2 |
| `ent_coef` | 熵正则化系数，鼓励探索 | 0.01 |
| `vf_coef` | 价值函数损失系数 | 0.5 |

##### 3.6 回调函数设置

```python
# 第 6 步：设置回调函数（保存最佳模型）
callback = SaveOnBestTrainingRewardCallback(
    check_freq=100,                # 每 100 步检查一次
    log_dir=log_dir,
    verbose=1
)
```

**作用**:
- 自动保存最佳模型
- 监控训练进度
- 防止过拟合（Early Stopping）

##### 3.7 训练循环

```python
# 第 7 步：开始训练
timesteps = params.get("timesteps", 100000)
model.learn(
    total_timesteps=timesteps,
    callback=callback,
    log_interval=params.get("log_interval", 1),
    progress_bar=True
)

# 第 8 步：保存最终模型
model.save(os.path.join(log_dir, "final_model"))
```

**训练过程**:
```
开始训练 100,000 timesteps
    ↓
收集 2048 steps 经验
    ↓
训练 10 epochs (batch_size=64)
    ↓
更新策略网络和价值网络
    ↓
检查是否是最佳模型 → 保存
    ↓
重复直到 100,000 steps
```

---

### 4. 测试模块 (test.py)

**位置**: `F:\MDCSWP\PythonEnd\mnt\utils\test.py`

**作用**: 🧪 **评估训练好的模型性能**

#### 📖 详细功能

##### 4.1 模型加载

```python
def test(params):
    # 第 1 步：加载训练好的模型
    model_path = params.get("train_model_dir")
    model_file = os.path.join(model_path, "best_model.zip")

    model = sb3.PPO.load(model_file)
```

**作用**:
- 加载保存的模型权重
- 支持不同算法的模型
- 自动恢复网络结构

##### 4.2 测试运行

```python
# 第 2 步：运行 N 个测试 episodes
num_test_episodes = params.get("test_episodes", 10)

for episode in range(num_test_episodes):
    obs, info = env.reset()
    episode_reward = 0
    done = False

    while not done:
        # 使用确定性策略（不探索）
        action, _states = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        episode_reward += reward
        done = terminated or truncated

    print(f"Episode {episode+1}: Reward = {episode_reward}")
```

**作用**:
- 使用确定性策略（`deterministic=True`）
- 不再探索，只利用学到的策略
- 记录测试性能

**测试 vs 训练**:
| 维度 | 训练 | 测试 |
|------|------|------|
| 策略 | 随机（探索） | 确定性（利用） |
| 目的 | 学习最优策略 | 评估性能 |
| 模型更新 | ✅ 更新权重 | ❌ 不更新 |
| Episode数 | 多（9000+） | 少（10-100） |

---

### 5. Gym 环境 (loadbalancing_env.py)

**位置**: `F:\MDCSWP\PythonEnd\gym_cloudsimplus\envs\loadbalancing_env.py`

**作用**: 🎮 **定义强化学习环境，连接 Python 和 Java**

#### 📖 详细功能

##### 5.1 环境初始化

```python
class LoadBalancingEnv(gym.Env):
    def __init__(self, config_params: dict, render_mode="ansi"):
        # 第 1 步：连接 Java Gateway
        gateway_host = self.config.get("gateway_host", "127.0.0.1")
        gateway_port = self.config.get("gateway_port", 25333)

        self.gateway = JavaGateway(
            gateway_parameters=GatewayParameters(
                auto_convert=True,
                port=gateway_port,
                address=gateway_host
            )
        )
        self.loadbalancer_gateway = self.gateway.entry_point
```

**作用**:
- 建立 Python-Java 通信桥梁
- 使用 Py4J 框架
- 支持自动类型转换

##### 5.2 配置传递

```python
# 第 2 步：将配置传递给 Java
params = self.gateway.jvm.java.util.HashMap()
for key, value in self.config.items():
    params.put(key, value)

self.loadbalancer_gateway.configureSimulation(params)
```

**作用**:
- 转换 Python dict 为 Java HashMap
- 配置 Java 端模拟器参数
- 确保两端参数一致

##### 5.3 定义观察空间

```python
# 第 3 步：定义观察空间（Agent 能看到什么）
self.observation_space = spaces.Dict({
    "vm_loads": spaces.Box(
        low=0.0, high=1.0,
        shape=(self.num_vms,),
        dtype=np.float32
    ),
    "vm_available_pes": spaces.Box(
        low=0, high=self.large_vm_pes,
        shape=(self.num_vms,),
        dtype=np.int32
    ),
    "waiting_cloudlets": spaces.Box(
        low=0, high=np.inf,
        shape=(1,),
        dtype=np.float32
    ),
    "next_cloudlet_pes": spaces.Box(
        low=0, high=np.inf,
        shape=(1,),
        dtype=np.float32
    )
})
```

**观察空间解释**:

| 观察变量 | 维度 | 含义 | 范围 |
|---------|------|------|------|
| `vm_loads` | (35,) | 每个 VM 的 CPU 负载 | [0, 1] |
| `vm_available_pes` | (35,) | 每个 VM 的可用核心数 | [0, 8] |
| `waiting_cloudlets` | (1,) | 等待队列长度 | [0, ∞) |
| `next_cloudlet_pes` | (1,) | 下一个任务需要的核心数 | [0, ∞) |

**为什么使用字典空间**?
- 不同类型的观察（连续/离散）
- 语义清晰，易于理解
- 支持 MultiInputPolicy

##### 5.4 定义动作空间

```python
# 第 4 步：定义动作空间（Agent 能做什么）
self.action_space = spaces.Discrete(self.num_vms + 1)
# 0 映射到 -1 (NoOp)
# 1 映射到 VM 0
# 2 映射到 VM 1
# ...
# 35 映射到 VM 34
```

**动作空间解释**:
- 离散动作：选择一个 VM
- `action = 0`: 不分配任务（NoOp）
- `action = 1-35`: 分配到对应的 VM

##### 5.5 Reset 方法

```python
def reset(self, seed=None, options=None):
    # 第 1 步：重置环境
    super().reset(seed=seed, options=options)

    # 第 2 步：调用 Java 端 reset
    reset_result_java = self.loadbalancer_gateway.reset(seed)

    # 第 3 步：提取初始观察
    observation = self._get_obs(reset_result_java.getObservation())
    info = self._process_info(reset_result_java.getInfo())

    return (observation, info)
```

**作用**:
- 重置 Java 模拟器状态
- 创建新的数据中心环境
- 返回初始观察

**调用流程**:
```
Python: env.reset()
    ↓ Py4J
Java: RLGateway.reset(seed)
    ↓
Java: 创建新的 SimulationCore
Java: 初始化 32 hosts, 35 VMs
Java: 加载工作负载
    ↓
Java: 返回 SimulationResetResult
    ↓ Py4J
Python: 解析观察和 info
Python: 返回 (obs, info)
```

##### 5.6 Step 方法

```python
def step(self, action):
    # 第 1 步：映射动作（0 → -1, 1 → 0, ...）
    target_vm_id = action - 1

    # 第 2 步：调用 Java 执行动作
    step_result_java = self.loadbalancer_gateway.step(target_vm_id)

    # 第 3 步：提取结果
    observation = self._get_obs(step_result_java.getObservation())
    reward = float(step_result_java.getReward())
    terminated = bool(step_result_java.isTerminated())
    truncated = bool(step_result_java.isTruncated())
    info = self._process_info(step_result_java.getInfo())

    return (observation, reward, terminated, truncated, info)
```

**执行流程**:
```
Python: env.step(action=5)  # 分配到 VM 4
    ↓
Python: 映射 action (5 → 4)
    ↓ Py4J
Java: RLGateway.step(target_vm_id=4)
    ↓
Java: 分配 Cloudlet 到 VM 4
Java: 推进模拟时间 1 秒
Java: 计算奖励
    ↓
Java: 返回 SimulationStepResult
    ↓ Py4J
Python: 解析 (obs, reward, done, info)
Python: 返回结果
```

##### 5.7 观察转换

```python
def _get_obs(self, java_obs_state):
    # 从 Java ObservationState 提取数据
    full_vm_loads = self._to_nparray(java_obs_state.getVmLoads())
    vm_loads = full_vm_loads[:self.num_vms]  # 截取前 35 个

    vm_available_pes = self._to_nparray(
        java_obs_state.getVmAvailablePes()
    )

    waiting_cloudlets = np.array([
        java_obs_state.getWaitingCloudlets()
    ], dtype=np.float32)

    next_cloudlet_pes = np.array([
        java_obs_state.getNextCloudletPes()
    ], dtype=np.float32)

    return {
        "vm_loads": vm_loads,
        "vm_available_pes": vm_available_pes,
        "waiting_cloudlets": waiting_cloudlets,
        "next_cloudlet_pes": next_cloudlet_pes,
    }
```

**作用**:
- 将 Java 对象转换为 NumPy 数组
- 确保数据类型正确
- 匹配观察空间定义

---

### 6. 回调函数 (save_on_best_training_reward_callback.py)

**位置**: `F:\MDCSWP\PythonEnd\mnt\callbacks\save_on_best_training_reward_callback.py`

**作用**: 💾 **在训练过程中自动保存最佳模型**

#### 📖 详细功能

```python
class SaveOnBestTrainingRewardCallback(BaseCallback):
    def __init__(self, check_freq: int, log_dir: str, verbose=1):
        super().__init__(verbose)
        self.check_freq = check_freq
        self.log_dir = log_dir
        self.save_path = os.path.join(log_dir, 'best_model')
        self.best_mean_reward = -np.inf

    def _on_step(self) -> bool:
        # 每 check_freq 步检查一次
        if self.n_calls % self.check_freq == 0:
            # 计算最近 100 个 episodes 的平均奖励
            mean_reward = np.mean(self.model.ep_info_buffer)

            # 如果是新的最佳性能，保存模型
            if mean_reward > self.best_mean_reward:
                self.best_mean_reward = mean_reward
                self.model.save(self.save_path)
                print(f"New best mean reward: {mean_reward:.2f}")

                # 保存 episode 详情
                self._save_episode_details()

        return True  # 继续训练
```

**作用**:
- 监控训练性能
- 自动保存最佳模型
- 记录最佳 episode 的详细步骤

**保存的文件**:
```
logs/.../
├── best_model.zip              ← 最佳模型权重
├── best_episode_details_XXXX.csv  ← 最佳 episode 每步的详细信息
```

---

## 数据流详解

### 🔄 完整数据流

```
1. 配置文件 (config.yml)
   ↓ config_loader.py
2. Python 参数字典 (params)
   ↓ entrypoint.py
3. 训练函数 (train.py)
   ↓ gym.make()
4. Gym 环境 (LoadBalancingEnv)
   ↓ Py4J Gateway
5. Java HashMap
   ↓ RLGateway.configureSimulation()
6. Java SimulationSettings
   ↓ SimulationCore
7. CloudSim Plus 模拟器
```

### 📡 Python-Java 通信

#### 初始化通信
```python
# Python
gateway = JavaGateway(port=25333)
java_gateway = gateway.entry_point

params_java = gateway.jvm.java.util.HashMap()
params_java.put("hosts_count", 32)
java_gateway.configureSimulation(params_java)
```

```java
// Java
public class RLGateway {
    public void configureSimulation(Map<String, Object> params) {
        this.settings = new SimulationSettings(params);
        // 提取 hosts_count
        int hostsCount = (Integer) params.get("hosts_count");  // 32
    }
}
```

#### Step 通信
```python
# Python: 执行动作
step_result = java_gateway.step(target_vm_id=4)
reward = step_result.getReward()           # -4.14
obs = step_result.getObservation()
vm_loads = obs.getVmLoads()                # [0.8, 0.6, ...]
```

```java
// Java: 处理动作
public SimulationStepResult step(int targetVmId) {
    // 分配 Cloudlet
    broker.assignCloudletToVm(targetVmId);

    // 推进时间
    simulationCore.runOneTimestep();

    // 计算奖励
    double reward = calculateReward();

    // 获取新状态
    ObservationState newState = getCurrentState();

    return new SimulationStepResult(newState, reward, done);
}
```

### 🎯 观察-动作-奖励循环

```
Episode 开始
    ↓
1. Python: obs, info = env.reset()
   Java: 重置模拟器，创建 32 hosts, 35 VMs
   ← 返回: obs = {vm_loads: [0,0,...], waiting_cloudlets: [3], ...}
    ↓
2. Python: action = model.predict(obs)  # action = 5
   ↓
3. Python: obs, reward, done, info = env.step(action)
   Java: 分配 Cloudlet 到 VM 4
   Java: 模拟运行 1 秒
   Java: Cloudlet 执行中...
   Java: 计算奖励 = -4.14
   ← 返回: obs (新状态), reward = -4.14, done = False
    ↓
4. Python: model.learn(obs, action, reward, next_obs)
   更新策略网络 θ
    ↓
5. 重复步骤 2-4，直到 done = True
    ↓
Episode 结束 (11 steps)
保存统计信息到 monitor.csv
    ↓
开始新 Episode
```

---

## 实验流程

### 🚀 完整实验流程

#### 阶段 1: 准备阶段

```
1. 编写配置文件 (config.yml)
   - 定义实验参数
   - 设置超参数
   - 配置模拟器

2. 启动 Java 服务器
   Terminal 1: cd JavaEnd && mvn compile exec:java

3. 激活 Python 环境
   Terminal 2: cd PythonEnd && .venv\Scripts\Activate.ps1
```

#### 阶段 2: 训练阶段

```
4. 设置实验 ID
   $env:EXPERIMENT_ID = "experiment_1"

5. 运行训练
   python mnt/utils/entrypoint.py

   ↓ 内部流程:

   entrypoint.py:
   - 加载 config.yml
   - 设置随机种子 (4567)
   - 创建日志目录
   - 调用 train.py

   train.py:
   - 创建 Gym 环境
   - 连接 Java Gateway
   - 创建 PPO 模型
   - 开始训练循环 (100,000 steps)

   训练循环:
   for timestep in range(100000):
       observation = env.reset()
       for step in range(11):  # 平均 episode 长度
           action = model.predict(observation)
           obs, reward, done, info = env.step(action)
           model.learn(...)
           if done:
               break

       if is_best_episode():
           save_model("best_model.zip")

   保存最终模型 ("final_model.zip")
```

#### 阶段 3: 结果阶段

```
6. 查看结果
   .\view_results.ps1 -ExperimentName "CSV_Train\Exp1_CSVSimple_Ent_0_01"

   输出:
   - 训练进度 (progress.csv)
   - Episode 记录 (monitor.csv)
   - 最佳模型 (best_model.zip)
   - 日志文件 (current_run.log)

7. 启动 TensorBoard
   tensorboard --logdir=logs
   打开 http://localhost:6006

   可视化:
   - 奖励曲线
   - 损失函数
   - 策略熵
   - Episode 长度
```

#### 阶段 4: 测试阶段（可选）

```
8. 测试训练好的模型
   设置测试模式:
   config.yml:
     mode: "test"
     train_model_dir: "logs/CSV_Train/Exp1_CSVSimple_Ent_0_01"

   运行测试:
   python mnt/utils/entrypoint.py

   输出:
   Episode 1: Reward = -4.14
   Episode 2: Reward = -4.14
   ...
   Average Reward: -4.14
```

---

## 关键概念

### 🧠 强化学习核心概念

#### 1. Agent (智能体)
**是什么**: 学习调度策略的"大脑"

**在本实验中**: PPO 神经网络
- 输入: 数据中心状态（VM 负载、队列长度等）
- 输出: 选择哪个 VM 来执行任务
- 目标: 最大化累积奖励

#### 2. Environment (环境)
**是什么**: Agent 交互的"世界"

**在本实验中**: 数据中心模拟器 (CloudSim Plus)
- 状态: 32 个主机、35 个 VM、工作负载队列
- 动作: 分配任务到特定 VM
- 奖励: 基于等待时间、利用率等的综合奖励

#### 3. State/Observation (状态/观察)
**是什么**: Agent 看到的环境信息

**在本实验中**:
```python
observation = {
    "vm_loads": [0.8, 0.6, 0.9, ...],        # 35 个 VM 的负载
    "vm_available_pes": [2, 4, 8, ...],      # 可用核心数
    "waiting_cloudlets": [5],                # 等待队列长度
    "next_cloudlet_pes": [4]                 # 下一个任务需要的核心数
}
```

#### 4. Action (动作)
**是什么**: Agent 能采取的行为

**在本实验中**:
- 动作空间: Discrete(36)
- `action = 0`: 不分配 (NoOp)
- `action = 1-35`: 分配到 VM 0-34

#### 5. Reward (奖励)
**是什么**: 环境对 Agent 行为的反馈

**在本实验中**:
```
总奖励 = -等待时间惩罚 - 低利用率惩罚 - 队列惩罚 - 违规惩罚

reward = (-0.75 × wait_time) +
         (-0.25 × unutilization) +
         (-0.55 × queue_length) +
         (-1.00 × invalid_action)

例子:
- 好的动作: reward = -4.14 (接近 0，惩罚少)
- 差的动作: reward = -16.71 (惩罚多)
```

#### 6. Policy (策略)
**是什么**: Agent 的决策函数 π(a|s)

**在本实验中**: PPO 神经网络
```
输入: observation (状态)
    ↓
神经网络 (3 层 MLP)
    ↓
输出: 每个动作的概率分布
[0.01, 0.05, 0.8, 0.02, ...]  # VM 2 概率最高 (0.8)
    ↓
采样动作: action = 2
```

#### 7. Episode (回合)
**是什么**: 从初始状态到终止状态的完整交互序列

**在本实验中**:
```
Episode 开始
  Step 1: 分配任务 1 到 VM 0, reward = -4.14
  Step 2: 分配任务 2 到 VM 24, reward = -0.24
  Step 3: 没有任务，NoOp, reward = -0.24
  ...
  Step 11: 所有任务完成
Episode 结束

Episode 长度: 11 steps
Episode 总奖励: -45.54
```

---

### 🎓 PPO 算法详解

**PPO (Proximal Policy Optimization)** 是目前最流行的强化学习算法之一。

#### 核心思想
"小步快跑"：每次更新策略时，不要改变太多，避免破坏已学到的好策略。

#### 数学原理

##### 1. 策略更新目标
```
最大化: L(θ) = E[ min(r(θ)·A, clip(r(θ), 1-ε, 1+ε)·A) ]

其中:
- r(θ) = π_new(a|s) / π_old(a|s)  # 新旧策略的比率
- A = 优势函数 (这个动作比平均好多少)
- ε = clip_range = 0.2  # 裁剪范围
```

##### 2. 裁剪机制
```
如果 r(θ) 太大 (> 1+ε):
  说明新策略给这个动作的概率太高了，裁剪到 1+ε

如果 r(θ) 太小 (< 1-ε):
  说明新策略给这个动作的概率太低了，裁剪到 1-ε

目的: 防止策略更新过大，保持稳定性
```

#### 训练流程

```
1. 收集经验 (n_steps = 2048 steps)
   for step in range(2048):
       action = policy.predict(obs)
       obs, reward, done, info = env.step(action)
       buffer.add(obs, action, reward)

2. 计算优势函数 (GAE)
   A = r + γ·V(s') - V(s)

   例子:
   reward = -4.14
   V(s) = -4.5   # 当前状态的预测价值
   V(s') = -4.0  # 下一个状态的预测价值
   A = -4.14 + 0.99×(-4.0) - (-4.5) = +0.4  ← 这个动作比平均好!

3. 策略更新 (n_epochs = 10)
   for epoch in range(10):
       for batch in buffer.get_batches(batch_size=64):
           # 计算策略损失
           policy_loss = -min(r·A, clip(r)·A)

           # 计算价值损失
           value_loss = (V_pred - V_target)²

           # 总损失
           loss = policy_loss + 0.5·value_loss - 0.01·entropy

           # 反向传播
           loss.backward()
           optimizer.step()

4. 重复步骤 1-3，直到 100,000 steps
```

#### 关键超参数效果

| 参数 | 作用 | 太小 | 太大 |
|------|------|------|------|
| `learning_rate` | 学习速度 | 学习太慢 | 不稳定 |
| `n_steps` | 经验缓冲区大小 | 数据不足 | 内存占用大 |
| `batch_size` | 训练批次大小 | 梯度噪声大 | 泛化能力差 |
| `clip_range` | 策略裁剪范围 | 更新太保守 | 更新太激进 |
| `ent_coef` | 探索系数 | 不探索 | 无法收敛 |

---

### 🏗️ CloudSim Plus 模拟器

**CloudSim Plus** 是一个事件驱动的数据中心模拟框架。

#### 核心组件

##### 1. Datacenter (数据中心)
```java
Datacenter dc = new DatacenterSimple(simulation);
dc.setSchedulingInterval(10);  # 每 10 秒调度一次
```

**包含**:
- 32 个物理主机
- 能源管理
- 网络拓扑

##### 2. Host (物理主机)
```java
Host host = new HostSimple(
    ram = 65536 MB,         # 64 GB RAM
    bw = 50000 Mbps,        # 50 Gbps
    storage = 100000 MB,    # 100 GB
    peList = [PE(50000 MIPS) × 16]  # 16 个核心，每个 50000 MIPS
);
```

**作用**:
- 运行虚拟机
- 管理资源分配
- 监控能耗

##### 3. VM (虚拟机)
```java
// Small VM (S)
Vm vmSmall = new VmSimple(
    mips = 50000,
    pesNumber = 2,      # 2 个核心
    ram = 8192 MB,      # 8 GB
    bw = 1000 Mbps      # 1 Gbps
);

// Medium VM (M): 4 cores, 16 GB
// Large VM (L): 8 cores, 32 GB
```

**在本实验中**:
- 20 个 Small VMs
- 10 个 Medium VMs
- 5 个 Large VMs
- 总共 35 个 VMs

##### 4. Cloudlet (任务)
```java
Cloudlet task = new CloudletSimple(
    length = 10000 MI,      # 任务长度 (百万指令)
    pesNumber = 4,          # 需要 4 个核心
    fileSize = 1024 MB,     # 输入文件大小
    outputSize = 1024 MB    # 输出文件大小
);
```

**属性**:
- 到达时间: `submissionDelay = 5.0`  # 5 秒后到达
- 执行时间 = length / (mips × pesNumber)
- 等待时间 = 开始执行时间 - 到达时间

#### 事件驱动模拟

```
时间轴:
t=0.0   模拟开始
        ├─ 创建 32 hosts
        ├─ 创建 35 VMs
        └─ 加载工作负载

t=0.0   Cloudlet 1 到达, PEs=2
        └─ 加入等待队列

t=1.0   Agent 决策: 分配到 VM 0
        ├─ Cloudlet 1 开始执行
        └─ VM 0 负载: 0% → 100%

t=3.5   Cloudlet 1 完成
        ├─ 记录等待时间 = 1.0
        ├─ 记录执行时间 = 2.5
        └─ VM 0 负载: 100% → 0%

t=5.0   Cloudlet 2 到达, PEs=4
        └─ 加入等待队列

t=6.0   Agent 决策: 分配到 VM 24
        └─ Cloudlet 2 开始执行

...

t=11.0  所有 Cloudlets 完成
        └─ Episode 结束
```

---

## 总结

### 📊 数据流总结

```
config.yml → Python 参数 → Gym 环境 → Java 模拟器
    ↓           ↓             ↓            ↓
  配置      合并配置      创建连接      初始化
              ↓             ↓            ↓
          设置随机种子   定义空间    创建资源
              ↓             ↓            ↓
          创建模型      reset()     重置状态
              ↓             ↓            ↓
          训练循环      step()      执行动作
              ↓             ↓            ↓
          更新策略      获取奖励    计算奖励
              ↓             ↓            ↓
          保存模型      记录日志    保存结果
```

### 🎯 关键文件速查

| 文件 | 作用 | 核心功能 |
|------|------|----------|
| `entrypoint.py` | 主入口 | 配置加载、种子设置、模式路由 |
| `config_loader.py` | 配置解析 | YAML 解析、参数合并 |
| `train.py` | 训练逻辑 | 环境创建、模型训练、结果保存 |
| `test.py` | 测试逻辑 | 模型加载、性能评估 |
| `loadbalancing_env.py` | Gym 环境 | 观察空间、动作空间、Python-Java 通信 |
| `save_on_best_training_reward_callback.py` | 回调 | 监控训练、保存最佳模型 |

### 💡 最佳实践

1. **实验管理**
   - 使用有意义的 `experiment_name`
   - 记录 `seed` 确保可重现
   - 保存 `config_used.yml` 备份

2. **超参数调整**
   - 先用小 `timesteps` 测试 (10,000)
   - 观察 TensorBoard 曲线
   - 逐步增加训练时长

3. **调试技巧**
   - 检查 `current_run.log` 查看错误
   - 使用 `verbose=1` 增加输出
   - 验证 Java 服务器正常运行

4. **性能优化**
   - 使用 GPU: `device: "cuda"`
   - 增大 `n_steps` 提高效率
   - 使用 `SubprocVecEnv` 并行采样

---

## 🎓 进阶主题

### 想了解更多？

- **强化学习基础**: 阅读 `RL_GUIDE.md`
- **实验配置**: 阅读 `EXPERIMENT_GUIDE.md`
- **快速参考**: 阅读 `QUICK_REFERENCE.md`
- **CloudSim Plus**: https://cloudsimplus.org/
- **Stable-Baselines3**: https://stable-baselines3.readthedocs.io/
- **Gymnasium**: https://gymnasium.farama.org/

---

**Happy Learning! 🚀**

*本文档详细讲解了整个实验系统的设计。如有疑问，请参考相关文档或查看代码注释。*
