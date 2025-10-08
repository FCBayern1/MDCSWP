# ☕ Java 端深度讲解 - CloudSim Plus 数据中心模拟器

> 本文档详细讲解 Java 端的所有代码文件，帮助你深入理解基于 CloudSim Plus 的数据中心模拟系统。

---

## 📚 目录

1. [Java 端整体架构](#java-端整体架构)
2. [核心文件详解](#核心文件详解)
3. [数据结构详解](#数据结构详解)
4. [工具类详解](#工具类详解)
5. [CloudSim Plus 扩展](#cloudsim-plus-扩展)
6. [测试文件](#测试文件)
7. [模拟执行流程](#模拟执行流程)

---

## Java 端整体架构

### 🏗️ 分层架构

```
┌─────────────────────────────────────────────────────────┐
│                  接口层 (RLGateway)                      │
│  - 接收 Python 请求                                       │
│  - Py4J Gateway Server (端口 25333)                     │
│  - 配置模拟器                                             │
│  - 执行 step/reset 操作                                  │
└─────────────────────────────────────────────────────────┘
                          ↓
┌─────────────────────────────────────────────────────────┐
│                  控制层 (SimulationCore)                 │
│  - 管理模拟生命周期                                       │
│  - 加载工作负载                                           │
│  - 推进模拟时间                                           │
│  - 收集状态信息                                           │
└─────────────────────────────────────────────────────────┘
                          ↓
┌─────────────────────────────────────────────────────────┐
│              模拟层 (CloudSim Plus)                      │
│  ┌───────────────────────────────────────────────┐     │
│  │  Datacenter                                    │     │
│  │    ├─ Host × 32                                │     │
│  │    │   └─ VmAllocationPolicyCustom            │     │
│  │    └─ VM × 35                                  │     │
│  │        └─ OptimizedCloudletScheduler          │     │
│  │                                                 │     │
│  │  LocalBroker                                   │     │
│  │    ├─ 管理 VM 生命周期                         │     │
│  │    ├─ 调度 Cloudlets                           │     │
│  │    └─ 跟踪任务状态                             │     │
│  └───────────────────────────────────────────────┘     │
└─────────────────────────────────────────────────────────┘
                          ↓
┌─────────────────────────────────────────────────────────┐
│                  数据层 (Workload)                       │
│  - WorkloadFileReader (读取 CSV/SWF)                    │
│  - CloudletDescriptor (任务描述)                        │
│  - 工作负载队列                                           │
└─────────────────────────────────────────────────────────┘
```

### 📁 文件组织结构

```
JavaEnd/src/main/java/com/mdcswp/josh/
├── 核心入口
│   ├── Main.java                      ← 启动 Py4J Gateway Server
│   └── RLGateway.java                 ← RL 接口，处理 Python 请求
│
├── 模拟控制
│   ├── SimulationCore.java            ← 模拟核心，管理整个模拟
│   ├── SimulationSettings.java        ← 配置管理
│   └── DatacenterSetup.java           ← 数据中心初始化
│
├── 资源调度
│   ├── LocalBroker.java               ← 任务调度器
│   ├── VmAllocationPolicyCustom.java  ← VM 分配策略
│   └── OptimizedCloudletScheduler.java ← Cloudlet 调度器
│
├── 数据结构
│   ├── CloudletDescriptor.java        ← 任务描述符
│   ├── LocalObservationState.java     ← 观察状态
│   ├── SimulationStepResult.java      ← Step 结果
│   ├── SimulationStepInfo.java        ← Step 信息
│   └── SimulationResetResult.java     ← Reset 结果
│
├── 工具类 (utils/)
│   ├── WorkloadFileReader.java        ← 工作负载读取器
│   ├── SimulationResultUtils.java     ← 结果工具
│   └── ConfigLoader.java              ← 配置加载器
│
├── CloudSim Plus 扩展
│   ├── HostWithoutCreatedList.java    ← 优化的 Host
│   └── GreenDatacenter.java           ← 绿色数据中心
│
└── 测试 (test/)
    ├── TestGreenDatacenter.java       ← 绿色数据中心测试
    └── TestWorkloadDistribution.java  ← 工作负载分布测试
```

---

## 核心文件详解

### 1. Main.java - 程序入口

**位置**: `com.mdcswp.josh.Main`

**作用**: 🚀 **启动 Py4J Gateway Server，等待 Python 连接**

#### 📖 详细讲解

```java
public class Main {
    private static final Logger logger = LoggerFactory.getLogger(Main.class);
    private static final int GATEWAY_PORT = 25333;

    public static void main(String[] args) {
        // 第 1 步：创建 RLGateway 实例（RL 接口）
        RLGateway gateway = new RLGateway();

        // 第 2 步：启动 Py4J Gateway Server
        GatewayServer server = new GatewayServer(
            gateway,              // Entry point（Python 调用的对象）
            GATEWAY_PORT,         // 端口 25333
            0,                    // Python 回调端口（自动分配）
            "127.0.0.1",          // 绑定到 localhost
            "127.0.0.1"           // Python 连接地址
        );

        server.start();
        logger.info("Starting server: /0.0.0.0 {}", GATEWAY_PORT);
        logger.info("Waiting for Python client to connect...");

        // 第 3 步：等待连接
        // 主线程保持运行，监听 Python 请求
    }

    // 关闭回调（由 Python 调用）
    public static void initiateShutdown(GatewayServer server) {
        logger.info("Shutdown initiated by Python.");
        server.shutdown();
        System.exit(0);
    }
}
```

**工作原理**:

```
Java 启动
    ↓
创建 GatewayServer (监听 25333)
    ↓
等待 Python 连接
    ↓
Python: JavaGateway(port=25333)
    ↓
连接建立！
    ↓
Python 可以调用: gateway.entry_point.configureSimulation(...)
                gateway.entry_point.reset(...)
                gateway.entry_point.step(...)
```

**关键点**:
- ✅ **单线程设计** - 主线程处理所有 Python 请求
- ✅ **阻塞等待** - 程序不会自动退出
- ✅ **优雅关闭** - Python 调用 `close()` 触发 `initiateShutdown()`

---

### 2. RLGateway.java - 强化学习接口

**位置**: `com.mdcswp.josh.RLGateway`

**作用**: 🌉 **Python 和 Java 模拟器之间的桥梁**

#### 📖 核心方法详解

##### 2.1 配置模拟器

```java
public void configureSimulation(Map<String, Object> params) {
    // 第 1 步：创建配置对象
    this.settings = new SimulationSettings(params);
    this.simName = settings.getSimulationName();

    logger.info("Simulation Name: {}", this.simName);
    logger.info("Simulation settings:\n{}", settings.printSettings());
    logger.info("Simulation configured. Waiting for reset...");
}
```

**作用**:
- 接收 Python 传递的配置参数
- 创建 `SimulationSettings` 对象
- 打印配置信息（便于调试）

**参数示例**:
```java
Map<String, Object> params = {
    "hosts_count": 32,
    "host_pes": 16,
    "host_pe_mips": 50000,
    "initial_s_vm_count": 20,
    "initial_m_vm_count": 10,
    "initial_l_vm_count": 5,
    "cloudlet_trace_file": "traces/three_60max_8maxcores.csv",
    "workload_mode": "CSV",
    "reward_wait_time_coef": 0.75,
    ...
}
```

##### 2.2 重置模拟

```java
public SimulationResetResult reset(long seed) {
    if (settings == null) {
        throw new IllegalStateException("Call configureSimulation first!");
    }

    logger.info("Reset request with seed {}", seed);

    // 第 1 步：停止旧模拟
    if (this.simulationCore != null) {
        this.simulationCore.stopSimulation();
    }

    // 第 2 步：创建新的模拟核心
    this.simulationCore = new SimulationCore(this.settings);

    // 第 3 步：计算 VM 容量
    this.maxPotentialVms = calculateMaxPotentialVms(settings);

    // 第 4 步：获取初始状态
    LocalObservationState initialState = getCurrentState();
    SimulationStepInfo initialInfo = new SimulationStepInfo(0.0);

    logger.info("Reset complete. {} Hosts, {} VMs, {} Cloudlets",
        simulationCore.getHostList().size(),
        simulationCore.getVmPool().size(),
        simulationCore.getBroker().getWaitingCloudletCount()
    );

    return new SimulationResetResult(initialState, initialInfo);
}
```

**执行流程**:
```
Python: env.reset(seed=4567)
    ↓ Py4J
Java: RLGateway.reset(4567)
    ↓
停止旧模拟（如果存在）
    ↓
创建 SimulationCore
    ├─ 初始化 CloudSim Plus 引擎
    ├─ 创建 32 个 Hosts
    ├─ 创建 35 个 VMs
    ├─ 加载工作负载 (CSV/SWF)
    └─ 启动模拟时钟
    ↓
获取初始观察状态:
    - vm_loads: [0, 0, 0, ...]
    - waiting_cloudlets: 3
    - next_cloudlet_pes: 2
    ↓
返回 SimulationResetResult
    ↓ Py4J
Python: 收到 (observation, info)
```

##### 2.3 执行单步

```java
public SimulationStepResult step(int targetVmId) {
    if (simulationCore == null || settings == null) {
        throw new IllegalStateException("Call reset() first!");
    }

    currentStep++;
    logger.debug("Step {} starting. Target VM ID: {}", currentStep, targetVmId);

    boolean assignSuccess = false;
    boolean wasInvalidAction = false;

    // 第 1 步：执行动作
    if (targetVmId == -1) {
        // NoOp - 不分配任务
        if (simulationCore.getBroker().hasWaitingCloudlets()) {
            wasInvalidAction = true;  // 有任务但不分配 = 无效动作
        }
    } else {
        // 分配任务到指定 VM
        if (simulationCore.getBroker().hasWaitingCloudlets()) {
            assignSuccess = simulationCore.getBroker()
                .assignCloudletToVm(targetVmId);

            if (!assignSuccess) {
                wasInvalidAction = true;  // 分配失败 = 无效动作
            }
        } else {
            wasInvalidAction = true;  // 没有任务却尝试分配 = 无效动作
        }
    }

    // 第 2 步：推进模拟时间
    simulationCore.runOneTimestep();  // 模拟运行 1 秒
    double currentClock = simulationCore.getClock();

    // 第 3 步：计算奖励
    double totalReward = calculateReward(wasInvalidAction);

    // 第 4 步：获取新状态
    LocalObservationState newState = getCurrentState();

    // 第 5 步：检查终止条件
    boolean terminated = !simulationCore.isRunning();
    boolean truncated = !terminated &&
        (currentStep >= settings.getMaxEpisodeLength());

    // 第 6 步：创建 Info 对象
    SimulationStepInfo stepInfo = new SimulationStepInfo(
        assignSuccess, false, false,
        false, false, wasInvalidAction,
        -1, 0,
        currentClock,
        this.rewardWaitTimeComponent,
        this.rewardUnutilizationComponent,
        this.rewardQueuePenaltyComponent,
        this.rewardInvalidActionComponent,
        getInfrastructureObservation(),
        simulationCore.getBroker()
            .getFinishedWaitTimesLastStep(currentClock)
    );

    return new SimulationStepResult(newState, totalReward,
                                   terminated, truncated, stepInfo);
}
```

**执行流程**:
```
Python: env.step(action=5)  # 分配到 VM 4
    ↓ Py4J
Java: RLGateway.step(targetVmId=4)
    ↓
动作验证:
├─ 队列中有任务吗？ → 是
├─ VM 4 存在吗？ → 是
├─ VM 4 有足够资源吗？ → 是
└─ 执行分配 → 成功

推进模拟:
├─ 当前时间: t = 5.0
├─ 执行 1 个时间步
├─ 新时间: t = 6.0
└─ CloudSim Plus 处理所有事件

计算奖励:
├─ 等待时间惩罚: -0.52 (有任务完成)
├─ 利用率惩罚: -0.24
├─ 队列惩罚: -0.0 (队列已清空)
└─ 总奖励: -0.76

获取新状态:
├─ vm_loads: [0.8, 0.6, 1.0, ...]
├─ waiting_cloudlets: 2
└─ next_cloudlet_pes: 4

检查终止:
├─ 所有任务完成？ → 否
├─ 达到最大步数？ → 否
└─ terminated = False

返回 SimulationStepResult
    ↓ Py4J
Python: 收到 (obs, reward=-0.76, done=False, info)
```

##### 2.4 奖励计算

```java
private double calculateReward(boolean wasInvalidAction) {
    LocalBroker broker = simulationCore.getBroker();
    List<Vm> runningVms = simulationCore.getVmPool();

    // 1. 等待时间惩罚
    List<Double> finishedWaitTimes = broker
        .getFinishedWaitTimesLastStep(simulationCore.getClock());
    double avgFinishedWaitTime = finishedWaitTimes.isEmpty() ? 0
        : finishedWaitTimes.stream()
            .mapToDouble(d -> d).average().orElse(0.0);

    this.rewardWaitTimeComponent =
        -settings.getRewardWaitTimeCoef() * Math.log1p(avgFinishedWaitTime);

    // 2. 利用率惩罚
    this.rewardUnutilizationComponent = 0;
    if (!runningVms.isEmpty()) {
        double avgUtilization = runningVms.stream()
            .mapToDouble(Vm::getCpuPercentUtilization)
            .average().orElse(0.0);

        double utilizationVariance = runningVms.stream()
            .mapToDouble(vm -> Math.pow(
                vm.getCpuPercentUtilization() - avgUtilization, 2))
            .average().orElse(0.0);

        double targetUtil = 0.95;
        double utilDeviationPenalty = Math.abs(avgUtilization - targetUtil);

        this.rewardUnutilizationComponent =
            -settings.getRewardUnutilizationCoef() *
            (Math.sqrt(utilizationVariance) + utilDeviationPenalty);
    }

    // 3. 队列长度惩罚
    this.rewardQueuePenaltyComponent =
        -settings.getRewardQueuePenaltyCoef() *
        getWaitingCloudletsRatio();

    // 4. 无效动作惩罚
    this.rewardInvalidActionComponent =
        -settings.getRewardInvalidActionCoef() *
        (wasInvalidAction ? 1.0 : 0.0);

    // 总奖励
    double totalReward = this.rewardWaitTimeComponent +
                        this.rewardUnutilizationComponent +
                        this.rewardQueuePenaltyComponent +
                        this.rewardInvalidActionComponent;

    return totalReward;
}
```

**奖励公式**:
```
总奖励 = Σ (系数 × 惩罚项)

= -0.75 × log(1 + 等待时间)
  -0.25 × (利用率方差 + |利用率 - 0.95|)
  -0.55 × (等待任务数 / 已到达任务数)
  -1.00 × (是否无效动作)
```

**奖励示例**:
```java
// 场景 1: 完美调度
finishedWaitTime = 0.1    // 等待很短
avgUtilization = 0.95     // 利用率刚好
queueRatio = 0.0          // 队列清空
wasInvalidAction = false

reward = -0.75×log(1.1) - 0.25×0.0 - 0.55×0.0 - 0.0
       = -0.071
       ≈ -0.07  ✅ 很好！

// 场景 2: 糟糕调度
finishedWaitTime = 10.0   // 等待很长
avgUtilization = 0.3      // 利用率低
queueRatio = 0.8          // 队列堆积
wasInvalidAction = true

reward = -0.75×log(11) - 0.25×0.65 - 0.55×0.8 - 1.0
       = -1.8 - 0.16 - 0.44 - 1.0
       = -3.4  ❌ 很差！
```

---

### 3. SimulationCore.java - 模拟核心

**位置**: `com.mdcswp.josh.SimulationCore`

**作用**: 🎮 **管理整个 CloudSim Plus 模拟的生命周期**

#### 📖 核心方法详解

##### 3.1 初始化模拟

```java
public SimulationCore(SimulationSettings settings) {
    this.settings = settings;
    this.resetSimulation();  // 立即初始化
}

public void resetSimulation() {
    logger.info("Resetting CloudSim simulation...");

    // 第 1 步：停止旧模拟
    stopSimulation();

    // 第 2 步：创建 CloudSim Plus 引擎
    simulation = new CloudSimPlus(settings.getMinTimeBetweenEvents());
    firstStep = true;

    // 第 3 步：初始化数据结构
    hostList = new ArrayList<>();
    vmPool = new ArrayList<>();
    cloudletList = new ArrayList<>();

    // 第 4 步：加载工作负载
    List<CloudletDescriptor> descriptors = loadCloudletDescriptors();
    logger.info("Loaded {} cloudlet descriptors", descriptors.size());

    // 第 5 步：分割大任务（可选）
    if (settings.isSplitLargeCloudlets()) {
        descriptors = splitLargeCloudletDescriptors(
            descriptors,
            settings.getMaxCloudletPes()
        );
    }

    // 第 6 步：转换为 Cloudlet 对象
    this.cloudletList = descriptors.stream()
        .map(CloudletDescriptor::toCloudlet)
        .filter(Objects::nonNull)
        .collect(Collectors.toList());

    // 第 7 步：创建 Broker
    broker = new LocalBroker(simulation, this.cloudletList);
    broker.setShutdownWhenIdle(false);

    // 第 8 步：创建 Datacenter 和 Hosts
    datacenter = DatacenterSetup.createDatacenter(
        simulation, settings, this.hostList,
        new VmAllocationPolicyCustom()
    );

    // 第 9 步：创建初始 VM 舰队
    DatacenterSetup.createInitialVmFleet(settings, this.vmPool);

    // 第 10 步：提交 VMs 到 Broker
    broker.submitVmList(new ArrayList<>(vmPool));

    // 第 11 步：关联 Cloudlets 到 Broker
    this.cloudletList.forEach(cloudlet -> {
        cloudlet.setBroker(broker);
    });

    // 第 12 步：启动模拟
    simulation.startSync();
    proceedClockTo(settings.getMinTimeBetweenEvents());

    logger.info("Reset complete. {} Hosts, {} VMs, {} Cloudlets",
        hostList.size(), vmPool.size(),
        broker.getWaitingCloudletCount());
}
```

**创建的资源**:
```
Datacenter
├─ Host 0 (16 cores, 50000 MIPS/core)
│   ├─ VM 0 (S: 2 cores, 8 GB RAM)
│   └─ VM 1 (S: 2 cores, 8 GB RAM)
├─ Host 1 (16 cores, 50000 MIPS/core)
│   ├─ VM 2 (S: 2 cores, 8 GB RAM)
│   └─ VM 3 (M: 4 cores, 16 GB RAM)
├─ ...
└─ Host 31 (16 cores, 50000 MIPS/core)
    ├─ VM 33 (L: 8 cores, 32 GB RAM)
    └─ VM 34 (L: 8 cores, 32 GB RAM)

Broker (LocalBroker)
├─ Waiting Queue: [Cloudlet 1, Cloudlet 2, Cloudlet 3]
├─ Arrival Times: {1: 0.0, 2: 5.0, 3: 10.0}
└─ Submitted VMs: [VM 0-34]
```

##### 3.2 加载工作负载

```java
private List<CloudletDescriptor> loadCloudletDescriptors() {
    String filePath = settings.getCloudletTraceFile();
    String mode = settings.getWorkloadMode();  // "CSV" or "SWF"
    int mips = settings.getWorkloadReaderMips();
    int maxLines = settings.getMaxCloudletsToCreateFromWorkloadFile();

    logger.info("Loading workload from: {}", filePath);

    try {
        WorkloadFileReader reader = new WorkloadFileReader(
            filePath, mode, mips
        );
        reader.setMaxLinesToRead(maxLines);
        return reader.generateDescriptors();
    } catch (RuntimeException e) {
        logger.error("Fatal error reading workload: {}", e.getMessage());
        throw new RuntimeException("Failed to load workload", e);
    }
}
```

**支持的工作负载格式**:

1. **CSV 格式** (简单):
```csv
job_id,arrival_time,mi,allocated_cores
1,0,10000,2
2,5,15000,4
3,10,8000,1
```

2. **SWF 格式** (标准工作负载格式):
```
; Standard Workload Format
; 列: JobID, SubmitTime, WaitTime, RunTime, AllocProcs, ...
1 0 -1 200 4 -1 -1 -1 -1 -1 -1 -1 -1 -1 -1 -1 -1 -1
2 100 -1 150 2 -1 -1 -1 -1 -1 -1 -1 -1 -1 -1 -1 -1 -1
```

##### 3.3 推进模拟时间

```java
public void runOneTimestep() {
    double timestep = settings.getSimulationTimestep();  // 默认 1.0 秒
    double targetTime = simulation.clock() + timestep;

    // 第 1 步：检查是否有新任务到达
    List<Cloudlet> newCloudlets = broker
        .getCloudletsToQueueAtThisTimestep(
            targetTime,
            simulation.clock(),
            simulation.clock()
        );

    // 第 2 步：将新到达的任务加入队列
    if (!newCloudlets.isEmpty()) {
        logger.debug("{} cloudlets arrived", newCloudlets.size());
    }

    // 第 3 步：推进模拟时钟
    proceedClockTo(targetTime);

    // 第 4 步：CloudSim Plus 自动处理所有事件:
    //   - VM 创建/销毁
    //   - Cloudlet 执行
    //   - 资源分配
    //   - 任务完成
}

private void proceedClockTo(double time) {
    if (!simulation.isRunning()) {
        return;
    }

    // 推进到指定时间
    // CloudSim Plus 会处理所有事件直到该时间点
    simulation.runFor(time - simulation.clock());
}
```

**时间线示例**:
```
t=0.0   初始化完成
        - 3 个任务在队列中
        - 35 个 VMs 准备就绪

t=1.0   Agent 分配 Cloudlet 1 到 VM 0
        runOneTimestep()
        - 推进到 t=1.0
        - Cloudlet 1 开始执行
        - VM 0 负载: 0% → 100%

t=2.0   Agent 分配 Cloudlet 2 到 VM 24
        runOneTimestep()
        - 推进到 t=2.0
        - Cloudlet 2 开始执行

t=3.5   (自动事件) Cloudlet 1 完成
        - 触发 onCloudletFinish 监听器
        - 记录等待时间 = 1.0
        - VM 0 负载: 100% → 0%

t=6.0   Agent 分配 Cloudlet 3 到 VM 5
        runOneTimestep()
        - 推进到 t=6.0

t=11.0  所有 Cloudlets 完成
        - isRunning() = false
        - Episode 结束
```

##### 3.4 获取状态

```java
public LocalObservationState getCurrentState() {
    // 第 1 步：初始化数组
    int numHosts = settings.getHostsCount();
    double[] hostLoads = new double[numHosts];
    double[] hostRamUsageRatio = new double[numHosts];

    double[] vmLoads = new double[maxPotentialVms];
    int[] vmAvailablePes = new int[maxPotentialVms];
    int[] vmTypes = new int[maxPotentialVms];
    int[] vmHostMap = new int[maxPotentialVms];
    Arrays.fill(vmHostMap, -1);

    // 第 2 步：填充 Host 数据
    List<Host> currentHosts = datacenter.getHostList();
    for (int i = 0; i < numHosts; i++) {
        if (i < currentHosts.size()) {
            Host host = currentHosts.get(i);
            if (host != null && host.isActive()) {
                hostLoads[i] = host.getCpuPercentUtilization();
                hostRamUsageRatio[i] = host.getRam()
                    .getPercentUtilization();
            }
        }
    }

    // 第 3 步：填充 VM 数据
    List<Vm> currentVms = vmPool;
    int actualVmCount = 0;
    for (Vm vm : currentVms) {
        if (vm != null && vm.isCreated() && !vm.isFailed()) {
            int vmId = (int) vm.getId();
            if (vmId >= 0 && vmId < maxPotentialVms) {
                vmLoads[vmId] = vm.getCpuPercentUtilization();
                vmAvailablePes[vmId] = (int) vm.getPesNumber();
                vmTypes[vmId] = vmTypeStringToIndex(vm.getDescription());
                vmHostMap[vmId] = (int) vm.getHost().getId();
                actualVmCount++;
            }
        }
    }

    // 第 4 步：获取队列状态
    int waitingCloudlets = broker.getWaitingCloudletCount();
    Cloudlet nextCloudlet = broker.peekWaitingCloudlet();
    int nextCloudletPes = (nextCloudlet != null)
        ? (int) nextCloudlet.getPesNumber() : 0;

    return new LocalObservationState(
        hostLoads, hostRamUsageRatio,
        vmLoads, vmTypes, vmHostMap,
        getInfrastructureObservation(),
        waitingCloudlets, nextCloudletPes,
        vmAvailablePes, actualVmCount, numHosts
    );
}
```

**返回的状态示例**:
```java
LocalObservationState {
    hostLoads: [0.8, 0.6, 0.9, 0.7, ...],      // 32 个 Host 的负载
    hostRamUsageRatio: [0.5, 0.4, ...],        // RAM 使用率
    vmLoads: [0.8, 0.0, 1.0, ...],             // 35 个 VM 的负载
    vmTypes: [1, 1, 2, 3, ...],                // 1=S, 2=M, 3=L
    vmHostMap: [0, 0, 1, 2, ...],              // VM 所在的 Host ID
    waitingCloudlets: 2,                        // 队列中有 2 个任务
    nextCloudletPes: 4,                         // 下一个任务需要 4 核
    actualVmCount: 35,                          // 实际 VM 数量
    actualHostCount: 32                         // 实际 Host 数量
}
```

---

### 4. SimulationSettings.java - 配置管理

**位置**: `com.mdcswp.josh.SimulationSettings`

**作用**: ⚙️ **解析和存储所有模拟配置参数**

#### 📖 详细讲解

```java
@Getter
@Setter
public class SimulationSettings {
    // VM 类型常量
    public static final String SMALL = "S";
    public static final String MEDIUM = "M";
    public static final String LARGE = "L";

    // 配置字段
    private final String simulationName;
    private final int hostsCount;
    private final int hostPes;
    private final long hostPeMips;
    private final long hostRam;
    // ... 更多字段

    public SimulationSettings(Map<String, Object> params) {
        // 从 Map 提取配置，提供默认值
        this.simulationName = getStringParam(params,
            "simulation_name", "DefaultSimulationName");

        // Host 配置
        this.hostsCount = getIntParam(params, "hosts_count", 10);
        this.hostPes = getIntParam(params, "host_pes", 16);
        this.hostPeMips = getLongParam(params, "host_pe_mips", 2000);
        this.hostRam = getLongParam(params, "host_ram", 65536);

        // VM 配置
        this.smallVmPes = getIntParam(params, "small_vm_pes", 2);
        this.smallVmRam = getLongParam(params, "small_vm_ram", 8192);
        this.mediumVmMultiplier = getIntParam(params,
            "medium_vm_multiplier", 2);
        this.largeVmMultiplier = getIntParam(params,
            "large_vm_multiplier", 4);

        // 初始 VM 舰队
        this.initialSVmCount = getIntParam(params,
            "initial_s_vm_count", 2);
        this.initialMVmCount = getIntParam(params,
            "initial_m_vm_count", 1);
        this.initialLVmCount = getIntParam(params,
            "initial_l_vm_count", 1);

        // 工作负载配置
        this.workloadMode = getStringParam(params,
            "workload_mode", "SWF");
        this.cloudletTraceFile = getStringParam(params,
            "cloudlet_trace_file", "Data/workload.swf");

        // 奖励权重
        this.rewardWaitTimeCoef = getDoubleParam(params,
            "reward_wait_time_coef", 0.1);
        this.rewardUnutilizationCoef = getDoubleParam(params,
            "reward_unutilization_coef", 0.85);
        // ...
    }

    // 辅助方法：安全提取整数
    private int getIntParam(Map<String, Object> params,
                           String key, int defaultValue) {
        Object value = params.get(key);
        if (value instanceof Number) {
            return ((Number) value).intValue();
        }
        return defaultValue;
    }

    // 类似的方法用于其他类型...
}
```

**配置参数分类**:

| 类别 | 参数示例 | 作用 |
|------|---------|------|
| **Host 配置** | `hosts_count`, `host_pes`, `host_pe_mips` | 定义物理主机 |
| **VM 配置** | `small_vm_pes`, `medium_vm_multiplier` | 定义虚拟机规格 |
| **初始舰队** | `initial_s_vm_count`, `initial_m_vm_count` | 初始 VM 数量 |
| **工作负载** | `workload_mode`, `cloudlet_trace_file` | 任务来源 |
| **奖励权重** | `reward_wait_time_coef`, `reward_queue_penalty_coef` | 奖励函数 |
| **模拟控制** | `simulation_timestep`, `max_episode_length` | 时间控制 |

---

### 5. LocalBroker.java - 任务调度器

**位置**: `com.mdcswp.josh.LocalBroker`

**作用**: 📋 **管理任务生命周期和调度**

#### 📖 核心功能详解

##### 5.1 初始化

```java
public class LocalBroker extends DatacenterBrokerSimple {
    private final Queue<Cloudlet> cloudletWaitingQueue;
    private final List<Cloudlet> inputCloudlets;
    private final PriorityQueue<Cloudlet> cloudletsQueue;
    private final Map<Long, Double> cloudletArrivalTimeMap;

    public LocalBroker(CloudSimPlus simulation,
                      List<Cloudlet> inputCloudlets) {
        super(simulation);

        this.inputCloudlets = new ArrayList<>(inputCloudlets);

        // 按到达时间排序的优先队列
        this.cloudletsQueue = new PriorityQueue<>(
            inputCloudlets.size(),
            (c1, c2) -> Double.compare(
                c1.getSubmissionDelay(),
                c2.getSubmissionDelay()
            )
        );
        this.cloudletsQueue.addAll(inputCloudlets);

        // 记录到达时间
        this.cloudletArrivalTimeMap = cloudletsQueue.stream()
            .collect(Collectors.toMap(
                Cloudlet::getId,
                Cloudlet::getSubmissionDelay
            ));

        // 初始化监听器
        initializeCloudletListeners();

        // 禁用自动销毁 VM
        this.setVmDestructionDelayFunction(vm -> Double.MAX_VALUE);
    }
}
```

##### 5.2 分配任务到 VM

```java
public boolean assignCloudletToVm(int targetVmId) {
    // 第 1 步：检查队列
    if (cloudletWaitingQueue.isEmpty()) {
        return false;  // 没有任务
    }

    // 第 2 步：获取下一个任务
    Cloudlet cloudlet = cloudletWaitingQueue.peek();

    // 第 3 步：查找目标 VM
    Vm targetVm = getVmExecList().stream()
        .filter(vm -> vm.getId() == targetVmId)
        .findFirst()
        .orElse(null);

    if (targetVm == null) {
        logger.warn("VM {} not found", targetVmId);
        return false;  // VM 不存在
    }

    // 第 4 步：检查资源
    if (!targetVm.isSuitableForCloudlet(cloudlet)) {
        logger.warn("VM {} cannot run cloudlet {}",
            targetVmId, cloudlet.getId());
        return false;  // 资源不足
    }

    // 第 5 步：移除任务并绑定到 VM
    cloudletWaitingQueue.poll();
    cloudlet.setVm(targetVm);

    // 第 6 步：提交执行
    sendNow(getDatacenter(), CloudSimTag.CLOUDLET_SUBMIT, cloudlet);

    logger.info("Cloudlet {} assigned to VM {}",
        cloudlet.getId(), targetVmId);
    return true;
}
```

**执行流程**:
```
Agent 决策: action = 5 (分配到 VM 4)
    ↓
assignCloudletToVm(4)
    ↓
检查队列: [Cloudlet 1, Cloudlet 2] → OK
    ↓
获取 Cloudlet 1: {id=1, pes=2, length=10000}
    ↓
查找 VM 4: {id=4, pes=4, mips=50000, load=0.3}
    ↓
检查资源: VM 4 有 4 核，Cloudlet 需要 2 核 → OK
    ↓
绑定: cloudlet.setVm(vm4)
    ↓
提交: sendNow(datacenter, CLOUDLET_SUBMIT, cloudlet1)
    ↓
CloudSim Plus 处理:
    - 在 VM 4 的调度器中添加 cloudlet1
    - 开始执行
    - 预计完成时间 = 当前时间 + (10000 / (50000 × 2))
                   = t + 0.1 秒
```

##### 5.3 任务到达管理

```java
public List<Cloudlet> getCloudletsToQueueAtThisTimestep(
        double targetTime, double startTime, double currentClock) {

    List<Cloudlet> newArrivals = new ArrayList<>();

    // 从优先队列中取出所有到达时间 <= targetTime 的任务
    while (!cloudletsQueue.isEmpty()) {
        Cloudlet cloudlet = cloudletsQueue.peek();
        double arrivalTime = cloudlet.getSubmissionDelay();

        if (arrivalTime <= targetTime) {
            cloudletsQueue.poll();
            cloudletWaitingQueue.add(cloudlet);
            newArrivals.add(cloudlet);

            logger.debug("Cloudlet {} arrived at {}",
                cloudlet.getId(), arrivalTime);
        } else {
            break;  // 后面的任务还没到达
        }
    }

    return newArrivals;
}
```

**到达时间线**:
```
工作负载:
  Cloudlet 1: arrival_time = 0.0
  Cloudlet 2: arrival_time = 5.0
  Cloudlet 3: arrival_time = 10.0

t=0.0   初始化
        getCloudletsToQueueAtThisTimestep(0.0)
        → Cloudlet 1 加入 waitingQueue

t=1.0   第一步
        getCloudletsToQueueAtThisTimestep(1.0)
        → 无新任务

t=5.0   第五步
        getCloudletsToQueueAtThisTimestep(5.0)
        → Cloudlet 2 加入 waitingQueue

t=10.0  第十步
        getCloudletsToQueueAtThisTimestep(10.0)
        → Cloudlet 3 加入 waitingQueue
```

##### 5.4 监听器

```java
private void addOnFinishListener(Cloudlet cloudlet) {
    cloudlet.addOnFinishListener(new EventListener<CloudletVmEventInfo>() {
        @Override
        public void update(CloudletVmEventInfo info) {
            double finishTime = getSimulation().clock();
            double arrivalTime = cloudletArrivalTimeMap.get(
                cloudlet.getId()
            );
            double waitTime = cloudlet.getExecStartTime() - arrivalTime;

            // 记录等待时间
            cloudletsFinishedWaitTimeLastTimestep.add(waitTime);
            cloudletsFinishedLastTimestep.add(cloudlet);

            logger.info("Cloudlet {} finished at {}. Wait time: {}",
                cloudlet.getId(), finishTime, waitTime);
        }
    });
}
```

**等待时间计算**:
```
Cloudlet 1:
  - arrival_time = 0.0
  - assign_time = 1.0 (Agent 分配)
  - start_time = 1.0 (立即开始)
  - finish_time = 3.5
  - wait_time = start_time - arrival_time = 1.0
  - exec_time = finish_time - start_time = 2.5

Cloudlet 2:
  - arrival_time = 5.0
  - assign_time = 6.0
  - start_time = 6.0
  - finish_time = 8.0
  - wait_time = 1.0
  - exec_time = 2.0
```

---

### 6. DatacenterSetup.java - 数据中心初始化

**位置**: `com.mdcswp.josh.DatacenterSetup`

**作用**: 🏭 **创建和配置数据中心资源**

#### 📖 核心方法详解

##### 6.1 创建数据中心

```java
public static Datacenter createDatacenter(
        CloudSimPlus simulation,
        SimulationSettings settings,
        List<Host> hostList,
        VmAllocationPolicy vmAllocationPolicy) {

    // 第 1 步：创建 Hosts
    for (int i = 0; i < settings.getHostsCount(); i++) {
        hostList.add(createHost(settings, i));
    }

    // 第 2 步：创建 Datacenter
    Datacenter dc = new DatacenterSimple(
        simulation,
        hostList,
        vmAllocationPolicy
    );

    // 第 3 步：配置调度间隔
    dc.setSchedulingInterval(
        settings.getSimulationTimestep()  // 默认 1.0 秒
    );

    logger.info("Created datacenter with {} hosts", hostList.size());
    return dc;
}
```

##### 6.2 创建 Host

```java
private static Host createHost(SimulationSettings settings, int hostId) {
    // 第 1 步：创建 PEs (处理单元/核心)
    List<Pe> peList = new ArrayList<>();
    for (int i = 0; i < settings.getHostPes(); i++) {
        peList.add(new PeSimple(settings.getHostPeMips()));
    }

    // 第 2 步：创建资源
    long ram = settings.getHostRam();        // 64 GB
    long bw = settings.getHostBw();          // 50 Gbps
    long storage = settings.getHostStorage(); // 100 GB

    // 第 3 步：创建 Host
    Host host = new HostSimple(ram, bw, storage, peList);
    host.setId(hostId);

    // 第 4 步：设置 VM 调度器
    host.setVmScheduler(new VmSchedulerTimeShared());

    return host;
}
```

**创建的 Host 规格**:
```java
Host {
    id: 0,
    pes: 16 × PeSimple(50000 MIPS),
    ram: 65536 MB (64 GB),
    bw: 50000 Mbps (50 Gbps),
    storage: 100000 MB (100 GB),
    vmScheduler: VmSchedulerTimeShared
}

总计算能力 = 16 cores × 50000 MIPS = 800,000 MIPS
数据中心总算力 = 32 hosts × 800,000 = 25,600,000 MIPS
```

##### 6.3 创建 VM 舰队

```java
public static void createInitialVmFleet(
        SimulationSettings settings,
        List<Vm> vmPool) {

    int vmId = 0;

    // 第 1 步：创建 Small VMs
    for (int i = 0; i < settings.getInitialSVmCount(); i++) {
        vmPool.add(createVm(settings, vmId++, "S", 1));
    }

    // 第 2 步：创建 Medium VMs
    for (int i = 0; i < settings.getInitialMVmCount(); i++) {
        vmPool.add(createVm(settings, vmId++, "M",
            settings.getMediumVmMultiplier()));
    }

    // 第 3 步：创建 Large VMs
    for (int i = 0; i < settings.getInitialLVmCount(); i++) {
        vmPool.add(createVm(settings, vmId++, "L",
            settings.getLargeVmMultiplier()));
    }

    logger.info("Created {} VMs: {} S, {} M, {} L",
        vmPool.size(),
        settings.getInitialSVmCount(),
        settings.getInitialMVmCount(),
        settings.getInitialLVmCount()
    );
}
```

##### 6.4 创建单个 VM

```java
private static Vm createVm(SimulationSettings settings,
                          int vmId,
                          String type,
                          int multiplier) {
    // 基础规格 (Small VM)
    int pes = settings.getSmallVmPes();         // 2
    long ram = settings.getSmallVmRam();        // 8192 MB
    long bw = settings.getSmallVmBw();          // 1000 Mbps
    long storage = settings.getSmallVmStorage(); // 4000 MB
    long mips = settings.getHostPeMips();       // 50000

    // 应用倍数
    pes *= multiplier;
    ram *= multiplier;
    bw *= multiplier;
    storage *= multiplier;

    // 创建 VM
    Vm vm = new VmSimple(vmId, mips, pes);
    vm.setRam(ram);
    vm.setBw(bw);
    vm.setSize(storage);
    vm.setDescription(type);  // "S", "M", or "L"

    // 设置 Cloudlet 调度器
    vm.setCloudletScheduler(new OptimizedCloudletScheduler());

    return vm;
}
```

**创建的 VM 规格**:
```
Small VM (S) × 20:
  - PEs: 2
  - RAM: 8 GB
  - BW: 1 Gbps
  - Storage: 4 GB
  - MIPS: 50000/PE
  - Total: 100,000 MIPS

Medium VM (M) × 10:
  - PEs: 4 (2 × multiplier)
  - RAM: 16 GB
  - BW: 2 Gbps
  - Storage: 8 GB
  - Total: 200,000 MIPS

Large VM (L) × 5:
  - PEs: 8 (2 × 4)
  - RAM: 32 GB
  - BW: 4 Gbps
  - Storage: 16 GB
  - Total: 400,000 MIPS

总 VM 算力 = 20×100k + 10×200k + 5×400k = 6,000,000 MIPS
资源利用率 = 6M / 25.6M ≈ 23.4%
```

---

## 数据结构详解

### 7. CloudletDescriptor.java - 任务描述符

**位置**: `com.mdcswp.josh.CloudletDescriptor`

**作用**: 📝 **中间数据结构，用于创建 Cloudlet 对象**

```java
@Getter
@Setter
public class CloudletDescriptor {
    private long jobId;
    private double arrivalTime;
    private long length;           // MI (Million Instructions)
    private int allocatedCores;

    public Cloudlet toCloudlet() {
        // 创建 Cloudlet
        CloudletSimple cloudlet = new CloudletSimple(
            jobId,
            length,
            allocatedCores
        );

        // 设置到达时间
        cloudlet.setSubmissionDelay(arrivalTime);

        // 设置文件大小 (可选)
        cloudlet.setFileSize(1024);    // 1 MB
        cloudlet.setOutputSize(1024);   // 1 MB

        return cloudlet;
    }
}
```

**使用流程**:
```
WorkloadFileReader 读取 CSV/SWF
    ↓
创建 CloudletDescriptor 列表
[
  {jobId=1, arrivalTime=0.0, length=10000, cores=2},
  {jobId=2, arrivalTime=5.0, length=15000, cores=4},
  {jobId=3, arrivalTime=10.0, length=8000, cores=1}
]
    ↓
转换为 Cloudlet 对象
[
  Cloudlet{id=1, length=10000, pes=2, delay=0.0},
  Cloudlet{id=2, length=15000, pes=4, delay=5.0},
  Cloudlet{id=3, length=8000, pes=1, delay=10.0}
]
    ↓
提交给 LocalBroker
```

---

### 8. LocalObservationState.java - 观察状态

**位置**: `com.mdcswp.josh.LocalObservationState`

**作用**: 📸 **封装环境状态，返回给 Python**

```java
@Getter
public class LocalObservationState {
    // Host 状态
    private final double[] hostLoads;         // (32,)
    private final double[] hostRamUsageRatio; // (32,)

    // VM 状态
    private final double[] vmLoads;           // (35+,) 填充
    private final int[] vmTypes;              // (35+,) 1=S, 2=M, 3=L
    private final int[] vmHostMap;            // (35+,) VM→Host 映射
    private final int[] vmAvailablePes;       // (35+,) 可用核心

    // 基础设施树
    private final int[] infrastructureObservation;

    // 队列状态
    private final int waitingCloudlets;
    private final int nextCloudletPes;

    // 元数据
    private final int actualVmCount;
    private final int actualHostCount;

    public LocalObservationState(...) {
        // 构造函数保存所有字段
        this.hostLoads = hostLoads;
        this.vmLoads = vmLoads;
        // ...
    }
}
```

**数据示例**:
```java
LocalObservationState {
    // 32 个 Hosts 的状态
    hostLoads: [
        0.8,  // Host 0: 80% 负载
        0.6,  // Host 1: 60% 负载
        0.9,  // Host 2: 90% 负载
        ...
    ],
    hostRamUsageRatio: [0.5, 0.4, 0.6, ...],

    // 35 个 VMs 的状态（填充到 maxPotentialVms）
    vmLoads: [
        0.8,  // VM 0: 80% 负载
        0.0,  // VM 1: 空闲
        1.0,  // VM 2: 满载
        ...
        0.0,  // VM 35-50: 未创建（填充 0）
    ],

    vmTypes: [
        1,    // VM 0: Small
        1,    // VM 1: Small
        2,    // VM 2: Medium
        3,    // VM 3: Large
        ...
    ],

    vmHostMap: [
        0,    // VM 0 在 Host 0 上
        0,    // VM 1 在 Host 0 上
        1,    // VM 2 在 Host 1 上
        ...
    ],

    // 队列状态
    waitingCloudlets: 2,        // 2 个任务等待
    nextCloudletPes: 4,         // 下一个任务需要 4 核

    // 元数据
    actualVmCount: 35,
    actualHostCount: 32
}
```

---

### 9. SimulationStepResult.java - Step 结果

**位置**: `com.mdcswp.josh.SimulationStepResult`

**作用**: 📤 **封装 step() 的返回结果**

```java
@Getter
public class SimulationStepResult {
    private final LocalObservationState observation;
    private final double reward;
    private final boolean terminated;
    private final boolean truncated;
    private final SimulationStepInfo info;

    public SimulationStepResult(
        LocalObservationState observation,
        double reward,
        boolean terminated,
        boolean truncated,
        SimulationStepInfo info
    ) {
        this.observation = observation;
        this.reward = reward;
        this.terminated = terminated;
        this.truncated = truncated;
        this.info = info;
    }
}
```

**Python 接收**:
```python
# Python 端
step_result = java_gateway.step(target_vm_id=4)

observation = step_result.getObservation()  # LocalObservationState
reward = step_result.getReward()            # -4.14
terminated = step_result.isTerminated()     # False
truncated = step_result.isTruncated()       # False
info = step_result.getInfo()                # SimulationStepInfo
```

---

### 10. SimulationStepInfo.java - Step 信息

**位置**: `com.mdcswp.josh.SimulationStepInfo`

**作用**: ℹ️ **提供 step 的详细信息**

```java
@Getter
public class SimulationStepInfo {
    // 动作结果
    private final boolean assignmentSuccess;
    private final boolean invalidActionTaken;

    // VM 相关 (用于扩展)
    private final boolean createVmAttempted;
    private final boolean createVmSuccess;
    private final boolean destroyVmAttempted;
    private final boolean destroyVmSuccess;

    // 资源变化
    private final int hostAffectedId;
    private final int coresChanged;

    // 模拟上下文
    private final double currentClock;
    private final int[] observationTreeArray;

    // 奖励组件
    private final double rewardWaitTimeComponent;
    private final double rewardUnutilizationComponent;
    private final double rewardQueuePenaltyComponent;
    private final double rewardInvalidActionComponent;

    // 完成的任务
    private final List<Double> completedCloudletWaitTimes;

    public Map<String, Object> toMap() {
        Map<String, Object> map = new HashMap<>();
        map.put("assignment_success", this.assignmentSuccess);
        map.put("invalid_action_taken", this.invalidActionTaken);
        map.put("current_clock", this.currentClock);
        map.put("reward_wait_time", this.rewardWaitTimeComponent);
        map.put("reward_unutilization", this.rewardUnutilizationComponent);
        map.put("reward_queue_penalty", this.rewardQueuePenaltyComponent);
        map.put("reward_invalid_action", this.rewardInvalidActionComponent);
        return map;
    }
}
```

**Python Monitor 使用**:
```python
# train.py 中
info_keywords_to_log = (
    "reward_wait_time",         # 记录到 CSV
    "reward_unutilization",     # 记录到 CSV
    "reward_queue_penalty",     # 记录到 CSV
    "reward_invalid_action",    # 记录到 CSV
    "assignment_success",       # 记录到 CSV
    "invalid_action_taken",     # 记录到 CSV
    "current_clock"             # 记录到 CSV
)
env = Monitor(env, log_dir, info_keywords=info_keywords_to_log)
```

---

## 工具类详解

### 11. WorkloadFileReader.java - 工作负载读取器

**位置**: `com.mdcswp.josh.utils.WorkloadFileReader`

**作用**: 📂 **读取 CSV 和 SWF 工作负载文件**

#### 📖 详细讲解

##### 11.1 构造函数

```java
public class WorkloadFileReader {
    private final String filePath;
    private final String mode;  // "CSV" or "SWF"
    private final int mipsReference;
    private int maxLinesToRead = Integer.MAX_VALUE;

    public WorkloadFileReader(String filePath,
                             String mode,
                             int mipsReference) {
        this.filePath = filePath;
        this.mode = mode.toUpperCase();
        this.mipsReference = mipsReference;
    }
}
```

##### 11.2 生成描述符

```java
public List<CloudletDescriptor> generateDescriptors() {
    if ("CSV".equals(mode)) {
        return readCsvWorkload();
    } else if ("SWF".equals(mode)) {
        return readSwfWorkload();
    } else {
        throw new IllegalArgumentException(
            "Unknown mode: " + mode
        );
    }
}
```

##### 11.3 读取 CSV

```java
private List<CloudletDescriptor> readCsvWorkload() {
    List<CloudletDescriptor> descriptors = new ArrayList<>();

    try (BufferedReader reader = new BufferedReader(
            new InputStreamReader(
                ResourceLoader.newInputStream(filePath)
            ))) {

        String line = reader.readLine();  // 跳过表头

        int linesRead = 0;
        while ((line = reader.readLine()) != null) {
            if (linesRead >= maxLinesToRead) break;

            String[] parts = line.split(",");
            if (parts.length < 4) continue;

            CloudletDescriptor desc = new CloudletDescriptor();
            desc.setJobId(Long.parseLong(parts[0].trim()));
            desc.setArrivalTime(Double.parseDouble(parts[1].trim()));
            desc.setLength(Long.parseLong(parts[2].trim()));
            desc.setAllocatedCores(Integer.parseInt(parts[3].trim()));

            descriptors.add(desc);
            linesRead++;
        }

    } catch (IOException e) {
        throw new UncheckedIOException(e);
    }

    return descriptors;
}
```

**CSV 格式**:
```csv
job_id,arrival_time,mi,allocated_cores
1,0,10000,2
2,5,15000,4
3,10,8000,1
```

##### 11.4 读取 SWF

```java
private List<CloudletDescriptor> readSwfWorkload() {
    // 使用 CloudSim Plus 的 SwfWorkloadFileReader
    SwfWorkloadFileReader swfReader =
        SwfWorkloadFileReader.getInstance(filePath, mipsReference);

    List<Cloudlet> cloudlets = swfReader.generateWorkload();

    // 转换为描述符
    List<CloudletDescriptor> descriptors = new ArrayList<>();
    for (Cloudlet c : cloudlets) {
        CloudletDescriptor desc = new CloudletDescriptor();
        desc.setJobId(c.getId());
        desc.setArrivalTime(c.getSubmissionDelay());
        desc.setLength(c.getLength());
        desc.setAllocatedCores((int) c.getPesNumber());
        descriptors.add(desc);
    }

    return descriptors;
}
```

**SWF 格式** (Standard Workload Format):
```
; Job: JobID SubmitTime WaitTime RunTime AllocProcs AvgCPU UsedMem ...
1 0 -1 200 4 -1 -1 -1 -1 -1 -1 -1 -1 -1 -1 -1 -1 -1
2 100 -1 150 2 -1 -1 -1 -1 -1 -1 -1 -1 -1 -1 -1 -1 -1
```

**转换逻辑**:
```
SWF RunTime (seconds) → Cloudlet Length (MI)
length = RunTime × AllocProcs × MIPS / 1,000,000

例子:
RunTime = 200 seconds
AllocProcs = 4 cores
MIPS = 50,000

length = 200 × 4 × 50,000 / 1,000,000
       = 40,000,000 / 1,000,000
       = 40 MI
```

---

### 12. SimulationResultUtils.java - 结果工具

**位置**: `com.mdcswp.josh.utils.SimulationResultUtils`

**作用**: 📊 **打印和保存模拟结果**

```java
public class SimulationResultUtils {
    public static void printAndSaveResults(
            SimulationCore core,
            String simName) {

        LocalBroker broker = core.getBroker();
        List<Cloudlet> finishedCloudlets = broker
            .getCloudletFinishedList();

        // 第 1 步：打印 Cloudlet 表格
        CloudletsTableBuilderWithDetails cloudletTable =
            new CloudletsTableBuilderWithDetails(finishedCloudlets);
        cloudletTable.build();

        // 第 2 步：打印 VM 表格
        List<Vm> vms = core.getVmPool();
        VmsTableBuilderWithDetails vmTable =
            new VmsTableBuilderWithDetails(vms);
        vmTable.build();

        // 第 3 步：计算统计信息
        double avgWaitTime = finishedCloudlets.stream()
            .mapToDouble(c ->
                c.getExecStartTime() -
                broker.getCloudletArrivalTimeMap().get(c.getId())
            )
            .average()
            .orElse(0.0);

        double avgExecTime = finishedCloudlets.stream()
            .mapToDouble(Cloudlet::getActualCpuTime)
            .average()
            .orElse(0.0);

        System.out.printf("Average Wait Time: %.2f s\n", avgWaitTime);
        System.out.printf("Average Exec Time: %.2f s\n", avgExecTime);
        System.out.printf("Total Cloudlets: %d\n",
            finishedCloudlets.size());
    }
}
```

**输出示例**:
```
CLOUDLET|VM|STATUS  |EXEC START|FINISH|LENGTH|#PES|WAIT TIME|EXEC TIME
--------|--|--------|----------|------|------|----|---------|----------
    1   | 0|FINISHED|      1.00|  3.50|10000 |  2 |     1.00|     2.50
    2   |24|FINISHED|      6.00|  8.00|15000 |  4 |     1.00|     2.00
    3   | 5|FINISHED|      7.00| 10.00| 8000 |  1 |     0.50|     3.00

VM|HOST|STATUS  |#PES|CPU %|RAM %|UPTIME
--|----|----|-------|-----|-----|------
 0|   0|RUNNING|    2| 65.2| 42.1| 11.00
24|   3|RUNNING|    4| 82.3| 58.9| 11.00
 5|   1|RUNNING|    1| 45.7| 31.2| 11.00
...

Average Wait Time: 0.83 s
Average Exec Time: 2.50 s
Total Cloudlets: 3
```

---

## CloudSim Plus 扩展

### 13. OptimizedCloudletScheduler.java - 优化的调度器

**位置**: `com.mdcswp.josh.OptimizedCloudletScheduler`

**作用**: ⚡ **高效的 Cloudlet 调度器**

```java
public class OptimizedCloudletScheduler
        extends CloudletSchedulerTimeShared {

    @Override
    public double cloudletResume(Cloudlet cloudlet) {
        // 优化的恢复逻辑
        // 减少不必要的计算
        return super.cloudletResume(cloudlet);
    }

    @Override
    public double updateProcessing(double currentTime,
                                   List<Double> mipsShare) {
        // 优化的更新逻辑
        // 批量处理以减少开销
        return super.updateProcessing(currentTime, mipsShare);
    }
}
```

**优化点**:
- 减少状态检查
- 批量更新
- 缓存计算结果

---

### 14. VmAllocationPolicyCustom.java - 自定义 VM 分配策略

**位置**: `com.mdcswp.josh.VmAllocationPolicyCustom`

**作用**: 🎯 **控制 VM 到 Host 的分配**

```java
public class VmAllocationPolicyCustom
        extends VmAllocationPolicySimple {

    @Override
    public HostSuitability allocateHostForVm(Vm vm) {
        // 第 1 步：找到合适的 Host
        List<Host> suitableHosts = getHostList().stream()
            .filter(host -> host.isSuitableForVm(vm))
            .collect(Collectors.toList());

        if (suitableHosts.isEmpty()) {
            return new HostSuitability("No suitable host");
        }

        // 第 2 步：选择最佳 Host (最低负载)
        Host bestHost = suitableHosts.stream()
            .min(Comparator.comparingDouble(
                Host::getCpuPercentUtilization
            ))
            .get();

        // 第 3 步：分配
        return allocateHostForVm(vm, bestHost);
    }
}
```

**分配策略**:
1. **First Fit**: 第一个合适的 Host
2. **Best Fit**: 负载最低的 Host (当前实现)
3. **Worst Fit**: 负载最高的 Host
4. **Round Robin**: 轮询分配

---

## 模拟执行流程

### 🔄 完整 Episode 执行流程

```
═══════════════════════════════════════════════════════════
Episode 开始
═══════════════════════════════════════════════════════════

【Python】env.reset(seed=4567)
    ↓ Py4J
【Java】RLGateway.reset(4567)
    ↓
    创建 SimulationCore
    ├─ CloudSimPlus 引擎初始化
    ├─ 创建 32 Hosts (每个 16 cores × 50000 MIPS)
    ├─ 创建 35 VMs (20 S + 10 M + 5 L)
    ├─ 加载工作负载: three_60max_8maxcores.csv
    │   ├─ Cloudlet 1: arrival=0.0, length=10000, pes=2
    │   ├─ Cloudlet 2: arrival=5.0, length=15000, pes=4
    │   └─ Cloudlet 3: arrival=10.0, length=8000, pes=1
    └─ 启动模拟时钟 t=0.0
    ↓
    返回初始状态:
    - vm_loads: [0, 0, 0, ...]
    - waiting_cloudlets: 1 (Cloudlet 1 已到达)
    - next_cloudlet_pes: 2
    ↓ Py4J
【Python】收到 (observation, info)

───────────────────────────────────────────────────────────
Step 1: t=0.0 → t=1.0
───────────────────────────────────────────────────────────

【Python】action = model.predict(obs)  # action = 1 (VM 0)
【Python】env.step(action=1)
    ↓ Py4J
【Java】RLGateway.step(targetVmId=0)
    ↓
    动作执行:
    ├─ 检查队列: [Cloudlet 1] ✓
    ├─ 获取 VM 0: {pes=2, mips=50000, load=0.0} ✓
    ├─ 分配: Cloudlet 1 → VM 0 ✓
    └─ 提交: CLOUDLET_SUBMIT
    ↓
    推进时间:
    ├─ runOneTimestep()
    ├─ t: 0.0 → 1.0
    ├─ 检查新到达: 无
    └─ CloudSim 处理事件:
        ├─ Cloudlet 1 在 VM 0 开始执行
        ├─ 预计完成时间 = 1.0 + 10000/(50000×2) = 1.1
        └─ VM 0 负载: 0% → 100%
    ↓
    计算奖励:
    ├─ wait_time: 0 (无完成任务)
    ├─ unutilization: -0.24
    ├─ queue: 0
    └─ total: -0.24
    ↓
    新状态:
    - vm_loads: [1.0, 0, 0, ...]
    - waiting_cloudlets: 0
    ↓ Py4J
【Python】收到 (obs, reward=-0.24, done=False, info)

───────────────────────────────────────────────────────────
Step 2: t=1.0 → t=2.0
───────────────────────────────────────────────────────────

【Python】action = 0 (NoOp)
【Python】env.step(action=0)
    ↓ Py4J
【Java】RLGateway.step(targetVmId=-1)
    ↓
    动作执行:
    ├─ targetVmId = -1 (NoOp)
    ├─ 队列为空，NoOp 有效
    └─ assignSuccess = False
    ↓
    推进时间:
    ├─ t: 1.0 → 2.0
    └─ CloudSim 处理:
        ├─ Cloudlet 1 继续执行...
        └─ VM 0 负载: 100%
    ↓
    奖励: -0.24
    ↓ Py4J
【Python】收到 (obs, reward=-0.24, done=False, info)

───────────────────────────────────────────────────────────
Step 3: t=2.0 → t=3.0 (Cloudlet 1 完成)
───────────────────────────────────────────────────────────

【Python】env.step(action=0)
    ↓
    推进时间:
    ├─ t: 2.0 → 3.0
    └─ CloudSim 处理:
        ├─ t=2.1: Cloudlet 1 完成! ✓
        │   ├─ 触发 onFinishListener
        │   ├─ 记录 wait_time = 1.0 - 0.0 = 1.0
        │   └─ VM 0 负载: 100% → 0%
        └─ t=3.0: 到达
    ↓
    计算奖励:
    ├─ wait_time: -0.75 × log(1 + 1.0) = -0.52
    ├─ unutilization: -0.24
    └─ total: -0.76
    ↓ Py4J
【Python】收到 (obs, reward=-0.76, done=False, info)

───────────────────────────────────────────────────────────
Step 5: t=4.0 → t=5.0 (Cloudlet 2 到达)
───────────────────────────────────────────────────────────

【Python】env.step(action=25)  # VM 24
    ↓
    推进时间:
    ├─ t: 4.0 → 5.0
    └─ 检查新到达:
        └─ Cloudlet 2 到达 (arrival_time=5.0)
    ↓
    新状态:
    - waiting_cloudlets: 1
    - next_cloudlet_pes: 4
    ↓ Py4J
【Python】收到 (obs, reward=-0.24, done=False, info)

───────────────────────────────────────────────────────────
Step 6: t=5.0 → t=6.0
───────────────────────────────────────────────────────────

【Python】env.step(action=25)  # 分配 Cloudlet 2 到 VM 24
    ↓
    动作执行:
    ├─ Cloudlet 2 (pes=4) → VM 24 (pes=4) ✓
    └─ 开始执行
    ↓
    推进时间: t → 6.0
    ↓
    奖励: -0.24
    ↓ Py4J
【Python】收到 (obs, reward=-0.24, done=False, info)

───────────────────────────────────────────────────────────
... 继续直到所有任务完成 ...
───────────────────────────────────────────────────────────

Step 11: t=10.0 → t=11.0 (所有任务完成)
    ↓
    推进时间:
    ├─ Cloudlet 2 完成
    ├─ Cloudlet 3 完成
    └─ 队列清空
    ↓
    检查终止:
    ├─ waiting_cloudlets = 0
    ├─ cloudletsQueue 为空
    └─ terminated = True ✓
    ↓ Py4J
【Python】收到 (obs, reward=-0.24, done=True, info)

═══════════════════════════════════════════════════════════
Episode 结束
═══════════════════════════════════════════════════════════

统计:
- Episode 长度: 11 steps
- 总奖励: -4.14
- 完成任务: 3
- 平均等待时间: 0.83 秒
- 平均执行时间: 2.50 秒

保存到 monitor.csv:
-4.14,11,32.5,0.0,-0.2375,0.0,0.0,True,False,35,11.0

【Python】开始新 Episode...
```

---

## 总结

### 📊 Java 端架构总结

```
┌─────────────────────────────────────┐
│   Main.java (启动 Gateway Server)    │
└─────────────────┬───────────────────┘
                  ↓
┌─────────────────────────────────────┐
│   RLGateway.java (RL 接口)          │
│   - configureSimulation()           │
│   - reset()                         │
│   - step()                          │
│   - calculateReward()               │
└─────────────────┬───────────────────┘
                  ↓
┌─────────────────────────────────────┐
│   SimulationCore.java (模拟核心)    │
│   - resetSimulation()               │
│   - runOneTimestep()                │
│   - getCurrentState()               │
└─────────────────┬───────────────────┘
                  ↓
┌─────────────────────────────────────┐
│   CloudSim Plus (模拟引擎)          │
│   ├─ Datacenter                     │
│   │   ├─ Host × 32                  │
│   │   └─ VM × 35                    │
│   └─ LocalBroker                    │
│       └─ Cloudlet 队列               │
└─────────────────────────────────────┘
```

### 🔑 关键文件速查

| 文件 | 作用 | 核心方法 |
|------|------|----------|
| `Main.java` | 入口 | `main()` |
| `RLGateway.java` | RL 接口 | `configureSimulation()`, `reset()`, `step()` |
| `SimulationCore.java` | 模拟核心 | `resetSimulation()`, `runOneTimestep()` |
| `SimulationSettings.java` | 配置 | 构造函数解析参数 |
| `LocalBroker.java` | 任务调度 | `assignCloudletToVm()` |
| `DatacenterSetup.java` | 资源创建 | `createDatacenter()`, `createHost()`, `createVm()` |
| `WorkloadFileReader.java` | 工作负载 | `generateDescriptors()` |
| `CloudletDescriptor.java` | 任务描述 | `toCloudlet()` |
| `LocalObservationState.java` | 状态 | Getter 方法 |
| `SimulationStepResult.java` | 结果 | Getter 方法 |

---

**Java 端设计完成！** 🎉

*这份文档详细讲解了 Java 端所有核心文件的设计和实现。结合 Python 端文档，你现在应该完全理解整个实验系统的架构了！*
