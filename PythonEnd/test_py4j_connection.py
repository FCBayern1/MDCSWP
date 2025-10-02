#!/usr/bin/env python3
"""
测试py4j连接的脚本
演示如何连接Java端并进行基本交互
"""

import time
import numpy as np
from py4j.java_gateway import JavaGateway, GatewayParameters
import logging

# 设置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def test_connection():
    """测试与Java端的连接"""

    logger.info("开始连接Java端...")

    try:
        # 创建网关连接
        gateway = JavaGateway(
            gateway_parameters=GatewayParameters(
                port=25333,  # Java端口
                auto_convert=True  # 自动类型转换
            )
        )

        # 获取入口点（RLGateway实例）
        rl_gateway = gateway.entry_point

        logger.info("成功连接到Java端!")

        # 测试Java端是否响应
        gateway.jvm.System.out.println("Python客户端已连接!")

        return gateway, rl_gateway

    except Exception as e:
        logger.error(f"连接失败: {e}")
        return None, None

def configure_simulation(gateway, rl_gateway):
    """配置仿真环境"""

    logger.info("配置仿真参数...")

    # 创建Java HashMap
    params = gateway.jvm.java.util.HashMap()

    # 设置参数
    params.put("dc_num", 5)  # 5个数据中心
    params.put("hosts_per_dc", 20)  # 每个DC 20台主机
    params.put("cloudlets", 1000)  # 1000个任务
    params.put("vms_per_dc", 40)  # 每个DC 40个VM
    params.put("max_steps", 500)  # 最大步数

    # 配置仿真
    rl_gateway.configureSimulation(params)

    logger.info("仿真配置完成!")

def test_reset(rl_gateway):
    """测试重置功能"""

    logger.info("测试环境重置...")

    # 重置环境
    reset_result = rl_gateway.reset(42)  # seed=42

    # 获取初始观察
    global_obs = reset_result.getGlobalObservation()

    # 打印观察状态信息
    logger.info(f"数据中心数量: {len(global_obs.getDcWindPower())}")
    logger.info(f"待处理任务数: {global_obs.getTotalPendingCloudlets()}")
    logger.info(f"全局绿色能源比例: {global_obs.getGlobalGreenRatio():.2%}")

    return global_obs

def test_global_step(rl_gateway):
    """测试全局调度步骤"""

    logger.info("测试全局调度...")

    # 执行一个全局步骤（选择数据中心0）
    step_result = rl_gateway.stepGlobal(0)

    # 获取结果
    obs = step_result.getObservation()
    reward = step_result.getReward()
    done = step_result.isTerminated()
    info = step_result.getInfo()

    logger.info(f"奖励: {reward:.2f}")
    logger.info(f"是否结束: {done}")
    logger.info(f"成功: {step_result.isSuccess()}")
    logger.info(f"风能利用率: {step_result.getWindUtilization():.2%}")

    return obs, reward, done

def test_local_step(rl_gateway):
    """测试本地VM调度"""

    logger.info("测试本地VM调度...")

    # 在数据中心0中选择VM 0
    step_result = rl_gateway.stepLocal(0, 0)

    # 获取结果
    obs = step_result.getObservation()
    reward = step_result.getReward()

    logger.info(f"本地奖励: {reward:.2f}")
    logger.info(f"DC风电比例: {obs.getDcWindRatio():.2%}")
    logger.info(f"队列长度: {obs.getDcQueueLength()}")

    return obs, reward

def process_observation_to_numpy(global_obs):
    """将Java观察状态转换为numpy数组"""

    # 获取各个数组
    dc_wind_power = np.array(global_obs.getDcWindPower())
    dc_utilization = np.array(global_obs.getDcUtilization())
    dc_queue_length = np.array(global_obs.getDcQueueLength())

    # 组合特征
    features = {
        'dc_wind_power': dc_wind_power,
        'dc_utilization': dc_utilization,
        'dc_queue_length': dc_queue_length,
        'next_cloudlet_mi': global_obs.getNextCloudletMI(),
        'next_cloudlet_pes': global_obs.getNextCloudletPEs()
    }

    logger.info("观察状态已转换为numpy数组")
    logger.info(f"数据中心风力: {dc_wind_power}")
    logger.info(f"数据中心利用率: {dc_utilization}")

    return features

def run_episode(rl_gateway, max_steps=100):
    """运行一个完整的episode"""

    logger.info(f"开始运行episode (最大{max_steps}步)...")

    # 重置环境
    reset_result = rl_gateway.reset(np.random.randint(0, 10000))
    total_reward = 0

    for step in range(max_steps):
        # 随机选择一个数据中心
        action = np.random.randint(0, 5)

        # 执行步骤
        step_result = rl_gateway.stepGlobal(action)

        # 累计奖励
        reward = step_result.getReward()
        total_reward += reward

        # 检查是否结束
        if step_result.isTerminated():
            logger.info(f"Episode在第{step}步结束")
            break

        if step % 20 == 0:
            logger.info(f"步骤 {step}: 累计奖励 = {total_reward:.2f}")

    logger.info(f"Episode完成! 总奖励: {total_reward:.2f}")
    return total_reward

def main():
    """主函数"""

    print("=" * 60)
    print("   py4j多数据中心任务调度测试")
    print("=" * 60)

    # 1. 连接Java端
    gateway, rl_gateway = test_connection()
    if not gateway:
        print("请先启动Java端: java -cp JavaEnd/target/classes Main")
        return

    try:
        # 2. 配置仿真
        configure_simulation(gateway, rl_gateway)

        # 3. 测试重置
        global_obs = test_reset(rl_gateway)

        # 4. 测试全局步骤
        obs, reward, done = test_global_step(rl_gateway)

        # 5. 测试本地步骤
        local_obs, local_reward = test_local_step(rl_gateway)

        # 6. 测试数据转换
        features = process_observation_to_numpy(obs)

        # 7. 运行一个完整episode
        total_reward = run_episode(rl_gateway, max_steps=50)

        print("\n" + "=" * 60)
        print("测试完成! py4j通信正常工作!")
        print("=" * 60)

    except Exception as e:
        logger.error(f"测试过程中发生错误: {e}")
        import traceback
        traceback.print_exc()

    finally:
        # 关闭连接
        gateway.shutdown()
        logger.info("已关闭与Java端的连接")

if __name__ == "__main__":
    main()