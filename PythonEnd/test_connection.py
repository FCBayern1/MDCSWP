#!/usr/bin/env python3
"""
测试JavaEnd和PythonEnd的连接
运行此脚本前请确保Java端服务器已启动
"""

import sys
import os
import time
import logging

# 添加项目路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from gym_cloudsimplus.envs.loadbalancing_env import LoadBalancingEnv

# 设置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def test_connection():
    """测试与Java端的连接"""
    
    print("=" * 60)
    print("  JavaEnd ↔ PythonEnd 连接测试")
    print("=" * 60)
    
    # 配置参数
    config = {
        "gateway_host": "127.0.0.1",
        "gateway_port": 25333,
        "gateway_max_retries": 5,
        "gateway_retry_delay": 2,
        
        # 仿真参数
        "hosts_count": 4,
        "host_pes": 8,
        "initial_s_vm_count": 2,
        "initial_m_vm_count": 1,
        "initial_l_vm_count": 1,
        "large_vm_pes": 4,
        "max_episode_length": 100,
        
        # 工作负载
        "workload_mode": "CSV",
        "cloudlet_trace_file": "test_workload.csv",
        "max_cloudlets_to_create_from_workload_file": 50,
        "workload_reader_mips": 1000,
        
        # 奖励系数
        "reward_wait_time_coef": 1.0,
        "reward_unutilization_coef": 0.5,
        "reward_queue_penalty_coef": 0.3,
        "reward_invalid_action_coef": 10.0,
        
        # 其他
        "simulation_timestep": 1.0,
        "min_time_between_events": 0.1,
        "seed": 42
    }
    
    try:
        print("1. 创建环境...")
        env = LoadBalancingEnv(config_params=config, render_mode="human")
        print("   ✅ 环境创建成功")
        
        print("\n2. 重置环境...")
        obs, info = env.reset(seed=42)
        print("   ✅ 环境重置成功")
        print(f"   观察空间: {list(obs.keys())}")
        print(f"   信息: {list(info.keys())}")
        
        print("\n3. 执行几个步骤...")
        for step in range(5):
            # 随机选择动作
            action = env.action_space.sample()
            
            # 执行动作
            obs, reward, terminated, truncated, info = env.step(action)
            
            print(f"   步骤 {step+1}: 动作={action}, 奖励={reward:.2f}, 结束={terminated}, 截断={truncated}")
            
            if terminated or truncated:
                print("   Episode结束")
                break
        
        print("\n4. 测试渲染...")
        render_info = env.render()
        print("   ✅ 渲染功能正常")
        
        print("\n5. 关闭环境...")
        env.close()
        print("   ✅ 环境关闭成功")
        
        print("\n" + "=" * 60)
        print("  🎉 所有测试通过！JavaEnd ↔ PythonEnd 连接正常")
        print("=" * 60)
        
        return True
        
    except Exception as e:
        print(f"\n❌ 测试失败: {e}")
        print("\n请检查:")
        print("1. Java端服务器是否已启动:")
        print("   cd JavaEnd && start_gateway.bat")
        print("2. 端口25333是否被占用")
        print("3. 防火墙设置")
        print("4. Java和Python版本兼容性")
        
        import traceback
        traceback.print_exc()
        return False

def create_test_workload():
    """创建测试工作负载文件"""
    import csv
    
    workload_file = "test_workload.csv"
    if not os.path.exists(workload_file):
        print(f"创建测试工作负载文件: {workload_file}")
        
        with open(workload_file, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['cloudlet_id', 'arrival_time', 'length', 'pes_required', 'file_size', 'output_size'])
            
            # 生成50个测试任务
            for i in range(50):
                arrival_time = i * 0.5  # 每0.5秒到达一个任务
                length = 1000 + (i % 10) * 100  # 1000-1900 MI
                pes_required = 1 + (i % 4)  # 1-4 PEs
                file_size = 1024 + i * 10
                output_size = 512 + i * 5
                
                writer.writerow([i+1, arrival_time, length, pes_required, file_size, output_size])
        
        print(f"   ✅ 测试工作负载文件已创建: {workload_file}")
    else:
        print(f"   ✅ 测试工作负载文件已存在: {workload_file}")

if __name__ == "__main__":
    print("准备测试环境...")
    create_test_workload()
    
    print("\n开始连接测试...")
    success = test_connection()
    
    if success:
        print("\n🎉 恭喜！你的JavaEnd和PythonEnd联动已经可以正常工作了！")
        print("\n下一步:")
        print("1. 运行训练: python mnt/utils/entrypoint.py")
        print("2. 查看日志: logs/ 目录")
        print("3. 调整配置: config.yml")
    else:
        print("\n❌ 连接测试失败，请检查上述问题后重试")
    
    input("\n按回车键退出...")
