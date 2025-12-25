import numpy as np
import pandas as pd
from core.aql_algorithm import AdaptiveQLearning
from core.test_environment import EmbeddedEnv
from utils.parameter_config import PARAMS
import os

# ===================== 基础配置（保证结果目录自动生成） =====================
# 创建结果输出目录（兼容可视化图表存储）
os.makedirs("../results", exist_ok=True)
os.makedirs("../results/plots", exist_ok=True)

def run_aql_experiment():
    """
    运行AQL算法实验（核心功能：图4-7的所有维度 + 兼容传统干扰场景）
    覆盖维度：
    - 负载场景（图5a/5b）：Light Load/High CPU Load/High Memory Load
    - 响应场景（图7）：Vulnerability Scan/DDoS Attack
    - 干扰场景（兼容旧版）：正常/DDOS攻击/电压波动
    输出指标：覆盖图4/5a/5b/6a/6b/7的所有核心字段
    """
    # 1. 初始化AQL算法和嵌入式测试环境
    aql = AdaptiveQLearning()
    env = EmbeddedEnv()
    experiment_results = []

    # 2. 定义场景组合（负载+响应+干扰，全覆盖图表/传统场景）
    # 2.1 负载场景（图5a/5b的x轴维度）
    load_scenarios = PARAMS["load_scenarios"]
    # 2.2 响应场景（图7的x轴维度）
    response_scenarios = PARAMS["response_scenarios"]
    # 2.3 干扰场景（兼容旧版，补充实验完整性）
    disturbance_scenarios = [
        ("normal", False, False),          # 无干扰
        ("ddos_attack", True, False),      # DDOS攻击干扰
        ("voltage_fluctuation", False, True)  # 电压波动干扰
    ]

    # 3. 遍历所有场景组合（保证结果维度全覆盖）
    for load_scenario in load_scenarios:
        # 设置当前负载场景（图5a/5b的负载初始化逻辑）
        env.set_load_scenario(load_scenario)
        
        for response_scenario in response_scenarios:
            # 设置当前响应场景（图7的响应时间修正逻辑）
            env.set_response_scenario(response_scenario)
            
            for dist_name, ddos_active, voltage_fluct_active in disturbance_scenarios:
                # 启用/禁用干扰
                env.ddos_active = ddos_active
                env.voltage_fluctuation_active = voltage_fluct_active

                # 4. 执行30轮独立实验（文档要求的统计显著性）
                for episode in range(PARAMS["episodes"]):
                    # 重置环境状态（保证每轮实验独立）
                    state_idx = env.reset()
                    total_reward = 0.0  # 累计奖励
                    step_count = 0       # 累计步数
                    done = False         # 实验终止标记

                    # 5. 单轮实验核心循环（AQL算法执行逻辑）
                    while not done:
                        # 5.1 状态感知：获取当前系统资源/故障状态
                        env_state = env.step("functional")  # 初始动作触发状态更新
                        cpu_usage = env_state["cpu_usage"]
                        ram_usage = env_state["ram_usage"]
                        remaining_time = env.remaining_time
                        fault_count = env_state["fault_count"]
                        
                        # 5.2 动态参数调整（AQL核心创新点：资源/时间自适应）
                        aql.update_parameters(cpu_usage, ram_usage, remaining_time)
                        
                        # 5.3 动作选择（ε-贪心策略，平衡探索/利用）
                        action_idx = aql.select_action(state_idx, fault_count)
                        action_type = aql.action_space[action_idx]

                        # 5.4 执行测试动作（传入algorithm=AQL，触发漏洞检测逻辑）
                        # 关键：图6a/6b的真阳性/假阳性计算
                        step_result = env.step(action_type, algorithm="AQL")
                        
                        # 5.5 提取动作执行后的反馈（更新状态/计算奖励）
                        next_state_idx = step_result["state_idx"]
                        coverage_gain = step_result["coverage_gain"]  # 覆盖度增益
                        response_time = step_result["response_time"]  # 响应时间（图7）
                        deadline_miss = step_result["deadline_miss"]  # 截止期错过标记
                        coverage_metrics = step_result["coverage_metrics"]  # 覆盖度指标（图4）
                        done = step_result["done"]  # 实验终止判断（覆盖度≥95%/时间耗尽）

                        # 5.6 计算奖励（AQL核心：覆盖+资源+延迟多目标优化）
                        reward = aql.calculate_reward(coverage_gain, cpu_usage, ram_usage, response_time)
                        # 5.7 更新Q表（强化学习核心：价值迭代）
                        aql.update_q_table(state_idx, action_idx, reward, next_state_idx)

                        # 5.8 累计数据（单轮实验）
                        total_reward += reward
                        step_count += 1
                        state_idx = next_state_idx

                    # 6. 记录单轮实验结果（图4-7的可视化字段）
                    episode_data = {
                        # 基础标识字段（多算法对比/场景筛选）
                        "algorithm": "AQL",                  # 算法名（图4/5/6/7对比）
                        "episode": episode + 1,              # 实验轮次
                        "load_scenario": load_scenario,      # 负载场景（图5a/5b）
                        "response_scenario": response_scenario,  # 响应场景（图7）
                        "disturbance_scenario": dist_name,   # 干扰场景（兼容旧版）
                        
                        # 覆盖度指标（图4）
                        "statement_coverage(%)": coverage_metrics["statement_coverage"],
                        "branch_coverage(%)": coverage_metrics["branch_coverage"],
                        "exception_coverage(%)": coverage_metrics["exception_coverage"],
                        
                        # 资源利用率指标（图5a/5b）
                        "avg_cpu_usage(%)": round(cpu_usage * 100, 1),  # CPU利用率（图5a）
                        "memory_usage(%)": round(step_result["memory_usage"] * 100, 1),  # 内存利用率（图5b）
                        
                        # 响应时间指标（图7）
                        "avg_response_time(ms)": round(response_time, 1),
                        
                        # 漏洞检测指标（图6a/6b）
                        "true_positives": step_result["true_positives"],    # 真阳性（TP）
                        "false_positives": step_result["false_positives"],  # 假阳性（FP）
                        "total_detections": step_result["total_detections"],# 总检测数（TP+FP）
                        
                        # 实验过程指标（辅助验证）
                        "total_steps": step_count,
                        "total_reward": round(total_reward, 3)
                    }
                    experiment_results.append(episode_data)
                    
                    # 实时打印进度（提升实验可监控性）
                    print(f"轮次 {episode+1:2d} | 负载：{load_scenario} | 响应：{response_scenario} | 干扰：{dist_name} | 语句覆盖：{coverage_metrics['statement_coverage']:.1f}%")

    # 7. 保存实验结果（CSV格式，直接作为可视化数据源）
    results_df = pd.DataFrame(experiment_results)
    results_df.to_csv("../results/aql_results.csv", index=False)
    
    # 8. 返回结果（便于后续批量分析）
    return results_df

# ===================== 主函数（执行实验） =====================
if __name__ == "__main__":
    # 打印实验开始提示
    print("===== 启动AQL算法实验（图4-7全维度） =====")
    print(f"实验配置：{PARAMS['episodes']}轮/场景 × {len(PARAMS['load_scenarios'])}负载 × {len(PARAMS['response_scenarios'])}响应 × 3干扰 = {PARAMS['episodes']*len(PARAMS['load_scenarios'])*len(PARAMS['response_scenarios'])*3}轮总实验")
    
    # 执行核心实验
    final_results = run_aql_experiment()
    
    # 打印实验完成提示
    print("\n===== AQL实验执行完成 =====")
    print(f"结果文件路径：results/aql_results.csv")
    print(f"结果维度：{final_results.shape[0]}行 × {final_results.shape[1]}列")
    print(f"核心验证：语句覆盖度均值 = {final_results['statement_coverage(%)'].mean():.1f}%（应≈92%，文档结论）")
    print(f"核心验证：AQL假阳性数均值 = {final_results['false_positives'].mean():.1f}（应=0，图6a特征）")




