import numpy as np
import pandas as pd
from core.test_environment import EmbeddedEnv
from utils.parameter_config import PARAMS
import os

os.makedirs("../results", exist_ok=True)

def run_traditional_ql():
    """运行传统QL（场景/检测逻辑）"""
    state_dim = 192
    action_space = ["functional", "performance", "security", "compatibility", "reliability"]
    action_dim = len(action_space)
    Q_table = np.zeros((state_dim, action_dim))
    alpha = 0.3
    gamma = 0.7
    epsilon = 0.1
    w_coverage = 0.5
    w_cpu = 0.3
    w_memory = 0.3
    beta = 0.2

    env = EmbeddedEnv()
    results = []

    # 遍历所有场景
    for load_scenario in PARAMS["load_scenarios"]:
        env.set_load_scenario(load_scenario)
        for response_scenario in PARAMS["response_scenarios"]:
            env.set_response_scenario(response_scenario)
            
            for episode in range(PARAMS["episodes"]):
                state_idx = env.reset()
                total_reward = 0.0
                step_count = 0
                done = False

                while not done:
                    if np.random.uniform(0,1) < epsilon:
                        action_idx = np.random.choice(action_dim)
                    else:
                        action_idx = np.argmax(Q_table[state_idx])
                    action_type = action_space[action_idx]

                    # 执行step时传入algorithm参数（Q-Learning）
                    step_result = env.step(action_type, algorithm="Q-Learning")
                    next_state_idx = step_result["state_idx"]
                    coverage_gain = step_result["coverage_gain"]
                    cpu_usage = step_result["cpu_usage"]
                    ram_usage = step_result["ram_usage"]
                    response_time = step_result["response_time"]
                    deadline_miss = step_result["deadline_miss"]
                    coverage_metrics = step_result["coverage_metrics"]
                    done = step_result["done"]

                    reward = w_coverage * coverage_gain - (w_cpu * cpu_usage + w_memory * ram_usage) - beta * (response_time / 100)
                    max_next_q = np.max(Q_table[next_state_idx])
                    Q_table[state_idx, action_idx] += alpha * (reward + gamma * max_next_q - Q_table[state_idx, action_idx])

                    total_reward += reward
                    step_count += 1
                    state_idx = next_state_idx

                # 记录结果（与AQL字段对齐）
                results.append({
                    "algorithm": "Q-Learning",
                    "episode": episode + 1,
                    "load_scenario": load_scenario,
                    "response_scenario": response_scenario,
                    "statement_coverage(%)": coverage_metrics["statement_coverage"],
                    "branch_coverage(%)": coverage_metrics["branch_coverage"],
                    "exception_coverage(%)": coverage_metrics["exception_coverage"],
                    "avg_cpu_usage(%)": round(cpu_usage * 100, 1),
                    "memory_usage(%)": round(step_result["memory_usage"] * 100, 1),
                    "avg_response_time(ms)": round(response_time, 1),
                    "true_positives": step_result["true_positives"],
                    "false_positives": step_result["false_positives"],
                    "total_detections": step_result["total_detections"]
                })
    return pd.DataFrame(results)

def run_random_testing():
    """运行随机测试（场景/检测逻辑）"""
    env = EmbeddedEnv()
    action_space = ["functional", "performance", "security", "compatibility", "reliability"]
    results = []

    for load_scenario in PARAMS["load_scenarios"]:
        env.set_load_scenario(load_scenario)
        for response_scenario in PARAMS["response_scenarios"]:
            env.set_response_scenario(response_scenario)
            
            for episode in range(PARAMS["episodes"]):
                env.reset()
                step_count = 0
                done = False

                while not done:
                    action_type = np.random.choice(action_space)
                    # 执行step时传入algorithm参数（Random Testing）
                    step_result = env.step(action_type, algorithm="Random Testing")
                    done = step_result["done"]
                    step_count += 1

                # 记录结果（与AQL/Q-Learning字段对齐）
                coverage_metrics = step_result["coverage_metrics"]
                cpu_usage = step_result["cpu_usage"]
                response_time = step_result["response_time"]
                results.append({
                    "algorithm": "Random Testing",
                    "episode": episode + 1,
                    "load_scenario": load_scenario,
                    "response_scenario": response_scenario,
                    "statement_coverage(%)": coverage_metrics["statement_coverage"],
                    "branch_coverage(%)": coverage_metrics["branch_coverage"],
                    "exception_coverage(%)": coverage_metrics["exception_coverage"],
                    "avg_cpu_usage(%)": round(cpu_usage * 100, 1),
                    "memory_usage(%)": round(step_result["memory_usage"] * 100, 1),
                    "avg_response_time(ms)": round(response_time, 1),
                    "true_positives": step_result["true_positives"],
                    "false_positives": step_result["false_positives"],
                    "total_detections": step_result["total_detections"]
                })
    return pd.DataFrame(results)

if __name__ == "__main__":
    print("===== 运行传统QL =====")
    ql_results = run_traditional_ql()
    print("===== 运行随机测试 =====")
    rt_results = run_random_testing()

    # 合并基线结果
    baseline_df = pd.concat([ql_results, rt_results], ignore_index=True)
    baseline_df.to_csv("../results/baseline_results.csv", index=False)
    print("\n基线算法实验完成！结果已保存到 results/baseline_results.csv")

