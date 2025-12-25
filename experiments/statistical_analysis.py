import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import f_oneway
from utils.parameter_config import PARAMS

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

def load_all_results():
    """加载AQL+基线结果，合并为可视化数据源"""
    aql_df = pd.read_csv("../results/aql_results.csv")
    baseline_df = pd.read_csv("../results/baseline_results.csv")
    combined_df = pd.concat([aql_df, baseline_df], ignore_index=True)
    return combined_df

def plot_fig4(combined_df):
    """生成图4：三种覆盖类型对比（AQL/QL/随机测试）"""
    plt.figure(figsize=(10, 6))
    coverage_types = ["statement_coverage(%)", "branch_coverage(%)", "exception_coverage(%)"]
    coverage_labels = ["语句覆盖度(%)", "分支覆盖度(%)", "异常路径覆盖度(%)"]
    algorithms = ["AQL", "Q-Learning", "Random Testing"]
    x = np.arange(len(coverage_types))
    width = 0.25

    # 计算每种算法的覆盖度均值
    for i, algo in enumerate(algorithms):
        algo_data = combined_df[combined_df["algorithm"] == algo]
        means = [algo_data[ct].mean() for ct in coverage_types]
        plt.bar(x + (i-1)*width, means, width, label=algo, color=PARAMS["plot_colors"][algo])

    # 图表样式
    plt.xlabel("覆盖类型")
    plt.ylabel("覆盖度(%)")
    plt.title("图4：三种算法的覆盖度对比（n=30）")
    plt.xticks(x, coverage_labels)
    plt.legend()
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig("../results/plots/fig4_coverage_comparison.png", dpi=300)
    plt.close()
    print("图4已生成")

def plot_fig5a(combined_df):
    """生成图5a：不同负载下的CPU利用率对比"""
    plt.figure(figsize=(10, 6))
    load_scenarios = PARAMS["load_scenarios"]
    algorithms = ["AQL", "Q-Learning", "Random Testing"]
    x = np.arange(len(load_scenarios))
    width = 0.25

    for i, algo in enumerate(algorithms):
        algo_data = combined_df[combined_df["algorithm"] == algo]
        means = [algo_data[algo_data["load_scenario"] == s]["avg_cpu_usage(%)"].mean() for s in load_scenarios]
        plt.bar(x + (i-1)*width, means, width, label=algo, color=PARAMS["plot_colors"][algo])

    plt.xlabel("负载场景")
    plt.ylabel("CPU利用率(%)")
    plt.title("图5a：不同负载场景下的CPU利用率对比（n=30）")
    plt.xticks(x, load_scenarios)
    plt.legend()
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig("../results/plots/fig5a_cpu_load.png", dpi=300)
    plt.close()
    print("图5a已生成")

def plot_fig5b(combined_df):
    """生成图5b：不同负载下的内存利用率对比"""
    plt.figure(figsize=(10, 6))
    load_scenarios = PARAMS["load_scenarios"]
    algorithms = ["AQL", "Q-Learning", "Random Testing"]
    x = np.arange(len(load_scenarios))
    width = 0.25

    for i, algo in enumerate(algorithms):
        algo_data = combined_df[combined_df["algorithm"] == algo]
        means = [algo_data[algo_data["load_scenario"] == s]["memory_usage(%)"].mean() for s in load_scenarios]
        plt.bar(x + (i-1)*width, means, width, label=algo, color=PARAMS["plot_colors"][algo])

    plt.xlabel("负载场景")
    plt.ylabel("内存利用率(%)")
    plt.title("图5b：不同负载场景下的内存利用率对比（n=30）")
    plt.xticks(x, load_scenarios)
    plt.legend()
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig("../results/plots/fig5b_memory_load.png", dpi=300)
    plt.close()
    print("图5b已生成")

def plot_fig6a(combined_df):
    """生成图6a：漏洞检测数对比（真阳性/假阳性）"""
    plt.figure(figsize=(10, 6))
    algorithms = ["AQL", "Q-Learning", "Random Testing"]
    metrics = ["true_positives", "false_positives"]
    metric_labels = ["真阳性(TP)", "假阳性(FP)"]
    x = np.arange(len(algorithms))
    width = 0.25

    for i, metric in enumerate(metrics):
        means = [combined_df[combined_df["algorithm"] == algo][metric].mean() for algo in algorithms]
        plt.bar(x + (i-0.5)*width, means, width, label=metric_labels[i], color=["#1f77b4", "#ff7f0e"][i])

    plt.xlabel("算法")
    plt.ylabel("检测数")
    plt.title("图6a：漏洞检测数对比（n=30）")
    plt.xticks(x, algorithms)
    plt.legend()
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig("../results/plots/fig6a_detections.png", dpi=300)
    plt.close()
    print("图6a已生成")

def plot_fig6b(combined_df):
    """生成图6b：总检测数对比（TP+FP）"""
    plt.figure(figsize=(10, 6))
    algorithms = ["AQL", "Q-Learning", "Random Testing"]
    x = np.arange(len(algorithms))
    width = 0.5

    means = [combined_df[combined_df["algorithm"] == algo]["total_detections"].mean() for algo in algorithms]
    plt.bar(x, means, width, color=[PARAMS["plot_colors"][algo] for algo in algorithms])

    # 标注数值（图6b）
    for i, mean in enumerate(means):
        plt.text(x[i], mean + 0.1, f"{mean:.1f}", ha='center', va='bottom')

    plt.xlabel("算法")
    plt.ylabel("总检测数")
    plt.title("图6b：总检测数对比（n=30）")
    plt.xticks(x, algorithms)
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig("../results/plots/fig6b_total_detections.png", dpi=300)
    plt.close()
    print("图6b已生成")

def plot_fig7(combined_df):
    """生成图7：不同响应场景下的响应时间对比"""
    plt.figure(figsize=(10, 6))
    response_scenarios = PARAMS["response_scenarios"]
    algorithms = ["AQL", "Q-Learning", "Random Testing"]
    x = np.arange(len(response_scenarios))
    width = 0.25

    for i, algo in enumerate(algorithms):
        algo_data = combined_df[combined_df["algorithm"] == algo]
        means = [algo_data[algo_data["response_scenario"] == s]["avg_response_time(ms)"].mean() for s in response_scenarios]
        plt.bar(x + (i-1)*width, means, width, label=algo, color=PARAMS["plot_colors"][algo])

    plt.xlabel("响应场景")
    plt.ylabel("响应时间(ms)")
    plt.title("图7：不同响应场景下的响应时间对比（n=30）")
    plt.xticks(x, response_scenarios)
    plt.legend()
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig("../results/plots/fig7_response_time.png", dpi=300)
    plt.close()
    print("图7已生成")

def anova_analysis(combined_df):
    """ANOVA统计检验（保留，验证显著性）"""
    metrics = ["statement_coverage(%)", "avg_cpu_usage(%)", "avg_response_time(ms)", "true_positives"]
    anova_results = []

    for metric in metrics:
        aql_data = combined_df[combined_df["algorithm"] == "AQL"][metric]
        ql_data = combined_df[combined_df["algorithm"] == "Q-Learning"][metric]
        rt_data = combined_df[combined_df["algorithm"] == "Random Testing"][metric]
        f_stat, p_value = f_oneway(aql_data, ql_data, rt_data)
        anova_results.append({
            "metric": metric,
            "F_statistic": round(f_stat, 2),
            "p_value": round(p_value, 4),
            "significant(p<0.01)": "Yes" if p_value < 0.01 else "No"
        })

    anova_df = pd.DataFrame(anova_results)
    anova_df.to_csv("../results/anova_statistics.csv", index=False)
    print("ANOVA统计结果已保存")

if __name__ == "__main__":
    # 加载合并数据
    combined_results = load_all_results()
    # 生成图4-7
    plot_fig4(combined_results)
    plot_fig5a(combined_results)
    plot_fig5b(combined_results)
    plot_fig6a(combined_results)
    plot_fig6b(combined_results)
    plot_fig7(combined_results)
    # ANOVA检验
    anova_analysis(combined_results)
    print("\n所有图表生成完成！结果保存在 results/plots/ 目录")

