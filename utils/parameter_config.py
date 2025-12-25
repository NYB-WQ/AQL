# 对应文档Table 1 + 图4-7
PARAMS = {
    # 参数
    "w_coverage": {"low_load": 0.8, "high_load": 0.3, "threshold": 70.0},
    "w_cpu": {"low_load": 0.2, "high_load": 0.6},
    "w_memory": {"low_load": 0.2, "high_load": 0.6},
    "beta": {"tight_time": 0.5, "sufficient_time": 0.1, "time_threshold": 10.0},
    "alpha": {"low_load": 0.5, "high_load": 0.1},
    "gamma": {"sufficient_resource": 0.9, "constrained_resource": 0.3},
    "epsilon": {"low_load": 0.1, "high_load": 0.3},
    "time_window": {"normal": 10.0, "high_load": 0.01},
    "cpu_high_load_threshold": 70.0,
    "max_ram": 32768,
    "max_flash": 131072,
    "test_paths_total": 1024,
    "critical_boundaries": 32,
    "random_seed": 2024,
    "episodes": 30,
    "ddos_packets_per_second": 1000,
    "voltage_range": (9.0, 14.0),
    "voltage_step": 0.1,
    
    # 图5a/5b（负载场景）
    "load_scenarios": ["Light Load", "High CPU Load", "High Memory Load"],
    # 图6a/6b（漏洞检测）
    "total_vulnerabilities": 5,  # 总漏洞数（图表标注≤5）
    "fp_rate_qlearning": 0.2,    # Q-Learning假阳性率20%（图6a特征）
    # 图7（响应时间场景）
    "response_scenarios": ["Vulnerability Scan", "DDoS Attack"],
    # 图表配色
    "plot_colors": {
        "AQL": "#1f77b4",
        "Q-Learning": "#ff7f0e",
        "Random Testing": "#2ca02c"
    }
}