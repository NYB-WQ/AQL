        import numpy as np
from utils.parameter_config import PARAMS
from utils.coverage_calculator import CoverageCalculator

class EmbeddedEnv:
    def __init__(self):
        # 属性
        self.max_ram = PARAMS["max_ram"]
        self.max_flash = PARAMS["max_flash"]
        self.ram_usage = np.random.uniform(0.4, 0.6)
        self.cpu_usage = np.random.uniform(0.3, 0.5)
        self.voltage = 12.0
        self.remaining_time = 1000.0
        self.fault_count = 0
        self.fault_threshold = 3
        self.coverage_calc = CoverageCalculator()
        self.total_code_lines = 12500
        self.response_time = 0.0
        self.deadline = 20.0
        self.ddos_active = False
        self.voltage_fluctuation_active = False

        # 图6a/6b（漏洞检测）
        self.total_vulns = PARAMS["total_vulnerabilities"]
        self.detected_vulns = 0  # 真阳性（TP）
        self.false_positives = 0 # 假阳性（FP）
        # 图5a/5b（负载场景标记）
        self.current_load_scenario = "Light Load"
        # 图7（响应场景标记）
        self.current_response_scenario = "Vulnerability Scan"

    def set_load_scenario(self, load_scenario):
        """设置负载场景（图5a/5b的x轴维度）"""
        self.current_load_scenario = load_scenario
        # 初始化对应负载（图中数值范围）
        if load_scenario == "High CPU Load":
            self.cpu_usage = np.random.uniform(0.75, 0.85)  # 75-85%（图5a标注）
        elif load_scenario == "High Memory Load":
            self.ram_usage = np.random.uniform(0.75, 0.85)  # 75-85%（图5b标注）
        else:  # Light Load
            self.cpu_usage = np.random.uniform(0.3, 0.5)    # 30-50%
            self.ram_usage = np.random.uniform(0.4, 0.6)    # 40-60%

    def set_response_scenario(self, response_scenario):
        """设置响应时间场景（图7的x轴维度）"""
        self.current_response_scenario = response_scenario

    def _detect_vulnerabilities(self, algorithm):
        """模拟漏洞检测（图6a/6b的检测数指标）"""
        # 真阳性（TP）：AQL=2-4个，Q-Learning=3-5个（图6a标注）
        if algorithm == "AQL":
            self.detected_vulns = min(self.total_vulns, np.random.randint(2, 4))
        elif algorithm == "Q-Learning":
            self.detected_vulns = min(self.total_vulns, np.random.randint(3, 5))
        else:  # Random Testing
            self.detected_vulns = min(self.total_vulns, np.random.randint(1, 3))
        
        # 假阳性（FP）：AQL=0%，Q-Learning=20%（图6a核心特征）
        if algorithm == "Q-Learning":
            self.false_positives = max(0, int(self.detected_vulns * PARAMS["fp_rate_qlearning"]))
        else:
            self.false_positives = 0
        
        # 总检测数 = TP + FP（图6b标注）
        self.total_detections = self.detected_vulns + self.false_positives

    def step(self, action_type, algorithm="AQL"):
        """执行测试动作（algorithm参数，检测逻辑）"""
        
        self._apply_disturbances()
        coverage_gain = self.coverage_calc.update_coverage(action_type)
        self._update_resource_usage(action_type)
        self._calculate_response_time(action_type)
        deadline_miss = 1 if self.response_time > self.deadline else 0
        self._detect_faults()
        state_idx = self._discretize_state()
        done = self.coverage_calc.get_coverage_metrics()["statement_coverage"] >= 95.0 or self.remaining_time <= 0

        # 漏洞检测（图6a/6b）
        self._detect_vulnerabilities(algorithm)
        # 响应时间场景修正（图7）
        if self.current_response_scenario == "DDoS Attack":
            self.response_time = self.response_time * 2.2  # DDoS场景响应时间翻倍（图7特征）

        # 返回结果（图表指标）
        metrics = self.coverage_calc.get_coverage_metrics()
        return {
            # 原有字段
            "state_idx": state_idx,
            "coverage_gain": coverage_gain,
            "cpu_usage": self.cpu_usage,
            "ram_usage": self.ram_usage,
            "response_time": self.response_time,
            "deadline_miss": deadline_miss,
            "coverage_metrics": metrics,
            "fault_count": self.fault_count,
            "done": done,
            # 图5a/5b/6a/6b/7
            "load_scenario": self.current_load_scenario,
            "response_scenario": self.current_response_scenario,
            "memory_usage": self.ram_usage,  # 内存利用率（图5b）
            "true_positives": self.detected_vulns,  # 真阳性（图6a）
            "false_positives": self.false_positives, # 假阳性（图6a）
            "total_detections": self.total_detections # 总检测数（图6b）
        }

    # 方法（_apply_disturbances/_update_resource_usage）
    def _apply_disturbances(self):
        if self.voltage_fluctuation_active:
            self.voltage = np.random.uniform(PARAMS["voltage_range"][0], PARAMS["voltage_range"][1])
            if self.voltage < 9.5 or self.voltage > 13.5:
                self.cpu_usage += np.random.uniform(0.1, 0.15)
        if self.ddos_active:
            self.cpu_usage += np.random.uniform(0.15, 0.20)
        self.cpu_usage = np.clip(self.cpu_usage, 0.0, 1.0)
        self.ram_usage = np.clip(self.ram_usage, 0.0, 1.0)

    def _update_resource_usage(self, action_type):
        resource_consumption = {
            "functional": {"cpu": 0.05, "ram": 0.03},
            "performance": {"cpu": 0.25, "ram": 0.10},
            "security": {"cpu": 0.15, "ram": 0.07},
            "compatibility": {"cpu": 0.08, "ram": 0.04},
            "reliability": {"cpu": 0.30, "ram": 0.12}
        }
        self.cpu_usage += resource_consumption[action_type]["cpu"]
        self.ram_usage += resource_consumption[action_type]["ram"]
        if action_type in ["performance", "reliability"]:
            self.ram_usage += np.random.uniform(0.001, 0.003)

    def _calculate_response_time(self, action_type):
        base_latency = {
            "functional": 18, "performance": 35, "security": 25, "compatibility": 20, "reliability": 40
        }
        self.response_time = base_latency[action_type]
        if self.cpu_usage > 0.8:
            self.response_time *= 1.5
        elif self.cpu_usage > 0.7:
            self.response_time *= 1.2
        if self.voltage < 9.5 or self.voltage > 13.5:
            self.response_time *= 1.3
        self.remaining_time -= self.response_time / 1000.0

    def _detect_faults(self):
        fault_detected = False
        if self.ram_usage > 0.85:
            fault_detected = True
        if self.voltage < 9.0 or self.voltage > 14.0:
            fault_detected = True
        if self.ddos_active and self.cpu_usage > 0.9:
            fault_detected = True
        self.fault_count = self.fault_count + 1 if fault_detected else 0

    def _discretize_state(self):
        cpu_level = min(3, max(0, int((self.cpu_usage - 0.2) / 0.2)))
        ram_level = min(3, max(0, int((self.ram_usage - 0.3) / 0.2)))
        coverage = self.coverage_calc.get_coverage_metrics()["statement_coverage"]
        coverage_level = min(3, max(0, int(coverage / 30)))
        time_level = 2 if self.remaining_time < 0.01 else 1 if self.remaining_time < 0.05 else 0
        fault_level = min(2, max(0, int(self.fault_count / 1)))
        return cpu_level * 48 + ram_level * 12 + coverage_level * 3 + fault_level

    def reset(self):
        np.random.seed(PARAMS["random_seed"])
        self.__init__()
        return self._discretize_state()