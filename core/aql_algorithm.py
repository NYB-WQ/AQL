import numpy as np
from utils.parameter_config import PARAMS

class AdaptiveQLearning:
    def __init__(self):
        # 状态空间与动作空间（文档3.2、3.3节）
        self.state_dim = 192  # 四维状态离散化后总数
        self.action_space = ["functional", "performance", "security", "compatibility", "reliability"]
        self.action_dim = len(self.action_space)
        
        # 初始化Q表（文档3.6节伪代码步骤2）
        self.Q_table = np.zeros((self.state_dim, self.action_dim))
        
        # 动态参数（初始值取自文档Table 1）
        self.alpha = PARAMS["alpha"]["low_load"]  # 学习率：初始0.5
        self.gamma = PARAMS["gamma"]["sufficient_resource"]  # 折扣因子：初始0.9
        self.epsilon = PARAMS["epsilon"]["low_load"]  # 探索率：初始0.1
        
        # 奖励函数权重（初始值）
        self.w_coverage = PARAMS["w_coverage"]["low_load"]
        self.w_cpu = PARAMS["w_cpu"]["low_load"]
        self.w_memory = PARAMS["w_memory"]["low_load"]
        self.beta = PARAMS["beta"]["sufficient_time"]
        
        # 时间窗口（文档3.5.1节）
        self.window_size = PARAMS["time_window"]["normal"]  # 初始10秒
        self.cpu_high_threshold = PARAMS["cpu_high_load_threshold"] / 100  # 70%

    def update_parameters(self, cpu_usage, ram_usage, remaining_time):
        """动态调整参数（对应文档3.4、3.5节）"""
        # 1. 调整时间窗口大小
        if cpu_usage >= self.cpu_high_threshold:
            self.window_size = PARAMS["time_window"]["high_load"]  # 高负载：10ms
        else:
            self.window_size = PARAMS["time_window"]["normal"]  # 正常负载：10秒
        
        # 2. 调整学习率α和折扣因子γ
        if cpu_usage > 0.8 or ram_usage > 0.85:  # 资源受限（CPU>80%或内存>85%）
            self.alpha = PARAMS["alpha"]["high_load"]  # 0.1（抑制策略波动）
            self.gamma = PARAMS["gamma"]["constrained_resource"]  # 0.3（侧重短期稳定）
            self.epsilon = PARAMS["epsilon"]["high_load"]  # 0.3（增加探索）
        else:  # 资源充足
            self.alpha = PARAMS["alpha"]["low_load"]  # 0.5（加速收敛）
            self.gamma = PARAMS["gamma"]["sufficient_resource"]  # 0.9（侧重长期覆盖）
            self.epsilon = PARAMS["epsilon"]["low_load"]  # 0.1（侧重利用）
        
        # 3. 调整奖励函数权重
        if cpu_usage < 0.5:  # 低负载（CPU<50%）：优先覆盖
            self.w_coverage = PARAMS["w_coverage"]["low_load"]  # 0.8
            self.w_cpu = PARAMS["w_cpu"]["low_load"]  # 0.2
            self.w_memory = PARAMS["w_memory"]["low_load"]  # 0.2
        elif cpu_usage >= self.cpu_high_threshold:  # 高负载：优先资源节约
            self.w_coverage = PARAMS["w_coverage"]["high_load"]  # 0.3
            self.w_cpu = PARAMS["w_cpu"]["high_load"]  # 0.6
            self.w_memory = PARAMS["w_memory"]["high_load"]  # 0.6
        
        # 4. 调整延迟惩罚系数β（剩余时间紧张时）
        if remaining_time < PARAMS["beta"]["time_threshold"] / 1000.0:  # 剩余时间<10ms
            self.beta = PARAMS["beta"]["tight_time"]  # 0.5（抑制高延迟测试）
        else:
            self.beta = PARAMS["beta"]["sufficient_time"]  # 0.1

    def select_action(self, state_idx, fault_count):
        """选择测试动作（文档3.3节ε-贪婪策略+异常触发逻辑）"""
        # 优先触发可靠性测试（连续异常≥3次）
        if fault_count >= PARAMS["fault_threshold"]:
            return self.action_space.index("reliability")
        
        # ε-贪婪策略
        if np.random.uniform(0, 1) < self.epsilon:
            return np.random.choice(self.action_dim)  # 探索：随机选择
        else:
            return np.argmax(self.Q_table[state_idx])  # 利用：选择Q值最大动作

    def calculate_reward(self, coverage_gain, cpu_usage, ram_usage, response_time):
        """多目标奖励函数（文档3.4.1节公式2）"""
        R_coverage = self.w_coverage * coverage_gain
        R_resource = -(self.w_cpu * cpu_usage + self.w_memory * ram_usage)
        R_latency = -self.beta * (response_time / 100)  # 归一化响应时间（ms→[0,1]）
        return R_coverage + R_resource + R_latency

    def update_q_table(self, state_idx, action_idx, reward, next_state_idx):
        """更新Q表（文档3.4.3节公式4）"""
        max_next_q = np.max(self.Q_table[next_state_idx])
        self.Q_table[state_idx, action_idx] += self.alpha * (
            reward + self.gamma * max_next_q - self.Q_table[state_idx, action_idx]
        )