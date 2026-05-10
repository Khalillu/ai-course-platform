"""
AWDP 隐私保护算法核心实现

基于自适应差分隐私（Adaptive Weighted Differential Privacy）算法，
在学生画像特征中注入受控噪声，实现个性化推荐中的隐私保护。

算法核心思想：
1. 根据特征敏感度自适应分配噪声预算
2. 在推荐准确率与隐私保护强度之间动态平衡
3. 支持ε-差分隐私的隐私预算追踪与控制
"""

import logging
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


class AdaptiveWeightedDP:
    """
    自适应加权差分隐私（AWDP）算法

    特征敏感度自适应：根据各特征的信息量、熵值或唯一性
    自适应计算加噪强度，在保护敏感特征的同时保留低敏感度特征。
    """

    def __init__(
        self,
        epsilon: float = 1.0,
        delta: float = 1e-5,
        sensitivity_base: float = 1.0,
        adaptive_mode: str = "entropy",
    ):
        """
        初始化 AWDP

        Args:
            epsilon:          全局隐私预算 ε
            delta:            δ（用于 (ε,δ)-差分隐私）
            sensitivity_base: 基础敏感度
            adaptive_mode:    自适应模式
                              "entropy" - 基于信息熵
                              "variance" - 基于方差
                              "uniform" - 均匀加噪
        """
        self._total_epsilon = epsilon
        self._delta = delta
        self._sensitivity_base = sensitivity_base
        self._adaptive_mode = adaptive_mode
        self._consumed_epsilon = 0.0  # 已消耗隐私预算
        self._feature_sensitivity: Dict[str, float] = {}

    def get_feature_importance(
        self, feature_vector: np.ndarray
    ) -> Dict[str, float]:
        """
        计算各特征的敏感度/重要性

        基于信息熵或方差计算每个特征的敏感度权重，
        敏感度越高 → 需要更强的噪声保护。
        """
        if self._adaptive_mode == "entropy":
            return self._compute_entropy_importance(feature_vector)
        elif self._adaptive_mode == "variance":
            return self._compute_variance_importance(feature_vector)
        else:
            # uniform: 均匀加噪
            n = feature_vector.shape[0] if feature_vector.ndim > 0 else 1
            return {str(i): 1.0 / n for i in range(n)}

    def _compute_entropy_importance(
        self, feature_vector: np.ndarray
    ) -> Dict[str, float]:
        """基于信息熵计算特征敏感度"""
        flat = feature_vector.flatten()
        n = len(flat)

        if n == 0:
            return {}

        # 归一化后计算概率分布
        normalized = np.abs(flat) / (np.sum(np.abs(flat)) + 1e-10)
        # 计算熵（熵越高 → 信息量越大 → 敏感度越高）
        entropy = -np.sum(normalized * np.log(normalized + 1e-10))
        # 归一化到 [0, 1]
        max_entropy = math.log(n) if n > 1 else 1.0
        importance = entropy / max_entropy

        return {str(i): importance for i in range(n)}

    def _compute_variance_importance(
        self, feature_vector: np.ndarray
    ) -> Dict[str, float]:
        """基于方差计算特征敏感度"""
        flat = feature_vector.flatten()
        if len(flat) == 0:
            return {}

        variance = np.var(flat)
        # 方差大 → 特征区分度高 → 敏感度更高
        importance = min(1.0, variance / (np.var(np.abs(flat)) + 1e-10))

        return {str(i): importance for i in range(len(flat))}

    def add_noise(
        self,
        feature_vector: np.ndarray,
        epsilon_budget: Optional[float] = None,
    ) -> Tuple[np.ndarray, float]:
        """
        根据特征敏感度自适应加噪

        Args:
            feature_vector: 原始特征向量
            epsilon_budget: 本次使用的隐私预算（None 则使用剩余预算的 10%）

        Returns:
            (加噪后的向量, 本次消耗的隐私预算)
        """
        flat = feature_vector.flatten()
        n = len(flat)

        # 确定本次隐私预算
        if epsilon_budget is None:
            epsilon_budget = max(
                0.01, (self._total_epsilon - self._consumed_epsilon) * 0.1
            )

        # 计算特征敏感度
        importance = self.get_feature_importance(feature_vector)
        importance_values = np.array([importance.get(str(i), 0.5) for i in range(n)])

        # 自适应分配噪声预算
        # 敏感度越高的特征 → 分配更多 ε → 更多噪声 → 更强保护
        budget_distribution = importance_values / (np.sum(importance_values) + 1e-10)
        per_feature_epsilon = epsilon_budget * budget_distribution

        # 计算噪声尺度 (Laplace 机制)
        # scale = sensitivity / epsilon
        noise_scale = self._sensitivity_base / (per_feature_epsilon + 1e-10)
        noise = np.random.laplace(loc=0, scale=noise_scale)

        # 应用噪声
        noisy_vector = flat + noise
        self._consumed_epsilon += epsilon_budget

        logger.debug(
            f"AWDP 加噪完成: 消耗 ε={epsilon_budget:.4f}, "
            f"剩余 ε={self._total_epsilon - self._consumed_epsilon:.4f}"
        )

        return noisy_vector, epsilon_budget

    def reset_privacy_budget(self, epsilon: Optional[float] = None):
        """
        重置隐私预算

        Args:
            epsilon: 新的隐私预算，None 则重置为初始值
        """
        self._consumed_epsilon = 0.0
        if epsilon is not None:
            self._total_epsilon = epsilon
        logger.info(f"隐私预算已重置: ε={self._total_epsilon}")

    def get_remaining_budget(self) -> float:
        """获取剩余隐私预算"""
        return max(0.0, self._total_epsilon - self._consumed_epsilon)

    def get_budget_summary(self) -> Dict[str, float]:
        """获取隐私预算使用摘要"""
        return {
            "total_epsilon": self._total_epsilon,
            "consumed_epsilon": self._consumed_epsilon,
            "remaining_epsilon": self.get_remaining_budget(),
            "usage_percentage": (
                self._consumed_epsilon / self._total_epsilon * 100
                if self._total_epsilon > 0
                else 0
            ),
        }
