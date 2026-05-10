"""
隐私保护的学生画像模块 — 在 AWDP 基础上管理学生画像访问

提供对学生画像中敏感字段的脱敏、加噪访问控制，
支持多级隐私保护等级（高/中/低）。
"""

import logging
from typing import Any, Dict, List, Optional

import numpy as np

from .awdp_core import AdaptiveWeightedDP

logger = logging.getLogger(__name__)


# 隐私保护等级对应的默认 ε 值
PRIVACY_LEVEL_EPSILON = {
    "high": 0.5,     # 强保护，高噪声
    "medium": 1.0,    # 中等保护
    "low": 2.0,       # 弱保护，低噪声
}

# 各字段的隐私敏感度标记
SENSITIVE_FIELDS = {
    "name": "high",
    "id": "high",
    "career_goal": "medium",
    "interests": "medium",
    "skill_level": "medium",
    "courses_taken": "low",
    "major": "low",
    "grade": "low",
}


class StudentProfileProtector:
    """
    学生画像隐私保护器

    根据隐私保护等级和字段敏感度，对被访问的学生画像
    数据进行自适应脱敏和加噪保护。
    """

    def __init__(
        self,
        default_privacy_level: str = "medium",
        awdp_instance: Optional[AdaptiveWeightedDP] = None,
    ):
        """
        初始化

        Args:
            default_privacy_level: 默认隐私保护等级
            awdp_instance:         AWDP 实例（None 则自动创建）
        """
        self._privacy_level = default_privacy_level
        self._awdp = awdp_instance or AdaptiveWeightedDP(
            epsilon=PRIVACY_LEVEL_EPSILON.get(default_privacy_level, 1.0)
        )

    def set_privacy_level(self, level: str):
        """
        设置隐私保护等级

        Args:
            level: "high" / "medium" / "low"
        """
        if level not in PRIVACY_LEVEL_EPSILON:
            raise ValueError(f"无效隐私等级: {level}，可选: high/medium/low")

        self._privacy_level = level
        self._awdp.reset_privacy_budget(PRIVACY_LEVEL_EPSILON[level])
        logger.info(f"隐私保护等级已设为: {level}")

    def protect_profile(self, profile: Dict[str, Any]) -> Dict[str, Any]:
        """
        保护学生画像数据

        对数值型字段：使用 AWDP 加噪
        对文本型字段：脱敏/泛化

        Args:
            profile: 原始学生画像

        Returns:
            保护后的学生画像
        """
        protected = {}

        for field, value in profile.items():
            field_sensitivity = SENSITIVE_FIELDS.get(field, "medium")

            # 根据字段敏感度和全局隐私等级决定处理方式
            if self._should_mask(field_sensitivity):
                protected[field] = self._mask_field(field, value)
            elif isinstance(value, (int, float, np.ndarray)) and field_sensitivity != "low":
                # 数值敏感字段 → AWDP 加噪
                noisy, _ = self._awdp.add_noise(np.array([float(value)]))
                protected[field] = float(noisy[0])
            elif isinstance(value, dict):
                # 嵌套字典 → 递归保护
                protected[field] = self.protect_profile(value)
            elif isinstance(value, list):
                # 列表字段 → 泛化处理
                protected[field] = self._generalize_list(value)
            else:
                protected[field] = value

        return protected

    def _should_mask(self, field_sensitivity: str) -> bool:
        """判断是否需要对字段进行掩码处理"""
        levels = ["low", "medium", "high"]
        field_level = levels.index(field_sensitivity)
        current_level = levels.index(self._privacy_level)
        # 字段敏感度 ≥ 当前隐私等级 → 掩码
        return field_level >= current_level

    def _mask_field(self, field: str, value: Any) -> Any:
        """对字段进行脱敏"""
        if field == "name":
            # 姓名 → 保留姓氏
            if isinstance(value, str) and len(value) > 1:
                return value[0] + "*"
            return "***"
        elif field == "id":
            # ID → 仅保留后4位
            if isinstance(value, str) and len(value) > 4:
                return "****" + value[-4:]
            return "****"
        elif field == "career_goal":
            # 职业目标 → 保留大方向
            return f"行业:{value}" if value else "未填写"
        else:
            return "***"

    def _generalize_list(self, value: List) -> List:
        """对列表字段做泛化处理"""
        if len(value) <= 2:
            return value
        # 超过2项时泛化为第一项+"等N项"
        return [value[0], f"等{len(value)}项"]

    def get_budget_summary(self) -> Dict[str, Any]:
        """获取隐私预算使用摘要"""
        summary = self._awdp.get_budget_summary()
        summary["privacy_level"] = self._privacy_level
        return summary
