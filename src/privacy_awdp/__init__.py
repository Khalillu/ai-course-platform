"""
隐私保护模块 — AWDP 自适应加权差分隐私

基于自适应加权差分隐私（AWDP）算法，在学生画像特征中
自适应注入噪声，实现个性化推荐与隐私保护的智能平衡。

核心组件：
    - AdaptiveWeightedDP: AWDP 算法核心实现
    - StudentProfileProtector: 学生画像隐私保护器
"""

from .awdp_core import AdaptiveWeightedDP
from .profile_protector import StudentProfileProtector

__all__ = [
    "AdaptiveWeightedDP",
    "StudentProfileProtector",
]
