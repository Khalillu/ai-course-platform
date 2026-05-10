"""
知识图谱推荐器 — 基于四维课程资源图谱的推荐策略

利用知识图谱中的"高校-特色课程-行业需求-学生画像"四维关联，
为每位学生推荐与其兴趣、目标行业匹配的特色课程。
"""

import logging
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


class KnowledgeGraphRecommender:
    """
    基于知识图谱的课程推荐器

    推荐策略：
    1. 行业匹配：根据学生的目标行业 → 行业相关课程
    2. 兴趣探索：根据学生的兴趣标签 → 类别相似课程
    3. 前沿推荐：优先推荐前言性评分高的课程
    4. 路径规划：考虑先修关系的课程路径推荐
    """

    def __init__(self, kg_service: Any):
        """
        初始化

        Args:
            kg_service: KnowledgeGraphService 实例
        """
        self._kg = kg_service

    def recommend(
        self, student_id: str, top_k: int = 10
    ) -> List[Dict[str, Any]]:
        """
        基于知识图谱为学生推荐课程

        Args:
            student_id: 学生 ID
            top_k:      推荐数量

        Returns:
            推荐列表
        """
        try:
            results = self._kg.recommend_courses_for_student(student_id, top_k)
            return [
                {
                    "course_id": item.get("course", {}).get("id", "unknown"),
                    "course_name": item.get("course", {}).get("name", ""),
                    "score": 0.8,
                    "reason": f"基于{item.get('from_industry', '行业')}需求推荐",
                }
                for item in results
            ]
        except Exception as e:
            logger.error(f"知识图谱推荐失败: {e}")
            return []

    def recommend_by_industry(
        self, industry_id: str, top_k: int = 10
    ) -> List[Dict[str, Any]]:
        """根据行业推荐课程"""
        try:
            courses = self._kg.get_courses_by_industry(industry_id)
            return [
                {
                    "course_id": c.get("id", ""),
                    "course_name": c.get("name", ""),
                    "score": c.get("frontier_score", 0.5),
                    "reason": "行业需求匹配",
                }
                for c in courses[:top_k]
            ]
        except Exception as e:
            logger.error(f"行业推荐失败: {e}")
            return []
