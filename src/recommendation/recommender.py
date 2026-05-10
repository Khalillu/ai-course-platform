"""
个性化选修推荐系统入口 — 统一推荐接口

融合 TextCNN 课程内容分析、协同过滤、知识图谱
和混合推荐策略，为每位学生生成个性化选修推荐列表。
"""

import logging
from typing import Any, Dict, List, Optional

import pandas as pd

logger = logging.getLogger(__name__)


class CourseRecommender:
    """
    个性化选修推荐器 — 统一推荐入口

    推荐策略融合：
    1. TextCNN: 基于课程文本内容的相似度推荐
    2. 协同过滤: 基于学生-课程交互矩阵
    3. 知识图谱: 基于图谱中的行业-课程关联
    4. 混合推荐: 加权融合以上策略
    """

    # 各推荐策略权重（可调）
    DEFAULT_WEIGHTS = {
        "textcnn": 0.25,
        "collaborative": 0.30,
        "knowledge_graph": 0.30,
        "popularity": 0.15,
    }

    def __init__(
        self,
        weights: Optional[Dict[str, float]] = None,
    ):
        """
        初始化推荐器

        Args:
            weights: 各推荐策略权重，默认按 DEFAULT_WEIGHTS
        """
        self._weights = weights or self.DEFAULT_WEIGHTS.copy()

        # 各推荐子模块（延迟初始化）
        self._textcnn_recommender = None
        self._collaborative_recommender = None
        self._kg_recommender = None

    def initialize_components(
        self,
        textcnn_model_path: Optional[str] = None,
        kg_service: Optional[Any] = None,
        interaction_matrix: Optional[pd.DataFrame] = None,
    ):
        """
        初始化各个推荐子模块

        Args:
            textcnn_model_path:   TextCNN 模型路径
            kg_service:           知识图谱服务实例
            interaction_matrix:   学生-课程交互矩阵
        """
        if textcnn_model_path:
            from .textcnn import TextCNNRecommender
            self._textcnn_recommender = TextCNNRecommender(model_path=textcnn_model_path)

        if kg_service:
            from .hybrid import KnowledgeGraphRecommender
            self._kg_recommender = KnowledgeGraphRecommender(kg_service=kg_service)

        if interaction_matrix is not None:
            from .collaborative_filtering import CollaborativeFiltering
            self._collaborative_recommender = CollaborativeFiltering(
                interaction_matrix=interaction_matrix
            )

        logger.info("推荐子模块初始化完成")

    def recommend(
        self,
        student_id: str,
        top_k: int = 10,
        exclude_taken: bool = True,
        strategy: str = "hybrid",
    ) -> List[Dict[str, Any]]:
        """
        为学生生成个性化推荐

        Args:
            student_id:    学生 ID
            top_k:         推荐数量
            exclude_taken: 是否排除已选课程
            strategy:      推荐策略（"hybrid"/"textcnn"/"collaborative"/"kg"/"popularity"）

        Returns:
            [{"course_id": "...", "course_name": "...", "score": 0.95, "reason": "..."}, ...]
        """
        if strategy == "hybrid":
            return self._hybrid_recommend(student_id, top_k, exclude_taken)
        elif strategy == "textcnn":
            return self._textcnn_recommend(student_id, top_k)
        elif strategy == "collaborative":
            return self._collaborative_recommend(student_id, top_k)
        elif strategy == "kg":
            return self._kg_recommend(student_id, top_k)
        elif strategy == "popularity":
            return self._popularity_recommend(top_k)
        else:
            raise ValueError(f"未知推荐策略: {strategy}")

    def _hybrid_recommend(
        self, student_id: str, top_k: int, exclude_taken: bool
    ) -> List[Dict[str, Any]]:
        """混合推荐：加权融合各策略结果"""
        all_scores = {}  # {course_id: total_score}

        # 收集各策略推荐结果
        strategies = {
            "textcnn": self._textcnn_recommend,
            "collaborative": self._collaborative_recommend,
            "kg": self._kg_recommend,
        }

        for name, func in strategies.items():
            weight = self._weights.get(name, 0)
            if weight == 0 or func is None:
                continue
            try:
                results = func(student_id, top_k * 2)
                for item in results:
                    course_id = item["course_id"]
                    all_scores[course_id] = (
                        all_scores.get(course_id, 0) + weight * item["score"]
                    )
            except Exception as e:
                logger.warning(f"推荐策略 {name} 执行失败: {e}")

        # 补充流行度推荐
        pop_weight = self._weights.get("popularity", 0)
        if pop_weight > 0:
            try:
                pop_results = self._popularity_recommend(top_k)
                for item in pop_results:
                    cid = item["course_id"]
                    all_scores[cid] = all_scores.get(cid, 0) + pop_weight * item["score"]
            except Exception:
                pass

        # 排序并返回 Top-K
        sorted_courses = sorted(
            all_scores.items(), key=lambda x: x[1], reverse=True
        )[:top_k]

        return [
            {"course_id": cid, "score": score, "reason": "混合推荐策略"}
            for cid, score in sorted_courses
        ]

    def _textcnn_recommend(
        self, student_id: str, top_k: int
    ) -> List[Dict[str, Any]]:
        """TextCNN 语义推荐"""
        if self._textcnn_recommender is None:
            logger.warning("TextCNN 推荐器未初始化")
            return []
        return self._textcnn_recommender.recommend(student_id, top_k)

    def _collaborative_recommend(
        self, student_id: str, top_k: int
    ) -> List[Dict[str, Any]]:
        """协同过滤推荐"""
        if self._collaborative_recommender is None:
            logger.warning("协同过滤推荐器未初始化")
            return []
        return self._collaborative_recommender.recommend(student_id, top_k)

    def _kg_recommend(
        self, student_id: str, top_k: int
    ) -> List[Dict[str, Any]]:
        """知识图谱推荐"""
        if self._kg_recommender is None:
            logger.warning("知识图谱推荐器未初始化")
            return []
        return self._kg_recommender.recommend(student_id, top_k)

    def _popularity_recommend(self, top_k: int) -> List[Dict[str, Any]]:
        """基于流行度的推荐（兜底策略）"""
        return [
            {"course_id": "popular_1", "score": 0.5, "reason": "热门推荐"},
        ]

    def update_weights(self, new_weights: Dict[str, float]):
        """更新推荐策略权重"""
        self._weights.update(new_weights)
        total = sum(self._weights.values())
        # 归一化
        self._weights = {k: v / total for k, v in self._weights.items()}
        logger.info(f"推荐权重已更新: {self._weights}")
