"""
协同过滤推荐模块

基于学生-课程交互矩阵，采用矩阵分解或邻居方法
实现个性化选修推荐。
"""

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.decomposition import NMF

logger = logging.getLogger(__name__)


class CollaborativeFiltering:
    """
    协同过滤推荐器

    支持两种模式：
    1. SVD: 基于奇异值分解的矩阵分解（默认）
    2. ItemKNN: 基于物品的 K 近邻
    """

    def __init__(
        self,
        interaction_matrix: Optional[pd.DataFrame] = None,
        method: str = "svd",
        n_factors: int = 20,
        n_neighbors: int = 20,
        reg_param: float = 0.1,
    ):
        """
        初始化协同过滤推荐器

        Args:
            interaction_matrix: 学生-课程交互矩阵
                                (rows=students, columns=courses, values=ratings)
            method:             协同过滤方法 ("svd" / "itemknn")
            n_factors:          矩阵分解的隐因子数
            n_neighbors:        邻居数量
            reg_param:          正则化参数
        """
        self._method = method
        self._n_factors = n_factors
        self._n_neighbors = n_neighbors
        self._reg_param = reg_param

        self._user_map: Dict[str, int] = {}   # student_id -> index
        self._item_map: Dict[str, int] = {}   # course_id -> index
        self._reverse_user_map: Dict[int, str] = {}
        self._reverse_item_map: Dict[int, str] = {}

        self._matrix: Optional[np.ndarray] = None
        self._user_factors: Optional[np.ndarray] = None
        self._item_factors: Optional[np.ndarray] = None
        self._item_similarity: Optional[np.ndarray] = None

        if interaction_matrix is not None:
            self.fit(interaction_matrix)

    def fit(self, interaction_matrix: pd.DataFrame):
        """
        训练协同过滤模型

        Args:
            interaction_matrix: 学生-课程交互矩阵
        """
        # 构建映射
        users = interaction_matrix.index.tolist()
        items = interaction_matrix.columns.tolist()

        self._user_map = {uid: i for i, uid in enumerate(users)}
        self._item_map = {iid: j for j, iid in enumerate(items)}
        self._reverse_user_map = {i: uid for uid, i in self._user_map.items()}
        self._reverse_item_map = {j: iid for iid, j in self._item_map.items()}

        self._matrix = interaction_matrix.values.astype(np.float32)

        if self._method == "svd":
            self._fit_svd()
        elif self._method == "itemknn":
            self._fit_item_knn()
        else:
            raise ValueError(f"未知协同过滤方法: {self._method}")

        logger.info(
            f"协同过滤模型训练完成: {len(users)} 位学生 × {len(items)} 门课程"
        )

    def _fit_svd(self):
        """SVD 矩阵分解"""
        from scipy.sparse.linalg import svds

        # 中心化
        user_mean = np.mean(self._matrix, axis=1, keepdims=True)
        matrix_centered = self._matrix - user_mean

        # SVD 分解
        k = min(self._n_factors, min(matrix_centered.shape) - 1)
        u, s, vt = svds(matrix_centered, k=k)
        self._user_factors = u * s
        self._item_factors = vt.T
        self._user_mean = user_mean

    def _fit_item_knn(self):
        """基于物品的 K 近邻"""
        n_items = self._matrix.shape[1]
        self._item_similarity = np.zeros((n_items, n_items))

        # 计算物品间的余弦相似度
        for i in range(n_items):
            for j in range(i + 1, n_items):
                vec_i = self._matrix[:, i]
                vec_j = self._matrix[:, j]
                norm_i = np.linalg.norm(vec_i)
                norm_j = np.linalg.norm(vec_j)
                if norm_i > 0 and norm_j > 0:
                    sim = np.dot(vec_i, vec_j) / (norm_i * norm_j)
                    self._item_similarity[i, j] = sim
                    self._item_similarity[j, i] = sim

    def recommend(
        self,
        student_id: str,
        top_k: int = 10,
        exclude_known: bool = True,
    ) -> List[Dict[str, Any]]:
        """
        为学生推荐课程

        Args:
            student_id:   学生 ID
            top_k:        推荐数量
            exclude_known: 是否排除已交互课程

        Returns:
            推荐列表
        """
        if student_id not in self._user_map:
            logger.warning(f"学生 {student_id} 不在训练数据中")
            return []

        user_idx = self._user_map[student_id]

        if self._method == "svd":
            scores = self._predict_svd(user_idx)
        else:
            scores = self._predict_knn(user_idx)

        # 转换为列表并排除已知交互
        items = list(self._item_map.values())
        known_items = set()
        if exclude_known and user_idx < self._matrix.shape[0]:
            known_items = set(np.where(self._matrix[user_idx] > 0)[0])

        recommendations = []
        for item_idx in np.argsort(scores)[::-1]:
            if item_idx in known_items:
                continue
            course_id = self._reverse_item_map[item_idx]
            recommendations.append({
                "course_id": course_id,
                "score": float(scores[item_idx]),
            })
            if len(recommendations) >= top_k:
                break

        return recommendations

    def _predict_svd(self, user_idx: int) -> np.ndarray:
        """SVD 预测评分"""
        if self._user_factors is None:
            return np.zeros(len(self._item_map))
        return (
            self._user_factors[user_idx] @ self._item_factors.T
            + self._user_mean[user_idx]
        )

    def _predict_knn(self, user_idx: int) -> np.ndarray:
        """KNN 预测评分"""
        if self._item_similarity is None:
            return np.zeros(len(self._item_map))

        n_items = len(self._item_map)
        scores = np.zeros(n_items)
        user_ratings = self._matrix[user_idx]

        for j in range(n_items):
            if user_ratings[j] > 0:
                continue
            # 从已评分的邻居课程加权预测
            rated = np.where(user_ratings > 0)[0]
            sims = self._item_similarity[j, rated]
            top_k_idx = np.argsort(sims)[-self._n_neighbors:]
            if len(top_k_idx) > 0:
                weights = sims[top_k_idx] / (np.sum(np.abs(sims[top_k_idx])) + 1e-8)
                scores[j] = np.dot(weights, user_ratings[rated[top_k_idx]])

        return scores