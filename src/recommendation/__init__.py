"""
个性化选修推荐系统

融合 TextCNN 语义分析、协同过滤矩阵分解、知识图谱
等多种推荐策略，实现个性化的选修课程推荐。

核心组件：
    - CourseRecommender: 融合多策略的统一推荐入口
    - TextCNNRecommender: 基于课程内容语义的推荐
    - CollaborativeFiltering: 基于学生-课程交互的协同过滤
    - KnowledgeGraphRecommender: 基于四维知识图谱的推荐
"""

from .recommender import CourseRecommender
from .textcnn import TextCNN, TextCNNRecommender
from .collaborative_filtering import CollaborativeFiltering
from .hybrid import KnowledgeGraphRecommender

__all__ = [
    "CourseRecommender",
    "TextCNN",
    "TextCNNRecommender",
    "CollaborativeFiltering",
    "KnowledgeGraphRecommender",
]
