"""
知识图谱服务层 — 统一封装图谱构建与查询接口

为上层推荐系统、虚拟助教等模块提供统一的 API 调用入口。
"""

import logging
from typing import Any, Dict, List, Optional

from .graph_builder import KnowledgeGraphBuilder
from .query import KnowledgeGraphQuery
from .schema import CourseNode, IndustryNode, KnowledgeGraphSchema, StudentNode, UniversityNode

logger = logging.getLogger(__name__)


class KnowledgeGraphService:
    """知识图谱服务 — 统一对外接口"""

    def __init__(
        self,
        uri: str,
        user: str,
        password: str,
        database: str = "neo4j",
        auto_init: bool = True,
    ):
        """
        初始化知识图谱服务

        Args:
            uri:        Neo4j 连接 URI
            user:       Neo4j 用户名
            password:   Neo4j 密码
            database:   数据库名称
            auto_init:  是否自动创建索引
        """
        self._builder = KnowledgeGraphBuilder(uri, user, password, database)
        self._query = KnowledgeGraphQuery(uri, user, password, database)
        self.schema = KnowledgeGraphSchema()

        if auto_init:
            self._builder.create_indexes()
            logger.info("知识图谱服务初始化完成")

    def close(self):
        """关闭服务"""
        self._builder.close()
        self._query.close()

    # ─── 构建接口 ──────────────────────────────────────────

    def add_university(self, **kwargs) -> str:
        return self._builder.add_university(UniversityNode(**kwargs))

    def add_course(self, **kwargs) -> str:
        return self._builder.add_course(CourseNode(**kwargs))

    def add_industry(self, **kwargs) -> str:
        return self._builder.add_industry(IndustryNode(**kwargs))

    def add_student(self, **kwargs) -> str:
        return self._builder.add_student(StudentNode(**kwargs))

    def create_relationship(
        self,
        from_id: str,
        from_label: str,
        to_id: str,
        to_label: str,
        rel_type: str,
        properties: Optional[Dict] = None,
    ):
        self._builder.create_relationship(
            from_id, from_label, to_id, to_label, rel_type, properties
        )

    def batch_add_courses(self, courses_data: List[Dict[str, Any]]):
        courses = [CourseNode(**data) for data in courses_data]
        self._builder.batch_add_courses(courses)

    # ─── 查询接口 ──────────────────────────────────────────

    def search_courses(self, keyword: str, limit: int = 20) -> List[Dict[str, Any]]:
        return self._query.search_courses(keyword, limit)

    def get_courses_by_category(self, category: str) -> List[Dict[str, Any]]:
        return self._query.get_courses_by_category(category)

    def get_courses_by_industry(self, industry_id: str) -> List[Dict[str, Any]]:
        return self._query.get_courses_by_industry(industry_id)

    def recommend_courses_for_student(
        self, student_id: str, top_k: int = 10
    ) -> List[Dict[str, Any]]:
        return self._query.recommend_courses_for_student(student_id, top_k)

    def get_hot_industry_courses(self, top_k: int = 10) -> List[Dict[str, Any]]:
        return self._query.get_hot_industry_courses(top_k)

    def get_graph_statistics(self) -> Dict[str, Any]:
        return self._query.get_graph_statistics()

    def clear_all(self):
        """清空所有数据（谨慎使用）"""
        self._builder.clear_graph()
