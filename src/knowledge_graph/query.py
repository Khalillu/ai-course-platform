"""
知识图谱查询引擎 — 支持多维度的图谱查询与分析

提供课程关联检索、行业需求匹配、个性化路径发现等查询能力。
"""

import logging
from typing import Any, Dict, List, Optional

from neo4j import GraphDatabase

logger = logging.getLogger(__name__)


class KnowledgeGraphQuery:
    """知识图谱查询引擎"""

    def __init__(self, uri: str, user: str, password: str, database: str = "neo4j"):
        self._driver = GraphDatabase.driver(uri, auth=(user, password))
        self._database = database

    def close(self):
        self._driver.close()

    # ─── 课程查询 ──────────────────────────────────────────

    def get_course_by_id(self, course_id: str) -> Optional[Dict[str, Any]]:
        """根据 ID 查询课程详情"""
        query = "MATCH (c:Course {id: $id}) RETURN c{.*} AS course"
        with self._driver.session(database=self._database) as session:
            result = session.run(query, id=course_id)
            record = result.single()
            return record["course"] if record else None

    def search_courses(self, keyword: str, limit: int = 20) -> List[Dict[str, Any]]:
        """关键词搜索课程"""
        query = """
        MATCH (c:Course)
        WHERE c.name CONTAINS $keyword OR c.description CONTAINS $keyword
        RETURN c{.*} AS course
        LIMIT $limit
        """
        with self._driver.session(database=self._database) as session:
            result = session.run(query, keyword=keyword, limit=limit)
            return [record["course"] for record in result]

    def get_courses_by_category(self, category: str) -> List[Dict[str, Any]]:
        """按类别获取课程"""
        query = """
        MATCH (c:Course {category: $category})
        RETURN c{.*} AS course
        ORDER BY c.frontier_score DESC
        """
        with self._driver.session(database=self._database) as session:
            result = session.run(query, category=category)
            return [record["course"] for record in result]

    # ─── 行业-课程关联 ─────────────────────────────────────

    def get_courses_by_industry(self, industry_id: str) -> List[Dict[str, Any]]:
        """查询与某行业需求相关的课程"""
        query = """
        MATCH (i:Industry {id: $industry_id})<-[:ALIGNS_WITH]-(c:Course)
        RETURN c{.*} AS course, i.name AS industry_name
        ORDER BY c.frontier_score DESC
        """
        with self._driver.session(database=self._database) as session:
            result = session.run(query, industry_id=industry_id)
            return [record["course"] for record in result]

    def get_hot_industry_courses(self, top_k: int = 10) -> List[Dict[str, Any]]:
        """查询热门行业关注的特色课程"""
        query = """
        MATCH (i:Industry)<-[r:ALIGNS_WITH]-(c:Course)
        RETURN c{.*} AS course, i.name AS industry, i.demand_hot_score AS heat
        ORDER BY i.demand_hot_score DESC, c.frontier_score DESC
        LIMIT $top_k
        """
        with self._driver.session(database=self._database) as session:
            result = session.run(query, top_k=top_k)
            return [record.data() for record in result]

    # ─── 学生推荐查询 ─────────────────────────────────────

    def recommend_courses_for_student(
        self, student_id: str, top_k: int = 10
    ) -> List[Dict[str, Any]]:
        """
        基于学生兴趣与目标行业推荐课程
        策略：通过学生兴趣标签和目标行业找到匹配的特色课程
        """
        query = """
        MATCH (s:Student {id: $student_id})
        OPTIONAL MATCH (s)-[:TARGETS]->(i:Industry)<-[:ALIGNS_WITH]-(c:Course)
        WHERE NOT (s)-[:ENROLLED]->(c) AND NOT (s)-[:INTERESTED]->(c)
        WITH c, i, s
        OPTIONAL MATCH (s)-[:INTERESTED]->(other:Course)
        WHERE other.category = c.category
        WITH c, i, COUNT(other) AS interest_score
        ORDER BY c.frontier_score DESC, interest_score DESC
        LIMIT $top_k
        RETURN c{.*} AS course, i.name AS from_industry
        """
        with self._driver.session(database=self._database) as session:
            result = session.run(query, student_id=student_id, top_k=top_k)
            return [record.data() for record in result]

    # ─── 课程关联分析 ─────────────────────────────────────

    def find_similar_courses(self, course_id: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """查找相似课程"""
        query = """
        MATCH (c:Course {id: $course_id})-[:SIMILAR_TO]->(similar:Course)
        RETURN similar{.*} AS course
        LIMIT $top_k
        """
        with self._driver.session(database=self._database) as session:
            result = session.run(query, course_id=course_id, top_k=top_k)
            return [record["course"] for record in result]

    def get_course_prerequisites(self, course_id: str) -> List[Dict[str, Any]]:
        """查询课程先修关系"""
        query = """
        MATCH (c:Course {id: $course_id})<-[:PREREQUISITE]-(pre:Course)
        RETURN pre{.*} AS prerequisite
        """
        with self._driver.session(database=self._database) as session:
            result = session.run(query, course_id=course_id)
            return [record["prerequisite"] for record in result]

    # ─── 统计查询 ──────────────────────────────────────────

    def get_graph_statistics(self) -> Dict[str, Any]:
        """获取知识图谱统计信息"""
        queries = {
            "universities": "MATCH (u:University) RETURN COUNT(u) AS count",
            "courses": "MATCH (c:Course) RETURN COUNT(c) AS count",
            "industries": "MATCH (i:Industry) RETURN COUNT(i) AS count",
            "students": "MATCH (s:Student) RETURN COUNT(s) AS count",
            "relationships": "MATCH ()-[r]->() RETURN COUNT(r) AS count",
        }
        stats = {}
        with self._driver.session(database=self._database) as session:
            for key, query in queries.items():
                stats[key] = session.run(query).single()["count"]
        return stats
