"""
知识图谱构建器 — 四维特色课程资源图谱的构建与更新

负责将结构化/半结构化数据导入 Neo4j 图数据库，
构建"高校-特色课程-行业需求-学生画像"四维知识图谱。
"""

import logging
from typing import Dict, List, Optional

from neo4j import GraphDatabase, Session

from .schema import (
    CourseNode,
    IndustryNode,
    KnowledgeGraphSchema,
    RelationType,
    StudentNode,
    UniversityNode,
)

logger = logging.getLogger(__name__)


class KnowledgeGraphBuilder:
    """知识图谱构建器"""

    def __init__(self, uri: str, user: str, password: str, database: str = "neo4j"):
        """
        初始化知识图谱构建器

        Args:
            uri:      Neo4j 连接 URI，如 bolt://localhost:7687
            user:     Neo4j 用户名
            password: Neo4j 密码
            database: 数据库名称，默认 "neo4j"
        """
        self._driver = GraphDatabase.driver(uri, auth=(user, password))
        self._database = database
        self._schema = KnowledgeGraphSchema()

    def close(self):
        """关闭数据库连接"""
        self._driver.close()

    # ─── 索引与约束 ───────────────────────────────────────

    def create_indexes(self):
        """创建节点索引与唯一约束"""
        queries = [
            "CREATE CONSTRAINT IF NOT EXISTS FOR (u:University) REQUIRE u.id IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS FOR (c:Course) REQUIRE c.id IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS FOR (i:Industry) REQUIRE i.id IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS FOR (s:Student) REQUIRE s.id IS UNIQUE",
            "CREATE INDEX IF NOT EXISTS FOR (c:Course) ON (c.name)",
            "CREATE INDEX IF NOT EXISTS FOR (c:Course) ON (c.category)",
            "CREATE INDEX IF NOT EXISTS FOR (i:Industry) ON (i.category)",
        ]
        with self._driver.session(database=self._database) as session:
            for query in queries:
                session.run(query)
        logger.info("知识图谱索引与约束创建完成")

    # ─── 节点操作 ──────────────────────────────────────────

    def add_university(self, university: UniversityNode) -> str:
        """添加高校节点"""
        query = """
        MERGE (u:University {id: $id})
        SET u.name = $name,
            u.location = $location,
            u.level = $level,
            u.disciplines = $disciplines
        RETURN u.id
        """
        with self._driver.session(database=self._database) as session:
            result = session.run(query, **university.__dict__)
            return result.single()[0]

    def add_course(self, course: CourseNode) -> str:
        """添加课程节点"""
        query = """
        MERGE (c:Course {id: $id})
        SET c.name = $name,
            c.code = $code,
            c.credits = $credits,
            c.hours = $hours,
            c.department = $department,
            c.category = $category,
            c.difficulty = $difficulty,
            c.description = $description,
            c.industry_tags = $industry_tags,
            c.frontier_score = $frontier_score
        RETURN c.id
        """
        with self._driver.session(database=self._database) as session:
            result = session.run(query, **course.__dict__)
            return result.single()[0]

    def add_industry(self, industry: IndustryNode) -> str:
        """添加行业需求节点"""
        query = """
        MERGE (i:Industry {id: $id})
        SET i.name = $name,
            i.category = $category,
            i.skill_requirements = $skill_requirements,
            i.demand_hot_score = $demand_hot_score,
            i.salary_range = $salary_range,
            i.trend = $trend
        RETURN i.id
        """
        with self._driver.session(database=self._database) as session:
            result = session.run(query, **industry.__dict__)
            return result.single()[0]

    def add_student(self, student: StudentNode) -> str:
        """添加学生画像节点"""
        query = """
        MERGE (s:Student {id: $id})
        SET s.name = $name,
            s.major = $major,
            s.grade = $grade,
            s.interests = $interests,
            s.skill_level = $skill_level,
            s.career_goal = $career_goal,
            s.courses_taken = $courses_taken,
            s.privacy_level = $privacy_level
        RETURN s.id
        """
        with self._driver.session(database=self._database) as session:
            result = session.run(query, **student.__dict__)
            return result.single()[0]

    # ─── 关系操作 ──────────────────────────────────────────

    def create_relationship(
        self,
        from_id: str,
        from_label: str,
        to_id: str,
        to_label: str,
        rel_type: str,
        properties: Optional[Dict] = None,
    ):
        """创建节点间关系"""
        props_str = ", ".join(f"{k}: ${k}" for k in (properties or {}).keys())
        query = (
            f"MATCH (a:{from_label} {{id: $from_id}}), "
            f"(b:{to_label} {{id: $to_id}}) "
            f"MERGE (a)-[r:{rel_type}]->(b)"
        )
        if props_str:
            query += f" SET r += {{{props_str}}}"

        params = {"from_id": from_id, "to_id": to_id}
        if properties:
            params.update(properties)

        with self._driver.session(database=self._database) as session:
            session.run(query, **params)

    def batch_add_courses(self, courses: List[CourseNode]):
        """批量添加课程节点"""
        with self._driver.session(database=self._database) as session:
            for course in courses:
                self.add_course(course)
        logger.info(f"批量添加 {len(courses)} 门课程完成")

    # ─── 清理 ──────────────────────────────────────────────

    def clear_graph(self):
        """清空整个知识图谱（谨慎使用）"""
        with self._driver.session(database=self._database) as session:
            session.run("MATCH (n) DETACH DELETE n")
        logger.warning("知识图谱已清空")
