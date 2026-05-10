"""
知识图谱模块 — 特色课程资源知识图谱构建与查询

基于 Neo4j 图数据库，构建"高校-特色课程-行业需求-学生画像"四维知识图谱。
"""

from .graph_builder import KnowledgeGraphBuilder
from .schema import KnowledgeGraphSchema
from .query import KnowledgeGraphQuery
from .service import KnowledgeGraphService

__all__ = [
    "KnowledgeGraphBuilder",
    "KnowledgeGraphSchema",
    "KnowledgeGraphQuery",
    "KnowledgeGraphService",
]
