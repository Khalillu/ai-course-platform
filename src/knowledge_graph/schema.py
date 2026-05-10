"""
知识图谱模式定义

定义知识图谱中的节点类型、关系类型及属性结构，
支撑"高校-特色课程-行业需求-学生画像"四维图谱。
"""

from dataclasses import dataclass, field
from typing import List, Optional


# ─── 节点类型 ─────────────────────────────────────────────

@dataclass
class UniversityNode:
    """高校节点"""
    id: str
    name: str                # 高校名称
    location: str = ""        # 所在地
    level: str = ""           # 办学层次（双一流/普通等）
    disciplines: List[str] = field(default_factory=list)  # 优势学科


@dataclass
class CourseNode:
    """课程节点"""
    id: str
    name: str                # 课程名称
    code: str = ""            # 课程代码
    credits: float = 0.0     # 学分
    hours: int = 0            # 学时
    department: str = ""      # 开课院系
    category: str = ""        # 课程类别（通识/专业/特色）
    difficulty: str = ""      # 难度等级
    description: str = ""     # 课程描述
    industry_tags: List[str] = field(default_factory=list)  # 关联行业标签
    frontier_score: float = 0.0  # 前沿性评分


@dataclass
class IndustryNode:
    """行业需求节点"""
    id: str
    name: str                # 行业名称
    category: str = ""        # 行业大类（IT/金融/制造等）
    skill_requirements: List[str] = field(default_factory=list)  # 技能需求
    demand_hot_score: float = 0.0  # 需求热度
    salary_range: str = ""    # 薪资范围
    trend: str = ""           # 发展趋势


@dataclass
class StudentNode:
    """学生画像节点"""
    id: str
    name: str = ""            # 姓名（可脱敏）
    major: str = ""           # 专业
    grade: str = ""           # 年级
    interests: List[str] = field(default_factory=list)  # 兴趣标签
    skill_level: dict = field(default_factory=dict)     # 各技能水平
    career_goal: str = ""     # 职业目标
    courses_taken: List[str] = field(default_factory=list)  # 已选课程
    privacy_level: str = "medium"  # 隐私保护等级


# ─── 关系类型 ─────────────────────────────────────────────

class RelationType:
    """知识图谱关系类型常量"""
    # 高校 → 课程
    OFFERS = "OFFERS"                # 开设课程
    # 课程 → 行业
    ALIGNS_WITH = "ALIGNS_WITH"      # 对接行业需求
    # 高校 → 行业
    COVERS_HOT_SECTOR = "COVERS_HOT_SECTOR"  # 覆盖热门领域
    # 学生 → 课程
    ENROLLED = "ENROLLED"           # 已选课程
    INTERESTED = "INTERESTED"       # 感兴趣
    RECOMMENDED = "RECOMMENDED"     # 推荐课程
    # 学生 → 行业
    TARGETS = "TARGETS"             # 目标行业
    # 课程 → 课程
    PREREQUISITE = "PREREQUISITE"   # 先修关系
    SIMILAR_TO = "SIMILAR_TO"       # 相似课程
    # 行业 → 技能
    REQUIRES = "REQUIRES"           # 所需技能


class KnowledgeGraphSchema:
    """知识图谱模式管理器"""

    NODE_LABELS = {
        "University": UniversityNode,
        "Course": CourseNode,
        "Industry": IndustryNode,
        "Student": StudentNode,
    }

    RELATION_TYPES = {
        RelationType.OFFERS,
        RelationType.ALIGNS_WITH,
        RelationType.COVERS_HOT_SECTOR,
        RelationType.ENROLLED,
        RelationType.INTERESTED,
        RelationType.RECOMMENDED,
        RelationType.TARGETS,
        RelationType.PREREQUISITE,
        RelationType.SIMILAR_TO,
        RelationType.REQUIRES,
    }

    @classmethod
    def validate_node(cls, label: str, data: dict) -> bool:
        """验证节点数据是否符合模式定义"""
        node_class = cls.NODE_LABELS.get(label)
        if node_class is None:
            return False
        # 检查必填字段
        required_fields = ["id", "name"]
        for field in required_fields:
            if field not in data or not data[field]:
                return False
        return True
