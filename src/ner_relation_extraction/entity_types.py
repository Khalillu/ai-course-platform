"""
命名实体与关系类型定义

定义 NER 可识别的实体类型及实体间的关系类型。
"""

from enum import Enum


class EntityType(str, Enum):
    """NER 实体类型枚举"""
    DISCIPLINE = "DISCIPLINE"               # 学科专业
    COURSE_NAME = "COURSE_NAME"             # 课程名称
    UNIVERSITY = "UNIVERSITY"               # 高校机构
    INDUSTRY = "INDUSTRY"                   # 行业领域
    SKILL = "SKILL"                         # 技能
    POSITION = "POSITION"                   # 职位
    TECHNOLOGY = "TECHNOLOGY"               # 技术名词
    LOCATION = "LOCATION"                   # 地名
    PERSON = "PERSON"                       # 人名
    TOOL = "TOOL"                           # 工具/平台
    STANDARD = "STANDARD"                   # 标准/规范

    @classmethod
    def chinese_name(cls, entity_type: "EntityType") -> str:
        """获取实体类型的中文名称"""
        mapping = {
            cls.DISCIPLINE: "学科专业",
            cls.COURSE_NAME: "课程名称",
            cls.UNIVERSITY: "高校机构",
            cls.INDUSTRY: "行业领域",
            cls.SKILL: "技能",
            cls.POSITION: "职位",
            cls.TECHNOLOGY: "技术名词",
            cls.LOCATION: "地名",
            cls.PERSON: "人名",
            cls.TOOL: "工具/平台",
            cls.STANDARD: "标准/规范",
        }
        return mapping.get(entity_type, str(entity_type))


class RelationType(str, Enum):
    """实体间关系类型枚举"""
    # 课程→行业
    ALIGNS_WITH = "ALIGNS_WITH"             # 对接行业需求
    # 课程→技能
    TEACHES = "TEACHES"                     # 教授技能
    # 技能→行业
    REQUIRED_BY = "REQUIRED_BY"             # 行业所需技能
    # 学科→课程
    COVERS = "COVERS"                       # 学科涵盖课程
    # 职位→技能
    NEEDS = "NEEDS"                         # 职位需要技能
    # 课程→课程
    PREREQUISITE = "PREREQUISITE"           # 先修关系
    # 大学→课程
    OFFERS = "OFFERS"                       # 开设课程

    @classmethod
    def chinese_name(cls, rel_type: "RelationType") -> str:
        """获取关系类型的中文名称"""
        mapping = {
            cls.ALIGNS_WITH: "对接行业需求",
            cls.TEACHES: "教授技能",
            cls.REQUIRED_BY: "行业所需技能",
            cls.COVERS: "学科涵盖课程",
            cls.NEEDS: "职位需要技能",
            cls.PREREQUISITE: "先修关系",
            cls.OFFERS: "开设课程",
        }
        return mapping.get(rel_type, str(rel_type))
