"""
NER & 关系抽取模块 — 实体识别与课程-行业关系抽取

基于 BERT-NER 进行学科实体、机构实体等命名实体识别；
基于 BERT 关系抽取模型提取课程与行业需求之间的关联关系。
"""

from .ner_model import BERTNERModel
from .relation_extractor import RelationExtractor
from .entity_types import EntityType, RelationType

__all__ = [
    "BERTNERModel",
    "RelationExtractor",
    "EntityType",
    "RelationType",
]
