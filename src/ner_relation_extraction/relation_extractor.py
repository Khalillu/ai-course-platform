"""
关系抽取器 — 提取课程-行业、课程-技能等关联关系

基于预训练 BERT 关系分类模型，识别文本中实体之间的语义关系。
"""

import logging
from typing import Dict, List, Optional, Tuple

import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
)

from .entity_types import RelationType
from .ner_model import BERTNERModel

logger = logging.getLogger(__name__)


class RelationExtractor:
    """
    实体关系抽取器

    流程：
    1. 使用 NER 识别文本中的实体对
    2. 对每对实体使用关系分类模型预测关系类型
    3. 过滤低置信度关系
    """

    # 教育领域预定义关系模板
    RELATION_TEMPLATES = {
        RelationType.ALIGNS_WITH: {
            "description": "课程对接行业需求",
            "examples": [
                ("人工智能导论", "AI行业"),
                ("大数据分析", "数据科学"),
            ],
        },
        RelationType.TEACHES: {
            "description": "课程教授技能",
            "examples": [
                ("Python编程", "Python语言"),
                ("机器学习", "深度学习"),
            ],
        },
        RelationType.PREREQUISITE: {
            "description": "先修关系",
            "examples": [
                ("高等数学", "概率论"),
                ("数据结构", "算法设计"),
            ],
        },
    }

    def __init__(
        self,
        ner_model: BERTNERModel,
        relation_model_name: str = "bert-base-chinese",
        confidence_threshold: float = 0.5,
        device: int = -1,
    ):
        """
        初始化关系抽取器

        Args:
            ner_model:               NER 实体识别模型实例
            relation_model_name:     关系分类模型名称
            confidence_threshold:    置信度阈值
            device:                  GPU 设备编号
        """
        self._ner = ner_model
        self._threshold = confidence_threshold

        logger.info(f"加载关系分类模型: {relation_model_name}")
        self._tokenizer = AutoTokenizer.from_pretrained(relation_model_name)
        self._model = AutoModelForSequenceClassification.from_pretrained(
            relation_model_name,
            num_labels=len(RelationType),
        )
        self._model.to(torch.device(f"cuda:{device}" if device >= 0 else "cpu"))
        self._model.eval()

        self._label_map = {i: rt for i, rt in enumerate(RelationType)}

    def extract_relations(
        self, text: str
    ) -> List[Dict]:
        """
        从文本中抽取出实体间关系

        Args:
            text: 输入文本

        Returns:
            [{"subject": "课程A", "object": "行业B", "relation": "ALIGNS_WITH", "score": 0.92}, ...]
        """
        # Step 1: 提取实体
        entities = self._ner.extract_entities(text)
        if len(entities) < 2:
            return []

        # Step 2: 枚举实体对进行关系分类
        relations = []
        for i in range(len(entities)):
            for j in range(len(entities)):
                if i == j:
                    continue
                e1, e2 = entities[i], entities[j]
                relation = self._predict_relation(e1["word"], e2["word"], text)
                if relation and relation["score"] >= self._threshold:
                    relations.append({
                        "subject": e1["word"],
                        "subject_type": e1["entity_group"],
                        "object": e2["word"],
                        "object_type": e2["entity_group"],
                        "relation": relation["type"],
                        "score": relation["score"],
                    })

        return relations

    def _predict_relation(
        self, entity1: str, entity2: str, context: str
    ) -> Optional[Dict]:
        """
        预测两个实体之间的关系

        Args:
            entity1: 实体1
            entity2: 实体2
            context: 上下文文本

        Returns:
            关系类型与置信度，或 None
        """
        # 构造关系分类输入
        inputs = self._tokenizer(
            text=entity1,
            text_pair=entity2,
            return_tensors="pt",
            truncation=True,
            max_length=128,
        )

        with torch.no_grad():
            outputs = self._model(**inputs)
            probs = torch.softmax(outputs.logits, dim=-1)
            max_prob, pred_idx = torch.max(probs, dim=-1)

        score = max_prob.item()
        if score < self._threshold:
            return None

        return {
            "type": self._label_map[pred_idx.item()].value,
            "score": score