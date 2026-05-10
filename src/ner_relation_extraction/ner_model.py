"""
BERT-NER 命名实体识别模型

基于预训练 BERT 模型（bert-base-chinese）微调的命名实体识别模型，
支持学科专业、课程名称、高校机构、行业领域等教育领域实体识别。
"""

import logging
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    Pipeline,
    pipeline,
)

from .entity_types import EntityType

logger = logging.getLogger(__name__)


class BERTNERModel:
    """
    BERT-NER 实体识别模型

    支持两种模式：
    1. 使用 Hugging Face 预训练 pipeline 直接推理
    2. 使用本地微调模型加载推理
    """

    def __init__(
        self,
        model_name_or_path: str = "bert-base-chinese",
        device: int = -1,
        use_fine_tuned: bool = False,
        fine_tuned_path: Optional[str] = None,
    ):
        """
        初始化 NER 模型

        Args:
            model_name_or_path: 预训练模型名称或路径，默认 "bert-base-chinese"
            device:             GPU 设备编号，-1 为 CPU
            use_fine_tuned:     是否使用本地微调模型
            fine_tuned_path:    微调模型路径
        """
        self._device = device
        self._model_name = model_name_or_path

        if use_fine_tuned and fine_tuned_path:
            logger.info(f"加载本地微调 NER 模型: {fine_tuned_path}")
            self._tokenizer = AutoTokenizer.from_pretrained(fine_tuned_path)
            self._model = AutoModelForTokenClassification.from_pretrained(
                fine_tuned_path
            )
        else:
            logger.info(f"加载预训练模型进行推理: {model_name_or_path}")
            self._tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
            self._model = None  # 使用 pipeline 时延迟加载

        self._pipeline: Optional[Pipeline] = None

    def _get_pipeline(self) -> Pipeline:
        """获取或创建 NER pipeline"""
        if self._pipeline is None:
            self._pipeline = pipeline(
                "ner",
                model=self._model or self._model_name,
                tokenizer=self._tokenizer,
                device=self._device,
                aggregation_strategy="simple",
            )
        return self._pipeline

    def extract_entities(
        self, text: str, entity_types: Optional[List[EntityType]] = None
    ) -> List[Dict]:
        """
        从文本中提取命名实体

        Args:
            text:         输入文本
            entity_types: 感兴趣的实体类型列表，None 表示全部

        Returns:
            实体列表，每个实体包含 word、entity_group、score、start、end
        """
        ner_pipeline = self._get_pipeline()
        results = ner_pipeline(text)

        if entity_types:
            target_types = {et.value for et in entity_types}
            results = [r for r in results if r["entity_group"] in target_types]

        return results

    def extract_entities_with_position(
        self, text: str
    ) -> List[Dict]:
        """
        提取实体并附带位置信息

        Returns:
            [{"text": "计算机科学", "type": "DISCIPLINE", "start": 0, "end": 5, "score": 0.98}, ...]
        """
        results = self.extract_entities(text)
        return [
            {
                "text": r["word"],
                "type": r["entity_group"],
                "start": r["start"],
                "end": r["end"],
                "score": r["score"],
            }
            for r in results
        ]

    def batch_extract(self, texts: List[str]) -> List[List[Dict]]:
        """批量提取实体"""
        return [self.extract_entities(text) for text in texts]

    def to_device(self, device: int):
        """切换设备"""
        self._device = device
        if self._pipeline is not None:
            self._pipeline.device = device
