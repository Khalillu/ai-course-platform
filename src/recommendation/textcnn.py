"""
TextCNN 课程内容语义分析模块

基于 TextCNN 深度网络对课程描述文本进行语义表示学习，
用于课程-课程相似度计算和学生兴趣匹配。
"""

import logging
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


class TextCNN(nn.Module):
    """
    TextCNN 模型

    使用多个不同大小的卷积核提取文本 n-gram 特征，
    用于课程文本的语义表示学习。
    """

    def __init__(
        self,
        vocab_size: int = 30000,
        embedding_dim: int = 200,
        num_filters: int = 100,
        filter_sizes: List[int] = None,
        dropout: float = 0.5,
        num_classes: int = 10,
        max_seq_length: int = 128,
    ):
        """
        初始化 TextCNN

        Args:
            vocab_size:     词表大小
            embedding_dim:  词嵌入维度
            num_filters:    每种卷积核的数量
            filter_sizes:   卷积核大小列表，默认 [2, 3, 4]
            dropout:        Dropout 比率
            num_classes:    输出类别数
            max_seq_length: 最大序列长度
        """
        super().__init__()
        filter_sizes = filter_sizes or [2, 3, 4]

        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.convs = nn.ModuleList([
            nn.Conv1d(
                in_channels=embedding_dim,
                out_channels=num_filters,
                kernel_size=fs,
            )
            for fs in filter_sizes
        ])
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(len(filter_sizes) * num_filters, num_classes)
        self._max_seq_length = max_seq_length
        self._embedding_dim = embedding_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播"""
        # x: (batch_size, seq_len)
        embedded = self.embedding(x)  # (batch, seq_len, embedding_dim)
        embedded = embedded.permute(0, 2, 1)  # (batch, embedding_dim, seq_len)

        # 多尺寸卷积 + 池化
        conv_outputs = []
        for conv in self.convs:
            conv_out = F.relu(conv(embedded))  # (batch, num_filters, conv_len)
            pooled = F.max_pool1d(conv_out, conv_out.size(2))  # (batch, num_filters, 1)
            conv_outputs.append(pooled.squeeze(2))

        # 拼接所有卷积输出
        cat = torch.cat(conv_outputs, dim=1)  # (batch, total_filters)
        cat = self.dropout(cat)
        logits = self.fc(cat)

        return logits

    def encode(self, x: torch.Tensor) -> np.ndarray:
        """获取文本的语义向量表示"""
        embedded = self.embedding(x)
        embedded = embedded.permute(0, 2, 1)

        features = []
        for conv in self.convs:
            conv_out = F.relu(conv(embedded))
            pooled = F.max_pool1d(conv_out, conv_out.size(2))
            features.append(pooled.squeeze(2))

        return torch.cat(features, dim=1).detach().cpu().numpy()


class TextCNNRecommender:
    """
    基于 TextCNN 的课程推荐器

    通过 TextCNN 对课程描述和新生的兴趣描述进行语义编码，
    计算余弦相似度，推荐语义上最匹配的课程。
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        model_kwargs: Optional[Dict] = None,
        device: str = "cpu",
    ):
        """
        初始化 TextCNN 推荐器

        Args:
            model_path:    TextCNN 模型权重路径
            model_kwargs:  模型初始化参数
            device:        设备
        """
        self._device = torch.device(device)

        model_kwargs = model_kwargs or {}
        self._model = TextCNN(**model_kwargs)
        self._model.to(self._device)
        self._model.eval()

        if model_path:
            logger.info(f"加载 TextCNN 模型权重: {model_path}")
            self._model.load_state_dict(
                torch.load(model_path, map_location=self._device)
            )

        # 缓存课程向量
        self._course_embeddings: Dict[str, np.ndarray] = {}

    def build_course_embeddings(
        self,
        course_ids: List[str],
        course_texts: List[str],
        tokenizer: Any,
    ):
        """
        批量构建课程语义向量

        Args:
            course_ids:  课程 ID 列表
            course_texts: 课程描述文本列表
            tokenizer:   分词器
        """
        self._course_embeddings = {}
        for cid, text in zip(course_ids, course_texts):
            vec = self._encode_text(text, tokenizer)
            self._course_embeddings[cid] = vec
        logger.info(f"已构建 {len(self._course_embeddings)} 门课程的语义向量")

    def recommend(
        self,
        student_id: str,
        top_k: int = 10,
        interest_text: Optional[str] = None,
        course_ids: Optional[List[str]] = None,
        tokenizer: Optional[Any] = None,
    ) -> List[Dict[str, Any]]:
        """
        基于语义相似度推荐课程

        Args:
            student_id:    学生 ID
            top_k:         推荐数量
            interest_text: 学生兴趣描述文本
            course_ids:    候选课程列表
            tokenizer:     分词器

        Returns:
            推荐列表
        """
        if not self._course_embeddings:
            return []

        # 编码学生兴趣
        if interest_text and tokenizer:
            student_vec = self._encode_text(interest_text, tokenizer)
        else:
            # 默认取向量平均值作为兴趣向量
            all_vecs = list(self._course_embeddings.values())
            student_vec = np.mean(all_vecs, axis=0)

        # 计算余弦相似度
        scores = []
        for cid, vec in self._course_embeddings.items():
            if course_ids and cid not in course_ids:
                continue
            similarity = float(np.dot(student_vec, vec) / (
                np.linalg.norm(student_vec) * np.linalg.norm(vec) + 1e-8
            ))
            scores.append({"course_id": cid, "score": similarity})

        # 排序返回 Top-K
        scores.sort(key=lambda x: x["score"], reverse=True)
        return scores[:top_k]

    def _encode_text(self, text: str, tokenizer: Any) -> np.ndarray:
        """编码单段文本"""
        tokens = tokenizer(
            text,
            padding="max_length",
            truncation=True,
            max_length=128,
            return_tensors="pt",
        )
        input_ids = tokens["input_ids"].to(self._device)
        with torch.no_grad():
            vec = self._model.encode(input_ids)
        return vec.flatten()
