"""
文本预处理工具 — 面向中文课程文本的清洗、分词与特征提取

为知识图谱实体抽取、TextCNN 模型训练等下游任务
提供标准化的文本预处理能力。
"""

import logging
import re
from typing import Any, Dict, List, Optional, Set

import jieba
import jieba.posseg as pseg

logger = logging.getLogger(__name__)


class TextPreprocessor:
    """
    中文课程文本预处理器

    功能：
    1. 文本清洗（去噪、标准化）
    2. 中文分词（基于 jieba）
    3. 词性标注
    4. 停用词过滤
    5. TF-IDF 特征提取
    """

    # 教育领域自定义词典（可扩展）
    EDUCATION_TERMS = [
        "课程差异化", "个性化服务", "知识图谱", "前沿性",
        "动态化", "特色课程", "选修推荐", "虚拟助教",
        "AWDP", "TextCNN", "BERT-NER", "差分隐私",
        "学分", "修读", "必修", "选修", "通识教育",
        "专业核心", "课程体系", "人才培养",
    ]

    def __init__(
        self,
        custom_dict: Optional[List[str]] = None,
        stopwords_path: Optional[str] = None,
        user_dict_path: Optional[str] = None,
    ):
        """
        初始化预处理器

        Args:
            custom_dict:    自定义词典列表
            stopwords_path: 停用词文件路径
            user_dict_path: jieba 用户词典路径
        """
        # 加载教育领域词典
        terms = custom_dict or self.EDUCATION_TERMS
        for term in terms:
            jieba.add_word(term)

        if user_dict_path:
            jieba.load_userdict(user_dict_path)

        # 停用词表
        self._stopwords: Set[str] = {"的", "了", "在", "是", "我", "有",
                                       "和", "就", "不", "人", "都", "一",
                                       "一个", "上", "也", "很", "到",
                                       "说", "要", "去", "你", "会",
                                       "着", "没有", "看", "好", "自己",
                                       "这", "他", "她", "它", "们"}

        if stopwords_path:
            try:
                with open(stopwords_path, "r", encoding="utf-8") as f:
                    self._stopwords.update(line.strip() for line in f)
            except Exception as e:
                logger.warning(f"加载停用词文件失败: {e}")

        logger.info(f"文本预处理器初始化完成，停用词数量: {len(self._stopwords)}")

    @staticmethod
    def clean_text(text: str) -> str:
        """
        清洗文本

        Args:
            text: 原始文本

        Returns:
            清洗后的文本
        """
        # 去除 HTML 标签
        text = re.sub(r"<[^>]+>", "", text)
        # 去除特殊字符（保留中文、英文、数字、基本标点）
        text = re.sub(r"[^\u4e00-\u9fa5a-zA-Z0-9\s,，。.。！？、：;；""''【】《》（）()\-+]", "", text)
        # 合并连续空白
        text = re.sub(r"\s+", " ", text)
        return text.strip()

    def segment(
        self,
        text: str,
        clean: bool = True,
        remove_stopwords: bool = True,
        with_pos: bool = False,
    ) -> List[str]:
        """
        中文分词

        Args:
            text:             输入文本
            clean:            是否先清洗
            remove_stopwords: 是否去除停用词
            with_pos:         是否返回带词性的元组

        Returns:
            分词结果列表
        """
        if clean:
            text = self.clean_text(text)

        if with_pos:
            words_pos = pseg.cut(text)
            result = []
            for word, pos in words_pos:
                if remove_stopwords and word in self._stopwords:
                    continue
                result.append((word, pos))
            return result
        else:
            words = jieba.cut(text, cut_all=False)
            if remove_stopwords:
                return [w for w in words if w.strip() and w not in self._stopwords]
            return [w for w in words if w.strip()]

    def extract_keywords(
        self,
        text: str,
        top_k: int = 10,
        with_weight: bool = False,
    ) -> List[Any]:
        """
        提取关键词

        Args:
            text:        输入文本
            top_k:       提取数量
            with_weight: 是否返回权重

        Returns:
            关键词列表
        """
        import jieba.analyse

        if with_weight:
            return jieba.analyse.extract_tags(
                text, topK=top_k, withWeight=True
            )
        return jieba.analyse.extract_tags(text, topK=top_k)

    def extract_entities(
        self, text: str
    ) -> Dict[str, List[str]]:
        """
        提取教育领域实体

        Args:
            text: 输入文本

        Returns:
            {"课程": [...], "专业": [...], "技能": [...], ...}
        """
        entities = {"课程": [], "专业": [], "技能": [], "概念": []}
        words_pos = self.segment(text, with_pos=True, remove_stopwords=True)

        for word, pos in words_pos:
            if pos.startswith("n"):  # 名词
                entities["概念"].append(word)

        # 使用 TF-IDF 提取的关键词作为候选实体
        keywords = self.extract_keywords(text, top_k=15)
        for kw in keywords:
            entities["概念"].append(kw)

        # 去重
        for key in entities:
            entities[key] = list(set(entities[key]))

        return entities
