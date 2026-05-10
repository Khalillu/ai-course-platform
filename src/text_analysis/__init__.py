"""
文本分析工具模块

提供中文课程文本的预处理、分词、关键词提取和实体抽取
等基础能力，支撑知识图谱实体识别和 TextCNN 内容分析。

核心组件：
    - TextPreprocessor: 文本预处理器，支持清洗、分词、词性标注、关键词提取
"""

from .preprocessor import TextPreprocessor

__all__ = [
    "TextPreprocessor",
]
