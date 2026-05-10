"""
虚拟助教智能工具模块

基于 RAG 检索增强生成架构，融合知识图谱检索和 LLM 推理，
为高校学生提供智能化的课程答疑辅导、学习路径规划服务。

核心组件：
    - VirtualAssistant: 虚拟助教核心，支持课程问答、学习路径规划和自由对话
"""

from .assistant import VirtualAssistant

__all__ = [
    "VirtualAssistant",
]
