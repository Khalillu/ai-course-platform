"""
动态课程内容生成模块

基于 Llama 3-7B 和 Stable Diffusion 等生成式AI技术，
实现动态课程内容生成和教学图例生成，支撑系统的
"动态化"目标。

核心组件：
    - LectureContentGenerator: 基于 LLM 的教案、案例、测验生成
    - CourseImageGenerator: 基于扩散模型的课程插图生成
"""

from .lecture_generator import LectureContentGenerator
from .image_generator import CourseImageGenerator

__all__ = [
    "LectureContentGenerator",
    "CourseImageGenerator",
]
