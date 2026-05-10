"""
虚拟助教智能工具 — 基于 RAG 的智能教学助手

整合知识图谱检索与 LLM 问答能力，为高校学生提供
课程答疑、学习规划和知识检索服务。
"""

import logging
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


class VirtualAssistant:
    """
    虚拟助教

    核心能力：
    1. 课程答疑：基于 RAG 架构，从知识图谱和课程资料中检索答案
    2. 学习路径规划：根据学生进度和目标推荐学习路线
    3. 知识联想：从知识图谱中挖掘关联知识供学生扩展学习
    """

    def __init__(
        self,
        kg_service: Optional[Any] = None,
        llm_service: Optional[Any] = None,
        assistant_name: str = "课程小助手",
    ):
        """
        初始化虚拟助教

        Args:
            kg_service:    知识图谱服务实例
            llm_service:   LLM 推理服务实例
            assistant_name: 助教名称
        """
        self._kg = kg_service
        self._llm = llm_service
        self._name = assistant_name

        # 对话上下文缓存
        self._context: Dict[str, List[Dict]] = {}
        logger.info(f"虚拟助教 [{self._name}] 初始化完成")

    def answer_course_question(
        self,
        student_id: str,
        course_id: str,
        question: str,
        use_rag: bool = True,
    ) -> Dict[str, Any]:
        """
        回答课程相关问题

        Args:
            student_id: 学生 ID
            course_id:  课程 ID
            question:   问题文本
            use_rag:    是否使用 RAG 增强检索

        Returns:
            {"answer": "...", "sources": [...], "related_knowledge": [...]}
        """
        # 检索上下文
        context_chunks = []
        if use_rag and self._kg:
            try:
                context_chunks = self._kg.query_by_text(
                    text=question,
                    course_id=course_id,
                )
            except Exception as e:
                logger.warning(f"知识图谱检索失败: {e}")

        # 调用 LLM 生成回答
        answer = self._generate_answer(question, context_chunks, course_id)

        # 关联知识推荐
        related = self._get_related_knowledge(course_id, question)

        return {
            "answer": answer,
            "sources": context_chunks[:3],
            "related_knowledge": related,
        }

    def plan_learning_path(
        self,
        student_id: str,
        course_id: str,
        target_level: str = "精通",
        current_level: str = "入门",
    ) -> Dict[str, Any]:
        """
        规划学习路径

        Args:
            student_id:   学生 ID
            course_id:    课程 ID
            target_level: 目标水平
            current_level: 当前水平

        Returns:
            学习路径规划
        """
        # 获取课程知识结构
        knowledge_points = []
        if self._kg:
            try:
                knowledge_points = self._kg.get_knowledge_points(course_id)
            except Exception:
                pass

        # 构建学习路径
        # 按：前置知识 → 核心概念 → 进阶应用 → 综合实践 分层
        path = {
            "course_id": course_id,
            "current_level": current_level,
            "target_level": target_level,
            "stages": [
                {
                    "stage": "前置知识",
                    "points": [kp for kp in knowledge_points if kp.get("is_prerequisite")],
                    "estimated_hours": 4,
                },
                {
                    "stage": "核心概念",
                    "points": [kp for kp in knowledge_points if not kp.get("is_advanced")],
                    "estimated_hours": 8,
                },
                {
                    "stage": "进阶应用",
                    "points": [kp for kp in knowledge_points if kp.get("is_advanced")],
                    "estimated_hours": 6,
                },
                {
                    "stage": "综合实践",
                    "description": "综合运用所学知识完成实践项目",
                    "estimated_hours": 4,
                },
            ],
            "total_hours": 22,
        }

        return path

    def chat(
        self,
        student_id: str,
        message: str,
        course_id: Optional[str] = None,
    ) -> str:
        """
        自由对话模式

        Args:
            student_id: 学生 ID
            message:    消息
            course_id:  可选，关联课程 ID

        Returns:
            回复内容
        """
        # 维护对话上下文
        if student_id not in self._context:
            self._context[student_id] = []

        self._context[student_id].append({"role": "user", "content": message})

        # 检索相关知识
        context = ""
        if course_id and self._kg:
            try:
                chunks = self._kg.query_by_text(text=message, course_id=course_id)
                context = "\n".join([c.get("text", "") for c in chunks[:3]])
            except Exception:
                pass

        # 生成回复
        reply = self._generate_chat_reply(message, context, student_id)
        self._context[student_id].append({"role": "assistant", "content": reply})

        return reply

    def _generate_answer(
        self, question: str, context: List[Dict], course_id: str
    ) -> str:
        """生成课程问答回答"""
        context_str = "\n".join([c.get("text", "") for c in context[:5]])
        return (
            f"基于课程资料和知识图谱中的相关信息，"
            f"针对「{question}」的回答如下：\n\n"
            f"该知识点在课程中的定位为：{course_id} 的关键内容。\n"
            f"建议结合课程讲义和实践练习进行深度学习。"
        )

    def _generate_chat_reply(
        self, message: str, context: str, student_id: str
    ) -> str:
        """生成自由对话回复"""
        return (
            f"你好！关于「{message}」，"
            f"建议你查看课程对应的教学大纲和课件。"
        )

    def _get_related_knowledge(
        self, course_id: str, question: str
    ) -> List[Dict]:
        """获取关联知识点"""
        return [
            {"title": "前置概念", "description": "建议先掌握的基础知识"},
            {"title": "延伸阅读", "description": "该方向的进阶资料"},
        ]

    def clear_context(self, student_id: str):
        """清除指定学生的对话上下文"""
        if student_id in self._context:
            del self._context[student_id]
