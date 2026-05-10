"""
动态课程内容生成器 — 基于 Llama 3-7B 生成差异化教学材料

根据课程知识点、行业前沿动态和学生画像，动态生成个性化的
教学内容（教案/讲义/案例），实现课程的动态化与差异化。
"""

import logging
from typing import Any, Dict, List, Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

logger = logging.getLogger(__name__)


class LectureContentGenerator:
    """
    动态课程内容生成器

    基于 Llama 3-7B 或其他 LLM，结合知识图谱中的课程信息
    和行业动态，生成个性化的教学内容。
    """

    # 内容生成模板
    SYSTEM_PROMPT_TEMPLATE = """你是一位高校课程内容专家。请根据以下信息生成{content_type}：

【课程名称】{course_name}
【课程描述】{course_description}
【目标受众】{target_audience}
【行业前沿】{industry_trends}
【教学风格】{teaching_style}

要求：
1. 内容应结合行业最新动态
2. 难度适中，匹配目标受众水平
3. 包含实际案例或应用场景
4. 突出课程的特色与差异化
5. {special_requirements}
"""

    def __init__(
        self,
        model_name: str = "meta-llama/Meta-Llama-3-7B-Instruct",
        device: str = "auto",
        max_length: int = 2048,
        temperature: float = 0.7,
        use_4bit: bool = True,
    ):
        """
        初始化课程内容生成器

        Args:
            model_name: 模型名称（Hugging Face ID 或本地路径）
            device:     设备（"auto"/"cpu"/"cuda:0"）
            max_length: 最大生成长度
            temperature: 生成温度
            use_4bit:   是否使用 4-bit 量化
        """
        self._model_name = model_name
        self._max_length = max_length
        self._temperature = temperature

        logger.info(f"加载 LLM 模型: {model_name}")

        # 量化配置（节省显存）
        quantization_config = None
        if use_4bit:
            from transformers import BitsAndBytesConfig
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
            )

        self._tokenizer = AutoTokenizer.from_pretrained(model_name)
        self._tokenizer.pad_token = self._tokenizer.eos_token

        self._model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=quantization_config,
            device_map=device if device == "auto" else None,
            torch_dtype=torch.float16,
            trust_remote_code=True,
        )

        if device != "auto":
            self._model.to(device)
        self._model.eval()

        self._pipe = pipeline(
            "text-generation",
            model=self._model,
            tokenizer=self._tokenizer,
            max_new_tokens=max_length,
            temperature=temperature,
            do_sample=True,
            top_p=0.9,
        )

    def generate_lesson_plan(
        self,
        course_name: str,
        course_description: str,
        target_audience: str = "本科生",
        industry_trends: str = "",
        teaching_style: str = "启发式",
        special_requirements: str = "",
    ) -> str:
        """
        生成课程教案

        Args:
            course_name:         课程名称
            course_description:  课程描述
            target_audience:     目标受众
            industry_trends:     行业前沿动态
            teaching_style:      教学风格
            special_requirements:特殊要求

        Returns:
            生成的教案内容
        """
        prompt = self.SYSTEM_PROMPT_TEMPLATE.format(
            content_type="一份详细教案",
            course_name=course_name,
            course_description=course_description,
            target_audience=target_audience,
            industry_trends=industry_trends,
            teaching_style=teaching_style,
            special_requirements=special_requirements,
        )

        messages = [
            {"role": "system", "content": "你是一位资深的大学课程设计专家。"},
            {"role": "user", "content": prompt},
        ]

        response = self._pipe(messages)[0]["generated_text"]
        return self._extract_response(response)

    def generate_case_study(
        self,
        course_name: str,
        industry_focus: str,
        difficulty: str = "中等",
    ) -> str:
        """
        生成行业案例

        Args:
            course_name:    课程名称
            industry_focus: 行业聚焦
            difficulty:     难度

        Returns:
            生成的案例内容
        """
        prompt = f"""请为课程《{course_name}》生成一个行业案例。

行业领域：{industry_focus}
案例难度：{difficulty}

要求：
1. 案例应真实反映该行业的当前挑战
2. 包含背景、问题描述、解决思路
3. 与课程知识点紧密关联
4. 提供思考题供学生讨论"""

        messages = [
            {"role": "system", "content": "你是一位行业案例分析专家。"},
            {"role": "user", "content": prompt},
        ]

        response = self._pipe(messages)[0]["generated_text"]
        return self._extract_response(response)

    def generate_quiz_questions(
        self,
        topic: str,
        num_questions: int = 5,
        difficulty: str = "中等",
        question_types: List[str] = None,
    ) -> List[str]:
        """
        生成测验题目

        Args:
            topic:           主题
            num_questions:   题目数量
            difficulty:      难度
            question_types:  题型列表

        Returns:
            题目列表
        """
        if question_types is None:
            question_types = ["选择题", "简答题"]

        prompt = f"""请根据以下主题生成 {num_questions} 道 {difficulty} 难度的题目。

主题：{topic}
题型：{'、'.join(question_types)}

要求：
1. 题目应覆盖该主题的核心知识点
2. 答案需准确、完整
3. 标注每题的分值"""

        messages = [
            {"role": "system", "content": "你是一位课程评估设计专家。"},
            {"role": "user", "content": prompt},
        ]

        response = self._pipe(messages)[0]["generated_text"]
        raw_text = self._extract_response(response)
        # 简单按换行拆分题目
        questions = [q.strip() for q in raw_text.split("\n\n") if q.strip()]
        return questions[:num_questions]

    def _extract_response(self, response: Any) -> str:
        """从模型响应中提取生成文本"""
        if isinstance(response, list):
            response = response[0]["generated_text"]
        if isinstance(response, dict):
            response = response.get("generated_text", str(response))
        # 去除 prompt 部分（保留最后一段）
        return str(response).strip()

    def update_teaching_style(self, new_temperature: float = 0.7):
        """更新生成参数"""
        self._temperature = new_temperature
        self._pipe.model.config.temperature = new_temperature
        logger.info(f"生成温度已更新为 {new_temperature}")
