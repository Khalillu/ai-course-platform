"""
教学图例生成器 — 基于扩散模型生成课程相关的可视化素材

支持生成课程插图、知识图谱可视化、数据图表等教学辅助图像。
"""

import logging
from typing import Dict, List, Optional

import torch
from diffusers import StableDiffusionPipeline

logger = logging.getLogger(__name__)


class CourseImageGenerator:
    """
    课程教学图例生成器

    使用 Stable Diffusion 生成与课程内容相关的
    插图、示意图、概念图等教学可视化素材。
    """

    def __init__(
        self,
        model_name: str = "runwayml/stable-diffusion-v1-5",
        device: str = "cpu",
        use_safety_checker: bool = False,
    ):
        """
        初始化图像生成器

        Args:
            model_name:        扩散模型名称
            device:            设备
            use_safety_checker: 是否启用安全检查器
        """
        self._device = device
        logger.info(f"加载图像生成模型: {model_name}")

        self._pipe = StableDiffusionPipeline.from_pretrained(
            model_name,
            torch_dtype=torch.float16 if device != "cpu" else torch.float32,
            safety_checker=None if not use_safety_checker else None,
        )
        self._pipe.to(device)
        self._pipe.set_progress_bar_config(disable=True)

    def generate_concept_image(
        self,
        concept: str,
        style: str = "educational illustration",
        width: int = 512,
        height: int = 512,
        negative_prompt: str = "text, watermark, low quality, blurry",
        num_inference_steps: int = 30,
    ) -> str:
        """
        生成课程概念图

        Args:
            concept:              概念描述
            style:                图像风格
            width, height:        图像尺寸
            negative_prompt:      负向提示词
            num_inference_steps:  推理步数

        Returns:
            生成图像的保存路径
        """
        prompt = (
            f"Educational illustration of {concept}, "
            f"{style}, clean, professional, "
            f"clear visual explanation, high quality"
        )

        with torch.no_grad():
            image = self._pipe(
                prompt=prompt,
                negative_prompt=negative_prompt,
                width=width,
                height=height,
                num_inference_steps=num_inference_steps,
            ).images[0]

        # 保存图像到临时目录
        import os
        import tempfile
        import uuid

        output_dir = "/tmp/course_images"
        os.makedirs(output_dir, exist_ok=True)
        output_path = os.path.join(output_dir, f"{uuid.uuid4().hex}.png")
        image.save(output_path)

        logger.info(f"概念图已生成: {output_path}")
        return output_path

    def generate_knowledge_graph_viz(
        self,
        entities: List[str],
        relations: List[str],
    ) -> str:
        """
        生成知识图谱可视化图

        Args:
            entities:  实体列表
            relations: 关系列表

        Returns:
            图像保存路径
        """
        entities_str = ", ".join(entities[:10])
        relations_str = ", ".join(relations[:10])

        prompt = (
            f"A knowledge graph visualization showing "
            f"entities: {entities_str} and "
            f"relations: {relations_str}, "
            f"node-link diagram style, educational, clean design"
        )

        with torch.no_grad():
            image = self._pipe(
                prompt=prompt,
                negative_prompt="text, cluttered, low quality",
                num_inference_steps=25,
            ).images[0]

        import os
        import uuid

        output_dir = "/tmp/course_images"
        os.makedirs(output_dir, exist_ok=True)
        output_path = os.path.join(output_dir, f"kg_{uuid.uuid4().hex}.png")
        image.save(output_path)

        return output_path

    def release_memory(self):
        """释放 GPU 显存"""
        if self._device != "cpu":
            self._pipe.to("cpu")
            torch.cuda.empty_cache()
            logger.info("显存已释放")
