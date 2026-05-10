"""
配置管理工具

提供统一的配置加载和访问接口，支持 YAML 配置文件
和 Python 字典两种配置源。
"""

import logging
import os
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

logger = logging.getLogger(__name__)


class ConfigManager:
    """
    配置管理器

    支持从 YAML 文件加载配置，提供层级化的配置访问接口。
    """

    _instance = None
    _config: Dict[str, Any] = {}

    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        config_path: Optional[str] = None,
        config_dict: Optional[Dict[str, Any]] = None,
    ):
        """
        初始化配置管理器（单例）

        Args:
            config_path:  YAML 配置文件路径
            config_dict:  配置字典
        """
        if config_path and not self._config:
            self.load_from_file(config_path)
        if config_dict and not self._config:
            self._config = config_dict

    def load_from_file(self, config_path: str):
        """从 YAML 文件加载配置"""
        path = Path(config_path)
        if not path.exists():
            logger.warning(f"配置文件不存在: {config_path}")
            return

        try:
            with open(path, "r", encoding="utf-8") as f:
                self._config = yaml.safe_load(f) or {}
            logger.info(f"配置已加载: {config_path}")
        except Exception as e:
            logger.error(f"加载配置文件失败: {e}")

    def get(
        self,
        key: str,
        default: Any = None,
        required: bool = False,
    ) -> Any:
        """
        获取配置项（支持点号分隔的层级访问）

        Args:
            key:      配置键（如 "models.llm.name"）
            default:  默认值
            required: 是否必需

        Returns:
            配置值
        """
        keys = key.split(".")
        value = self._config

        for k in keys:
            if isinstance(value, dict):
                value = value.get(k)
            else:
                if required:
                    raise KeyError(f"缺少必需的配置项: {key}")
                return default

        if value is not None:
            return value
        if required:
            raise KeyError(f"缺少必需的配置项: {key}")
        return default

    def set(self, key: str, value: Any):
        """设置配置项"""
        keys = key.split(".")
        config = self._config
        for k in keys[:-1]:
            if k not in config:
                config[k] = {}
            config = config[k]
        config[keys[-1]] = value

    def get_all(self) -> Dict[str, Any]:
        """获取全部配置"""
        return self._config

    def reload(self, config_path: str):
        """重新加载配置"""
        self._config = {}
        self.load_from_file(config_path)

    @staticmethod
    def find_config(
        filename: str = "config.yaml",
        search_paths: Optional[list] = None,
    ) -> Optional[str]:
        """
        查找配置文件

        Args:
            filename:     配置文件名
            search_paths: 搜索路径列表

        Returns:
            找到的配置文件路径，未找到返回 None
        """
        if search_paths is None:
            search_paths = [
                ".",
                "./configs",
                "../configs",
                os.path.expanduser("~/.ai-course-platform"),
            ]

        for search_path in search_paths:
            full_path = os.path.join(search_path, filename)
            if os.path.exists(full_path):
                return full_path
        return None
