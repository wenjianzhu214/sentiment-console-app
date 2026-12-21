# -*- coding: utf-8 -*-
"""模型与数据集的来源解析。

只使用本机已有资源：随安装包分发的模型/数据集，或使用者在网页上传的压缩包。
不联网下载，也不调用 HuggingFace。
"""
from __future__ import annotations

from config import display, resolve


def is_local_model(model_dir: str) -> bool:
    """本地是否已有可用的模型目录。"""
    return (resolve(model_dir) / "config.json").exists()


def is_local_dataset(data_dir: str) -> bool:
    """本地是否已有 save_to_disk 格式的数据集目录。"""
    return (resolve(data_dir) / "dataset_dict.json").exists()


def model_source(model_dir: str) -> str:
    """返回 from_pretrained 可用的模型目录；缺失时抛出明确提示。"""
    if not is_local_model(model_dir):
        raise FileNotFoundError(
            "未找到模型：请上传模型压缩包，或把模型目录放到项目根目录（默认 rbt3）"
        )
    return str(resolve(model_dir))


def model_label(model_dir: str) -> str:
    """给日志用的模型来源说明（不暴露本机路径）。"""
    return display(resolve(model_dir)) if is_local_model(model_dir) else "未找到模型"


def dataset_source(data_dir: str) -> str:
    """返回数据集目录；缺失时抛出明确提示。"""
    if not is_local_dataset(data_dir):
        raise FileNotFoundError(
            "未找到数据集：请上传数据集压缩包，或把 save_to_disk 数据集放到项目根目录（默认 ChnSentiCorp）"
        )
    return str(resolve(data_dir))


def dataset_label(data_dir: str) -> str:
    """给日志用的数据集来源说明（不暴露本机路径）。"""
    return display(resolve(data_dir)) if is_local_dataset(data_dir) else "未找到数据集"


def load_dataset_any(data_dir: str):
    """读取本地 save_to_disk 数据集；缺失时抛出明确提示。"""
    from datasets import load_from_disk

    return load_from_disk(dataset_source(data_dir))
