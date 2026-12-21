# -*- coding: utf-8 -*-
"""模型与数据集的来源解析。

本地存在对应目录时直接使用，缺失时回退到 HuggingFace Hub 上的公开模型与数据集，
这样同一套代码既能离线运行，也能直接部署到云端的 Streamlit。
"""
from __future__ import annotations

from config import display, resolve

HUB_MODEL_ID = "hfl/rbt3"
HUB_DATASET_ID = "seamew/ChnSentiCorp"


def is_local_model(model_dir: str) -> bool:
    """本地是否已有可用的模型目录。"""
    return (resolve(model_dir) / "config.json").exists()


def is_local_dataset(data_dir: str) -> bool:
    """本地是否已有 save_to_disk 格式的数据集目录。"""
    return (resolve(data_dir) / "dataset_dict.json").exists()


def model_source(model_dir: str) -> str:
    """返回 from_pretrained 可用的来源：本地目录或云端模型 id。"""
    return str(resolve(model_dir)) if is_local_model(model_dir) else HUB_MODEL_ID


def model_label(model_dir: str) -> str:
    """给日志用的模型来源说明（不暴露本机路径）。"""
    return display(resolve(model_dir)) if is_local_model(model_dir) else f"{HUB_MODEL_ID}（云端下载）"


def dataset_label(data_dir: str) -> str:
    """给日志用的数据集来源说明（不暴露本机路径）。"""
    return display(resolve(data_dir)) if is_local_dataset(data_dir) else f"{HUB_DATASET_ID}（云端下载）"


def load_dataset_any(data_dir: str):
    """优先读取本地 save_to_disk 数据集，缺失时从 Hub 在线加载。"""
    from datasets import load_dataset, load_from_disk

    if is_local_dataset(data_dir):
        return load_from_disk(str(resolve(data_dir)))

    ds = load_dataset(HUB_DATASET_ID)
    # Hub 上的划分名是 validation，本地是 test，这里统一成 test 供后续代码使用
    if "test" not in ds and "validation" in ds:
        ds["test"] = ds["validation"]
    return ds
