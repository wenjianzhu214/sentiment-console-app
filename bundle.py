# -*- coding: utf-8 -*-
"""内置资源包：把仓库里分卷存放的模型与数据集，在运行时拼装成可用目录。

GitHub 网页上传单文件上限 25 MB，而模型权重约 149 MB，因此权重要切成多个分卷。
应用启动时按 manifest.json 把分卷合并到临时目录，再从该目录加载模型与数据。
"""
from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path

import streamlit as st

APP_DIR = Path(__file__).resolve().parent
BUNDLE_DIR = APP_DIR / "bundle"


def has_bundle() -> bool:
    """仓库里是否带了内置资源包。"""
    return (BUNDLE_DIR / "manifest.json").exists()


@st.cache_resource(show_spinner="正在展开内置模型与数据集…")
def assembled() -> tuple[str, str]:
    """拼装分卷资源，返回 (模型目录, 数据集目录)；没有内置资源时返回空串。"""
    if not has_bundle():
        return "", ""

    manifest = json.loads((BUNDLE_DIR / "manifest.json").read_text(encoding="utf-8"))
    root = Path(tempfile.mkdtemp(prefix="bundle_"))
    model_dir = root / "model"
    data_dir = root / "data"

    for dst, src in manifest["model"]["files"].items():
        (model_dir / dst).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(BUNDLE_DIR / src, model_dir / dst)

    weight = model_dir / manifest["model"]["weight_name"]
    with weight.open("wb") as out:
        for part in manifest["model"]["weight_parts"]:
            with (BUNDLE_DIR / part).open("rb") as fh:
                shutil.copyfileobj(fh, out, 1024 * 1024)

    for dst, src in manifest["data"]["files"].items():
        (data_dir / dst).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(BUNDLE_DIR / src, data_dir / dst)

    return str(model_dir), str(data_dir)


def default_model_dir() -> str:
    """界面默认模型路径：内置资源优先，否则用工程目录下的 rbt3。"""
    if not has_bundle():
        return "rbt3"
    return assembled()[0] or "rbt3"


def default_dataset_dir() -> str:
    """界面默认数据集路径：内置资源优先，否则用工程目录下的 ChnSentiCorp。"""
    if not has_bundle():
        return "ChnSentiCorp"
    return assembled()[1] or "ChnSentiCorp"
