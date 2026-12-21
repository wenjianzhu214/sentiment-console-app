# -*- coding: utf-8 -*-
"""训练参数定义、校验与 TrainingArguments 兼容构造。

界面里所有路径都以“相对项目根目录”的形式展示与填写，
既方便迁移，也不会把使用者的本机目录暴露在页面上。
"""
from __future__ import annotations

import inspect
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

# 项目根目录（本文件位于 可视化练习/ 下，上一级即为 自然语言/）
APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent


def _writable_output_default() -> str:
    """输出目录：优先用程序目录下的 output_dir，云端只读时退回临时目录。"""
    for candidate in (APP_DIR / "output_dir", Path(tempfile.gettempdir()) / "sentiment_output"):
        try:
            candidate.mkdir(parents=True, exist_ok=True)
            probe = candidate / ".probe"
            probe.write_text("1", encoding="utf-8")
            probe.unlink()
            return candidate.name if candidate.parent == APP_DIR else str(candidate)
        except OSError:
            continue
    return str(Path(tempfile.gettempdir()) / "sentiment_output")


# 界面上展示与填写的路径
DEFAULT_MODEL_DIR = "rbt3"
DEFAULT_DATA_DIR = "ChnSentiCorp"
DEFAULT_OUTPUT_DIR = _writable_output_default()


def resolve(path_text: str) -> Path:
    """把界面输入的路径解析成绝对路径。

    相对路径先看程序目录（云端仓库根），再回退到项目根目录，
    这样同一套代码在本地和云端都能找到资源。
    """
    p = Path(str(path_text).strip())
    if p.is_absolute():
        return p
    local = APP_DIR / p
    return local if local.exists() else (PROJECT_ROOT / p)


def resolve_output(path_text: str) -> Path:
    """输出目录相对程序所在目录解析，方便整个文件夹拷贝到别处运行。"""
    p = Path(str(path_text).strip())
    return p if p.is_absolute() else (APP_DIR / p)


def display(path_text: str | Path) -> str:
    """把绝对路径转成相对项目根目录的展示文本，避免暴露本机目录结构。"""
    try:
        return str(Path(path_text).resolve().relative_to(PROJECT_ROOT))
    except Exception:  # noqa: BLE001
        return Path(path_text).name


def cuda_available() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


@dataclass
class TrainConfig:
    """一次训练所需的全部参数，均可由界面传入。"""

    model_dir: str = DEFAULT_MODEL_DIR
    data_dir: str = DEFAULT_DATA_DIR
    output_dir: str = DEFAULT_OUTPUT_DIR
    owner: str = ""  # 训练结果归谁：每个账号一个子目录，互不可见

    train_size: int = 400
    test_size: int = 200

    num_train_epochs: float = 1.0
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    train_batch_size: int = 8
    eval_batch_size: int = 8
    eval_steps: int = 20
    save_steps: int = 50
    eval_strategy: str = "steps"
    save_strategy: str = "no"
    max_length: int = 128
    seed: int = 2024
    use_cuda: bool = False

    # ---------- 路径 ----------
    @property
    def model_path(self) -> Path:
        return resolve(self.model_dir)

    @property
    def data_path(self) -> Path:
        return resolve(self.data_dir)

    @property
    def output_path(self) -> Path:
        base = resolve_output(self.output_dir)
        return base / self.owner.strip() if self.owner.strip() else base

    # ---------- 校验 ----------
    def validate(self) -> list[str]:
        """返回错误信息列表；为空表示配置可用。"""
        errors: list[str] = []

        model = self.model_path
        if not model.is_dir():
            errors.append(f"未找到模型目录（默认 rbt3），请上传模型或放到项目根目录")
        elif not (model / "config.json").exists():
            errors.append("模型目录缺少 config.json，请确认是 HuggingFace 模型目录")
        elif not ((model / "pytorch_model.bin").exists() or (model / "model.safetensors").exists()):
            errors.append("模型目录缺少权重文件（pytorch_model.bin 或 model.safetensors）")

        data = self.data_path
        if not data.is_dir():
            errors.append("未找到数据集目录（默认 ChnSentiCorp），请上传数据集或放到项目根目录")
        elif not (
            (data / "dataset_dict.json").exists() or any(data.glob("*.arrow")) or any(data.glob("*/*.arrow"))
        ):
            errors.append("数据集目录不是 save_to_disk 格式（缺少 dataset_dict.json / arrow 文件）")

        if self.train_size <= 0:
            errors.append("训练样本量必须大于 0")
        if self.test_size <= 0:
            errors.append("测试样本量必须大于 0")
        if self.num_train_epochs <= 0:
            errors.append("训练轮次必须大于 0")
        if self.learning_rate <= 0:
            errors.append("学习率必须大于 0")
        if self.train_batch_size <= 0 or self.eval_batch_size <= 0:
            errors.append("批次大小必须大于 0")
        if self.eval_strategy == "steps" and self.eval_steps <= 0:
            errors.append("按步评估时 eval_steps 必须大于 0")
        if self.save_strategy == "steps" and self.save_steps <= 0:
            errors.append("按步保存时 save_steps 必须大于 0")
        if self.max_length <= 0:
            errors.append("最大序列长度必须大于 0")

        try:
            self.output_path.mkdir(parents=True, exist_ok=True)
        except Exception as e:  # noqa: BLE001
            errors.append(f"输出目录无法创建：{e}")

        return errors

    # ---------- TrainingArguments 兼容构造 ----------
    def training_kwargs(self) -> dict:
        """按当前 transformers 版本生成可用的 TrainingArguments 参数。

        transformers 5.x 将 evaluation_strategy 改名为 eval_strategy、移除 no_cuda，
        这里通过签名探测自动适配，避免直接照搬旧脚本导致报错。
        """
        from transformers import TrainingArguments

        params = set(inspect.signature(TrainingArguments.__init__).parameters)
        kwargs: dict = {
            "output_dir": str(self.output_path),
            "eval_strategy": self.eval_strategy,
            "eval_steps": self.eval_steps,
            "save_strategy": self.save_strategy,
            "save_steps": self.save_steps,
            "num_train_epochs": self.num_train_epochs,
            "learning_rate": self.learning_rate,
            "weight_decay": self.weight_decay,
            "per_device_train_batch_size": self.train_batch_size,
            "per_device_eval_batch_size": self.eval_batch_size,
            "seed": self.seed,
            "logging_steps": max(1, min(self.eval_steps, 10)),
            "report_to": [],
            "overwrite_output_dir": True,
            "save_total_limit": 1,
        }

        # 设备选择：显式用 use_cpu 表达（v5），旧版回退到 no_cuda
        use_cpu = (not self.use_cuda) or (not cuda_available())
        if "use_cpu" in params:
            kwargs["use_cpu"] = use_cpu
        elif "no_cuda" in params:
            kwargs["no_cuda"] = use_cpu

        # 评估策略字段名兼容
        if "eval_strategy" not in params and "evaluation_strategy" in params:
            kwargs["evaluation_strategy"] = kwargs.pop("eval_strategy")

        return {k: v for k, v in kwargs.items() if k in params}
