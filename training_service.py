# -*- coding: utf-8 -*-
"""后台训练服务：把耗时的训练放到子线程，主线程（界面）不卡死。

界面只通过 get_job()/snapshot() 读取状态，通过 start_training()/request_stop() 控制，
通过 predict() 使用训练好的模型。
"""
from __future__ import annotations

import inspect
import threading
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from config import TrainConfig, display
from resources import dataset_label, load_dataset_any, model_label, model_source

LABELS = {0: "负面", 1: "正面"}


@dataclass
class JobState:
    """训练任务状态。所有写入都在锁内完成，保证线程安全。"""

    status: str = "idle"  # idle / preparing / training / evaluating / finished / failed / stopped
    stage: str = "等待开始"
    progress: float = 0.0  # 0.0 ~ 1.0
    logs: list[str] = field(default_factory=list)
    history: list[dict] = field(default_factory=list)  # Trainer 的日志记录
    metrics: dict = field(default_factory=dict)
    error: str = ""
    traceback_text: str = ""
    dataset_info: dict = field(default_factory=dict)
    model_ready: bool = False
    stop_requested: bool = False
    started_at: float = 0.0
    finished_at: float = 0.0
    max_length: int = 128

    # 运行时对象（不参与快照）
    model: Any = None
    tokenizer: Any = None
    device: Any = None

    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    # ---------- 写入接口 ----------
    def log(self, message: str) -> None:
        with self._lock:
            self.logs.append(f"[{time.strftime('%H:%M:%S')}] {message}")
            if len(self.logs) > 2000:
                del self.logs[:500]

    def set(self, **kwargs: Any) -> None:
        with self._lock:
            for k, v in kwargs.items():
                setattr(self, k, v)

    def add_history(self, record: dict) -> None:
        with self._lock:
            self.history.append(record)

    # ---------- 读取接口 ----------
    def snapshot(self) -> dict:
        with self._lock:
            now = time.time()
            elapsed = 0.0
            if self.started_at:
                elapsed = (self.finished_at or now) - self.started_at
            return {
                "status": self.status,
                "stage": self.stage,
                "progress": self.progress,
                "logs": list(self.logs),
                "history": list(self.history),
                "metrics": dict(self.metrics),
                "error": self.error,
                "traceback_text": self.traceback_text,
                "dataset_info": dict(self.dataset_info),
                "model_ready": self.model_ready,
                "stop_requested": self.stop_requested,
                "elapsed": elapsed,
            }


# 每个账号一份训练状态：模型与训练结果按账号隔离，别人看不到也用不了。
# Streamlit 重跑脚本时模块只导入一次，状态得以保留。
_JOBS: dict[str, JobState] = {}
_JOBS_LOCK = threading.Lock()
_THREAD: threading.Thread | None = None
_RUNNING_USER = ""


def _job_key(username: str) -> str:
    return (username or "").strip() or "default"


def get_job(username: str = "") -> JobState:
    """取某个账号的训练状态，没有则新建。"""
    key = _job_key(username)
    with _JOBS_LOCK:
        job = _JOBS.get(key)
        if job is None:
            job = JobState()
            _JOBS[key] = job
        return job


def snapshot(username: str = "") -> dict:
    return get_job(username).snapshot()


def is_running() -> bool:
    return _THREAD is not None and _THREAD.is_alive()


def running_user() -> str:
    """当前正在训练的账号；没有训练时返回空字符串。"""
    return _RUNNING_USER if is_running() else ""


def request_stop(username: str = "") -> None:
    job = get_job(username)
    job.set(stop_requested=True)
    job.log("已请求停止，将在当前 step 结束后停止……")


def _make_progress_callback(job: JobState):
    """构造进度回调；transformers 延迟到这里导入，界面首次加载无需等待重型依赖。"""
    from transformers import TrainerCallback

    class _ProgressCallback(TrainerCallback):
        """把训练过程实时写回 JobState，并支持中途停止。"""

        BASE = 0.30
        SPAN = 0.60

        def __init__(self, job: JobState) -> None:
            self.job = job

        def on_log(self, args, state, control, logs=None, **kwargs):  # noqa: ANN001
            if not logs:
                return
            record = {"step": state.global_step, **{k: v for k, v in logs.items() if isinstance(v, (int, float))}}
            self.job.add_history(record)
            parts = [f"step {state.global_step}"]
            for key in ("loss", "learning_rate", "eval_loss", "eval_accuracy"):
                if key in logs:
                    value = logs[key]
                    parts.append(f"{key}={value:.4f}" if isinstance(value, float) else f"{key}={value}")
            self.job.log(" | ".join(parts))

        def on_step_end(self, args, state, control, **kwargs):  # noqa: ANN001
            if state.max_steps:
                self.job.set(progress=min(self.BASE + self.SPAN * state.global_step / state.max_steps, 0.90))
            if self.job.stop_requested:
                control.should_training_stop = True

    return _ProgressCallback(job)


def _compute_metrics(eval_pred):  # noqa: ANN001
    logits, labels = eval_pred
    preds = logits.argmax(axis=-1)
    return {"accuracy": float((preds == labels).mean())}


def start_training(cfg: TrainConfig, username: str = "") -> bool:
    """启动后台训练线程，返回是否成功启动。

    同一时间只允许一个训练任务（云端 1 GB 内存跑不了两个），
    但每个账号的训练状态与模型各自独立。
    """
    global _THREAD, _RUNNING_USER
    if is_running():
        return False

    job = get_job(username)
    with job._lock:
        job.status = "preparing"
        job.stage = "准备训练环境"
        job.progress = 0.0
        job.logs.clear()
        job.history.clear()
        job.metrics = {}
        job.error = ""
        job.traceback_text = ""
        job.model_ready = False
        job.stop_requested = False
        job.started_at = time.time()
        job.finished_at = 0.0
        job.model = None
        job.tokenizer = None
        job.max_length = cfg.max_length

    _RUNNING_USER = _job_key(username)
    _THREAD = threading.Thread(target=_run, args=(cfg, job), daemon=True)
    _THREAD.start()
    return True


def _run(cfg: TrainConfig, job: JobState) -> None:
    try:
        import torch
        from datasets import load_from_disk
        from transformers import (
            AutoModelForSequenceClassification,
            AutoTokenizer,
            DataCollatorWithPadding,
            Trainer,
            TrainingArguments,
            set_seed,
        )

        set_seed(cfg.seed)
        job.log("开始一次新的训练任务")
        job.log(f"模型来源：{model_label(cfg.model_dir)}")
        job.log(f"数据集来源：{dataset_label(cfg.data_dir)}")
        job.log(f"训练样本={cfg.train_size}，测试样本={cfg.test_size}，轮次={cfg.num_train_epochs}，学习率={cfg.learning_rate:g}")

        # 1) 加载数据集
        job.set(stage="加载数据集", progress=0.05)
        dataset = load_dataset_any(cfg.data_dir)
        train_len = len(dataset["train"])
        test_len = len(dataset["test"])
        train_n = min(cfg.train_size, train_len)
        test_n = min(cfg.test_size, test_len)
        train_ds = dataset["train"].shuffle(seed=cfg.seed).select(range(train_n))
        test_ds = dataset["test"].shuffle(seed=cfg.seed).select(range(test_n))
        job.set(dataset_info={"train_available": train_len, "test_available": test_len, "train_used": train_n, "test_used": test_n})
        job.log(f"数据集加载完成：训练集可用 {train_len} 条，使用 {train_n} 条；测试集可用 {test_len} 条，使用 {test_n} 条")
        if train_n < cfg.train_size:
            job.log(f"注意：请求的训练样本 {cfg.train_size} 超过上限，已自动截断为 {train_n}")
        job.set(progress=0.12)

        # 2) 分词器与编码
        job.set(stage="加载分词器并编码数据")
        tokenizer = AutoTokenizer.from_pretrained(model_source(cfg.model_dir))
        job.log(f"分词器类型：{type(tokenizer).__name__}")

        def encode(batch):
            return tokenizer(batch["text"], truncation=True, max_length=cfg.max_length)

        train_ds = train_ds.map(encode, batched=True, batch_size=100, remove_columns=["text"])
        test_ds = test_ds.map(encode, batched=True, batch_size=100, remove_columns=["text"])
        job.log("数据编码完成（已按 max_length 截断）")
        job.set(progress=0.24)

        # 3) 加载模型
        job.set(stage="加载预训练模型")
        device = torch.device("cuda" if (cfg.use_cuda and torch.cuda.is_available()) else "cpu")
        if cfg.use_cuda and device.type == "cpu":
            job.log("未检测到可用 GPU，已自动退回 CPU 运行")
        allow_legacy_weights()
        model = AutoModelForSequenceClassification.from_pretrained(
            model_source(cfg.model_dir), num_labels=2
        ).to(device)
        job.set(model=model, tokenizer=tokenizer, device=device)
        job.log(f"模型加载完成，运行设备：{device}")

        # 4) 训练参数与训练器
        job.set(stage="构建训练器")
        args = TrainingArguments(**cfg.training_kwargs())
        trainer_kwargs = dict(
            model=model,
            args=args,
            train_dataset=train_ds,
            eval_dataset=test_ds,
            compute_metrics=_compute_metrics,
            data_collator=DataCollatorWithPadding(tokenizer),
            callbacks=[_make_progress_callback(job)],
        )
        # transformers 5.x 用 processing_class 取代 tokenizer 参数
        if "processing_class" in inspect.signature(Trainer.__init__).parameters:
            trainer_kwargs["processing_class"] = tokenizer
        trainer = Trainer(**trainer_kwargs)

        # 5) 训练
        job.set(status="training", stage="训练中", progress=0.30)
        job.log("开始训练……")
        trainer.train()

        if job.stop_requested:
            job.set(status="stopped", stage="已停止", progress=job.snapshot()["progress"])
            job.log("训练已被手动停止")
            job.set(finished_at=time.time(), model_ready=True)
            return

        # 6) 评估与保存
        job.set(status="evaluating", stage="评估并保存模型", progress=0.92)
        metrics = trainer.evaluate()
        clean_metrics = {k: float(v) for k, v in metrics.items() if isinstance(v, (int, float))}
        job.set(metrics=clean_metrics)
        job.log("评估完成：" + "，".join(f"{k}={v:.4f}" for k, v in clean_metrics.items() if "runtime" not in k))

        best_dir = cfg.output_path / "best_model"
        trainer.save_model(str(best_dir))
        tokenizer.save_pretrained(str(best_dir))
        job.log(f"模型已保存到：{display(best_dir)}")

        job.set(model=model, tokenizer=tokenizer, model_ready=True)
        job.set(status="finished", stage="训练完成", progress=1.0, finished_at=time.time())
        job.log("训练完成，可切换到“模型试用”输入句子测试")

    except Exception as e:  # noqa: BLE001
        job.set(
            status="failed",
            stage="训练失败",
            error=f"{type(e).__name__}: {e}",
            traceback_text=traceback.format_exc(),
            finished_at=time.time(),
        )
        job.log(f"训练失败：{type(e).__name__}: {e}")


def allow_legacy_weights() -> None:
    """兼容旧版权重：rbt3 的 pytorch_model.bin 不是 zip 格式，新版 torch 默认拒绝加载。

    torch 2.6 起 torch.load 默认 weights_only=True，遇到旧格式会抛 UnpicklingError。
    这里的模型文件来自本人可控的安装包或用户上传，因此放开该限制。
    """
    import torch

    if getattr(torch.load, "_legacy_compat", False):
        return
    original = torch.load

    def compat_load(*args, **kwargs):
        # transformers 会显式传 weights_only=True，这里必须强制覆盖而不是 setdefault
        kwargs["weights_only"] = False
        return original(*args, **kwargs)

    compat_load._legacy_compat = True
    torch.load = compat_load


def load_trained_model(model_dir: str, username: str = "", use_cuda: bool = False) -> None:
    """加载已训练好的模型用于推理（无需重新训练）。"""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    allow_legacy_weights()
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    device = torch.device("cuda" if (use_cuda and torch.cuda.is_available()) else "cpu")
    model.to(device)
    model.eval()
    job = get_job(username)
    job.set(model=model, tokenizer=tokenizer, device=device, model_ready=True)
    job.log(f"已加载模型：{model_dir}（设备：{device}）")


def predict(text: str, username: str = "", max_length: int | None = None) -> dict:
    """对一句话做情感预测，返回标签与两类概率（只使用当前账号自己的模型）。"""
    import torch

    job = get_job(username)
    if not job.model_ready or job.model is None:
        raise RuntimeError("模型尚未就绪，请先完成一次训练，或在“模型试用”中加载已训练的模型")

    model, tokenizer, device = job.model, job.tokenizer, job.device
    model.eval()
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=max_length or job.max_length,
        padding=True,
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        logits = model(**inputs).logits
    probs = torch.softmax(logits, dim=-1)[0].tolist()
    index = int(max(range(len(probs)), key=lambda i: probs[i]))
    return {"label": LABELS.get(index, str(index)), "index": index, "probs": probs}
