import argparse
import json
import sys
import time
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from itertools import islice
from pathlib import Path
from typing import Literal, NotRequired, Self, TypedDict

import torch
from sklearn.metrics import accuracy_score, f1_score
from datasets import ClassLabel, Dataset
from torch.utils.data import RandomSampler
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from transformers import AutoConfig, AutoModelForSequenceClassification, PreTrainedModel
from transformers.configuration_utils import PreTrainedConfig
from transformers.modeling_outputs import SequenceClassifierOutput

# 兼容直接执行 runner/train.py。
sys.path.append(str(Path(__file__).resolve().parents[2]))
from src.config.config import DIR, FILENAME, HYPERPARAMETER as HP
from src.config.schema import MetricName
from src.preprocess.dataset import Loader, get_loader


type TrainMode = Literal["first", "continue"]
type Batch = Mapping[str, torch.Tensor]
type Scores = dict[MetricName, float]


class ModelInputs(TypedDict):
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    token_type_ids: NotRequired[torch.Tensor]
    labels: torch.Tensor


class Settings(TypedDict):
    batch_size: int
    metric: MetricName
    amp: bool
    train: str
    valid: str


class Checkpoint(TypedDict):
    epoch: int
    batch_in_epoch: int
    global_step: int
    best_metric: float | None
    checks_without_improvement: NotRequired[int]
    shuffle_seed: int
    log_dir: str
    settings: Settings
    model_config: str
    model: dict[str, torch.Tensor]
    optimizer: dict[str, object]
    scaler: dict[str, float | int]
    cpu_rng: torch.Tensor
    cuda_rng: torch.Tensor | None


@dataclass
class Metrics:
    """按样本汇总一个训练区间或一次完整验证的结果。"""

    loss_sum: float = 0.0
    labels: list[int] = field(default_factory=list)
    predictions: list[int] = field(default_factory=list)

    def update(self: Self, loss: torch.Tensor, logits: torch.Tensor, labels: torch.Tensor) -> None:
        self.loss_sum += float(loss.item()) * len(labels)
        self.labels.extend(labels.tolist())
        self.predictions.extend(logits.detach().argmax(dim=-1).tolist())

    def compute(self: Self) -> Scores:
        return {
            "loss": self.loss_sum / len(self.labels),
            "accuracy": float(accuracy_score(self.labels, self.predictions)),
            "f1-score": float(f1_score(
                self.labels, self.predictions, average="weighted", zero_division=0
            )),
        }


def check_settings(device: torch.device) -> None:
    if HP.SAVE_METRICE not in ("loss", "accuracy", "f1-score"):
        raise ValueError("SAVE_METRICE 只能是 loss、accuracy 或 f1-score")
    if type(HP.CHECK_STEPS) is not int or HP.CHECK_STEPS <= 0:
        raise ValueError("CHECK_STEPS 必须是正整数")
    if type(HP.EARLY_STOP) is not int or HP.EARLY_STOP <= 0:
        raise ValueError("EARLY_STOP 必须是正整数")
    if not isinstance(HP.IF_AUTOCAST, bool):
        raise ValueError("IF_AUTOCAST 必须为 True 或 False")
    if HP.IF_AUTOCAST and (
        device.type != "cuda" or not torch.cuda.is_available()
        or not torch.amp.autocast_mode.is_autocast_available("cuda")
        or torch.cuda.get_device_capability(device) < (5, 3)
    ):
        raise RuntimeError("当前设备不支持 CUDA FP16 混合精度，请设置 IF_AUTOCAST=False")


def dataset_of(loader: Loader) -> Dataset:
    """加载器使用 Hugging Face Dataset，标签和数据指纹由它提供。"""
    if not isinstance(loader.dataset, Dataset):
        raise TypeError("训练和验证需要 Hugging Face Dataset")
    return loader.dataset


def get_labels(train_loader: Loader, valid_loader: Loader) -> list[str]:
    """按标签文件的行序读取类别，并核对训练集和验证集的标签编号。"""
    path: Path = DIR.MODELS_DIR / FILENAME.LABELSMAP
    labels: list[str] = path.read_text(encoding="utf-8").splitlines()
    split: str
    loader: Loader
    for split, loader in (("train", train_loader), ("valid", valid_loader)):
        feature: object = dataset_of(loader).features["label"]
        if not isinstance(feature, ClassLabel) or labels != feature.names:
            raise ValueError(f"{path} 与 {split} 数据集的类别或顺序不一致")
    return labels


def forward_batch(
    model: PreTrainedModel, batch: Batch, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """训练和验证共用前向计算，返回损失、分类分数和真实标签。"""
    inputs: ModelInputs = {
        "input_ids": batch["input_ids"].to(device),
        "attention_mask": batch["attention_mask"].to(device),
        "labels": batch["labels"].to(device),
    }
    if "token_type_ids" in batch:
        inputs["token_type_ids"] = batch["token_type_ids"].to(device)
    with torch.amp.autocast(device.type, dtype=torch.float16, enabled=HP.IF_AUTOCAST):
        outputs: SequenceClassifierOutput = model(**inputs)
    if outputs.loss is None or outputs.logits is None:
        raise ValueError("分类模型必须返回 loss 和 logits")
    return outputs.loss, outputs.logits, inputs["labels"]


def train_one_batch(
    model: PreTrainedModel,
    batch: Batch,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scaler: torch.amp.GradScaler,
    metrics: Metrics,
) -> None:
    """处理单个训练批次。关闭 AMP 时，scaler 直接调用普通反向传播和优化器。"""
    optimizer.zero_grad(set_to_none=True)
    loss: torch.Tensor
    logits: torch.Tensor
    labels: torch.Tensor
    loss, logits, labels = forward_batch(model, batch, device)
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
    metrics.update(loss, logits, labels)


@torch.inference_mode()
def validate(model: PreTrainedModel, loader: Loader, device: torch.device) -> Scores:
    model.eval()
    metrics: Metrics = Metrics()
    batch: Batch
    for batch in tqdm(loader, desc="验证", leave=False):
        metrics.update(*forward_batch(model, batch, device))
    return metrics.compute()


def is_better(value: float, best: float | None) -> bool:
    if best is None:
        return True
    return value < best if HP.SAVE_METRICE == "loss" else value > best


@dataclass
class Progress:
    """epoch 从 0 开始，batch_in_epoch 表示本轮已处理的批次数。"""

    epoch: int = 0
    batch_in_epoch: int = 0
    global_step: int = 0
    best_metric: float | None = None
    checks_without_improvement: int = 0
    shuffle_seed: int = field(default_factory=lambda: int(torch.randint(2**31, ()).item()))
    log_dir: str = field(default_factory=lambda: time.strftime("%Y-%m-%d_%H-%M-%S"))


def evaluate_and_log(
    model: PreTrainedModel,
    valid_loader: Loader,
    device: torch.device,
    metrics: Metrics,
    writer: SummaryWriter,
    progress: Progress,
) -> None:
    """在同一步记录训练区间和完整验证集的指标，并按验证结果选优。"""
    valid: Scores = validate(model, valid_loader, device)
    model.train()
    step: int = progress.global_step
    split: str
    scores: Scores
    key: MetricName
    value: float
    for split, scores in (("train", metrics.compute()), ("valid", valid)):
        for key, value in scores.items():
            writer.add_scalar(f"{split}/{key}", value, step)
        values: str = (
            f"loss={scores['loss']:.6f} accuracy={scores['accuracy']:.6f} "
            f"f1-score={scores['f1-score']:.6f}"
        )
        tqdm.write(f"[step={step}] {split} {values}")
    writer.flush()

    score: float = valid[HP.SAVE_METRICE]
    if is_better(score, progress.best_metric):
        model.save_pretrained(DIR.MODELS_DIR / "best")
        progress.best_metric = score
        progress.checks_without_improvement = 0
        tqdm.write(f"已保存最佳模型，valid/{HP.SAVE_METRICE}={score:.6f}")
    else:
        progress.checks_without_improvement += 1
        tqdm.write(
            f"valid/{HP.SAVE_METRICE} 连续未改善 "
            f"{progress.checks_without_improvement}/{HP.EARLY_STOP}"
        )


def save_checkpoint(
    path: Path,
    model: PreTrainedModel,
    optimizer: torch.optim.Adam,
    scaler: torch.amp.GradScaler,
    progress: Progress,
    settings: Settings,
) -> None:
    """临时文件写完后再替换，写入中断时保留上一个完整断点。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp: Path = path.with_suffix(path.suffix + ".tmp")
    state: Checkpoint = {
        "epoch": progress.epoch,
        "batch_in_epoch": progress.batch_in_epoch,
        "global_step": progress.global_step,
        "best_metric": progress.best_metric,
        "checks_without_improvement": progress.checks_without_improvement,
        "shuffle_seed": progress.shuffle_seed,
        "log_dir": progress.log_dir,
        "settings": settings,
        "model_config": model.config.to_json_string(use_diff=False),
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict(),
        "cpu_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
    }
    torch.save(state, temp)
    temp.replace(path)


def load_training(
    mode: TrainMode, path: Path, device: torch.device, labels: list[str], settings: Settings
) -> tuple[PreTrainedModel, torch.optim.Adam, torch.amp.GradScaler, Progress]:
    """恢复时先在 CPU 读取断点，避免在显卡上额外保留整份 Adam 状态。"""
    state: Checkpoint | None = None
    model: PreTrainedModel
    id2label: dict[int, str] = dict(enumerate(labels))
    if mode == "continue" and path.is_file():
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["settings"] != settings:
            raise ValueError("断点与当前数据、批量大小、选优指标或 AMP 设置不一致")
        config_data: dict[str, object] = json.loads(state["model_config"])
        config: PreTrainedConfig = AutoConfig.for_model(**config_data)
        model = AutoModelForSequenceClassification.from_config(config)
        model.load_state_dict(state["model"])
    elif mode == "continue":
        # 兼容旧版保存在 models 根目录的 Hugging Face 权重。
        if not (DIR.MODELS_DIR / "config.json").is_file():
            raise FileNotFoundError(f"缺少断点 {path}，且未找到旧版模型")
        tqdm.write("仅加载旧版模型权重，优化器和训练进度从头开始")
        model = AutoModelForSequenceClassification.from_pretrained(DIR.MODELS_DIR)
    else:
        label2id: dict[str, int] = dict(zip(labels, range(len(labels)), strict=True))
        model = AutoModelForSequenceClassification.from_pretrained(
            "google-bert/bert-base-chinese", cache_dir=DIR.PRETRAINED_DIR,
            num_labels=len(labels), id2label=id2label, label2id=label2id,
        )

    if model.config.id2label != id2label:
        raise ValueError("模型与数据集的标签顺序不一致")
    model.to(device)
    optimizer: torch.optim.Adam = torch.optim.Adam(model.parameters(), lr=HP.LEARNING_RATE)
    scaler: torch.amp.GradScaler = torch.amp.GradScaler("cuda", enabled=HP.IF_AUTOCAST)
    if HP.IF_AUTOCAST and not scaler.is_enabled():
        raise RuntimeError("GradScaler 初始化失败，请检查 CUDA 环境")
    if state is None:
        return model, optimizer, scaler, Progress()

    optimizer.load_state_dict(state["optimizer"])
    scaler.load_state_dict(state["scaler"])
    progress: Progress = Progress(
        epoch=state["epoch"],
        batch_in_epoch=state["batch_in_epoch"],
        global_step=state["global_step"],
        best_metric=state["best_metric"],
        checks_without_improvement=state.get("checks_without_improvement", 0),
        shuffle_seed=state["shuffle_seed"],
        log_dir=state["log_dir"],
    )
    torch.set_rng_state(state["cpu_rng"])
    if device.type == "cuda" and state["cuda_rng"] is not None:
        torch.cuda.set_rng_state(state["cuda_rng"])
    tqdm.write(f"已恢复断点，完成 {progress.global_step} 步，本轮完成 {progress.batch_in_epoch} 批")
    return model, optimizer, scaler, progress


def train(type: TrainMode = "first") -> None:
    """first 从预训练模型开始，continue 优先恢复最新训练断点。"""
    if type not in ("first", "continue"):
        raise ValueError("只能选 first 和 continue 两种模式")
    device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    check_settings(device)
    name: str = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    tqdm.write(f"训练设备 {name}，AMP={HP.IF_AUTOCAST}")

    train_loader: Loader = get_loader("train")
    valid_loader: Loader = get_loader("valid")
    if not len(train_loader) or not len(valid_loader):
        raise ValueError("训练集和验证集不能为空")
    labels: list[str] = get_labels(train_loader, valid_loader)
    path: Path = DIR.MODELS_DIR / "latest" / FILENAME.CHECK_POINT
    settings: Settings = {
        "batch_size": HP.BATCH_SIZE, "metric": HP.SAVE_METRICE, "amp": HP.IF_AUTOCAST,
        "train": dataset_of(train_loader)._fingerprint,
        "valid": dataset_of(valid_loader)._fingerprint,
    }
    model: PreTrainedModel
    optimizer: torch.optim.Adam
    scaler: torch.amp.GradScaler
    progress: Progress
    model, optimizer, scaler, progress = load_training(type, path, device, labels, settings)
    if progress.checks_without_improvement >= HP.EARLY_STOP:
        tqdm.write("该断点已触发早停。如需继续训练，请调大 EARLY_STOP。")
        return
    total_steps: int = len(train_loader) * HP.EPOCHS
    # 断点总在区间统计结束后写入，续训从新统计区间开始。
    metrics: Metrics = Metrics()
    writer: SummaryWriter
    epoch: int
    batch: Batch

    with SummaryWriter(DIR.LOGS_DIR / progress.log_dir) as writer:
        for epoch in range(progress.epoch, HP.EPOCHS):
            tqdm.write(f"======Epoch {epoch + 1}/{HP.EPOCHS}======")
            model.train()
            # 单独控制本轮乱序。恢复时跳过已训练的批次，不消耗模型的随机数。
            generator: torch.Generator = torch.Generator().manual_seed(progress.shuffle_seed + epoch)
            if not isinstance(train_loader.sampler, RandomSampler):
                raise TypeError("训练集需要使用 RandomSampler 才能恢复随机采样顺序")
            sampler: RandomSampler = train_loader.sampler
            train_loader.generator = generator
            sampler.generator = generator
            start: int = progress.batch_in_epoch
            batches: Iterator[Batch] = islice(train_loader, start, None)
            for batch in tqdm(batches, initial=start, total=len(train_loader), desc="训练"):
                train_one_batch(model, batch, optimizer, device, scaler, metrics)
                progress.global_step += 1
                progress.batch_in_epoch += 1
                if progress.batch_in_epoch == len(train_loader):
                    progress.epoch = epoch + 1
                    progress.batch_in_epoch = 0

                # 跨轮累计步数，训练结束时补验不足一个间隔的尾段。
                if progress.global_step % HP.CHECK_STEPS == 0 or progress.global_step == total_steps:
                    evaluate_and_log(model, valid_loader, device, metrics, writer, progress)
                    save_checkpoint(path, model, optimizer, scaler, progress, settings)
                    if progress.checks_without_improvement >= HP.EARLY_STOP:
                        tqdm.write(
                            f"[step={progress.global_step}] 触发早停，"
                            f"最佳 valid/{HP.SAVE_METRICE}={progress.best_metric}"
                        )
                        return
                    metrics = Metrics()


if __name__ == "__main__":
    parser: argparse.ArgumentParser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true", help="从 latest 继续训练")
    args: argparse.Namespace = parser.parse_args()
    train("continue" if args.resume else "first")
