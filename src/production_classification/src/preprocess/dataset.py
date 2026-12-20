from pathlib import Path
from typing import Literal, TypedDict, cast

from datasets import Dataset, DatasetDict, load_from_disk
from torch.utils.data import DataLoader, Dataset as TorchDataset
from transformers import AutoTokenizer, DataCollatorWithPadding, PreTrainedTokenizerBase

from src.config.config import DIR, HYPERPARAMETER


type Split = Literal["train", "valid", "test"]


class TokenizedRow(TypedDict):
    """单条样本。整理成批次后，DataCollator 会把 label 改为 labels。"""

    input_ids: list[int]
    token_type_ids: list[int]
    attention_mask: list[int]
    label: int


type Loader = DataLoader[TokenizedRow]


def get_dataset(type: Split = "train") -> Dataset:
    """读取单个数据分区。"""
    data_path: Path = DIR.PROCESSED_DATA_DIR / type
    dataset: Dataset | DatasetDict = load_from_disk(str(data_path))
    if not isinstance(dataset, Dataset):
        raise TypeError(f"{data_path} 应包含单个 Dataset")
    return dataset


def get_loader(type: Split = "train") -> Loader:
    """使用分词器动态补齐每批样本。"""
    dataset: Dataset = get_dataset(type=type)
    tokenizer: PreTrainedTokenizerBase = AutoTokenizer.from_pretrained(
        "google-bert/bert-base-chinese", cache_dir=DIR.PRETRAINED_DIR
    )
    data_collator: DataCollatorWithPadding = DataCollatorWithPadding(
        tokenizer=tokenizer, padding=True, return_tensors="pt"
    )
    # Hugging Face Dataset 实现了 PyTorch 按索引取样所需的接口。
    dataloader: Loader = DataLoader(
        dataset=cast(TorchDataset[TokenizedRow], dataset),
        batch_size=HYPERPARAMETER.BATCH_SIZE,
        shuffle=True,
        collate_fn=data_collator,
    )
    return dataloader
