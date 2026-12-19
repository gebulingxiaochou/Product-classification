# 测试时加上，发布时注释掉
# import sys
# sys.path.append(
#     r"D:\Code_Working\Python_Working\Product_classification\src\production_classification"
# )

from pathlib import Path

from datasets import Dataset
from datasets import load_from_disk
from transformers import DataCollatorWithPadding, AutoTokenizer
from torch.utils.data import DataLoader

from src.config.config import *


def get_dataset(type: str = "train") -> Dataset:
    """获取目标dataset

        Args:
            type: DatasetDict中的哪一个子Dataset

        Returns:
            Dataset: 成功获取的Dataset
    """

    data_path: Path = DIR.PROCESSED_DATA_DIR / type
    return load_from_disk(data_path)


def get_loader(type: str = "train") -> DataLoader:
    """获取目标dataloader

        Args:
            type: DatasetDict中的哪一个子Dataset
        
        Returns:
            Dataloader: 成功构建的Dataloader
    """

    # 获取数据
    dataset: Dataset = get_dataset(type=type)

    # 创建数据对齐工具
    data_collator : DataCollatorWithPadding = DataCollatorWithPadding(
        tokenizer=AutoTokenizer.from_pretrained(
            pretrained_model_name_or_path="google-bert/bert-base-chinese",
            cache_dir=DIR.PRETRAINED_DIR
        ),
        padding=True,
        return_tensors="pt"
    )

    # 创建dataloader
    dataloader: DataLoader = DataLoader(
        dataset=dataset,
        batch_size=HYPERPARAMETER.BATCH_SIZE,
        shuffle=True,
        collate_fn=data_collator
    )

    return dataloader


# 测试
# if __name__ == "__main__":
#     dataloader: DataLoader = get_loader("train")

#     for batch in dataloader:
#         for k, v in batch.items():
#             print("\n")
#             print(k, end="\n")
#             print(v, end="\n")
#             print("\n")
#         break
