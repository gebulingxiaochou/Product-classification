from typing import TypedDict

from datasets import ClassLabel, DatasetDict, load_dataset
from transformers import AutoTokenizer, BatchEncoding, PreTrainedTokenizerBase

from src.config.config import DIR, FILENAME


class RawRow(TypedDict):
    text_a: str | None
    label: str


class TextBatch(TypedDict):
    text_a: list[str]
    label: list[int]


def has_text(row: RawRow) -> bool:
    return row["text_a"] is not None


def preprocess() -> None:
    """过滤空文本，编码类别与文本，保存三个数据分区。"""
    data_files: dict[str, str] = {
        "train": str(DIR.RAW_DATA_DIR / FILENAME.RAW_TRAIN_DATA),
        "valid": str(DIR.RAW_DATA_DIR / FILENAME.RAW_VALID_DATA),
        "test": str(DIR.RAW_DATA_DIR / FILENAME.RAW_TEST_DATA),
    }
    dataset_dict: DatasetDict = load_dataset(
        path="csv", delimiter="\t", data_files=data_files
    )
    dataset_dict = dataset_dict.filter(has_text)

    names_list: list[str] = list(set(dataset_dict["train"]["label"]))
    dataset_dict = dataset_dict.cast_column("label", ClassLabel(names=names_list))
    (DIR.MODELS_DIR / FILENAME.LABELSMAP).write_text("\n".join(names_list), encoding="utf-8")

    tokenizer: PreTrainedTokenizerBase = AutoTokenizer.from_pretrained(
        "google-bert/bert-base-chinese", cache_dir=DIR.PRETRAINED_DIR
    )

    def tokenize(batch: TextBatch) -> BatchEncoding:
        return tokenizer(batch["text_a"], truncation=True)

    dataset_dict = dataset_dict.map(tokenize, batched=True, remove_columns="text_a")
    dataset_dict.save_to_disk(DIR.PROCESSED_DATA_DIR)
