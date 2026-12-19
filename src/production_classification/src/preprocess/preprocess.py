# 测试时加上，发布时注释掉
# import sys
# sys.path.append(
#     r"D:\Code_Working\Python_Working\Product_classification\src\production_classification"
# )

from transformers import AutoTokenizer
from transformers import PreTrainedTokenizer
from datasets import DatasetDict
from datasets import load_dataset, ClassLabel

from src.config.config import *


def preprocess() -> None:
    """数据预处理
    """

    # 获取数据
    dataset_dict: DatasetDict = load_dataset(
        path="csv",
        delimiter="\t",
        data_files={
            "train": str(DIR.RAW_DATA_DIR / FILENAME.RAW_TRAIN_DATA),
            "valid": str(DIR.RAW_DATA_DIR / FILENAME.RAW_VALID_DATA),
            "test": str(DIR.RAW_DATA_DIR / FILENAME.RAW_TEST_DATA)
        }
    )

    # 数据过滤
    dataset_dict = dataset_dict.filter(lambda x: x["text_a"] is not None)

    # 打标签
    names_list: list[str] = list(set(dataset_dict["train"]["label"]))
    dataset_dict = dataset_dict.cast_column(
        "label",
        ClassLabel(names=names_list)
    )

    # 保存标签映射
    with open(DIR.MODELS_DIR / FILENAME.LABELSMAP, "w", encoding="utf-8") as f:
        f.write("\n".join(names_list))

    # 分词器处理text_a
    tokenizer: PreTrainedTokenizer = AutoTokenizer.from_pretrained(
        pretrained_model_name_or_path="google-bert/bert-base-chinese",
        cache_dir=DIR.PRETRAINED_DIR
    )
    dataset_dict = dataset_dict.map(
        lambda row: tokenizer(
            row["text_a"],
            truncation=True
        ),
        batched=True,
        remove_columns="text_a"
    )

    #保存dataset_dict
    dataset_dict.save_to_disk(DIR.PROCESSED_DATA_DIR)


# 测试
# if __name__ == "__main__":
#     preprocess()