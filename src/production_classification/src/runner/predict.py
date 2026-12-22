import sys
from pathlib import Path
from typing import TypedDict

import torch
from transformers.modeling_outputs import SequenceClassifierOutput
from transformers import AutoTokenizer, PreTrainedTokenizerBase, BatchEncoding
from transformers import AutoModelForSequenceClassification, PreTrainedModel

# 兼容直接执行 runner/train.py。
sys.path.append(str(Path(__file__).resolve().parents[2]))
from src.config.config import DIR


class Predict(TypedDict):
    discription: str | list[str]
    label: str | list[str]
    device: str


def predict(description: str | list[str]) -> Predict:
    """根据商品描述预测商品的分类

        Args:
            discription: 商品描述
        
        Returns:
            Predict: 返回商品描述和商品类别和推理设备名称的字典
    """

    # 构建分词器
    tokenizer: PreTrainedTokenizerBase = AutoTokenizer.from_pretrained(
        "google-bert/bert-base-chinese",
        cache_dir=DIR.PRETRAINED_DIR,
        local_files_only=True
    )

    # 定义推理设备
    device: torch.device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    # 构建模型
    model: PreTrainedModel = AutoModelForSequenceClassification.from_pretrained(
        pretrained_model_name_or_path=DIR.MODELS_DIR / "best",
        local_files_only=True
    ).to(device)

    # 分词
    inputs: BatchEncoding = tokenizer(
        description,
        padding=True,
        truncation=True,
        return_tensors="pt"
    ).to(device)

    # 开始预测
    model.eval()
    with torch.inference_mode():
        outputs: SequenceClassifierOutput = model(**inputs)

        logits: torch.tensor = outputs.logits

        predict_ids: torch.tensor = logits.argmax(dim=-1)

        predict_labels: list[str] = [
            model.config.id2label[i] for i in predict_ids.tolist()
        ]

    # 构建返回字典
    predict_dist: Predict = {
        "discription": description,
        "device": torch.cuda.get_device_name(device)
    }

    if isinstance(description, str):
        predict_dist["label"] = predict_labels[0]
    else:
        predict_dist["label"] = predict_labels

    return predict_dist


if __name__ == "__main__":
    text0: str = "苹果笔记本电脑"
    text1: list[str] = [
        "华为Mate60Pro智能手机",
        "苹果笔记本电脑",
        "蒙牛纯牛奶",
        "男士休闲运动鞋"
    ]

    print(predict(text0))
    print(predict(text1))