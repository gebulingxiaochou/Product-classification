# 训练时改为本机的工作路径
import sys
sys.path.append(
    r"D:\Code_Working\Python_Working\Product_classification\src\production_classification"
)

import time

import torch
import torch.nn as nn
from tqdm import tqdm
from torch.utils.data import DataLoader
from torch.utils.tensorboard.writer import SummaryWriter
from transformers import AutoModelForSequenceClassification
from transformers.modeling_outputs import SequenceClassifierOutput

from src.config.config import*
from src.preprocess.dataset import *


def train_one_epoch(
        model: nn.Module,
        dataloader: DataLoader,
        optimizer: torch.optim.Optimizer,
        device: torch.device
) -> float:
    """训练一轮，返回一轮的平均损失

        Args:
            model: 模型
            dataloder: 数据迭代器
            optimizer: 参数优化器
            device: 模型训练设备

        Returns:
            float: 模型训练的损失
    """

    # 开启训练模式
    model.train()
    total_loss: float = 0.0

    # 开始训练，按批次迭代
    for batch in tqdm(dataloader, desc="训练"):
        # 将数据运往GPU
        inputs: dict[str, torch.Tensor] = {
            k:v.to(device) for k, v in batch.items()
        }
        # 前向传播
        outputs: SequenceClassifierOutput = model(**inputs)

        # 获取损失
        loss: torch.Tensor = outputs.loss

        # 反向传播
        loss.backward()

        # 梯度更新
        optimizer.step()

        # 梯度清零
        optimizer.zero_grad()

        # 记录损失
        total_loss += loss.item()

    return total_loss / len(dataloader)


def train(type: str = "first") -> None:
    """训练全部批次

        Args:
            type: "first"代表从pretrained加载权重从头训练
                  "continue"代表从models加载权重继续训练
    """

    # 定义训练设备
    device: torch.device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    ) 

    # 加载数据
    dataloader: DataLoader = get_loader()

    # 获取标签类别，构建映射关系
    with open(DIR.MODELS_DIR / FILENAME.LABELSMAP, "r", encoding="utf-8") as f:
        labels_list: list[str] = f.read().splitlines()
    id2label: dict[int, str] = {
        i:l for i, l in enumerate(labels_list)
    }
    label2id: dict[str, int] = {
        l:i for i, l in enumerate(labels_list) 
    }

    # 定义模型
    match type:
        case "first":
            model: nn.Module = AutoModelForSequenceClassification.from_pretrained(
                "google-bert/bert-base-chinese",
                cache_dir=DIR.PRETRAINED_DIR,
                num_labels=len(labels_list),
                id2label=id2label,
                label2id=label2id
            ).to(device)

        case "continue":
            model: nn.Module = AutoModelForSequenceClassification.from_pretrained(
                DIR.MODELS_DIR
            ).to(device)

        case _:
            raise TypeError("只能选first和continue两种模式")

    # 定义优化器
    optimizer: torch.optim.Optimizer = torch.optim.Adam(
        model.parameters(),
        lr=HYPERPARAMETER.LEARNING_RATE
    )

    # 创建日志写入器
    writer: SummaryWriter = SummaryWriter(
        DIR.LOGS_DIR / time.strftime("%Y-%m-%d_%H-%M-%S")
    )

    # 开始训练
    min_loss: float = float("inf")

    print(f"训练设备{torch.cuda.get_device_name(device)}")
    for epoch in range(HYPERPARAMETER.EPOCHS):
        print(f"======Epoch{epoch + 1}/{HYPERPARAMETER.EPOCHS}======")
        
        # 训练一轮
        this_loss: float = train_one_epoch(
            model=model,
            dataloader=dataloader,
            optimizer=optimizer,
            device=device
        )

        print(f"loss: {this_loss:.6f}")

        #记录训练日志
        writer.add_scalar("loss", this_loss, epoch + 1)

        # 判断是否保存模型参数
        if this_loss < min_loss:
            min_loss = this_loss
            model.save_pretrained(DIR.MODELS_DIR)
            print("模型保存成功")

    writer.close()


# 测试
if __name__ == "__main__":
    train("continue")
