from pathlib import Path
from dataclasses import dataclass
from typing import Literal


type MetricName = Literal["loss", "accuracy", "f1-score"]


@dataclass
class DirPath:
    """文件路径配置
    
        ROOT_DIR: 根目录
        DATA_DIR: 总数据目录
        RAW_DATA_DIR: 原数据目录
        PROCESSED_DATA_DIR: 预处理数据目录
        LOGS_DIR: 日志目录
        MODELS_DIR: 模型目录
        PRETRAINED_DIR: 预训练模型
    """

    ROOT_DIR: Path
    DATA_DIR: Path
    RAW_DATA_DIR: Path
    PROCESSED_DATA_DIR: Path
    LOGS_DIR: Path
    MODELS_DIR: Path
    PRETRAINED_DIR: Path


@dataclass
class FileName:
    """文件名配置

        RAW_TRAIN_DATA: 原训练集文件
        RAW_VALID_DATA: 原验证集文件
        RAW_TEST_DATA: 原测试集文件
        LABELSMAP: 标签文件
        CHECK_POINT: 检查点文件
    """

    RAW_TRAIN_DATA: str
    RAW_VALID_DATA: str
    RAW_TEST_DATA: str
    LABELSMAP: str
    CHECK_POINT: str


@dataclass
class HyperParameter:
    """超参数定义
    
        BATCH_SIZE: 批量数
        EPOCHS: 训练轮次数
        LEARNING_RATE: 学习率
        IF_AUTOCAST: 启用 CUDA FP16 混合精度，设备不支持时请设为 False
        CHECK_STEPS: 每隔多少个训练批次验证、记录指标并保存断点，必须是正整数
        SAVE_METRICE: 验证集选优指标，loss 取最小，accuracy 或 f1-score 取最大
        EARLY_STOP: 连续多少次验证未改善时停止训练，必须是正整数
    """
    
    BATCH_SIZE: int
    EPOCHS: int
    LEARNING_RATE: float
    IF_AUTOCAST: bool
    CHECK_STEPS: int
    SAVE_METRICE: MetricName
    EARLY_STOP: int
