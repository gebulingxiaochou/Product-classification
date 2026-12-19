from pathlib import Path
from dataclasses import dataclass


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
    """

    RAW_TRAIN_DATA: str
    RAW_VALID_DATA: str
    RAW_TEST_DATA: str
    LABELSMAP: str


@dataclass
class HyperParameter:
    """超参数定义
    
        BATCH_SIZE: 批量数
        EPOCHS: 训练轮次数
        LEARNING_RATE: 学习率
    """
    
    BATCH_SIZE: int
    EPOCHS: int
    LEARNING_RATE: float
    