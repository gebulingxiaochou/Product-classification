from pathlib import Path

from production_classification.src.config.schema import *


# 初始化文件路径配置
DIR: DirPath = DirPath(
    ROOT_DIR=Path(__file__).parent.parent.parent,
    DATA_DIR=(Path(__file__).parent.parent.parent) / "data",
    RAW_DATA_DIR=(Path(__file__).parent.parent.parent) / "data" / "raw",
    PROCESSED_DATA_DIR=(Path(__file__).parent.parent.parent) / "data" / "processed",
    LOGS_DIR=(Path(__file__).parent.parent.parent) / "logs",
    MODELS_DIR=(Path(__file__).parent.parent.parent) / "models"
)

#初始化文件名配置
FILENAME: FileName = FileName(
    RAW_TRAIN_DATA="train.txt",
    RAW_VALID_DATA="valid.txt",
    RAW_TEST_DATA="test.txt"
)

#初始化超参数配置
HYPERPARAMETER: HyperParameter = HyperParameter(
    BATCH_SIZE=64,
    EPOCHS=10,
    LEARNING_RATE=1e-5
)