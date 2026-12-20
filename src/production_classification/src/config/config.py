from pathlib import Path

from src.config.schema import DirPath, FileName, HyperParameter


# 初始化文件路径配置
PREFIX: Path = Path(__file__).parent.parent.parent

DIR: DirPath = DirPath(
    ROOT_DIR=PREFIX,
    DATA_DIR=PREFIX / "data",
    RAW_DATA_DIR=PREFIX / "data" / "raw",
    PROCESSED_DATA_DIR=PREFIX / "data" / "processed",
    LOGS_DIR=PREFIX / "logs",
    MODELS_DIR=PREFIX / "models",
    PRETRAINED_DIR=PREFIX / "pretrained"
)

#初始化文件名配置
FILENAME: FileName = FileName(
    RAW_TRAIN_DATA="train.txt",
    RAW_VALID_DATA="valid.txt",
    RAW_TEST_DATA="test.txt",
    LABELSMAP="labels.txt",
    CHECK_POINT="check_point.pt"
)

#初始化超参数配置
HYPERPARAMETER: HyperParameter = HyperParameter(
    BATCH_SIZE=64,
    EPOCHS=11,
    LEARNING_RATE=1e-5,
    IF_AUTOCAST=True,
    CHECK_STEPS=100,
    SAVE_METRICE="loss",
    EARLY_STOP=5
)
