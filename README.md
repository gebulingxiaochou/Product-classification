# 中文商品分类 · Product Classification

用中文商品名称或描述预测一个商品类别。项目基于 [BERT 中文预训练模型](https://huggingface.co/google-bert/bert-base-chinese)，提供本地预测、FastAPI 接口、微调与断点续训。示例数据包含 [30 个类别](src/production_classification/models/labels.txt)。

> 仓库提供源码、原始数据、预处理数据、模型权重、训练断点、预训练模型缓存和 TensorBoard 日志。模型权重与断点通过 Git LFS 下载，合计约 2.05 GB。

| 输入 | 本地模型预测 |
| --- | --- |
| 苹果笔记本电脑 | 3C数码 |
| 华为手机 | 3C数码 |
| 蒙牛纯牛奶 | 乳品 |

以上是当前权重的推理示例。更换模型后结果可能不同。

[快速启动](#快速启动) · [调用接口](#调用接口) · [训练与续训](#训练与续训) · [查看训练曲线](#查看训练曲线) · [许可证](#许可证)

## 快速启动

安装 Git LFS。新克隆时在 PowerShell 中执行以下命令。已有克隆时，在仓库根目录运行 `git pull` 和 `git lfs pull`。[Git LFS 安装说明](https://git-lfs.com/)

```powershell
git lfs install
git clone https://github.com/gebulingxiaochou/Product-classification.git
Set-Location Product-classification
git lfs pull
```

以下命令在仓库根目录（含 `pyproject.toml` 和 `uv.lock`）的 **Windows PowerShell** 中执行。使用已有模型时可以跳过预处理和训练。

### 1. 准备环境

- Python 3.14 和 [uv](https://docs.astral.sh/uv/getting-started/installation/)。
- 推荐使用带 NVIDIA 显卡的机器。项目将 PyTorch 和 torchvision 指向 CUDA 13.4 的 `cu134` 软件源，请确认显卡驱动兼容。
- 当前预测函数会调用 `torch.cuda.get_device_name(device)`。纯 CPU 环境会在构造响应时失败，详见[常见问题](#常见问题)。

```powershell
uv sync --locked
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

第二行输出的布尔值应为 `True`。以下命令直接使用项目虚拟环境，无需手动激活。

### 2. 检查本地模型

以下路径均相对于 `src/production_classification/`。

| 路径 | 用途 |
| --- | --- |
| `models/best/config.json` | 模型结构和类别编号映射 |
| `models/best/model.safetensors` | 微调后的分类权重 |
| `pretrained/models--google-bert--bert-base-chinese/` | Hugging Face 缓存，预测时从中加载分词器 |

预测只读本地模型与分词器。若仅缺分词器缓存，可联网执行一次以下命令。缺少分类权重时，需取得完整的 `best` 目录或自行训练。

```powershell
.\.venv\Scripts\python.exe -c "from transformers import AutoTokenizer; AutoTokenizer.from_pretrained('google-bert/bert-base-chinese', cache_dir='src/production_classification/pretrained')"
```

### 3. 启动服务

> **启动前检查响应字段。** [predict.py](src/production_classification/src/runner/predict.py) 中的 `Predict` 声明了 `description`，返回字典却写成了 `"discription": description`。请将该键统一为 `"description": description`，否则 FastAPI 会在预测完成后抛出 `ResponseValidationError`，返回 HTTP 500。直接运行预测脚本不经过这层校验。

本地文件齐备后，可在当前 PowerShell 窗口开启离线模式，避免运行时向 Hugging Face Hub 发出请求。

```powershell
$env:HF_HUB_OFFLINE = "1"
.\.venv\Scripts\python.exe -m uvicorn main:app --app-dir src/production_classification --host 127.0.0.1 --port 8000
```

浏览器打开 [Swagger UI](http://127.0.0.1:8000/docs)，展开 **POST /predict**，点击 **Try it out**，填写请求后点击 **Execute**。在服务窗口按 `Ctrl+C` 停止服务。

也可以直接运行内置的单条和批量预测示例，无需启动 HTTP 服务。

```powershell
.\.venv\Scripts\python.exe .\src\production_classification\src\runner\predict.py
```

## 调用接口

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/` | 返回 `"Hello Uvicorn"`，只能确认服务可访问 |
| POST | `/predict` | 接收单条字符串或非空字符串列表，返回类别和设备 |
| GET | `/docs`、`/redoc` | 交互式文档和接口参考 |
| GET | `/openapi.json` | OpenAPI 定义 |

在第二个 PowerShell 窗口运行以下命令。显式使用 UTF-8，避免中文在传输时乱码。

```powershell
$uri = "http://127.0.0.1:8000/predict"
$body = @{ description = @("华为手机", "蒙牛纯牛奶") } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri $uri -ContentType "application/json; charset=utf-8" -Body ([Text.Encoding]::UTF8.GetBytes($body))
```

统一字段后的预期批量响应，类别顺序与请求一致。

```json
{
  "description": ["华为手机", "蒙牛纯牛奶"],
  "label": ["3C数码", "乳品"],
  "device": "NVIDIA GeForce RTX 4060 Laptop GPU"
}
```

单条请求使用 `{"description": "苹果笔记本电脑"}`，对应的 `label` 是字符串。输入即使只有一项，只要传入列表，返回的 `label` 也是列表。

设备名随机器变化。每个请求都会重新加载分词器和模型，批量数据会一次送入模型。大批量任务请分批发送，避免显存不足。

## 训练与续训

### 数据准备

本地示例实验使用了 88,824 条训练样本、22,207 条验证样本和 22,207 条测试样本。训练脚本使用训练集和验证集，测试集保留供独立评估。已有 `data/processed/` 和对应的 `models/labels.txt` 时可直接训练。

使用自己的数据时，在 `src/production_classification/data/raw/` 下提供 `train.txt`、`valid.txt` 和 `test.txt`。每个文件使用 UTF-8 编码，包含表头，用制表符分隔两列。验证集和测试集的标签必须出现在训练集中。

```tsv
text_a	label
苹果笔记本电脑	3C数码
蒙牛纯牛奶	乳品
```

> **续训前不要重新预处理。** 当前代码用 `set` 构造类别列表，重新运行可能改变类别编号。更换数据前，请先备份原来的 `data/processed/` 和 `models/`，用新的空输出目录保存新数据。

仅在需要生成新数据时执行。预处理会过滤缺失文本、编码类别、分词并保存数据。若需联网下载基础模型或分词器，先在当前窗口取消离线模式。

```powershell
Remove-Item Env:HF_HUB_OFFLINE -ErrorAction SilentlyContinue
New-Item -ItemType Directory -Force .\src\production_classification\models | Out-Null
.\.venv\Scripts\python.exe -c "import sys; sys.path.insert(0, 'src/production_classification'); from src.preprocess.preprocess import preprocess; preprocess()"
```

### 选择启动方式

**从预训练 BERT 开始微调**。新训练使用新的日志目录，后续保存会覆盖同名的最佳模型和最新断点。需要保留旧实验时请先备份。

```powershell
.\.venv\Scripts\python.exe .\src\production_classification\src\runner\train.py
```

**从断点恢复**。只加载来源可信的断点。恢复时保持数据、批量大小、选优指标和 AMP 设置一致。

```powershell
.\.venv\Scripts\python.exe .\src\production_classification\src\runner\train.py --resume
```

- `models/latest/check_point.pt` 保存模型、Adam、AMP 缩放器、训练位置、随机状态、最佳分数和早停计数。续训沿用原日志目录，从上次成功保存的位置继续。
- `models/best/` 是供预测加载的 Hugging Face 模型目录。仅当验证指标严格改善时更新。
- 若已达到总轮数，增加 `EPOCHS` 后才能继续。若已触发早停，需要将 `EARLY_STOP` 调到大于已累计的未改善次数。

### 训练配置

编辑 [config.py](src/production_classification/src/config/config.py) 中的 `HYPERPARAMETER`。各字段定义见 [schema.py](src/production_classification/src/config/schema.py)。

| 配置 | 当前值 | 含义 |
| --- | --- | --- |
| `BATCH_SIZE` | `64` | 每批样本数，显存不足时可在新训练前调小 |
| `EPOCHS` | `11` | 总轮数上限，包含已完成的轮次 |
| `LEARNING_RATE` | `1e-5` | 新建 Adam 的学习率 |
| `IF_AUTOCAST` | `True` | CUDA FP16 混合精度，CPU 训练需设为 `False` |
| `CHECK_STEPS` | `100` | 每隔多少个训练批次完整验证、写日志和保存断点 |
| `SAVE_METRICE` | `"loss"` | 按验证损失取最小值，也可选 `"accuracy"` 或 `"f1-score"` 取最大值 |
| `EARLY_STOP` | `5` | 连续 5 次验证未改善时先保存断点再停止，同分计入未改善次数 |

全局步数跨轮累计，训练结束时会补验不足一个间隔的最后一段。每次验证都遍历完整验证集，增加检查频率会延长训练时间。

## 查看训练曲线

另开终端，在仓库根目录启动 TensorBoard。

```powershell
.\.venv\Scripts\tensorboard.exe --logdir .\src\production_classification\logs --host 127.0.0.1 --port 6006
```

打开 [TensorBoard](http://127.0.0.1:6006)，在 **Runs** 选择对应时间目录，进入 **Scalars** 或 **Time Series**。横轴选择 **Step**。首次训练需等第 100 步的完整验证结束才会写入第一组数值。

| 指标 | 训练区间 | 完整验证集 |
| --- | --- | --- |
| 按样本平均的损失 | `train/loss` | `valid/loss` |
| 分类准确率 | `train/accuracy` | `valid/accuracy` |
| 按各类真实样本量加权的 F1 | `train/f1-score` | `valid/f1-score` |

## 代码结构

```text
src/production_classification/
├── main.py                    FastAPI 应用和请求模型
├── src/
│   ├── config/                路径、文件名、训练参数及类型定义
│   ├── preprocess/
│   │   ├── preprocess.py      读取文本、编码标签、分词
│   │   └── dataset.py         加载数据集，按批次动态填充
│   └── runner/
│       ├── train.py           训练、验证、早停、断点与日志
│       └── predict.py         单条和批量预测
├── data/                      原始与处理后的数据
├── pretrained/                预训练模型和分词器缓存
├── models/                    标签、最佳模型和训练断点
└── logs/                      TensorBoard 事件文件
```

## 常见问题

- **Hugging Face 返回 HTTP 429**。确认缓存完整后，在启动进程前设置 `$env:HF_HUB_OFFLINE = "1"`。需要下载缺失文件时，请恢复联网模式。
- **CPU 上预测失败**。当前 [predict.py](src/production_classification/src/runner/predict.py) 返回设备名时直接调用 CUDA 接口。适配 CPU 时可将设备名表达式改为 `torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"`。
- **找不到模块 `src`**。从仓库根目录运行命令，保留 Uvicorn 的 `--app-dir src/production_classification` 参数。
- **模型或缓存无法加载**。如果权重文件只有百余字节，里面是 Git LFS 指针。请在 Git 克隆的仓库中执行 `git lfs pull`，然后检查 `models/best/` 下的权重和 `pretrained/` 下的分词器文件。

## 许可证

本项目的原创代码和文档采用 [BSD Zero Clause License（0BSD）](LICENSE)。任何人都可以免费使用、复制、修改和分发，包括商业使用。该许可证不要求署名、保留许可声明或公开修改后的源码。软件按原样提供，不作担保。

基础权重与分词器来自 `google-bert/bert-base-chinese`，遵循 Apache 2.0。`models/best/` 和 `models/latest/` 包含使用本项目数据微调后的权重。[上游模型卡](https://huggingface.co/google-bert/bert-base-chinese/tree/8f23c25b06e129b6c986331a13d8d025a92cf0ea) · [Apache 2.0 许可证](LICENSE-APACHE-2.0)

0BSD 适用于项目原创代码和文档。依赖库各自遵循其许可证。仓库未提供训练数据的独立再授权说明，使用或再分发数据及其训练产物前，请确认相应权限。
