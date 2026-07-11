# kaa-intelligence

KAA 游戏 UI 视觉模型训练工具包。基于 [Ultralytics YOLOv11](https://docs.ultralytics.com/)，从 KAA trace 数据构建数据集、训练与验证检测模型。

## 项目结构

```
kaa-intelligence/
├── kaa_intelligence/
│   ├── cli.py                         # 统一命令行入口
│   ├── common/
│   │   ├── preprocess.py              # 可复用预处理（色调随机化等）
│   │   ├── export.py                  # 模型导出（ONNX 等）
│   │   └── yolo.py                    # YOLO 标签与 data.yaml 工具
│   └── tasks/
│       └── commu_event_buttons.py     # 交流事件按钮检测任务
├── datasets/                          # 构建后的 YOLO 数据集（gitignore）
├── runs/                              # 训练产物（gitignore）
└── weights/                           # 导出的部署模型（gitignore）
```

每个检测任务对应 `tasks/` 下的一个模块；共享逻辑放在 `common/`。

## 环境要求

- Python >= 3.10
- 可选：NVIDIA GPU + CUDA 版 PyTorch（加速训练）

```bash
uv sync
```

若需 GPU 训练，额外安装 CUDA 版 PyTorch（按 [pytorch.org](https://pytorch.org/) 选择对应 CUDA 版本）：

```bash
uv pip uninstall -y torch torchvision
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
```

## 快速开始

以 **commu-event-buttons**（培育模式交流事件按钮检测）为例：

```bash
# 1. 从 trace 构建 YOLO 数据集（--source 必填）
kaai build commu-event-buttons \
  --source path/to/traces/commu-event-buttons

# 2. 训练
kaai train commu-event-buttons --epochs 100 --batch 4

# 3. 在验证集上评估
kaai test commu-event-buttons

# 4. 对任意图片目录推理
kaai test commu-event-buttons --predict-dir path/to/images

# 5. 导出为 ONNX
kaai export commu-event-buttons
```

指定 GPU：`--device 0`。留空则自动选择（有 CUDA 用 GPU，否则 CPU）。

## commu-event-buttons 数据说明

原始 trace 目录需包含：

- `commu-event-buttons.log` — 样本元数据
- `rect_{N}_1_{uuid}.png` — 原始截图（**使用 `_1_`，不用 `_2_` 标注图**）

标签规则：

| `rect_count` | 含义 | YOLO 标签 |
|---:|---|---|
| 0 或 1 | 负样本 | 空 `.txt` |
| 2 或 3 | 正样本 | 写入 bbox |

预处理（训练集）：

- 每张原图额外生成 3 份色调随机化副本（±30°），避免模型依赖按钮颜色

路径约定：

| 用途 | 路径 |
|---|---|
| 原始 trace | 构建时通过 `--source` **显式指定** |
| 输出数据集 | `datasets/commu-event-buttons/`（可用 `--output` 覆盖） |
| 训练权重 | `runs/commu-event-buttons/train/weights/best.pt` |
| 导出模型 | `weights/commu-event-buttons/best.onnx`（可用 `--output` 覆盖） |

## 常用参数

**build**

```bash
kaai build commu-event-buttons \
  --source path/to/traces/commu-event-buttons \
  --output datasets/commu-event-buttons \
  --hue-variants 3 \
  --hue-max-shift 30 \
  --val-ratio 0.2
```

**train**

```bash
kaai train commu-event-buttons \
  --model yolo11n.pt \
  --epochs 100 \
  --batch 4 \
  --imgsz 640 \
  --device 0
```

**test**

```bash
kaai test commu-event-buttons \
  --weights runs/commu-event-buttons/train/weights/best.pt \
  --conf 0.25
```

**export**

```bash
kaai export commu-event-buttons \
  --weights runs/commu-event-buttons/train/weights/best.pt \
  --format onnx \
  --output weights/commu-event-buttons/best.onnx \
  --imgsz 640
```

当前支持 `--format onnx`；更多格式可在 `common/export.py` 的 `SUPPORTED_FORMATS` 中扩展。

## 添加新任务

1. 在 `kaa_intelligence/tasks/` 下新建模块（如 `rec_card.py`），实现 `build_dataset`、`train`、`test`、`export` 及默认路径常量
2. 在 `kaa_intelligence/cli.py` 的 `TASKS` 字典中注册

```python
TASKS = {
    "commu-event-buttons": commu_event_buttons,
    "rec-card": rec_card,  # 新增
}
```

无需新建独立 script。

## 与 KAA 的关系

本仓库负责模型训练；KAA 主项目（KotonesAutoAssistant）通过 trace 采集数据，训练完成的权重可集成回 `CommuEventButtonUI` 等模块用于推理。