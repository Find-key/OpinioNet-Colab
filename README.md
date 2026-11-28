# OpinioNet-Colab

本仓库基于 [eguilg/OpinioNet](https://github.com/eguilg/OpinioNet) 进行静态工程化清理与兼容性适配，使其能够在 **Google Colab（Python 3.12+/3.13 + PyTorch 2.x + Pandas 2.x + `pytorch-pretrained-bert==0.6.2`）** 环境中直接拉取并稳定运行。

仓库同时保留了**天池品牌评论观点挖掘初赛（美妆数据集，13 类）**与**复赛（笔记本数据集，11 类）**的完整训练/推理链路，并保持原有 `BertPreTrainedModel` 模型结构与算法逻辑不变。

---

## 一、脚本分工

### 1. 公共基础模块（`src/`）
| 文件 | 说明 |
| :--- | :--- |
| `src/config.py` | 预训练模型配置字典 `PRETRAINED_MODELS` 及默认路径/超参常量 |
| `src/dataset.py` | `ReviewDataset`（有监督数据集）、`CorpusDataset`（无监督 MLM 语料数据集）及各阶段 `DataLoader` |
| `src/model.py` | `OpinioNet` 主模型（默认 `type='makeup'`，支持 `type='laptop'`）、`gen_candidates`、`beam_search` 与 `nms_filter` |
| `src/lr_scheduler.py` | `GradualWarmupScheduler` 学习率预热调度器 |

### 2. 初赛主链路（美妆数据集，13 类 `ID2MAKUP`）
| 文件 | 说明 |
| :--- | :--- |
| `src/train.py` | 单折划分训练与验证，默认保存最优权重至 `../models/saved_best_model` |
| `src/train_cv.py` | 5 折交叉验证训练，保存各折权重至 `../models/saved_best_model_cv{0..4}` |
| `src/eval.py` | 加载单模型权重推理，输出初赛提交 CSV（`id,A,O,C,P`，无表头、UTF-8 无 BOM） |
| `src/eval_ensemble.py` | 加载 5 折交叉验证权重做集成推理，输出初赛提交 CSV |

### 3. 复赛迁移链路（笔记本数据集，11 类 `ID2LAPTOP`）
| 文件 | 说明 |
| :--- | :--- |
| `src/pretrain.py` | 阶段一联合预训练（无监督语料 MLM + 美妆标注数据），保存 `../models/pretrained_{name}` |
| `src/pretrain2.py` | 联合美妆/笔记本标注数据与 MLM 语料的双任务预训练 |
| `src/pretrain2_cv.py` | 含笔记本自举伪标签的 5 折双任务预训练，并写入 `models/thresh_dict.json` |
| `src/finetune_cv.py` | 在笔记本标注集上进行 5 折交叉验证微调，保存权重与验证阈值至 `models/thresh_dict.json` |
| `src/train_round2.py` | 美妆 + 笔记本 + MLM 联合训练脚本 |
| `src/eval_round2.py` | 复赛单模型推理脚本 |
| `src/eval_ensemble_round2.py` | 复赛集成推理脚本（读取 `models/thresh_dict.json`） |
| `src/eval_ensemble_final.py` | 复赛集成推理及伪标签生成脚本（供 `label_corpus.sh` 调用） |

---

## 二、Google Colab 运行示例

### 1. 拉取代码与安装依赖
Colab 已预装 PyTorch，仅需安装轻量依赖（不要重装 `torch`）：
```bash
git clone https://github.com/Find-key/OpinioNet-Colab.git
cd OpinioNet-Colab
pip install -r requirements_colab.txt
```

### 2. 下载预训练模型并准备 `bert_config.json`
`pytorch-pretrained-bert==0.6.2` 加载本地目录时需要 `bert_config.json`、`pytorch_model.bin` 和 `vocab.txt`。在下载 `hfl/chinese-roberta-wwm-ext` 后需复制一份 `config.json` 为 `bert_config.json`：
```python
from huggingface_hub import snapshot_download
import os, shutil

model_dir = "models/chinese_roberta_wwm_ext_pytorch"
snapshot_download(repo_id="hfl/chinese-roberta-wwm-ext", local_dir=model_dir)

cfg = os.path.join(model_dir, "config.json")
bert_cfg = os.path.join(model_dir, "bert_config.json")
if os.path.exists(cfg) and not os.path.exists(bert_cfg):
    shutil.copyfile(cfg, bert_cfg)
```

### 3. 准备数据集目录
将天池数据集放置到 `data/` 目录下：
```text
data/
├── TRAIN/
│   ├── Train_reviews.csv
│   └── Train_labels.csv
└── TEST/
    └── Test_reviews.csv
```
（若运行复赛脚本，还需按各脚本路径要求放入 `Train_makeup_*`、`Train_laptop_*` 等文件。）

### 4. 运行初赛训练与推理

> **注意**：`src/` 下脚本默认使用相对路径 `../models`、`../data`、`../submit`，请在 `src/` 目录下执行。

- **单折训练与推理**：
  ```bash
  cd src
  python train.py --epochs 30 --batch_size 12 --save_thresh 0.75
  python eval.py
  ```
- **5 折交叉验证训练与集成推理**：
  ```bash
  cd src
  python train_cv.py --epochs 30 --folds 5 --batch_size 12 --save_thresh 0.75
  python eval_ensemble.py
  ```
- **自定义参数提示**：若快速验证流程时验证集 F1 尚未达到 `0.75`，可通过 `--save_thresh 0.0` 确保权重正常保存；推理结果将自动生成在 `submit/` 目录中。

### 5. 运行复赛流程（可选）
```bash
cd src
python pretrain.py --base_model roberta
python finetune_cv.py --base_model roberta
python eval_ensemble_round2.py
```
