# SChroDiT

**SChroDiT: A Scalable Diffusion Transformer for Single-Cell Chromatin Conformation Generation**
（面向单细胞染色质构象生成的可扩展扩散 Transformer）

[English](README.md) | 简体中文

> **状态：** 仓库正在准备公开发布，预训练权重与更多数据说明将在论文发表后补充。

SChroDiT 从 DNA 序列与染色质可及性（DNase-seq）数据预测单细胞三维染色质构象：前端采用
EPCOT 风格的特征提取，主干采用基于 patch 的扩散 Transformer（DiT）生成构象。

## 概览

流程分两个阶段：

1. **前端（EPCOT）** — `src/model/Embedder/` 从 DNA 序列 + DNase-seq 提取逐段（per-segment）
   特征嵌入。
2. **扩散主干** — `src/model/Diffuser/` 从嵌入生成距离图。

核心组件：

- **DiT**（`DiT.py`）— 距离图 patch 化、跨注意力位置解析条件注入（PRC）、基因组相对位置偏置
  （GRPB）、AdaLN-Zero 时间步调制。
- **并行训练** — 在数据并行之上支持 METP 环形张量并行（`metp.py`）与 Ulysses 序列并行
  （`sequence_parallel.py`）。
- **ChromoGen 基线** — 保留原 U-Net 主干（`Unet.py`）与 `ChromoGen` 命名空间加载路径，用于基线对比。
- `SChroDiT`（`src/model/SChroDiT.py`）— 顶层模型，串联前后端。

## 安装

```bash
conda env create -f environment.yml   # 创建 'SChroDiT' 环境
conda activate SChroDiT
pip install -e .
```

Python 3.12、PyTorch 2.6.0（CUDA 12.1）。`SChroDiT` 与 `ChromoGen` 两个包名均映射到 `src/`：
新代码使用 `from SChroDiT...`；`ChromoGen...` 命名空间用于加载旧版基线权重。

## 数据与权重

测序输入遵循 ChromoGen 数据管线。公开的 ChromoGen 数据集（序列嵌入、构象、预训练 U-Net
基线 `chromogen.pt`）保存在 Zenodo：
[https://zenodo.org/records/14218666](https://zenodo.org/records/14218666)

```bash
# 示例 —— 完整文件列表见 Zenodo 记录页
wget https://zenodo.org/records/14218666/files/chromogen.pt        # 预训练基线（U-Net）
wget https://zenodo.org/records/14218666/files/embeddings.tar.gz   # GM12878 EPCOT 嵌入
wget https://zenodo.org/records/14218666/files/outside_data.tar.gz # hg19.h5 + Dip-C 数据
```

- 下载工具使用的基因组组装 / DNase-seq 源地址见 `src/_resources/download_links.json`。
- SChroDiT 训练权重：待发布（将放在 Zenodo）。

## 快速开始

使用预训练基线的最小端到端冒烟测试（需 GPU；完整版见 `scripts/testing/test_schrodit.py`）：

```python
from ChromoGen.model.ChromoGen import ChromoGen

model = ChromoGen.from_file('data/chromogen.pt')
model.attach_data(
    alignment_filepath='data/inputs/hg19.h5',
    bigWig_filepath='data/inputs/DNase-seq/GM12878.bigWig',
    region_length=1_280_000, resolution=1000,
)
result = model.cuda()('chr6', 6000, samples_per_region=1,
                      cond_scales=[5.0], rescaled_phis=[8.0], silent=True)
print(result.compute_rg().item())   # 回转半径
```

## 训练与评估

所有入口均为普通 Python 脚本（多 GPU 用 `torchrun`；不含调度器特定的投递脚本）。详见
[`scripts/README.md`](scripts/README.md) 与 [`scripts/template/README.md`](scripts/template/README.md)：

```bash
# 训练 DiT-Base 配置
python scripts/training/train_ablation.py --config baseline \
    --config_fp schrodit_data/dipc/processed_data.h5 \
    --embedding_dir schrodit_data/embeddings/GM12878/ \
    --save_folder results/dit_base

# 统一 8 项指标评估
python scripts/evaluation/evaluate_unified.py --model results/dit_base/model-120.pt \
    --model_name dit_base --n_samples 200 --n_regions 50
```

## 仓库结构

```
├── src/                 模型代码（SChroDiT + ChromoGen 双命名空间）
│   ├── model/           前端、扩散主干、顶层模型
│   ├── data_utils/      测序输入加载
│   └── Conformations/   三维坐标 / 距离图 / 轨迹
├── scripts/             训练、评估、嵌入生成、分析（见 scripts/README.md）
├── environment.yml      conda 环境
└── setup.py
```

## 许可证

MIT — 见 [LICENSE](LICENSE)。部分代码改编自第三方 MIT 项目：ChromoGen
（ZhangGroup-MITChemistry）、denoising-diffusion-pytorch（lucidrains）、EPCOT
（liu-bioinfo-lab）、U-DiT、ParaDySe。详细署名见 `src/model/Diffuser/README.md` 与各文件头注释。

## 引用

论文发表后补充。
