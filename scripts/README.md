# SChroDiT Scripts

SChroDiT 的训练、评估、embedding 生成、分析与测试脚本。均为普通 Python 入口，可直接 `python` 运行；多 GPU 用 `torchrun` 启动。

## 目录结构

```
scripts/
├── training/          模型训练
├── evaluation/        模型评估与论文图表数据生成 (GM12878 + IMR-90)
├── embeddings/        EPCOT embedding 生成
├── analysis/          结果聚合与诊断分析（纯 CPU、只读）
├── benchmark/         系统 benchmark 与汇总
├── template/          训练/评估模板入口 (train_0531 / eval_0531)
└── testing/           接口测试和 smoke test
```

## 训练 (`scripts/training/`)

| 脚本 | 用途 |
|------|------|
| `train_ablation.py` | 统一训练入口，支持所有 DiT 变体（**主力脚本**） |
| `train_dit_distill.py` | U-Net → DiT 知识蒸馏训练 |
| `train_unet.py` | U-Net baseline 训练（参考/复现用） |

### train_ablation.py 用法

```bash
# 使用预定义配置
python scripts/training/train_ablation.py --config <name> --config_fp ... --embedding_dir ... --save_folder ...

# 预定义配置:
#   baseline   PRC + GRPB (DiT-Base)
#   no_prc     Flatten + GRPB
#   no_grpb    PRC + None
#   std_rpb    PRC + Standard RPB
#   cnn_stem   PRC + GRPB + CNN Stem
#   small      DiT-Small (depth=4, hidden=256)

# 自定义参数
python scripts/training/train_ablation.py \
    --conditioning_mode prc \
    --position_bias grpb \
    --hidden_dim 512 --depth 12 --num_heads 8 \
    ...
```

## 评估 (`scripts/evaluation/`)

| 脚本 | 用途 |
|------|------|
| `evaluate_unified.py` | 统一评估，8 项指标，所有模型（**主力脚本**） |
| `evaluate_imr90.py` | IMR-90 评估（2 项指标: md_lp, lp_lp） |
| `embedding_stats_e1.py` | 逐样本嵌入统计（解析嵌入失败率 / 镜像简并） |
| `example_regions.py` + `example_regions_render*.py` | 例区采样与渲染 |
| `fig1_*.py` | 论文图 1 的前向数据生成 |
| `make_chr2_pool.py` | chr2 held-out 评测区域池构建 |

### 用法

```bash
# GM12878 单模型（有 Dip-C ground truth）
python scripts/evaluation/evaluate_unified.py \
    --model results/dit_base/model-120.pt \
    --model_name dit_base --n_samples 200 --n_regions 50

# IMR-90（无 Dip-C ground truth，仅 Hi-C 对比）
python scripts/evaluation/evaluate_imr90.py \
    --model results/dit_base/model-120.pt --n_regions 50
```

8 项指标：Median Distance PCC / Contact PCC / Dip-C Contact PCC / KL by separation /
Insulation Score PCC / Rg KS / RMSD (Kabsch) / Domain Boundary。

## Embedding 生成 (`scripts/embeddings/`)

| 脚本 | 用途 |
|------|------|
| `generate_embeddings.py` | 单染色体 embedding 生成 |
| `generate_all_embeddings.py` | 全部染色体串行生成 (GM12878) |
| `generate_imr90_embeddings.py` | IMR-90 全部染色体 |
| `generate_imr90_embeddings_single.py` | IMR-90 单染色体 |

输出目录: `data/embeddings/<cell_type>/` (GM12878) / `schrodit_data/embeddings/IMR90/`

## 分析 (`scripts/analysis/`)

| 脚本 | 用途 |
|------|------|
| `analyze_insulation.py` / `visualize_insulation.py` | insulation score 分析与可视化 |
| `compare_tier1_loss_curves.py` | 训练 loss 曲线对比（纯日志解析） |
| `e1_aggregate.py` / `e1_unet600k_addendum.py` | E1 嵌入统计聚合 |
| `chr2_m1_aggregate.py` / `m2_n500_aggregate.py` | M1/M2 评测结果聚合出数 |

## Benchmark (`scripts/benchmark/`)

| 脚本 | 用途 |
|------|------|
| `bench_scaling.py` | 可扩展性系统 benchmark（trainability frontier / throughput / memory） |
| `make_summary.py` | 汇总 benchmark jsonl 为 markdown 报告 |

## 测试 (`scripts/testing/`)

| 脚本 | 用途 |
|------|------|
| `test_dit.py` | DiT 接口兼容性测试 (shape, CFG, save/load) |
| `test_schrodit.py` | SChroDiT 端到端 smoke test (ChromoGen baseline，需 GPU) |
| `test_deca_offline.py` | DECA 解耦注意力设计的离线验证（纯 CPU） |

## 模板 (`scripts/template/`)

`train_0531.py` / `eval_0531.py` —— 统一的训练/评估入口，参数见该目录 `README.md`。
