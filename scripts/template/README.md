# SChroDiT Template Scripts

统一的训练 / 评估模板入口（纯 Python，单卡直接 `python`，多卡用 `torchrun` 启动）。

## 文件说明

| 文件 | 作用 |
|------|------|
| `train_0531.py` | 训练逻辑：创建模型 / DataLoader / Trainer |
| `eval_0531.py` | 评估逻辑：FastEvaluator + 8 项指标 |

## 启动方式

```bash
# 单卡训练
python scripts/template/train_0531.py --config baseline \
    --config_fp schrodit_data/dipc/processed_data.h5 \
    --embedding_dir schrodit_data/embeddings/GM12878/ \
    --save_folder results/dit_base

# 多 GPU（torchrun；数据按 chromosomes[rank::world_size] 自动分片）
torchrun --nproc_per_node=2 scripts/template/train_0531.py ...

# 序列并行：设置环境变量 SP_SIZE（要求 num_heads 可被 SP_SIZE 整除）
SP_SIZE=2 torchrun --nproc_per_node=2 scripts/template/train_0531.py ...

# 评估
python scripts/template/eval_0531.py --model results/dit_base/model-120.pt \
    --dipc_data schrodit_data/dipc/processed_data.h5 \
    --embedding_dir schrodit_data/embeddings/GM12878/ \
    --mcool schrodit_data/hic/GM12878/GM12878_hg19_5kb.mcool \
    --n_regions 50 --n_samples 200
```

---

## 预定义模型配置 (`--config`)

| 名称 | 说明 | 参数量 |
|------|------|--------|
| `baseline` | PRC + GRPB (DiT-Base) | 37.3M |
| `small` | DiT-Small (depth=4, hidden=256) | 6.1M |
| `no_prc` | Flatten + GRPB | 50.1M |
| `no_grpb` | PRC + None | 37.3M |
| `std_rpb` | PRC + Standard RPB | 37.3M |
| `cnn_stem` | PRC + GRPB + CNN Stem | 37.4M |
| `skip_residual` | PRC + GRPB + Skip + Global Residual | ~37M |
| `patch1_window_attn` | patch_size 1 + 局部窗口注意力 | 37.3M |
| `u_dit` | U-DiT 结构 | 37.3M |
| `deca` | DECA 解耦 local/global cross-attention | 37.3M |

---

## Python 参数 (`train_0531.py`)

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--config` | None | 预定义配置，会覆盖以下参数 |
| `--conditioning_mode` | prc | 条件嵌入方式: `prc` / `flatten` |
| `--position_bias` | grpb | 位置编码: `grpb` / `standard_rpb` / `none` |
| `--use_cnn_stem` | False | 启用 CNN Stem |
| `--stem_dim` | 64 | CNN Stem 通道数 |
| `--use_skip` | False | 启用 Long Skip Connection |
| `--use_global_residual` | False | 启用 Global Residual |
| `--use_sp` | False | 启用 Sequence Parallelism |
| `--sp_world_size` | - | SP 组内 GPU 数 |
| `--hidden_dim` | 384 | 隐藏层维度 |
| `--depth` | 12 | Transformer 层数 |
| `--num_heads` | 6 | 注意力头数 |
| `--mlp_ratio` | 4.0 | MLP 扩展比例 |
| `--patch_size` | 4 | Patch 大小 |
| `--config_fp` | (必填) | Dip-C 数据路径 |
| `--embedding_dir` | (必填) | Embedding 目录 |
| `--segment_length` | 64 | 序列长度 |
| `--chromosomes` | 1-22 | 训练染色体 |
| `--timesteps` | 1000 | 扩散步数 |
| `--sampling_timesteps` | None | 采样步数 (None=DDPM) |
| `--beta_schedule` | cosine | 噪声调度 |
| `--cond_drop_prob` | 0.5 | CFG 条件丢弃概率 |
| `--batch_size` | 128 | Batch size |
| `--lr` | 1e-4 | 学习率 |
| `--num_steps` | 300000 | 总训练步数 |
| `--save_every` | 60000 | Checkpoint 保存间隔 |
| `--gradient_accumulate` | 1 | 梯度累积步数 |
| `--amp` | True | 混合精度 |
| `--insulation_loss` | False | 启用 Insulation-aware 辅助损失 |
| `--lambda_ins` | 0.1 | Insulation loss 权重 |
| `--save_folder` | (必填) | 保存目录 |
| `--resume` | False | 从最新 checkpoint 恢复 |

## Python 参数 (`eval_0531.py`)

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--model` | (必填) | 模型 checkpoint 路径 |
| `--model_name` | None | 输出文件前缀（默认从路径推断） |
| `--dipc_data` | schrodit_data/.../processed_data.h5 | Dip-C 数据 |
| `--embedding_dir` | schrodit_data/.../GM12878/ | Embedding 目录 |
| `--mcool` | schrodit_data/.../GM12878_hg19_5kb.mcool | Hi-C mcool |
| `--n_regions` | 50 | 评估总 region 数（多 GPU 时自动均分） |
| `--n_samples` | 200 | 每 region 采样数 |
| `--batch_size` | None | 采样 batch size（默认=n_samples/cond_scales 数） |
| `--cond_scales` | "1.0,0.0;5.0,8.0" | CFG 配置 |
| `--use_step_cache` | False | 启用 Step Cache |
| `--cache_threshold` | 0.1 | Step Cache 触发阈值 |
| `--region_start` | 0 | 起始 region 索引 |
| `--region_end` | -1 | 结束 region 索引（-1=全部） |
| `--output_dir` | schrodit_results/ | 结果保存目录 |

## 评估指标（8 项）

1. **Median Distance PCC** — 模型 vs Dip-C 中位距离图相关
2. **Contact PCC** — 模型 Hi-C vs 实验 Hi-C 相关
3. **Dip-C Contact PCC** — Dip-C vs 实验 Hi-C（参考基线）
4. **KL by Separation** — KL 散度（按基因组距离分组）
5. **Insulation Score PCC** — TAD boundary 定位准确性
6. **Rg KS** — Rg 分布 KS 检验
7. **RMSD (Kabsch)** — Kabsch 对齐后 RMSD
8. **Domain Boundary** — boundary probability 相关

## 加速特性

| 特性 | 说明 |
|------|------|
| `torch.compile` | 融合 DiT block 算子，`Trainer.train()` 中自动启用 |
| 染色体分片加载 | 每卡只加载 `chromosomes[rank::world_size]` |
| DP/SP 自动识别 | `SP_SIZE` 环境变量控制分片逻辑 |
| 模型一次加载 | FastEvaluator 复用模型实例（评估） |
| CFG Batch | 条件/无条件合并一次 forward（评估） |
