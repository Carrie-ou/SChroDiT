#!/usr/bin/env python
"""Train SChroDiT U-Net baseline (original architecture) for comparison.

2026-11-10 入口修复（E2 前置，M2 统一协议）：
  * 修复启动即崩的 dl.ifetch(0) —— ifetch 是 EmbeddedRegions 的方法
    （training_utils/EmbeddedRegions.py），须取 dl.embedded_regions.ifetch(0)，
    与 train_0531.py / train_dit_distill.py 的取 batch 方式一致；
  * 删除 --ema_decay：SChroDiTDiffuserTrainer 没有 EMA（ema_decay 落入
    **kwargs 被静默吞掉，Trainer.py 全文件无 self.ema），保留只会误导；
  * 新增 --seed（统一协议 seed 42，照 train_dit_distill.py 的播种方式）；
  * 新增 --mixed_precision：Trainer 用显式 mixed_precision_type 构造
    Accelerator（Trainer.py:59-62），会覆盖 accelerate launch 的同名旗标；
    默认 bf16 与 DiT 统一协议一致（fp16 有 13458 步溢出→NCCL allreduce
    挂死的前科，见 train_0531.py [BF16] 注释）。
"""

import argparse
from pathlib import Path

import torch

from SChroDiT.model.Diffuser.Unet import Unet
from SChroDiT.model.Diffuser.SChroDiTDiffuser import SChroDiTDiffuser

# [NCCL-ROBUST] 与 train_0531.py 相同：把 NCCL 集合通信默认超时 10min 拉长到
# 30min。共享 NAS 上长时间多卡训练会碰到瞬时 I/O 停顿（一次 patch1 长跑曾
# ~13.5k 步死于 600s ALLREDUCE 超时），30min 能容忍瞬时停顿仍可捕获真死锁。
import datetime as _nccl_dt
import torch.distributed as _nccl_dist
_orig_init_process_group = _nccl_dist.init_process_group
def _init_process_group_long_timeout(*args, **kwargs):
    if kwargs.get('timeout') is None:
        kwargs['timeout'] = _nccl_dt.timedelta(minutes=30)
    return _orig_init_process_group(*args, **kwargs)
_nccl_dist.init_process_group = _init_process_group_long_timeout


def parse_args():
    p = argparse.ArgumentParser(description='Train SChroDiT U-Net baseline')
    p.add_argument('--config_fp', type=str, required=True)
    p.add_argument('--embedding_dir', type=str, required=True)
    p.add_argument('--segment_length', type=int, default=64)
    p.add_argument('--chromosomes', nargs='+', default=[str(k) for k in range(1, 23)])
    # U-Net architecture (same as pretrained model)
    p.add_argument('--dim', type=int, default=64)
    p.add_argument('--dim_mults', type=int, nargs='+', default=[1, 2, 4, 8])
    p.add_argument('--channels', type=int, default=2)
    p.add_argument('--cond_drop_prob', type=float, default=0.5)
    # Diffusion
    p.add_argument('--timesteps', type=int, default=1000)
    p.add_argument('--sampling_timesteps', type=int, default=None)
    p.add_argument('--beta_schedule', type=str, default='cosine')
    # Training
    p.add_argument('--batch_size', type=int, default=128)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--num_steps', type=int, default=600_000)
    p.add_argument('--save_every', type=int, default=5000)
    # 注意：原 --ema_decay 已删除——SChroDiTDiffuserTrainer 的 **kwargs 会把它
    # 静默吞掉，Trainer 体系全库无 EMA，传了也不生效（见文件头注释）。
    p.add_argument('--gradient_accumulate', type=int, default=1)
    p.add_argument('--amp', action='store_true', default=False)
    # [BF16] Trainer 会用显式 mixed_precision_type 重建 Accelerator
    # （Trainer.py:59-62），accelerate launch 的 --mixed_precision 会被覆盖，
    # 所以这里才是真正生效的旋钮（与 train_0531.py [BF16] 注释同理）。
    p.add_argument('--mixed_precision', type=str, default='bf16', choices=['fp16', 'bf16'],
                   help='AMP dtype (default bf16, 统一协议口径; fp16 有溢出→'
                        'inf 梯度→NCCL allreduce 挂死的前科)')
    p.add_argument('--seed', type=int, default=None,
                   help='Fix python/numpy/torch seeds (2026-09-01 unified protocol: 42)')
    # Paths
    p.add_argument('--save_folder', type=str, default='./results_unet/')
    p.add_argument('--resume', action='store_true', default=False)
    args = p.parse_args()

    if args.seed is not None:
        import random as _random
        import numpy as _np
        _random.seed(args.seed)
        _np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        print(f'[seed] torch/numpy/random seeded with {args.seed}', flush=True)
    return args


def main():
    args = parse_args()

    c = args.channels
    image_size = args.segment_length // 2

    # Build DataLoader
    print('Building DataLoader...', flush=True)
    diffuser_for_dl = SChroDiTDiffuser(image_size=image_size)
    dl = diffuser_for_dl.get_dataloader(
        embeddings_directory=args.embedding_dir,
        configuration_filepath=args.config_fp,
        chromosomes=args.chromosomes,
        segment_length=args.segment_length,
        batch_size=args.batch_size,
    )

    # ifetch 是 EmbeddedRegions 的方法（training_utils/EmbeddedRegions.py），
    # DataLoader 把它挂在 self.embedded_regions（training_utils/DataLoader.py:37）；
    # train_0531.py:289 / train_dit_distill.py:165 均用 dl.embedded_regions.ifetch(0)。
    emb_shape = tuple(dl.embedded_regions.ifetch(0)[0].shape)
    print(f'Embedding shape: {emb_shape}', flush=True)

    # Build U-Net
    unet = Unet(
        dim=args.dim,
        dim_mults=tuple(args.dim_mults),
        channels=c,
        cond_drop_prob=args.cond_drop_prob,
        embedding_dimensions=emb_shape,
    )
    n_params = sum(p.numel() for p in unet.parameters()) / 1e6
    print(f'U-Net params: {n_params:.1f}M', flush=True)

    # Build diffuser
    diffuser = SChroDiTDiffuser(
        model=unet,
        image_size=image_size,
        timesteps=args.timesteps,
        sampling_timesteps=args.sampling_timesteps,
        beta_schedule=args.beta_schedule,
    )

    # Build Trainer（ema_decay 已删除：**kwargs 吞参数、全库无 EMA，见文件头注释；
    # compile_model=False 与 train_dit_distill.py 一致，避免 564M U-Net 每片
    # 都花几分钟做 torch.compile 预热）
    trainer = diffuser.get_trainer(
        data_loader=dl,
        save_folder=args.save_folder,
        gradient_accumulate_every=args.gradient_accumulate,
        train_lr=args.lr,
        train_num_steps=args.num_steps,
        save_and_sample_every=args.save_every,
        amp=args.amp,
        mixed_precision_type=args.mixed_precision,
        split_batches=True,
        max_grad_norm=1.,
        compile_model=False,
    )

    # Resume
    save_path = Path(args.save_folder)
    if args.resume and save_path.exists():
        milestone = 0
        for f in save_path.glob('model-*.pt'):
            try:
                milestone = max(milestone, int(f.stem.split('-')[-1]))
            except ValueError:
                pass
        if milestone > 0:
            print(f'Resuming from model-{milestone}', flush=True)
            trainer.load(milestone=milestone)

    print('Starting U-Net training...', flush=True)
    trainer.train()


if __name__ == '__main__':
    main()
