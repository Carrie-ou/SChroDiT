#!/usr/bin/env python
"""Train SChroDiT ablation variants.

Supports all ablation configurations through flags:
  --conditioning_mode prc|flatten    (A2: PRC vs Flatten conditioning)
  --position_bias grpb|standard_rpb|none  (A3: GRPB vs Standard RPB vs None)
  --use_cnn_stem                      (A4: CNN Stem on/off)
  --stem_dim 64
  --use_skip                          (A5: Long Skip Connections)
  --use_global_residual               (A6: Global Residual)

Predefined configs for common ablations:
  --config baseline        PRC + GRPB (default DiT-Base)
  --config no_prc          Flatten + GRPB (A2)
  --config no_grpb         PRC + None (A3a)
  --config std_rpb         PRC + Standard RPB (A3b)
  --config cnn_stem        PRC + GRPB + CNN Stem (A4)
  --config small           DiT-Small (depth=4, hidden=256)
  --config skip_residual   PRC + GRPB + LSC + Global Residual (A5+A6)

Usage:
  python scripts/training/train_ablation.py --config no_prc --save_folder results/ablation_no_prc
  python scripts/training/train_ablation.py --conditioning_mode flatten --position_bias grpb --save_folder results/custom
"""
import argparse
from pathlib import Path

import torch

from SChroDiT.model.Diffuser.DiT import DiT
from SChroDiT.model.Diffuser.SChroDiTDiffuser import SChroDiTDiffuser


ABLATION_CONFIGS = {
    'baseline':  dict(conditioning_mode='prc', position_bias='grpb', use_cnn_stem=False, hidden_dim=384, depth=12, num_heads=6),
    'no_prc':    dict(conditioning_mode='flatten', position_bias='grpb', use_cnn_stem=False, hidden_dim=384, depth=12, num_heads=6),
    'no_grpb':   dict(conditioning_mode='prc', position_bias='none', use_cnn_stem=False, hidden_dim=384, depth=12, num_heads=6),
    'std_rpb':   dict(conditioning_mode='prc', position_bias='standard_rpb', use_cnn_stem=False, hidden_dim=384, depth=12, num_heads=6),
    'cnn_stem':  dict(conditioning_mode='prc', position_bias='grpb', use_cnn_stem=True, stem_dim=64, hidden_dim=384, depth=12, num_heads=6),
    'small':     dict(conditioning_mode='prc', position_bias='grpb', use_cnn_stem=False, hidden_dim=256, depth=4, num_heads=4),
    'skip_residual': dict(
        conditioning_mode='prc', position_bias='grpb',
        use_cnn_stem=False, use_skip=True, use_global_residual=True,
        hidden_dim=384, depth=12, num_heads=6,
    ),
}


def parse_args():
    p = argparse.ArgumentParser(description='Train SChroDiT ablation variant')
    # Predefined config
    p.add_argument('--config', type=str, default=None,
                   choices=list(ABLATION_CONFIGS.keys()),
                   help='Predefined ablation configuration')
    # Individual overrides
    p.add_argument('--conditioning_mode', type=str, default='prc', choices=['prc', 'flatten'])
    p.add_argument('--position_bias', type=str, default='grpb', choices=['grpb', 'standard_rpb', 'none'])
    p.add_argument('--use_cnn_stem', action='store_true', default=False)
    p.add_argument('--no_cnn_stem', action='store_false', dest='use_cnn_stem')
    p.add_argument('--stem_dim', type=int, default=64)
    p.add_argument('--use_skip', action='store_true', default=False)
    p.add_argument('--no_skip', action='store_false', dest='use_skip')
    p.add_argument('--use_global_residual', action='store_true', default=False)
    p.add_argument('--no_global_residual', action='store_false', dest='use_global_residual')
    p.add_argument('--use_sp', action='store_true', default=False,
                   help='Enable sequence parallelism (Ulysses)')
    p.add_argument('--hidden_dim', type=int, default=384)
    p.add_argument('--depth', type=int, default=12)
    p.add_argument('--num_heads', type=int, default=6)
    p.add_argument('--mlp_ratio', type=float, default=4.0)
    p.add_argument('--patch_size', type=int, default=4)
    # Data
    p.add_argument('--config_fp', type=str, required=True)
    p.add_argument('--embedding_dir', type=str, required=True)
    p.add_argument('--segment_length', type=int, default=64)
    p.add_argument('--chromosomes', nargs='+', default=[str(k) for k in range(1, 23)])
    # Diffusion
    p.add_argument('--timesteps', type=int, default=1000)
    p.add_argument('--sampling_timesteps', type=int, default=None)
    p.add_argument('--beta_schedule', type=str, default='cosine')
    p.add_argument('--cond_drop_prob', type=float, default=0.5)
    # Training
    p.add_argument('--batch_size', type=int, default=128)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--num_steps', type=int, default=300_000)
    p.add_argument('--save_every', type=int, default=60000)
    p.add_argument('--gradient_accumulate', type=int, default=1)
    p.add_argument('--amp', action='store_true', default=True)
    # Paths
    p.add_argument('--save_folder', type=str, required=True)
    p.add_argument('--resume', action='store_true', default=False)
    return p.parse_args()


def main():
    args = parse_args()

    # Build DiT config from predefined + overrides
    dit_config = dict(
        conditioning_mode=args.conditioning_mode,
        position_bias=args.position_bias,
        use_cnn_stem=args.use_cnn_stem,
        stem_dim=args.stem_dim,
        use_skip=args.use_skip,
        use_global_residual=args.use_global_residual,
        hidden_dim=args.hidden_dim,
        depth=args.depth,
        num_heads=args.num_heads,
    )
    if args.config:
        dit_config.update(ABLATION_CONFIGS[args.config])

    c = 2
    image_size = args.segment_length // 2

    # DataLoader
    print(f'Building DataLoader for ablation: {args.config or "custom"}...', flush=True)
    diffuser_for_dl = SChroDiTDiffuser(image_size=image_size)
    dl = diffuser_for_dl.get_dataloader(
        embeddings_directory=args.embedding_dir,
        configuration_filepath=args.config_fp,
        chromosomes=args.chromosomes,
        segment_length=args.segment_length,
        batch_size=args.batch_size,
    )

    emb_shape = tuple(dl.embedded_regions.ifetch(0)[0].shape)
    print(f'Embedding shape: {emb_shape}', flush=True)

    # DiT
    dit = DiT(
        patch_size=args.patch_size,
        hidden_dim=dit_config.pop('hidden_dim'),
        depth=dit_config.pop('depth'),
        num_heads=dit_config.pop('num_heads'),
        mlp_ratio=args.mlp_ratio,
        channels=c,
        cond_drop_prob=args.cond_drop_prob,
        embedding_dimensions=emb_shape,
        image_size=image_size,
        use_sp=args.use_sp,
        **dit_config,
    )
    n_params = sum(p.numel() for p in dit.parameters()) / 1e6
    cfg_desc = f"cond={dit.conditioning_mode}, bias={dit.position_bias_type}, stem={dit.use_cnn_stem}, skip={dit.use_skip}, residual={dit.use_global_residual}"
    print(f'DiT params: {n_params:.1f}M ({cfg_desc})', flush=True)

    # Diffuser + Trainer
    diffuser = SChroDiTDiffuser(
        model=dit,
        image_size=image_size,
        timesteps=args.timesteps,
        sampling_timesteps=args.sampling_timesteps,
        beta_schedule=args.beta_schedule,
    )

    trainer = diffuser.get_trainer(
        data_loader=dl,
        save_folder=args.save_folder,
        gradient_accumulate_every=args.gradient_accumulate,
        train_lr=args.lr,
        train_num_steps=args.num_steps,
        save_and_sample_every=args.save_every,
        amp=args.amp,
        split_batches=True,
        max_grad_norm=1.,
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

    # Initialize SP after accelerator setup
    if args.use_sp and hasattr(dit, 'setup_sp'):
        dit.setup_sp()

    print(f'Starting training ({cfg_desc})...', flush=True)
    trainer.train()


if __name__ == '__main__':
    main()
