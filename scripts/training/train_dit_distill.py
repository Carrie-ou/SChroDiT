#!/usr/bin/env python
"""Train DiT student with U-Net teacher distillation.

Distills boundary/structural knowledge from a pretrained U-Net (or any teacher)
into a DiT student by adding an auxiliary loss between student and teacher
predictions in noise, x0, contact, or insulation space.

Example:
  # Warm-start DiT-Base from checkpoint, distill x0 space
  python scripts/training/train_dit_distill.py \\
      --teacher_ckpt data/chromogen.pt \\
      --student_ckpt results/dit_base/model-120.pt \\
      --config_fp schrodit_data/dipc/processed_data.h5 \\
      --embedding_dir schrodit_data/embeddings/GM12878/ \\
      --save_folder results/ablation_dit_distill_x0 \\
      --distill_mode x0 --lambda_distill 1.0 \\
      --num_steps 50000 --save_every 5000

  # Train DiT-Base from scratch with x0 distillation
  python scripts/training/train_dit_distill.py \\
      --teacher_ckpt data/chromogen.pt \\
      --config baseline \\
      ...
"""
import argparse
import json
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
    p = argparse.ArgumentParser(description='Distill DiT student from U-Net teacher')

    # Teacher / Student checkpoints
    p.add_argument('--teacher_ckpt', type=str, required=True,
                   help='Path to teacher diffuser checkpoint (e.g. data/chromogen.pt)')
    p.add_argument('--student_ckpt', type=str, default=None,
                   help='Path to student DiT checkpoint for warm start (optional)')

    # Student architecture: either predefined config or manual overrides
    p.add_argument('--config', type=str, default=None,
                   choices=list(ABLATION_CONFIGS.keys()),
                   help='Predefined DiT ablation configuration')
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

    # Distillation
    p.add_argument('--distill_mode', type=str, default='x0',
                   choices=['noise', 'x0', 'contact', 'insulation', 'contact+insulation', 'x0+noise', 'feature', 'contact+feature'],
                   help='Space in which to match teacher predictions')
    p.add_argument('--lambda_distill', type=float, default=1.0,
                   help='Weight of distillation loss relative to diffusion loss')
    p.add_argument('--distill_feature_pairs', type=str, default=None,
                   help='JSON list of feature-layer pairs for distill_mode=feature, '
                        'e.g. [{"student": "blocks.3", "teacher": "downs.2.3"}, ...]')

    # Data
    p.add_argument('--config_fp', type=str, required=True)
    p.add_argument('--embedding_dir', type=str, required=True)
    p.add_argument('--segment_length', type=int, default=64)
    p.add_argument('--chromosomes', nargs='+', default=[str(k) for k in range(1, 23)])
    p.add_argument('--shuffle', dest='shuffle', action='store_true', default=True,
                   help='Shuffle the dataset at every epoch boundary (default: True)')
    p.add_argument('--no-shuffle', dest='shuffle', action='store_false',
                   help='Disable per-epoch reshuffling; avoids expensive DataFrame reset at epoch boundary')

    # Diffusion
    p.add_argument('--timesteps', type=int, default=1000)
    p.add_argument('--sampling_timesteps', type=int, default=None)
    p.add_argument('--beta_schedule', type=str, default='cosine')
    p.add_argument('--cond_drop_prob', type=float, default=0.5)

    # Training
    p.add_argument('--batch_size', type=int, default=128)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--num_steps', type=int, default=50_000)
    p.add_argument('--save_every', type=int, default=5_000)
    p.add_argument('--gradient_accumulate', type=int, default=1)
    p.add_argument('--amp', action='store_true', default=True)

    # Paths
    p.add_argument('--save_folder', type=str, required=True)
    p.add_argument('--resume', action='store_true', default=False)
    p.add_argument('--resume_milestone', type=int, default=None,
                   help='Specific model milestone to resume from (e.g. 9). If not set, uses the latest available.')
    p.add_argument('--seed', type=int, default=None,
                   help='Fix python/numpy/torch seeds (2026-09-01 unified protocol: 42)')
    return p.parse_args()


def main():
    args = parse_args()
    if args.seed is not None:
        import random as _random
        import numpy as _np
        _random.seed(args.seed)
        _np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)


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

    # DataLoader (used for both teacher inspection and student training)
    print('Building DataLoader...', flush=True)
    diffuser_for_dl = SChroDiTDiffuser(image_size=image_size)
    dl = diffuser_for_dl.get_dataloader(
        embeddings_directory=args.embedding_dir,
        configuration_filepath=args.config_fp,
        chromosomes=args.chromosomes,
        segment_length=args.segment_length,
        batch_size=args.batch_size,
        shuffle=args.shuffle,
    )

    emb_shape = tuple(dl.embedded_regions.ifetch(0)[0].shape)
    print(f'Embedding shape: {emb_shape}', flush=True)

    # Parse feature-layer distillation pairs
    distill_feature_pairs = None
    if 'feature' in args.distill_mode:
        if args.distill_feature_pairs is not None:
            distill_feature_pairs = json.loads(args.distill_feature_pairs)
        else:
            # Default: align a mid-level DiT block with U-Net 8x8 features and the
            # deepest DiT block with the U-Net bottleneck at 4x4.
            distill_feature_pairs = [
                {'student': 'blocks.3', 'teacher': 'downs.2.3'},
                {'student': 'blocks.11', 'teacher': 'mid_block2'},
            ]
        print(f'Feature distillation pairs: {distill_feature_pairs}', flush=True)

    # Load teacher (frozen)
    print(f'Loading teacher from {args.teacher_ckpt}', flush=True)
    teacher = SChroDiTDiffuser.from_file(args.teacher_ckpt)
    teacher.eval()
    teacher.requires_grad_(False)
    print(f'Teacher: {teacher.model.__class__.__name__}, objective={teacher.objective}', flush=True)

    # Build / load student DiT
    if args.student_ckpt is not None:
        print(f'Warm-starting student from {args.student_ckpt}', flush=True)
        student_diffuser_loaded = SChroDiTDiffuser.from_file(args.student_ckpt)
        student_model = student_diffuser_loaded.model
    else:
        print('Initializing student DiT from scratch', flush=True)
        student_model = DiT(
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

    n_params = sum(p.numel() for p in student_model.parameters()) / 1e6
    cfg_desc = f"cond={student_model.conditioning_mode}, bias={student_model.position_bias_type}, stem={student_model.use_cnn_stem}, skip={student_model.use_skip}, residual={student_model.use_global_residual}"
    print(f'Student DiT params: {n_params:.1f}M ({cfg_desc})', flush=True)

    # Build student diffuser with teacher attached
    student_diffuser = SChroDiTDiffuser(
        model=student_model,
        image_size=image_size,
        timesteps=args.timesteps,
        sampling_timesteps=args.sampling_timesteps,
        beta_schedule=args.beta_schedule,
        distill_teacher=teacher,
        lambda_distill=args.lambda_distill,
        distill_mode=args.distill_mode,
        distill_feature_pairs=distill_feature_pairs,
    )

    trainer = student_diffuser.get_trainer(
        data_loader=dl,
        save_folder=args.save_folder,
        gradient_accumulate_every=args.gradient_accumulate,
        train_lr=args.lr,
        train_num_steps=args.num_steps,
        save_and_sample_every=args.save_every,
        amp=args.amp,
        split_batches=True,
        max_grad_norm=1.,
        compile_model=False,
    )

    # Resume
    save_path = Path(args.save_folder)
    if args.resume and save_path.exists():
        if args.resume_milestone is not None:
            milestone = args.resume_milestone
            print(f'Resuming from specified model-{milestone}', flush=True)
            trainer.load(milestone=milestone)
        else:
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
    if args.use_sp and hasattr(student_model, 'setup_sp'):
        student_model.setup_sp()

    print(f'Starting distillation ({cfg_desc}, mode={args.distill_mode}, lambda={args.lambda_distill})...', flush=True)
    trainer.train()


if __name__ == '__main__':
    main()
