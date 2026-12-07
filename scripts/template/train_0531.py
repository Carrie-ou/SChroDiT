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
  --config local_attn      PRC + GRPB + Local Window Attention (first 4 layers, 5x5 window)
  --config u_dit           PRC + GRPB + U-DiT (U-shaped encoder-decoder with DownSample Attn)

Usage:
  python scripts/training/train_ablation.py --config no_prc --save_folder results/ablation_no_prc
  python scripts/training/train_ablation.py --conditioning_mode flatten --position_bias grpb --save_folder results/custom
"""
import argparse
from pathlib import Path

import torch

from SChroDiT.model.Diffuser.DiT import DiT
from SChroDiT.model.Diffuser.UDiT import UDiT
from SChroDiT.model.Diffuser.SChroDiTDiffuser import SChroDiTDiffuser

# [NCCL-ROBUST] Extend the default NCCL collective timeout (10min -> 30min).
# Long multi-GPU runs on shared NAS can hit intermittent I/O stalls that exceed
# PyTorch's 600s default, tripping the NCCL watchdog and killing the whole job
# (a patch1 long run died at step ~13.5k after a 600034ms ALLREDUCE timeout,
# despite healthy loss/throughput and no OOM/hardware errors). 30min tolerates
# transient stalls while still catching true deadlocks. accelerate 1.13 calls
# torch.distributed.init_process_group(backend=..., **kwargs) with no timeout,
# so patching the attribute works across accelerate versions.
import datetime as _nccl_dt
import torch.distributed as _nccl_dist
_orig_init_process_group = _nccl_dist.init_process_group
def _init_process_group_long_timeout(*args, **kwargs):
    if kwargs.get('timeout') is None:
        kwargs['timeout'] = _nccl_dt.timedelta(minutes=30)
    return _orig_init_process_group(*args, **kwargs)
_nccl_dist.init_process_group = _init_process_group_long_timeout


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
    'local_attn': dict(
        conditioning_mode='prc', position_bias='grpb',
        use_cnn_stem=False, hidden_dim=384, depth=12, num_heads=6,
        use_local_attention=True, local_window_size=2, local_attention_layers=4,
    ),
    # patch1-window-attn: eliminate patchify at the source (patch_size=1 -> 1024
    # tokens, no Nyquist collapse) + 12-layer LocalWindowAttention(w=3) so each
    # token attends to a 7x7 neighbourhood == insulation ws=7. 12 stacked local
    # layers give a theoretical receptive field >32 (full-map). Warm-starts 99.97%
    # of dit_base weights (only patch_embed proj + output_proj shape-incompatible;
    # output_proj zero-init => step-0 prediction == 0 noise, safe). See
    # Design rationale: patch_size 1 + local window attention. Pass --patch_size 1 --init_from
    # results/dit_base/model-120.pt.
    'patch1_window_attn': dict(
        conditioning_mode='prc', position_bias='grpb',
        use_cnn_stem=False, hidden_dim=384, depth=12, num_heads=6,
        use_local_attention=True, local_window_size=3,    # w=3 -> 7x7 == ws=7
        local_attention_layers=12,                        # all 12 layers local
    ),
    'u_dit': dict(
        conditioning_mode='prc', position_bias='grpb',
        use_cnn_stem=False, hidden_dim=384, num_heads=6,
        use_u_dit=True, u_dit_depth_enc=3, u_dit_depth_mid=6, u_dit_depth_dec=3,
    ),
    # DECA (decoupled local/global cross-attention): split the PRC cross-attn
    # heads into local-alignment heads (bead-anchored -inf mask, delta=2) +
    # global-context heads (baseline soft alignment). 6 heads -> 3+3. Warm-start
    # from results/dit_base/model-120.pt (mask adds 0 params, strict=False keeps
    # every cross-attn weight). Ablations: --num_local_heads 4|2|1, --local_delta 4|8.
    'deca': dict(
        conditioning_mode='prc', position_bias='grpb',
        use_cnn_stem=False, hidden_dim=384, depth=12, num_heads=6,
        num_local_heads=3, local_delta=2,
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
    # Hybrid U-Net Decoder (§12.1): multi-scale decoder + identity skip bypassing
    # patchify. Mutually exclusive with global_residual (asserted in DiT.__init__).
    p.add_argument('--use_hybrid_decoder', action='store_true', default=False)
    p.add_argument('--no_hybrid_decoder', action='store_false', dest='use_hybrid_decoder')
    # Local Window Attention
    p.add_argument('--use_local_attention', action='store_true', default=False)
    p.add_argument('--no_local_attention', action='store_false', dest='use_local_attention')
    p.add_argument('--local_window_size', type=int, default=2)
    p.add_argument('--local_attention_layers', type=int, default=4)
    # U-DiT
    p.add_argument('--use_u_dit', action='store_true', default=False)
    p.add_argument('--no_u_dit', action='store_false', dest='use_u_dit')
    p.add_argument('--u_dit_depth_enc', type=int, default=3)
    p.add_argument('--u_dit_depth_mid', type=int, default=6)
    p.add_argument('--u_dit_depth_dec', type=int, default=3)
    p.add_argument('--u_dit_down_factor', type=int, default=2)
    p.add_argument('--sp_world_size', type=int, default=0,
                   help='SP world size (0=no SP, >0=enable SP, must divide num_heads)')
    p.add_argument('--hidden_dim', type=int, default=384)
    p.add_argument('--depth', type=int, default=12)
    p.add_argument('--num_heads', type=int, default=6)
    # DECA: decoupled local/global cross-attention heads. First num_local_heads
    # heads of each block's cross-attn get a bead-anchored -inf mask (local
    # alignment); the rest keep baseline soft alignment (global context).
    # Default None -> 0 (no mask, baseline-identical).
    p.add_argument('--num_local_heads', type=int, default=None,
                   help='Local-alignment heads per cross-attn (default None=0: no mask, '
                        'baseline-identical; DiT-Base 6 heads -> 3 = 3 local + 3 global)')
    p.add_argument('--local_delta', type=int, default=2,
                   help='DECA local-head window half-width in 20kb beads (default 2)')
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
    p.add_argument('--seed', type=int, default=None,
                   help='global seed (torch/numpy/random); None = legacy unseeded behaviour')

    p.add_argument('--num_steps', type=int, default=300_000)
    p.add_argument('--save_every', type=int, default=60000)
    p.add_argument('--gradient_accumulate', type=int, default=1)
    p.add_argument('--amp', action='store_true', default=True)
    # [BF16] Mixed-precision dtype. bf16 has fp32-equivalent dynamic range (no
    # overflow -> inf), avoiding the fp16 failure mode where 13458 trained steps
    # of weight growth push an MLP/attention activation >65504, producing inf
    # gradients that make NCCL's fp16 ring ALLREDUCE hang (patch1 16308 & 16319
    # both died deterministically at exactly 13458 trained steps, SeqNum=161501,
    # NumelIn=590594, ALLREDUCE; all ranks completed=161500/enqueued=161508 ->
    # the op itself wedged, not a missing rank; DataLoader.sample(frac=1) is
    # unseeded so data order differs between the two runs -> the trigger is
    # state-driven fp16 overflow, not a bad sample). NOTE: accelerate's own
    # --mixed_precision flag is OVERRIDDEN by Trainer's explicit mixed_precision
    # arg below, so this is the knob that actually takes effect.
    p.add_argument('--mixed_precision', type=str, default='fp16', choices=['fp16', 'bf16'],
                   help='AMP dtype (default fp16). bf16 avoids fp16-overflow -> inf-grad -> '
                        'NCCL allreduce hang.')
    # [INS-AWARE] Insulation-aware loss
    p.add_argument('--insulation_loss', action='store_true', default=False,
                   help='Enable insulation-aware auxiliary loss')
    p.add_argument('--lambda_ins', type=float, default=0.1,
                   help='Weight for insulation loss (default: 0.1)')
    # [INS-EVAL] Eval-aligned insulation aux loss on TARGET (contact-domain, fixed cross-diag)
    p.add_argument('--insulation_eval_loss', action='store_true', default=False,
                   help='Enable eval-aligned contact-domain insulation aux loss (on target x_start)')
    p.add_argument('--lambda_ins_eval', type=float, default=0.0,
                   help='Weight for eval-aligned insulation loss (default: 0.0; try 0.1)')
    # [LRW] Long-range-weighted primary diffusion loss (SepRamp): multiplicative
    # per-pixel weight upweighting genomic separation >= 4 to test hypothesis #1
    # (loss dominated by short-range contacts). alpha=0 recovers uniform baseline.
    p.add_argument('--sep_weight', action='store_true', default=False,
                   help='Enable SepRamp long-range-weighted primary diffusion MSE')
    p.add_argument('--sep_alpha', type=float, default=3.0,
                   help='SepRamp ramp amplitude (w ranges 1 -> 1+alpha over sep 4..63; default 3.0)')
    # [MSL] Multi-scale auxiliary loss (Tier-1 Scheme 2): avg-pool prediction/
    # target at kernels 2/4/8 and add weighted per-resolution MSE. Coarse scales
    # supervise long-range structure the single-resolution MSE underweights.
    p.add_argument('--multiscale_loss', action='store_true', default=False,
                   help='Enable multi-scale auxiliary loss (avg-pool 2/4/8)')
    p.add_argument('--multiscale_weights', type=str, default='0.5,0.5,0.5',
                   help='Comma-separated weights for pool2/pool4/pool8 (default "0.5,0.5,0.5")')
    # [FREQ] Frequency-domain auxiliary loss (Tier-1 Scheme 3): weighted MSE on
    # the 2D FFT magnitude spectrum, low frequencies (long-range) upweighted.
    p.add_argument('--freq_loss', action='store_true', default=False,
                   help='Enable frequency-domain auxiliary loss (low-freq upweighted FFT MSE)')
    p.add_argument('--freq_lambda', type=float, default=0.5,
                   help='Weight for frequency-domain loss (default 0.5)')
    p.add_argument('--freq_eps', type=float, default=1e-3,
                   help='eps for freq weight w(u,v) = 1/(u^2+v^2+eps) (default 1e-3)')
    # Finetune from an external checkpoint (loads model weights only, optimizer resets)
    p.add_argument('--init_from', type=str, default=None,
                   help='Path to a model checkpoint to load weights from (bypasses trainer-{milestone}.pt pairing)')
    p.add_argument('--compile_model', action='store_true', default=False,
                   help='Enable torch.compile (default off for DDP stability on long runs)')
    # Paths
    p.add_argument('--save_folder', type=str, required=True)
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
    # Record parser defaults so main() can detect explicitly-set CLI overrides.
    # Use first action per dest (store_true has default=False; store_false has default=None;
    # taking first avoids store_false's None overwriting the real default).
    defaults = {}
    for action in p._actions:
        if action.dest == 'help':
            continue
        if action.dest not in defaults:
            defaults[action.dest] = action.default
    return args, defaults


def main():
    args, defaults = parse_args()

    # Keys that form the model config dict
    MODEL_CONFIG_KEYS = [
        'conditioning_mode', 'position_bias', 'use_cnn_stem', 'stem_dim',
        'use_skip', 'use_global_residual', 'use_hybrid_decoder', 'use_local_attention',
        'local_window_size', 'local_attention_layers',
        'use_u_dit', 'u_dit_depth_enc', 'u_dit_depth_mid', 'u_dit_depth_dec',
        'u_dit_down_factor', 'hidden_dim', 'depth', 'num_heads',
        'num_local_heads', 'local_delta',
    ]

    # Build model config with correct precedence:
    #   CLI explicit args > ABLATION_CONFIGS (if --config) > argparse defaults
    if args.config:
        dit_config = dict(ABLATION_CONFIGS[args.config])
        # Only override with CLI args that differ from argparse defaults
        # (i.e., explicitly set by user on command line)
        for key in MODEL_CONFIG_KEYS:
            val = getattr(args, key, None)
            if val is not None and val != defaults.get(key):
                dit_config[key] = val
                print(f'  CLI override: {key}={val} (config had {ABLATION_CONFIGS[args.config].get(key, "N/A")})', flush=True)
    else:
        dit_config = {key: getattr(args, key) for key in MODEL_CONFIG_KEYS}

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
        sp_size=max(args.sp_world_size, 1),
    )

    emb_shape = tuple(dl.embedded_regions.ifetch(0)[0].shape)
    print(f'Embedding shape: {emb_shape}', flush=True)

    # Create model (DiT or U-DiT)
    use_u_dit = dit_config.pop('use_u_dit', False)
    if use_u_dit:
        model = UDiT(
            patch_size=args.patch_size,
            hidden_dim=dit_config.pop('hidden_dim'),
            num_heads=dit_config.pop('num_heads'),
            mlp_ratio=args.mlp_ratio,
            channels=c,
            cond_drop_prob=args.cond_drop_prob,
            embedding_dimensions=emb_shape,
            image_size=image_size,
            **{k: v for k, v in dit_config.items() if k.startswith('u_dit_') or
               k in ('conditioning_mode', 'position_bias', 'use_cnn_stem', 'stem_dim',
                     'use_skip', 'use_global_residual')},
        )
        n_params = sum(p.numel() for p in model.parameters()) / 1e6
        total_depth = (dit_config.get('u_dit_depth_enc', 3) +
                       dit_config.get('u_dit_depth_mid', 6) +
                       dit_config.get('u_dit_depth_dec', 3))
        cfg_desc = (f"U-DiT enc/mid/dec={dit_config.get('u_dit_depth_enc',3)}/"
                    f"{dit_config.get('u_dit_depth_mid',6)}/{dit_config.get('u_dit_depth_dec',3)} "
                    f"({total_depth} blocks), cond={model.conditioning_mode}")
        print(f'U-DiT params: {n_params:.1f}M ({cfg_desc})', flush=True)
    else:
        dit_config.pop('u_dit_depth_enc', None)
        dit_config.pop('u_dit_depth_mid', None)
        dit_config.pop('u_dit_depth_dec', None)
        dit_config.pop('u_dit_down_factor', None)
        model = DiT(
            patch_size=args.patch_size,
            hidden_dim=dit_config.pop('hidden_dim'),
            depth=dit_config.pop('depth'),
            num_heads=dit_config.pop('num_heads'),
            mlp_ratio=args.mlp_ratio,
            channels=c,
            cond_drop_prob=args.cond_drop_prob,
            embedding_dimensions=emb_shape,
            image_size=image_size,
            use_sp=args.sp_world_size > 0,
            sp_world_size=max(args.sp_world_size, 1),
            **dit_config,
        )
        n_params = sum(p.numel() for p in model.parameters()) / 1e6
        cfg_desc = f"cond={model.conditioning_mode}, bias={model.position_bias_type}, stem={model.use_cnn_stem}, skip={model.use_skip}, residual={model.use_global_residual}, hybrid={getattr(model, 'use_hybrid_decoder', False)}, local_attn={model.use_local_attention}"
        print(f'DiT params: {n_params:.1f}M ({cfg_desc})', flush=True)

    # Diffuser + Trainer
    diffuser = SChroDiTDiffuser(
        model=model,
        image_size=image_size,
        timesteps=args.timesteps,
        sampling_timesteps=args.sampling_timesteps,
        beta_schedule=args.beta_schedule,
        # [INS-AWARE] Insulation-aware loss
        use_insulation_loss=args.insulation_loss,
        lambda_ins=args.lambda_ins,
        # [INS-EVAL] Eval-aligned insulation aux loss on TARGET
        use_insulation_eval_loss=args.insulation_eval_loss,
        lambda_ins_eval=args.lambda_ins_eval,
        # [LRW] SepRamp long-range-weighted primary diffusion loss
        sep_weight=args.sep_weight,
        sep_alpha=args.sep_alpha,
        # [MSL] Multi-scale auxiliary loss (Tier-1 Scheme 2)
        multiscale_loss=args.multiscale_loss,
        multiscale_weights=tuple(float(x) for x in args.multiscale_weights.split(',')),
        # [FREQ] Frequency-domain auxiliary loss (Tier-1 Scheme 3)
        freq_loss=args.freq_loss,
        freq_lambda=args.freq_lambda,
        freq_eps=args.freq_eps,
    )

    # Initialize from an external checkpoint (loads model weights only; optimizer
    # and step counter start fresh). Use instead of --resume when the source ckpt
    # lacks a paired trainer-{milestone}.pt (Trainer.load would skip otherwise).
    if args.init_from:
        print(f'Loading model weights from {args.init_from}', flush=True)
        # strict=False: the source ckpt (e.g. dit_base) may predate newly-added
        # modules (global_residual); those keep their constructed zero-init and
        # only start learning from the warm-started backbone.
        diffuser.load(args.init_from, strict=False)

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
        compile_model=args.compile_model,
        sp_world_size=max(args.sp_world_size, 1),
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
    if args.sp_world_size > 0 and hasattr(model, 'setup_sp'):
        model.setup_sp()

    print(f'Starting training ({cfg_desc})...', flush=True)
    trainer.train()


if __name__ == '__main__':
    main()
