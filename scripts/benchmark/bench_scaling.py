#!/usr/bin/env python
"""Scaling/system benchmark harness (B0 frontier / B1 throughput / B2 memory).

Synthetic microbenchmark for the scalability system study:
  * shapes fully determined by the format (N beads, r kb/bead): tokens=(N/8)^2,
    folded map [2, N/2, N/2], cond length S = ceil(N*r/5);
  * no real data, no quality metrics ;
  * real code path: SChroDiTDiffuser.p_losses + model forward/backward/step;
  * per-step reseeding keeps t / noise / cond-drop identical across METP
    ranks (production requirement, same as test_metp_train.py).

Strategies:
  single  plain 1-process (also 1 proc of a torchrun job is rejected)
  dp2     DDP over 2 ranks (different synthetic batch per rank)
  sp2     DiT(use_sp=True) + init_sp + DDP (existing main-code SP, read-only)
  metp2   DiTMETP + DDP (same batch on both ranks; sequence-split)
  metp    world-size-generic alias of metp2 (recorded as metp{world}); use with
          torchrun --nproc_per_node=p for tensor-parallel degree p (p must divide the
          6 attention heads, so p in {2,3,6}; 2026-09-01 plan item 4)

Models: dit (DiT-Base shape) | unet (ChromoGen U-Net via SChroDiTDiffuser).
OOM is a data point: recorded as status=OOM.

Usage (one invocation per combination; a multi-process launcher splits processes
because NCCL P2P breaks on re-created process groups):
  python  scripts/benchmark/bench_scaling.py --format 512:20 --model dit --strategy single
  torchrun --nproc_per_node=2 scripts/benchmark/bench_scaling.py --format 512:20 \
      --model dit --strategy metp2
Appends one JSON line per run to --out.
"""
import argparse
import json
import math
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))

RESULT_KEYS = ('format', 'model', 'strategy', 'batch', 'steps', 'warmup',
               'status', 'samples_per_s', 'step_time_ms', 'peak_mem_GB',
               'loss_last', 'params_M', 'tokens', 'S', 'image_size', 'rank0',
               'no_grpb')


def build_model(args, S):
    from SChroDiT.model.Diffuser.DiT import DiT
    from SChroDiT.model.Diffuser.DiT_METP import DiTMETP

    common = dict(hidden_dim=args.hidden, depth=args.depth, num_heads=6,
                  patch_size=4, image_size=args.N // 2,
                  embedding_dimensions=(1, S, 256),
                  conditioning_mode='prc', cond_drop_prob=0.5)

    if args.model == 'unet':
        return None  # constructed inside SChroDiTDiffuser (real path)
    if args.strategy in ('metp2', 'metp'):
        model = DiTMETP(position_bias='none' if args.no_grpb else 'grpb',
                        **common)
    else:
        model = DiT(position_bias='none' if args.no_grpb else 'grpb',
                    use_sp=(args.strategy == 'sp2'), **common)
    return model


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--format', required=True, help='N:r_kb  e.g. 512:20')
    p.add_argument('--model', choices=['dit', 'unet'], default='dit')
    p.add_argument('--strategy', choices=['single', 'dp2', 'sp2', 'metp2', 'metp'],
                   default='single')
    p.add_argument('--batch', type=int, default=128)
    p.add_argument('--warmup', type=int, default=3)
    p.add_argument('--steps', type=int, default=0, help='0 = auto by size')
    p.add_argument('--hidden', type=int, default=384)
    p.add_argument('--depth', type=int, default=12)
    p.add_argument('--no-grpb', action='store_true',
                   help='position_bias=none (B2 GRPB O(s^2) ablation)')
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--out', default='schrodit_results/system_bench/bench_runs.jsonl')
    args = p.parse_args()

    parts = args.format.split(':')
    args.N, r_kb = int(parts[0]), float(parts[1])
    S = math.ceil(args.N * r_kb / 5)
    tokens = (args.N // 8) ** 2

    import torch.distributed as dist
    distributed = args.strategy != 'single'
    if distributed:
        backend = 'nccl' if torch.cuda.is_available() else 'gloo'
        dist.init_process_group(backend)
        world = dist.get_world_size()
        rank = dist.get_rank()
        if torch.cuda.is_available():
            torch.cuda.set_device(rank % torch.cuda.device_count())
    else:
        world, rank = 1, 0
    device = torch.device(f'cuda:{torch.cuda.current_device()}') \
        if torch.cuda.is_available() else torch.device('cpu')

    if args.steps == 0:
        args.steps = 20 if tokens <= 1024 else (10 if tokens <= 4096 else 5)

    result = dict.fromkeys(RESULT_KEYS)
    result.update(format=args.format, model=args.model,
                  strategy=(f'metp{world}' if args.strategy == 'metp' else args.strategy),
                  batch=args.batch, steps=args.steps, warmup=args.warmup,
                  tokens=tokens, S=S, image_size=args.N // 2, rank0=rank == 0,
                  no_grpb=args.no_grpb)

    from SChroDiT.model.Diffuser.SChroDiTDiffuser import SChroDiTDiffuser
    torch.manual_seed(0)
    model = build_model(args, S)
    try:
        if model is None:
            diffuser = SChroDiTDiffuser(
                dim=64, dim_mults=(1, 2, 4, 8), channels=2,
                embedding_dimensions=(1, S, 256), image_size=args.N // 2,
                timesteps=1000, cond_drop_prob=0.5)
        else:
            diffuser = SChroDiTDiffuser(
                model=model, image_size=args.N // 2, timesteps=1000)
            if args.strategy == 'sp2':
                from SChroDiT.model.Diffuser.sequence_parallel import init_sp
                assert world == 2, 'sp2 needs exactly 2 ranks'
                init_sp(group=dist.group.WORLD)
        # the whole diffuser (incl. its alphas/betas buffers) must live on the
        # device -- the Trainer relies on Accelerate for this; p_losses's
        # extract() would otherwise mix cpu buffers with cuda tensors
        diffuser.to(device)
        params_M = sum(q.numel() for q in diffuser.parameters()) / 1e6
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        result.update(status='OOM(build)', params_M=None)
        finish(result, args, distributed, dist)
        return
    result.update(params_M=round(params_M, 2))

    raw_model = diffuser.model  # construction used raw attributes
    if distributed:
        from torch.nn.parallel import DistributedDataParallel as DDP
        ddp = DDP(raw_model, find_unused_parameters=True,
                  device_ids=[torch.cuda.current_device()] if device.type == 'cuda' else None)
        diffuser.model = ddp
    opt = torch.optim.AdamW(diffuser.parameters(), lr=args.lr)

    # per-step data: metp2 shares one logical batch across ranks (same seed);
    # dp2/sp2 use rank-specific batches (data-parallel semantics)
    def draw(step):
        seed = 1000 + step + (0 if args.strategy in ('metp2', 'metp') else 10000 * rank)
        torch.manual_seed(seed)
        x = torch.randn(args.batch, 2, args.N // 2, args.N // 2, device=device)
        emb = torch.randn(args.batch, S, 256, device=device)
        t = torch.randint(0, 1000, (args.batch,), device=device)
        nz = torch.randn_like(x)
        torch.manual_seed(500000 + step)  # cond-drop mask: identical per rank
        return x, emb, t, nz

    try:
        for i in range(args.warmup):
            x, emb, t, nz = draw(i)
            loss = diffuser.p_losses(x, emb, t, noise=nz)
            loss.backward()
            opt.step()
            opt.zero_grad(set_to_none=True)

        if device.type == 'cuda':
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        for i in range(args.steps):
            x, emb, t, nz = draw(args.warmup + i)
            loss = diffuser.p_losses(x, emb, t, noise=nz)
            loss.backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
        if device.type == 'cuda':
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0

        logical_batch = args.batch if args.strategy in ('metp2', 'metp') \
            else args.batch * world
        result.update(status='OK',
                      samples_per_s=round(logical_batch * args.steps / dt, 2),
                      step_time_ms=round(dt / args.steps * 1e3, 2),
                      loss_last=round(loss.item(), 6))
        if device.type == 'cuda':
            mem = torch.cuda.max_memory_allocated() / 1e9
            if distributed:
                m = torch.tensor([mem], device=device)
                dist.all_reduce(m, op=dist.ReduceOp.MAX)
                mem = m.item()
            result.update(peak_mem_GB=round(mem, 3))
        else:
            result.update(peak_mem_GB=None)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        result.update(status='OOM(train)')
    finally:
        finish(result, args, distributed, dist)


def finish(result, args, distributed, dist):
    if distributed and dist.is_initialized():
        dist.barrier()
    if result.get('rank0', True):
        os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
        with open(args.out, 'a') as f:
            f.write(json.dumps(result) + '\n')
        print('[bench] ' + json.dumps(result))
    if distributed and dist.is_initialized():
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
