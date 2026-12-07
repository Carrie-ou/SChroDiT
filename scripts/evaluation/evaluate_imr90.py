#!/usr/bin/env python
"""Evaluate SChroDiT models on IMR-90 (no Dip-C ground truth).

Only 2 metrics available:
  1. md_lp: median distance vs Hi-C log-probability PCC
  2. lp_lp: model Hi-C contact prob vs experimental Hi-C PCC

Regions are determined from U-Net pregenerated conformations.
U-Net baseline uses pregenerated coords; DiT models sample from IMR-90 embeddings.

Usage:
  # U-Net baseline (pregenerated)
  python scripts/evaluation/evaluate_imr90.py --use_pregenerated --n_regions 50

  # Single DiT model
  python scripts/evaluation/evaluate_imr90.py --model results/dit_base/model-120.pt --n_regions 50
"""
import sys
import os
import glob
import pickle
import tarfile
import io
import argparse
import time
from pathlib import Path
from collections import defaultdict

import torch
import numpy as np
from tqdm.auto import tqdm

from SChroDiT import Conformations
from SChroDiT.model.Diffuser.SChroDiTDiffuser import SChroDiTDiffuser

try:
    from SChroDiT.data_utils import HiCDataset
    HAS_HIC = True
except ImportError:
    HAS_HIC = False

R_C = 1.5
SIGMA = 3.72
DECAY_RATE = 3.45
RESOLUTION = 20_000
SEGMENT_LENGTH = 64
CGEN_DIR = Path('schrodit_data/conformations/ChromoGen/genome_wide/IMR90')


# ============================================================
# Data loading
# ============================================================

def preload_embeddings(embedding_dir, regions):
    cache = {}
    by_chrom = defaultdict(list)
    for chrom, idx in regions:
        by_chrom[chrom].append(idx)

    for chrom, indices in by_chrom.items():
        tar_path = f'{embedding_dir}/chrom_{chrom}.tar.gz'
        if not os.path.exists(tar_path):
            continue
        print(f'  Pre-loading chrom_{chrom} ({len(indices)} regions)...', end='', flush=True)
        t0 = time.time()
        idx_set = set(indices)
        with tarfile.open(tar_path, 'r:gz') as tar:
            for member in tar.getmembers():
                f = tar.extractfile(member)
                if f is None:
                    continue
                df = pickle.load(io.BytesIO(f.read()))
                for gi in list(idx_set):
                    mask = df.index.get_level_values('Genomic_Index') == gi
                    if mask.any():
                        emb = df[mask].iloc[0]['Data']
                        if not isinstance(emb, torch.Tensor):
                            emb = torch.tensor(emb)
                        if emb.dim() == 2:
                            emb = emb.unsqueeze(0)
                        cache[(str(chrom), gi)] = emb
                        idx_set.discard(gi)
                if not idx_set:
                    break
        print(f' {time.time()-t0:.1f}s', flush=True)
    return cache


def load_pregenerated_coords(chrom, genomic_index):
    start_k = genomic_index // 1000
    files = [
        CGEN_DIR / f'chrom_{chrom}/start_idx_{start_k}_cond_scale_1.0_rescaled_phi_0.0.pt',
        CGEN_DIR / f'chrom_{chrom}/start_idx_{start_k}_cond_scale_5.0_rescaled_phi_8.0.pt',
    ]
    all_coords = None
    for fp in files:
        if not fp.exists():
            continue
        coords = Conformations(fp, drop_invalid_conformations=True)
        if all_coords is None:
            all_coords = coords
        else:
            all_coords = all_coords.cat(coords)
    return all_coords


def sample_distance_maps(model_path, embedding, n_samples, cond_scales, device='cuda', sampling_timesteps=None):
    diffuser = SChroDiTDiffuser.from_file(model_path)
    # DDIM short-sampling (None = full DDPM-1000). SChroDiTDiffuser subclasses
    # GaussianDiffusion, so sampling_timesteps/is_ddim_sampling are instance attrs set
    # at construction; from_file rebuilds with the default (1000). Patch post-load.
    if sampling_timesteps is not None:
        diffuser.sampling_timesteps = sampling_timesteps
        diffuser.is_ddim_sampling = sampling_timesteps < diffuser.num_timesteps
    if torch.cuda.is_available():
        diffuser = diffuser.to(device)
    device = next(diffuser.parameters()).device

    all_dists = []
    batch_size = 4
    n_per_scale = n_samples // len(cond_scales)

    for scale, phi in cond_scales:
        emb = embedding.to(device)
        for i in range(0, n_per_scale, batch_size):
            bs = min(batch_size, n_per_scale - i)
            emb_batch = emb.unsqueeze(0).expand(bs, -1, -1, -1)
            with torch.no_grad():
                dists = diffuser.sample(emb_batch, cond_scale=scale, rescaled_phi=phi, coordinates=False)
            if hasattr(dists, 'values'):
                all_dists.append(dists.values.cpu())
            elif isinstance(dists, torch.Tensor):
                all_dists.append(dists.cpu())

    return torch.cat(all_dists, dim=0)


def get_available_regions(max_regions=None):
    import random
    if not CGEN_DIR.exists():
        raise FileNotFoundError(f'IMR-90 pregenerated data not found at {CGEN_DIR}')

    candidates = []
    for f in CGEN_DIR.rglob('start_idx_*_cond_scale_1.0_rescaled_phi_0.0.pt'):
        chrom = f.parent.name.split('_')[-1]
        if chrom == 'X':
            continue
        start_idx = int(f.name.split('_')[2]) * 1000
        candidates.append((chrom, start_idx))

    random.seed(42)
    random.shuffle(candidates)

    if max_regions:
        candidates = candidates[:max_regions]
    return candidates


# ============================================================
# Metric computation
# ============================================================

def compute_pcc(x, y):
    # Robustify: collapse any leading singleton dims -> 2D [n,n]. model_dists.median
    # returns a [1,n,n] Distances (singleton batch dim) while exp Hi-C is [n,n]; the
    # old 3D-and-3D-only squeeze branch triu-indexed a [1,n,n] with i,j in [0,n) ->
    # "index k out of bounds for dimension 0 with size 1".
    while x.dim() > 2:
        x = x.squeeze(0)
    while y.dim() > 2:
        y = y.squeeze(0)
    n = x.shape[-1]
    # device-safe: build indices on x.device so a GPU contact map does not hit a
    # CPU/GPU mismatch that the caller's try/except would silently swallow into NaN
    # (eval-hic-device-silent-swallow). x is the post-squeeze tensor; exp is moved to
    # model device before all PCC calls, so x.device == y.device here.
    i, j = torch.triu_indices(n, n, 1, device=x.device)
    a = x[i, j].float()
    b = y[i, j].float()
    valid = a.isfinite() & b.isfinite()
    if valid.sum() < 10:
        return float('nan')
    data = torch.stack([a[valid], b[valid]], dim=0)
    return torch.corrcoef(data)[0, 1].item()


def compute_md_lp(model_median_dists, exp_hic):
    """Median distance vs Hi-C log-probability PCC."""
    return compute_pcc(model_median_dists, exp_hic.log())


def compute_lp_lp(model_hic, exp_hic):
    """Model Hi-C vs experimental Hi-C PCC."""
    return compute_pcc(model_hic, exp_hic)


def _pcc_1d(a, b):
    """Pearson correlation of two equal-length 1-D tensors.

    Mirrors eval_0531.compute_pcc semantics (the stratified-by-separation routine feeds
    it 1-D vectors). Kept separate from this file's matrix/triu ``compute_pcc``, which
    would mis-index a 1-D input as an n*n matrix.
    """
    vx = a - a.mean()
    vy = b - b.mean()
    return float((vx * vy).sum() / (vx.norm() * vy.norm() + 1e-10))


def compute_contact_pcc_by_separation(model_hic, exp_hic,
                                      bins=((1, 3), (4, 7), (8, 15), (16, 31), (32, 63))):
    """Distance-stratified contact PCC (Akita/Orca-style): Pearson(model, exp) within each
    genomic-separation band |i-j|. Cross-cell-type counterpart of the GM12878 §17 diagnostic.

    At 20 kb/bead (RESOLUTION) the default log-spaced bands span intra-TAD to inter-TAD:
      1-3 (20-60 kb), 4-7 (80-140 kb), 8-15 (160-300 kb), 16-31 (320-620 kb), 32-63 (640-1260 kb).
    Reveals which band carries the global contact PCC and exposes any long-range/boundary
    weakness the global scalar averages away -- tests whether the DiT sep>=4 collapse seen
    in GM12878 (docs §17) generalises to IMR-90 (closes open hypothesis #6, cross-cell-type
    scale robustness).
    Returns ``{contact_pcc_sep_<lo>_<hi>: float}``.

    Device-safe: ``triu_indices`` is built on ``exp_hic.device`` so a GPU contact map does
    not trigger a CPU/GPU mismatch that the caller's try/except would silently swallow into
    NaN (see project memory eval-hic-device-silent-swallow).
    """
    n = exp_hic.shape[-1]
    i, j = torch.triu_indices(n, n, 1, device=exp_hic.device)
    a = model_hic[i, j].float()
    b = exp_hic[i, j].float()
    sep = (j - i).long()
    valid = a.isfinite() & b.isfinite()
    results = {}
    for lo, hi in bins:
        mask = valid & (sep >= lo) & (sep <= hi)
        key = f'contact_pcc_sep_{lo}_{hi}'
        if mask.sum().item() < 10:
            results[key] = float('nan')
        else:
            results[key] = _pcc_1d(a[mask], b[mask])
    return results


def compute_insulation_score_pcc(model_IS, gt_IS, ws=7):
    """Pearson corr between two insulation-score 1-vectors (HiCMap.compute_insulation output).

    Matches eval_0531.py:199-213 (paper-canonical InsPCC): strip the NaN window edges
    [ws:-ws], correlate the central insulation profiles with a finite-mask. Self-contained
    vector PCC (this file's compute_pcc is the matrix/triu variant, unsuitable for a 1-D IS
    vector). This is the cross-cell-type InsPCC used to test whether the DiT InsPCC~=0
    architecture bottleneck (GM12878, docs §15) generalises to IMR-90.
    """
    m = model_IS.squeeze().float()
    g = gt_IS.squeeze().float()
    m = m[ws:-ws]
    g = g[ws:-ws]
    valid = m.isfinite() & g.isfinite()
    if valid.sum() < 5:
        return float('nan')
    mv, gv = m[valid], g[valid]
    mv = mv - mv.mean()
    gv = gv - gv.mean()
    return float((mv * gv).sum() / (mv.norm() * gv.norm() + 1e-10))


# ============================================================
# Per-region evaluation
# ============================================================

def evaluate_region(
    chrom, genomic_index,
    model_path=None, cond_scales=None,
    pregenerated=False, hic_dataset=None, device='cuda', n_samples=200,
    emb_cache=None, sampling_timesteps=None,
):
    # Get model conformations
    if pregenerated:
        model_coords = load_pregenerated_coords(chrom, genomic_index)
        if model_coords is None:
            return None
        model_dists = model_coords.distances
        n_model = len(model_coords)
    else:
        if model_path is None or emb_cache is None:
            return None
        emb = emb_cache.get((str(chrom), genomic_index))
        if emb is None:
            return None
        model_dists_raw = sample_distance_maps(
            model_path, emb, n_samples,
            cond_scales or [(1.0, 0.0), (5.0, 8.0)],
            device=device,
            sampling_timesteps=sampling_timesteps,
        )
        model_dist_obj = Conformations(model_dists_raw.float())
        model_dists = model_dist_obj.distances
        n_model = len(model_dists_raw)

    model_median = model_dists.median
    metrics = {'n_model': n_model}

    # Hi-C metrics
    metrics['md_lp'] = float('nan')
    metrics['lp_lp'] = float('nan')
    metrics['insulation_pcc'] = float('nan')   # paper canonical (model IS vs exp Hi-C IS)
    # Distance-stratified contact PCC bands (default NaN; filled when Hi-C is available)
    for _lo, _hi in ((1, 3), (4, 7), (8, 15), (16, 31), (32, 63)):
        metrics[f'contact_pcc_sep_{_lo}_{_hi}'] = float('nan')

    if hic_dataset is not None:
        try:
            model_hic = model_dists.compute_hic(R_C, SIGMA, DECAY_RATE)
            stop = genomic_index + SEGMENT_LENGTH * RESOLUTION
            exp_hic = hic_dataset.fetch(str(chrom), genomic_index, stop, balance=True)

            dev = model_hic.values.device
            exp_vals = exp_hic.values.to(dev)          # [64,64] contact-prob tensor (Tensor, not Conformations)
            model_median_vals = Conformations(model_median.values.to(dev))

            # FIX (was all-NaN): exp_vals is already a Tensor (exp_hic.values.to(dev));
            # the prior code passed exp_vals.values, where Tensor.values is a *method*
            # reference -> "'builtin_function_or_method' has no attribute 'log'" inside
            # compute_md_lp -> caught -> NaN. Pass exp_vals directly.
            metrics['md_lp'] = compute_md_lp(model_median_vals.values, exp_vals)
            metrics['lp_lp'] = compute_lp_lp(model_hic.values, exp_vals)

            # Insulation PCC (paper canonical; matches eval_0531.py:467-482). IMR-90 has
            # no Dip-C, so only the exp-Hi-C reference is available (no insulation_pcc_dipc).
            model_IS = model_hic.compute_insulation(window_size=7)
            exp_IS = exp_hic.compute_insulation(window_size=7)
            metrics['insulation_pcc'] = compute_insulation_score_pcc(model_IS, exp_IS)

            # Distance-stratified contact PCC (Akita/Orca-style): global lp_lp decomposed
            # by genomic-separation band. Cross-cell-type version of the §17 GM12878
            # diagnostic -- tests whether DiT's sep>=4 collapse generalises to IMR-90.
            metrics.update(compute_contact_pcc_by_separation(
                model_hic.values.to(dev), exp_hic.values.to(dev)))
        except Exception as e:
            print(f'    Hi-C error: {e}', file=sys.stderr)

    return metrics


# ============================================================
# Main
# ============================================================

def run_eval(model_path, model_name, args, hic_dataset, regions, emb_cache=None):
    cond_scales = []
    for pair in args.cond_scales.split(';'):
        scale, phi = pair.split(',')
        cond_scales.append((float(scale), float(phi)))

    pregenerated = (model_path is None)

    all_metrics = defaultdict(list)
    all_metrics['regions'] = []
    t_start = time.time()

    for chrom, genomic_index in tqdm(regions, desc=f'  {model_name}'):
        result = evaluate_region(
            chrom, genomic_index,
            model_path=model_path,
            cond_scales=None if pregenerated else cond_scales,
            pregenerated=pregenerated,
            hic_dataset=hic_dataset,
            device=args.device,
            n_samples=args.n_samples,
            emb_cache=emb_cache,
            sampling_timesteps=args.sampling_timesteps,
        )
        if result is None:
            continue

        for k, v in result.items():
            all_metrics[k].append(v)
        all_metrics['regions'].append((str(chrom), int(genomic_index)))

    for k in list(all_metrics.keys()):
        if k == 'regions':
            continue
        if all_metrics[k] and isinstance(all_metrics[k][0], (int, float)):
            all_metrics[k] = torch.tensor(all_metrics[k])

    elapsed = time.time() - t_start
    print(f'  {model_name}: {len(all_metrics["regions"])} regions evaluated in {elapsed/60:.1f}min', flush=True)

    return dict(all_metrics)


def print_summary(name, results):
    print(f'\n  {name}:')
    md_lp = results.get('md_lp', torch.tensor([]))
    if len(md_lp) > 0 and md_lp.isfinite().sum() > 0:
        fm = md_lp.isfinite()
        print(f'    md_lp (dist vs Hi-C log-prob): mean={md_lp[fm].mean():.4f}  median={md_lp[fm].median():.4f}')

    lp_lp = results.get('lp_lp', torch.tensor([]))
    if len(lp_lp) > 0 and lp_lp.isfinite().sum() > 0:
        fm = lp_lp.isfinite()
        print(f'    lp_lp (Hi-C contact PCC):      mean={lp_lp[fm].mean():.4f}  median={lp_lp[fm].median():.4f}')

    ins = results.get('insulation_pcc', torch.tensor([]))
    if len(ins) > 0 and ins.isfinite().sum() > 0:
        fm = ins.isfinite()
        sem = ins[fm].std(unbiased=True).item() / max(fm.sum().item(), 1) ** 0.5
        print(f'    insulation_pcc (paper-canonical): mean={ins[fm].mean():.4f}  median={ins[fm].median():.4f}  SEM={sem:.4f}')

    # Distance-stratified contact PCC (per-band mean); RESOLUTION is bp/bead -> //1000 to kb
    for lo, hi in ((1, 3), (4, 7), (8, 15), (16, 31), (32, 63)):
        v = results.get(f'contact_pcc_sep_{lo}_{hi}', torch.tensor([]))
        if len(v) > 0 and v.isfinite().sum() > 0:
            fm = v.isfinite()
            kb = f'{lo * RESOLUTION // 1000}-{hi * RESOLUTION // 1000}'
            print(f'    contact_pcc sep {lo:>2}-{hi:<2} ({kb:>5} kb): '
                  f'mean={v[fm].mean():.4f}  n={fm.sum().item()}')


def main():
    parser = argparse.ArgumentParser(description='Evaluate on IMR-90 (no Dip-C)')
    parser.add_argument('--model', type=str, default=None)
    parser.add_argument('--models', nargs='+', default=None)
    parser.add_argument('--model_name', type=str, default=None)
    parser.add_argument('--model_names', nargs='+', default=None)
    parser.add_argument('--use_pregenerated', action='store_true')
    # Data
    parser.add_argument('--embedding_dir', type=str, default='schrodit_data/embeddings/IMR90/')
    parser.add_argument('--mcool', type=str, default='schrodit_data/hic/IMR90/IMR90_hg19.mcool')
    # Eval
    parser.add_argument('--n_regions', type=int, default=50)
    parser.add_argument('--n_samples', type=int, default=200)
    parser.add_argument('--cond_scales', type=str, default='1.0,0.0;5.0,8.0')
    parser.add_argument('--sampling_timesteps', type=int, default=None,
                        help='DDIM sampling steps (None = full DDPM-1000, strict A/B vs U-Net)')
    parser.add_argument('--device', type=str, default='cuda')
    # Output
    parser.add_argument('--output_dir', type=str, default='schrodit_results/')
    parser.add_argument('--region_start', type=int, default=0,
                        help='Region slice start for GPU sharding (default 0 = all)')
    parser.add_argument('--region_end', type=int, default=-1,
                        help='Region slice end for GPU sharding (-1 = to the end)')
    args = parser.parse_args()

    models = []
    if args.use_pregenerated:
        # honor --model_name so sharded runs don't overwrite results_unet_imr90.pt
        models.append((None, args.model_name or 'unet_imr90'))
    elif args.models:
        names = args.model_names or [Path(m).parent.name + '_' + Path(m).stem for m in args.models]
        models = list(zip(args.models, names))
    elif args.model:
        name = args.model_name or Path(args.model).parent.name + '_' + Path(args.model).stem
        models = [(args.model, name)]
    else:
        parser.error('Specify --model, --models, or --use_pregenerated')

    print('=' * 70)
    print(f'SChroDiT IMR-90 Evaluation (no Dip-C ground truth)')
    print(f'  Models: {[n for _, n in models]}')
    print(f'  Samples/region: {args.n_samples}')
    print(f'  Max regions: {args.n_regions}')
    print(f'  Metrics: md_lp, lp_lp, insulation_pcc (paper-canonical)')
    print('=' * 70)
    sys.stdout.flush()

    # Hi-C
    hic_dataset = None
    if args.mcool and HAS_HIC:
        try:
            hic_dataset = HiCDataset(args.mcool, RESOLUTION)
            print(f'\nHi-C loaded at {RESOLUTION}bp resolution', flush=True)
        except Exception as e:
            print(f'\nWarning: Could not load Hi-C: {e}', flush=True)

    # Regions
    print('Finding regions from pregenerated IMR-90 data...', flush=True)
    regions = get_available_regions(max_regions=args.n_regions)
    if args.region_end == -1:
        regions = regions[args.region_start:]
    else:
        regions = regions[args.region_start:args.region_end]
    print(f'  Shard [{args.region_start}:{args.region_end}] -> {len(regions)} regions', flush=True)
    print(f'  Found {len(regions)} regions', flush=True)
    for chrom, idx in regions[:5]:
        print(f'    chr{chrom}:{idx}')
    if len(regions) > 5:
        print(f'    ... and {len(regions) - 5} more')

    # Pre-load embeddings
    emb_cache = {}
    need_sampling = any(p is not None for p, _ in models)
    if need_sampling:
        print('Pre-loading IMR-90 embeddings...', flush=True)
        emb_cache = preload_embeddings(args.embedding_dir, regions)
        print(f'  Cached {len(emb_cache)} embeddings', flush=True)

    # Evaluate
    all_results = {}
    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)

    for model_path, model_name in models:
        print(f'\n--- Evaluating: {model_name} ---', flush=True)
        results = run_eval(model_path, model_name, args, hic_dataset, regions, emb_cache)
        all_results[model_name] = results
        print_summary(model_name, results)

        save_data = {
            'results': results,
            'config': {
                'model': model_path or 'pregenerated_chromogen_imr90',
                'model_name': model_name,
                'cell_type': 'IMR-90',
                'n_samples': args.n_samples,
                'resolution': RESOLUTION,
                'segment_length': SEGMENT_LENGTH,
            }
        }
        torch.save(save_data, output_dir / f'results_{model_name}.pt')

    # Summary
    print('\n' + '=' * 70)
    print('IMR-90 COMPARISON TABLE')
    print('=' * 70)

    for metric, label in [('md_lp', 'Dist vs Hi-C log-prob (median)'),
                           ('lp_lp', 'Hi-C contact PCC (mean)'),
                           ('insulation_pcc', 'Insulation PCC (mean, paper-canonical)')]:
        line = f'{label}: '
        for name, results in all_results.items():
            vals = results.get(metric, torch.tensor([]))
            fm = vals.isfinite()
            if fm.sum() > 0:
                stat = vals[fm].median() if metric == 'md_lp' else vals[fm].mean()
                line += f'  {name}={stat:.4f}'
        print(line)

    print(f'\nResults saved to {output_dir}/', flush=True)


if __name__ == '__main__':
    main()
