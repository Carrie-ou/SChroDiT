#!/usr/bin/env python
"""Fast evaluation with xDiT-style acceleration for SChroDiT.

Key optimizations over evaluate_unified_v3.py:
  1. Model loaded ONCE (not per-region) via FastEvaluator
  2. CFG Batch Parallelism (cond + uncond in one forward, ~2x speedup)
  3. Multi-GPU region-level parallelism (split regions across GPUs)
  4. Configurable batch size for max GPU utilization

Usage:
  # Single GPU, fast evaluation
  python scripts/evaluation/evaluate_fast.py \\
      --model results/dit_base/model-120.pt \\
      --model_name dit_base --n_samples 200 --n_regions 50

  # Multi-GPU (4 GPUs, region-parallel)
  torchrun --nproc_per_node=4 scripts/evaluation/evaluate_fast.py \\
      --model results/dit_base/model-120.pt \\
      --model_name dit_base --n_samples 200 --n_regions 200

  # With step caching
  python scripts/evaluation/evaluate_fast.py \\
      --model results/dit_base/model-120.pt \\
      --use_step_cache --cache_threshold 0.1
"""
import sys
import os
import argparse
import time
import pickle
import tarfile
import io
from pathlib import Path
from collections import defaultdict

import torch
import numpy as np
from tqdm.auto import tqdm

# Relative imports (works from project root or via pip install)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
os.chdir(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from SChroDiT import Conformations
from SChroDiT.model.Diffuser.training_utils import ConfigDataset
from SChroDiT.model.Diffuser.inference_utils import FastEvaluator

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
MIN_DIPC = 80
CGEN_DIR = Path('schrodit_data/conformations/ChromoGen/genome_wide/GM12878')


def load_config_dataset(dipc_path, chroms=None):
    return ConfigDataset(
        str(dipc_path), segment_length=SEGMENT_LENGTH, remove_diagonal=False,
        batch_size=0, normalize_distances=False, geos=None, organisms=None,
        cell_types=None, cell_numbers=None, chroms=chroms, replicates=None,
        shuffle=False, allow_overlap=True, two_channels=False, try_GPU=False,
        mean_dist_fp=None, mean_sq_dist_fp=None,
    )


def preload_embeddings(embedding_dir, regions):
    cache = {}
    extracted_dir = Path(embedding_dir) / 'extracted'

    if extracted_dir.exists():
        t0 = time.time()
        for chrom, idx, _ in regions:
            fp = extracted_dir / str(chrom) / f'{idx}.pt'
            if fp.exists():
                cache[(str(chrom), idx)] = torch.load(fp, map_location='cpu', weights_only=True)
        print(f'  Loaded {len(cache)} embeddings from extracted files in {time.time()-t0:.1f}s', flush=True)
        return cache

    by_chrom = defaultdict(list)
    for chrom, idx, _ in regions:
        by_chrom[chrom].append(idx)

    for chrom, indices in by_chrom.items():
        tar_path = f'{embedding_dir}/chrom_{chrom}.tar.gz'
        if not os.path.exists(tar_path):
            continue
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
    return cache


def get_available_regions(config_ds, max_regions=None, include_chrX=False, allowed_chroms=None):
    import random
    if not CGEN_DIR.exists():
        raise FileNotFoundError(f'ChromoGen genome-wide data not found at {CGEN_DIR}')
    candidates = []
    for f in CGEN_DIR.rglob('start_idx_*_cond_scale_1.0_rescaled_phi_0.0.pt'):
        chrom = f.parent.name.split('_')[-1]
        if allowed_chroms is not None:
            if chrom not in allowed_chroms:
                continue
        elif chrom == 'X' and not include_chrX:
            continue
        start_idx = int(f.name.split('_')[2]) * 1000
        candidates.append((chrom, start_idx))
    random.seed(42)
    random.shuffle(candidates)
    regions = []
    for chrom, start_idx in candidates:
        if max_regions and len(regions) >= max_regions:
            break
        result = config_ds.fetch_specific_coords(str(chrom), start_idx)
        if result is not None and result[1] is not None:
            n_dipc = result[1].shape[0]
            if n_dipc >= MIN_DIPC:
                regions.append((chrom, start_idx, n_dipc))
    return regions


# ============================================================
# Metrics (same as evaluate_unified_v3)
# ============================================================

def compute_pcc(a, b):
    vx = a - a.mean()
    vy = b - b.mean()
    return (vx * vy).sum() / (vx.norm() * vy.norm() + 1e-10)


def compute_distance_pcc(model_median, dipc_median):
    n = model_median.num_beads
    i, j = torch.triu_indices(n, n, 1, device=model_median.values.device)
    a = model_median.values[0, i, j].float()
    b = dipc_median.values[0, i, j].float()
    return compute_pcc(a, b).item()


def compute_contact_pcc(model_hic, exp_hic):
    n = exp_hic.shape[-1]
    i, j = torch.triu_indices(n, n, 1, device=exp_hic.device)
    a = model_hic[i, j].float()
    b = exp_hic[i, j].float()
    valid = a.isfinite() & b.isfinite()
    if valid.sum() < 10:
        return float('nan')
    return compute_pcc(a[valid], b[valid]).item()


def distance_to_contact(distance, r_c=R_C, sigma=SIGMA, decay=DECAY_RATE):
    # NOTE: the decay branch MUST be divided by 2 to be continuous with the tanh
    # branch at r_c (both -> 0.5 at d=r_c). This matches compute_hic in
    # _ConformationsABC.py and the original ChromoGen paper. The earlier version
    # omitted /2 here, producing a spurious +0.5 jump at r_c=1.5 that corrupted
    # insulation scores. Prefer compute_hic() directly where possible.
    return torch.where(
        distance < r_c,
        0.5 * (1 + torch.tanh(sigma * (r_c - distance))),
        0.5 * (r_c / distance) ** decay,
    )


def compute_insulation_pcc(model_contact, gt_contact, window=7):
    n = model_contact.shape[-1]
    if n <= 2 * window:
        return float('nan')
    model_ins, gt_ins = [], []
    for k in range(window, n - window):
        model_ins.append(model_contact[k-window:k, k+1:k+1+window].sum().log2())
        gt_ins.append(gt_contact[k-window:k, k+1:k+1+window].sum().log2())
    model_ins = torch.tensor(model_ins).float()
    gt_ins = torch.tensor(gt_ins).float()
    valid = model_ins.isfinite() & gt_ins.isfinite()
    if valid.sum() < 5:
        return float('nan')
    return compute_pcc(model_ins[valid], gt_ins[valid]).item()


def compute_insulation_score_pcc(model_IS, gt_IS, ws=7):
    """Pearson corr between two insulation-score vectors (HiCMap.compute_insulation output).

    Matches the original ChromoGen paper: strip the NaN window edges, correlate the
    central insulation profiles. (compute_insulation returns NaN at the first/last ws positions.)
    """
    m = model_IS[ws:-ws].float()
    g = gt_IS[ws:-ws].float()
    valid = m.isfinite() & g.isfinite()
    if valid.sum() < 5:
        return float('nan')
    return compute_pcc(m[valid], g[valid]).item()


def compute_rg(coords):
    if coords.dim() == 1:
        return None
    if coords.dim() == 2:
        center = coords.mean(0)
        return ((coords - center) ** 2).sum(1).mean().sqrt().item()
    center = coords.mean(-2, keepdim=True)
    return ((coords - center) ** 2).sum(-1).mean(-1).sqrt().mean().item()


def compute_rg_ks(model_coords_list, gt_coords_list):
    model_rgs = [rg for c in model_coords_list if (rg := compute_rg(c)) is not None and not torch.isnan(torch.tensor(rg))]
    gt_rgs = [rg for c in gt_coords_list if (rg := compute_rg(c)) is not None and not torch.isnan(torch.tensor(rg))]
    if len(model_rgs) < 10 or len(gt_rgs) < 10:
        return float('nan')
    from scipy.stats import ks_2samp
    stat, _ = ks_2samp(model_rgs, gt_rgs)
    return stat


def compute_kl_by_separation(model_dists, gt_dists, seps=(1, 2, 5, 10, 20, 30)):
    """KL(model || Dip-C) at each genomic separation, Rice rule binning."""
    results = {}
    for sep in seps:
        gt_vals, gen_vals = [], []
        for d in gt_dists:
            v = torch.diagonal(d, offset=sep)
            if v.numel() > 0:
                gt_vals.append(v)
        for d in model_dists:
            v = torch.diagonal(d, offset=sep)
            if v.numel() > 0:
                gen_vals.append(v)
        if not gt_vals or not gen_vals:
            continue
        gt_all = torch.cat(gt_vals).float()
        gen_all = torch.cat(gen_vals).float()
        n = min(gt_all.numel(), gen_all.numel())
        n_bins = max(int(2 * n ** (1 / 3)), 10)
        vmax = gt_all.max()
        delta = vmax / n_bins
        bins = torch.arange(0, vmax + delta / 2, delta, dtype=gt_all.dtype)
        exp_probs = torch.histogram(gen_all, bins).hist
        ref_probs = torch.histogram(gt_all, bins).hist
        exp_probs = exp_probs / exp_probs.sum()
        ref_probs = ref_probs / ref_probs.sum()
        idx = torch.where((exp_probs != 0) & (ref_probs != 0))[0]
        if len(idx) == 0:
            continue
        exp_probs, ref_probs = exp_probs[idx], ref_probs[idx]
        kl = (exp_probs * (exp_probs.log() - ref_probs.log())).sum()
        results[f'kl_sep_{sep}'] = kl.item()
    return results


def compute_contact_pcc_by_separation(model_hic, exp_hic,
                                      bins=((1, 3), (4, 7), (8, 15), (16, 31), (32, 63))):
    """Distance-stratified contact PCC: Pearson(model, exp) within each genomic-separation band.

    Decomposes the global ``compute_contact_pcc`` by |i-j| (genomic separation in beads), in the
    spirit of distance-stratified correlation used by Akita / Orca / HiCRep SCC. At 20 kb
    resolution (RESOLUTION=20000 bp/bead) the default log-spaced bands span intra-TAD to inter-TAD:
        1-3 (20-60 kb), 4-7 (80-140 kb), 8-15 (160-300 kb), 16-31 (320-620 kb), 32-63 (640-1260 kb).
    This reveals which separation band carries the global contact PCC and exposes any
    long-range (inter-TAD / boundary) weakness that the global scalar averages away -- the
    diagnostic that explains why DiT matches U-Net on global contact PCC yet fails on
    insulation (TAD-boundary localisation).
    Returns ``{contact_pcc_sep_<lo>_<hi>: float}`` per band.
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
            results[key] = compute_pcc(a[mask], b[mask]).item()
    return results


def compute_rmsd_stats(model_coords, dipc_coords):
    """RMSD between model and Dip-C using Kabsch superposition (nm)."""
    model_centered = model_coords.center_coordinates().float_().cpu_()
    dipc_centered = dipc_coords.center_coordinates().float_().cpu_()
    n_model, n_dipc = len(model_centered), len(dipc_centered)
    if n_model == 0 or n_dipc == 0:
        return {'rmsd_all_median': float('nan'), 'rmsd_min_median': float('nan')}
    rmsds = []
    for i in range(min(n_dipc, 50)):
        ref = dipc_centered[i]
        model_aligned = model_centered.clone().superpose(ref, use_mdtraj=True)
        rmsd_row = model_aligned.rmsd(ref, use_mdtraj=True)
        rmsds.append(rmsd_row)
    rmsds = torch.stack(rmsds, dim=0)
    nan_mask = model_centered.values.isnan().any(-1).any(-1)
    if nan_mask.any():
        rmsds[:, nan_mask] = float('nan')
    rmsds_nm = rmsds * 100
    flat = rmsds_nm.flatten()
    valid = flat.isfinite()
    all_median = flat[valid].median().item() if valid.sum() > 0 else float('nan')
    rmsds_temp = rmsds_nm.clone()
    rmsds_temp[rmsds_temp.isnan()] = float('inf')
    min_vals = rmsds_temp.min(dim=1).values
    valid_min = min_vals.isfinite()
    min_median = min_vals[valid_min].median().item() if valid_min.sum() > 0 else float('nan')
    return {'rmsd_all_median': all_median, 'rmsd_min_median': min_median}


def compute_boundary_stats(model_coords_list, dipc_coords_list):
    """Domain boundary analysis matching ChromoGen Figure 4B."""
    from scipy.spatial.distance import pdist, squareform
    from scipy.ndimage import gaussian_filter

    gb, valley, su, sl = 1.0, 1, 10, 6

    def nan_gaussian_filter(mat, sigma):
        U = np.array(mat, dtype=float)
        nan_mask = np.isnan(U)
        V = U.copy(); V[nan_mask] = 0
        VV = gaussian_filter(V, sigma=sigma)
        W = np.ones_like(U); W[nan_mask] = 0
        WW = gaussian_filter(W, sigma=sigma)
        Z = VV / np.maximum(WW, 1e-10)
        Z[nan_mask] = np.nan
        return Z

    def get_boundaries_one(distance_mat):
        n = distance_mat.shape[0]
        smoothed = nan_gaussian_filter(distance_mat, gb)
        np.fill_diagonal(smoothed, np.nan)
        ratios, centers = [], []
        for i in range(n):
            x_l, y_l, x_r, y_r = [], [], [], []
            for j in range(sl):
                x_l.extend(i + j + np.arange(su).tolist())
                y_l.extend([i + j] * su)
                x_r.extend(i + j + sl + np.arange(su).tolist())
                y_r.extend([i + j + sl] * su)
            x_l, y_l, x_r, y_r = np.array(x_l), np.array(y_l), np.array(x_r), np.array(y_r)
            if (np.all(x_l >= 0) and np.all(x_r >= 0) and np.all(y_l >= 0) and np.all(y_r >= 0) and
                    np.all(x_l < n) and np.all(x_r < n) and np.all(y_l < n) and np.all(y_r < n)):
                val_l, val_r = np.nanmean(smoothed[x_l, y_l]), np.nanmean(smoothed[x_r, y_r])
                if np.isfinite(val_l) and np.isfinite(val_r) and val_r > 0:
                    ratios.append(val_l / val_r)
                    centers.append(i + sl)
        if not ratios:
            return np.array([]), np.array([])
        ratios, centers = np.array(ratios), np.array(centers)
        ratio_ext = np.concatenate([[1], ratios, [1]])
        local_max = np.where(((ratio_ext[1:-1] - ratio_ext[:-2]) > 0) & ((ratio_ext[1:-1] - ratio_ext[2:]) > 0))[0]
        local_max = local_max[ratios[local_max] > 1.0]
        good = []
        for idx in local_max:
            left, right = max(0, idx - valley), min(len(ratios), idx + valley + 1)
            if ratios[idx] == np.nanmax(ratios[left:right]):
                good.append(idx)
        good = np.array(good, dtype=int) if good else np.array([], dtype=int)
        return (centers[good] if len(good) > 0 else np.array([])), (ratios[good] if len(good) > 0 else np.array([]))

    def analyze_group(coords_list):
        all_positions, all_strengths, n_cells = [], [], 0
        for coords in coords_list:
            if coords.dim() == 1:
                continue
            c = coords.float().numpy()
            if c.ndim == 2 and c.shape[1] == 3:
                dist_mat = squareform(pdist(c))
                positions, strengths = get_boundaries_one(dist_mat)
                all_positions.extend(positions.tolist())
                all_strengths.extend(strengths.tolist())
                n_cells += 1
        if n_cells == 0:
            return None, None
        if all_positions:
            positions = np.array(all_positions)
            unique_pos, counts = np.unique(positions, return_counts=True)
            probability = counts / n_cells
        else:
            unique_pos, probability = np.array([]), np.array([])
        strengths = np.array(all_strengths)
        strengths = strengths[np.isfinite(strengths)] if len(strengths) > 0 else np.array([])
        return probability, strengths

    model_prob, model_strengths = analyze_group(model_coords_list)
    dipc_prob, dipc_strengths = analyze_group(dipc_coords_list)
    results = {}
    if (model_prob is not None and dipc_prob is not None and len(model_prob) > 2 and len(dipc_prob) > 2):
        min_len = min(len(model_prob), len(dipc_prob))
        from scipy.stats import pearsonr
        try:
            corr, _ = pearsonr(model_prob[:min_len], dipc_prob[:min_len])
            results['boundary_prob_corr'] = corr
        except Exception:
            results['boundary_prob_corr'] = float('nan')
    else:
        results['boundary_prob_corr'] = float('nan')
    if len(model_strengths) > 0:
        results['boundary_strength_model_mean'] = float(np.mean(model_strengths))
        results['boundary_strength_model_median'] = float(np.median(model_strengths))
    else:
        results['boundary_strength_model_mean'] = float('nan')
        results['boundary_strength_model_median'] = float('nan')
    if len(dipc_strengths) > 0:
        results['boundary_strength_dipc_mean'] = float(np.mean(dipc_strengths))
        results['boundary_strength_dipc_median'] = float(np.median(dipc_strengths))
    else:
        results['boundary_strength_dipc_mean'] = float('nan')
        results['boundary_strength_dipc_median'] = float('nan')
    return results


# ============================================================
# Fast evaluation core
# ============================================================

def evaluate_region_fast(evaluator, chrom, genomic_index, config_ds,
                         embedding, n_samples, cond_scales, hic_dataset=None,
                         sampling_timesteps=None):
    """Evaluate one region using FastEvaluator (model already loaded)."""
    result = config_ds.fetch_specific_coords(str(chrom), genomic_index)
    if result is None or result[1] is None:
        return None
    _, dipc_coords_tensor = result
    if dipc_coords_tensor is None:
        return None

    n_dipc = dipc_coords_tensor.shape[0]
    if n_dipc < MIN_DIPC:
        return None

    # Sample using FastEvaluator (model loaded once, CFG batch parallelism)
    all_dists = []
    n_per_scale = n_samples // len(cond_scales)

    for scale, phi in cond_scales:
        dists = evaluator.sample(
            embedding, n_samples=n_per_scale,
            cond_scale=scale, rescaled_phi=phi,
            batch_size=n_per_scale,
            sampling_timesteps=sampling_timesteps,
        )
        all_dists.append(dists)

    model_dists_raw = torch.cat(all_dists, dim=0)
    model_dist_obj = Conformations(model_dists_raw.float())
    model_dists = model_dist_obj.distances
    n_model = len(model_dists_raw)
    model_coords_all = model_dist_obj.uncorrected_coordinates.values
    model_median = model_dists.median

    dipc_coords = Conformations(dipc_coords_tensor.float())
    dipc_dists = dipc_coords.distances
    dipc_median = dipc_dists.median

    metrics = {'n_dipc': n_dipc, 'n_model': n_model}

    # 1. Distance PCC
    metrics['distance_pcc'] = compute_distance_pcc(model_median, dipc_median) if n_dipc >= MIN_DIPC else float('nan')

    # 2-3. Contact PCC
    metrics['contact_pcc_model'] = float('nan')
    metrics['contact_pcc_dipc'] = float('nan')
    if hic_dataset is not None:
        try:
            model_hic = model_dists.compute_hic(R_C, SIGMA, DECAY_RATE)
            dipc_hic = dipc_dists.compute_hic(R_C, SIGMA, DECAY_RATE)
            stop = genomic_index + dipc_median.num_beads * RESOLUTION
            exp_hic = hic_dataset.fetch(str(chrom), genomic_index, stop, balance=True)
            dev = model_hic.values.device
            metrics['contact_pcc_model'] = compute_contact_pcc(model_hic.values.to(dev), exp_hic.values.to(dev))
            metrics['contact_pcc_dipc'] = compute_contact_pcc(dipc_hic.values.to(dev), exp_hic.values.to(dev))
            # Distance-stratified contact PCC (Akita/Orca-style): global contact_pcc decomposed
            # by genomic-separation band. Reveals which band carries the global signal and
            # exposes any long-range/boundary weakness invisible to the global scalar.
            strat_pcc = compute_contact_pcc_by_separation(model_hic.values.to(dev), exp_hic.values.to(dev))
            metrics.update(strat_pcc)
        except Exception as e:
            print(f'    Hi-C error: {e}', file=sys.stderr)

    # 4. Insulation PCC — paper-faithful: compute_hic (continuous, /2 on both branches)
    #    -> HiCMap.compute_insulation(window=7), then Pearson of insulation profiles.
    #    insulation_pcc     = model insulation vs EXPERIMENTAL Hi-C  (canonical paper metric)
    #    insulation_pcc_dipc = model insulation vs Dip-C             (for comparison)
    metrics['insulation_pcc'] = float('nan')
    metrics['insulation_pcc_dipc'] = float('nan')
    if n_dipc > 0 and n_model > 0:
        try:
            model_hic = model_dists.compute_hic(R_C, SIGMA, DECAY_RATE)
            model_IS = model_hic.compute_insulation(window_size=7)
            # vs experimental Hi-C (paper canonical)
            if hic_dataset is not None:
                stop = genomic_index + dipc_median.num_beads * RESOLUTION
                exp_hic = hic_dataset.fetch(str(chrom), genomic_index, stop, balance=True)
                exp_IS = exp_hic.compute_insulation(window_size=7)
                metrics['insulation_pcc'] = compute_insulation_score_pcc(model_IS, exp_IS)
            # vs Dip-C (comparison; uses the same corrected compute_hic)
            dipc_hic = dipc_dists.compute_hic(R_C, SIGMA, DECAY_RATE)
            dipc_IS = dipc_hic.compute_insulation(window_size=7)
            metrics['insulation_pcc_dipc'] = compute_insulation_score_pcc(model_IS, dipc_IS)
        except Exception as e:
            print(f'    Insulation error: {e}', file=sys.stderr)

    # 5. Rg KS
    model_coord_list = [model_coords_all[i] for i in range(min(n_model, 100))]
    gt_coord_list = [dipc_coords_tensor[i] for i in range(min(n_dipc, 100))]
    try:
        metrics['rg_ks'] = compute_rg_ks(model_coord_list, gt_coord_list)
    except Exception:
        metrics['rg_ks'] = float('nan')

    # 6. KL by separation
    try:
        model_dist_list = [model_dists.values[i] for i in range(min(n_model, 100))]
        gt_dist_list = [dipc_dists.values[i] for i in range(min(n_dipc, 100))]
        kl_results = compute_kl_by_separation(model_dist_list, gt_dist_list)
        metrics.update(kl_results)
    except Exception:
        pass

    # 7. RMSD (Kabsch)
    try:
        model_coord_obj = Conformations(model_coords_all[:100].float())
        dipc_coord_obj = Conformations(dipc_coords_tensor[:min(n_dipc, 100)].float())
        rmsd_results = compute_rmsd_stats(model_coord_obj, dipc_coord_obj)
        metrics.update(rmsd_results)
    except Exception:
        metrics['rmsd_all_median'] = float('nan')
        metrics['rmsd_min_median'] = float('nan')

    # 8. Domain boundary
    try:
        boundary_results = compute_boundary_stats(model_coord_list, gt_coord_list)
        metrics.update(boundary_results)
    except Exception:
        metrics['boundary_prob_corr'] = float('nan')

    return metrics


def main():
    parser = argparse.ArgumentParser(description='Fast evaluation with xDiT acceleration')
    parser.add_argument('--model', type=str, required=True)
    parser.add_argument('--model_name', type=str, default=None)
    parser.add_argument('--dipc_data', type=str, default='schrodit_data/dipc/processed_data.h5')
    parser.add_argument('--embedding_dir', type=str, default='schrodit_data/embeddings/GM12878/')
    parser.add_argument('--mcool', type=str, default='schrodit_data/hic/GM12878/GM12878_hg19_5kb.mcool')
    parser.add_argument('--n_regions', type=int, default=50)
    parser.add_argument('--include_chrX', action='store_true', default=False,
                        help='Include chrX (held-out: models trained chr1-22 only per '
                             'train_0531 --chromosomes default). Tests cross-chromosome '
                             'generalisation; closes data-leakage reviewer concern.')
    parser.add_argument('--chromosomes', nargs='+', default=None,
                        help='Specific chromosome subset to eval (overrides default chr1-22; '
                             'e.g. --chromosomes X for chrX-only held-out, --chromosomes 1 22 '
                             'for held-out pair). Models were trained on chr1-22 only.')
    parser.add_argument('--n_samples', type=int, default=200)
    parser.add_argument('--batch_size', type=int, default=None, help='Sampling batch size per cond_scale')
    parser.add_argument('--cond_scales', type=str, default='1.0,0.0;5.0,8.0')
    parser.add_argument('--sampling_timesteps', type=int, default=None, help='DDIM steps (None=full DDPM 1000)')
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--output_dir', type=str, default='schrodit_results/')
    parser.add_argument('--use_step_cache', action='store_true', default=False)
    parser.add_argument('--cache_threshold', type=float, default=0.1)
    # Multi-GPU region parallelism
    parser.add_argument('--region_start', type=int, default=0)
    parser.add_argument('--region_end', type=int, default=-1)
    parser.add_argument('--resume_eval', action='store_true', default=False,
                        help='Resume from existing partial results file')
    parser.add_argument('--save_every_n', type=int, default=5,
                        help='Save intermediate results every N regions (default: 5)')
    args = parser.parse_args()

    model_name = args.model_name or Path(args.model).parent.name

    # Parse cond_scales
    cond_scales = []
    for pair in args.cond_scales.split(';'):
        scale, phi = pair.split(',')
        cond_scales.append((float(scale), float(phi)))

    # Check multi-GPU via torchrun
    rank, world_size = 0, 1
    if 'RANK' in os.environ:
        torch.distributed.init_process_group('nccl')
        rank = torch.distributed.get_rank()
        world_size = torch.distributed.get_world_size()
        torch.cuda.set_device(rank)
        args.device = f'cuda:{rank}'

    print(f'[Rank {rank}] Fast Evaluation: {model_name}')
    print(f'[Rank {rank}]   CFG batch parallelism: enabled')
    print(f'[Rank {rank}]   Step cache: {args.use_step_cache}')
    print(f'[Rank {rank}]   World size: {world_size}', flush=True)

    # --- Step 1: Rank 0 selects ALL regions on full data (ensures consistency) ---
    if getattr(args, 'chromosomes', None):
        all_chroms = [str(c).replace('chr', '') for c in args.chromosomes]
    else:
        all_chroms = [str(k) for k in range(1, 23)] + (['X'] if args.include_chrX else [])
    all_regions = []
    if rank == 0:
        config_ds_all = load_config_dataset(args.dipc_data, chroms=all_chroms)
        all_regions = get_available_regions(config_ds_all, max_regions=args.n_regions,
                                            include_chrX=args.include_chrX,
                                            allowed_chroms=set(all_chroms))
        # Convert to serialisable list of tuples
        all_regions = [(c, s, n) for c, s, n in all_regions]
        print(f'[Rank 0] Selected {len(all_regions)} regions from full chromosome set', flush=True)

    # Broadcast to all ranks
    if world_size > 1:
        import torch.distributed as dist
        _dev = f'cuda:{rank}'
        # Broadcast length first
        if rank == 0:
            length_tensor = torch.tensor([len(all_regions)], dtype=torch.long, device=_dev)
        else:
            length_tensor = torch.tensor([0], dtype=torch.long, device=_dev)
        dist.broadcast(length_tensor, src=0)
        n_total = length_tensor.item()
        # Pack regions into a flat tensor: [chrom_int, start_idx, n_dipc] per region
        if rank == 0:
            packed = torch.tensor([(int(c), s, n) for c, s, n in all_regions], dtype=torch.long, device=_dev).flatten()
        else:
            packed = torch.zeros(n_total * 3, dtype=torch.long, device=_dev)
        dist.broadcast(packed, src=0)
        # Unpack
        all_regions = [(str(packed[i].item()), packed[i+1].item(), packed[i+2].item()) for i in range(0, len(packed), 3)]

    # --- Step 2: Shard regions (not chromosomes) across ranks ---
    my_regions = all_regions[rank::world_size] if world_size > 1 else all_regions

    # Slice for manual range override
    if args.region_end > 0:
        my_regions = my_regions[args.region_start:args.region_end]

    # --- Step 3: Load data only for needed chromosomes ---
    needed_chroms = sorted(set(c for c, _, _ in my_regions))
    print(f'[Rank {rank}]   Chromosomes needed: {needed_chroms}', flush=True)
    config_ds = load_config_dataset(args.dipc_data, chroms=needed_chroms)
    hic_dataset = None
    if args.mcool and HAS_HIC:
        try:
            hic_dataset = HiCDataset(args.mcool, RESOLUTION)
        except Exception:
            pass

    regions = my_regions
    print(f'[Rank {rank}] Evaluating {len(regions)} regions', flush=True)

    # Pre-load embeddings
    emb_cache = preload_embeddings(args.embedding_dir, regions)
    print(f'[Rank {rank}] Cached {len(emb_cache)} embeddings', flush=True)

    # Initialize FastEvaluator (model loaded ONCE)
    t_load = time.time()
    evaluator = FastEvaluator(
        args.model, device=args.device,
        use_cfg_batch=True,
        use_step_cache=args.use_step_cache,
        cache_threshold=args.cache_threshold,
    )
    print(f'[Rank {rank}] Model loaded in {time.time()-t_load:.1f}s', flush=True)

    # Evaluate
    all_metrics = defaultdict(list)
    t_start = time.time()
    n_completed = 0

    # --- Resume: load existing partial results ---
    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)
    results_path = output_dir / f'results_{model_name}_fast.pt'
    # Per-rank partial file for incremental saving
    rank_path = output_dir / f'results_{model_name}_rank{rank}_fast.pt'

    completed_regions = set()  # Track (chrom, genomic_index) tuples already evaluated
    # Try rank-specific file first (for multi-GPU resume), then fall back to merged file
    resume_path = rank_path if rank_path.exists() else (results_path if results_path.exists() else None)
    if args.resume_eval and resume_path is not None:
        existing = torch.load(resume_path, map_location='cpu')
        existing_results = existing.get('results', {})
        existing_regions_list = existing.get('regions', [])
        for k, v in existing_results.items():
            if isinstance(v, torch.Tensor):
                all_metrics[k] = v.tolist()
            elif isinstance(v, list):
                all_metrics[k] = v
        completed_regions = {(r[0], r[1]) for r in existing_regions_list}
        n_completed = len(completed_regions)
        print(f'[Rank {rank}] Resumed from {resume_path.name}: {n_completed} regions already done', flush=True)

    def save_rank_results(all_metrics, completed_regions):
        """Save this rank's results to its own file (always safe to call)."""
        results = {}
        for k, v in all_metrics.items():
            if v and isinstance(v[0], (int, float)):
                results[k] = torch.tensor(v)
        save_data = {
            'results': results,
            'regions': list(completed_regions),
            'config': {
                'model': args.model,
                'model_name': model_name,
                'n_samples': args.n_samples,
                'cfg_batch': True,
                'step_cache': args.use_step_cache,
                'world_size': world_size,
                'rank': rank,
                'n_completed': len(completed_regions),
            }
        }
        torch.save(save_data, rank_path)

    for i, (chrom, genomic_index, n_dipc) in enumerate(tqdm(regions, desc=f'  [{model_name}]', disable=rank > 0)):
        # Skip already completed regions when resuming
        if (str(chrom), genomic_index) in completed_regions:
            continue

        emb = emb_cache.get((str(chrom), genomic_index))
        if emb is None:
            continue

        metrics = evaluate_region_fast(
            evaluator, chrom, genomic_index, config_ds,
            emb, args.n_samples, cond_scales, hic_dataset,
            sampling_timesteps=args.sampling_timesteps,
        )
        if metrics is None:
            continue

        for k, v in metrics.items():
            all_metrics[k].append(v)
        completed_regions.add((str(chrom), genomic_index))
        n_completed += 1

        # Incremental save every N regions (each rank saves its own file)
        if n_completed % args.save_every_n == 0:
            save_rank_results(all_metrics, completed_regions)
            elapsed = time.time() - t_start
            rate = n_completed / elapsed * 60
            print(f'[Rank {rank}] {n_completed} done ({n_completed}/{len(regions)}), saved checkpoint, {rate:.1f} regions/hr', flush=True)

    elapsed = time.time() - t_start
    print(f'[Rank {rank}] {len(all_metrics.get("n_dipc", []))} regions in {elapsed/60:.1f}min', flush=True)

    # Final save: each rank saves its own file first
    save_rank_results(all_metrics, completed_regions)

    # Convert to tensors
    results = {}
    for k, v in all_metrics.items():
        if v and isinstance(v[0], (int, float)):
            results[k] = torch.tensor(v)

    # Multi-GPU gather
    if world_size > 1:
        gathered = [None] * world_size
        torch.distributed.all_gather_object(gathered, results)
        if rank == 0:
            merged = defaultdict(list)
            for r in gathered:
                for k, v in r.items():
                    if isinstance(v, torch.Tensor):
                        merged[k] = torch.cat([merged.get(k, torch.tensor([])), v])
                    else:
                        merged[k].extend(v if isinstance(v, list) else [v])
            results = dict(merged)

    # Save merged results (rank 0 only for multi-GPU, or single GPU)
    if rank == 0:
        save_data = {
            'results': results,
            'config': {
                'model': args.model,
                'model_name': model_name,
                'n_samples': args.n_samples,
                'cfg_batch': True,
                'step_cache': args.use_step_cache,
                'world_size': world_size,
            }
        }
        torch.save(save_data, results_path)

        # Print summary
        dpcc = results.get('distance_pcc', torch.tensor([]))
        fm = dpcc.isfinite()
        if fm.sum() > 0:
            print(f'\n  Distance PCC:    mean={dpcc[fm].mean():.4f}  median={dpcc[fm].median():.4f}  (n={fm.sum()})')
        cpcc = results.get('contact_pcc_model', torch.tensor([]))
        fm2 = cpcc.isfinite()
        if fm2.sum() > 0:
            print(f'  Contact PCC:     mean={cpcc[fm2].mean():.4f}')
        ins = results.get('insulation_pcc', torch.tensor([]))
        fm3 = ins.isfinite()
        if fm3.sum() > 0:
            print(f'  Insulation PCC (vs Hi-C):  mean={ins[fm3].mean():.4f}  median={ins[fm3].median():.4f}  (n={fm3.sum()})')
        ins_d = results.get('insulation_pcc_dipc', torch.tensor([]))
        fm3d = ins_d.isfinite()
        if fm3d.sum() > 0:
            print(f'  Insulation PCC (vs DipC):  mean={ins_d[fm3d].mean():.4f}  median={ins_d[fm3d].median():.4f}  (n={fm3d.sum()})')
        rg = results.get('rg_ks', torch.tensor([]))
        if rg.isfinite().sum() > 0:
            print(f'  Rg KS stat:      mean={rg[rg.isfinite()].mean():.4f}')

        # KL by separation
        for sep in [1, 2, 5, 10, 20, 30]:
            kl_key = f'kl_sep_{sep}'
            kl = results.get(kl_key, torch.tensor([]))
            if kl.isfinite().sum() > 0:
                print(f'  KL sep={sep:<3}:     mean={kl[kl.isfinite()].mean():.4f}')

        rmsd_all = results.get('rmsd_all_median', torch.tensor([]))
        if len(rmsd_all) > 0 and rmsd_all.isfinite().sum() > 0:
            fm_ra = rmsd_all.isfinite()
            print(f'  RMSD all (nm):   mean={rmsd_all[fm_ra].mean():.2f}  median={rmsd_all[fm_ra].median():.2f}')
        rmsd_min = results.get('rmsd_min_median', torch.tensor([]))
        if len(rmsd_min) > 0 and rmsd_min.isfinite().sum() > 0:
            fm_rm = rmsd_min.isfinite()
            print(f'  RMSD best (nm):  mean={rmsd_min[fm_rm].mean():.2f}  median={rmsd_min[fm_rm].median():.2f}')

        bpc = results.get('boundary_prob_corr', torch.tensor([]))
        if len(bpc) > 0 and bpc.isfinite().sum() > 0:
            fm_b = bpc.isfinite()
            print(f'  Boundary corr:   mean={bpc[fm_b].mean():.4f}')

        print(f'\nResults saved to {results_path}', flush=True)
        # Clean up per-rank files after successful merge
        if world_size > 1:
            for r in range(world_size):
                rp = output_dir / f'results_{model_name}_rank{r}_fast.pt'
                if rp.exists():
                    rp.unlink()

    if world_size > 1:
        torch.distributed.destroy_process_group()


if __name__ == '__main__':
    main()
