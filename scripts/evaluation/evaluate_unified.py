#!/usr/bin/env python
"""Unified evaluation for SChroDiT paper (all models, all metrics).

Metrics per region:
  1. Median Distance PCC         model median dist vs Dip-C median dist
  2. Contact PCC                 model Hi-C vs experimental Hi-C
  3. Dip-C Contact PCC           Dip-C Hi-C vs experimental Hi-C (reference)
  4. Distance KL (by separation) KL(model ‖ Dip-C) with Rice rule binning
  5. Insulation Score PCC        model vs Dip-C insulation score
  6. Rg KS statistic             Rg distribution similarity
  7. RMSD (Kabsch)               all-alignment and best-alignment RMSD (nm)
  8. Domain Boundary             boundary probability correlation and strength

Usage:
  # Single model
  python scripts/evaluation/evaluate_unified.py \\
      --model results/dit_base/model-120.pt \\
      --model_name dit_base \\
      --n_samples 200 --n_regions 50

  # U-Net baseline (pregenerated)
  python scripts/evaluation/evaluate_unified.py \\
      --use_pregenerated --model_name unet_baseline --n_regions 50

  # Batch: compare multiple models
  python scripts/evaluation/evaluate_unified.py \\
      --models results/dit_base/model-120.pt results/dit_small/model-120.pt \\
      --model_names dit_base dit_small \\
      --n_samples 200 --n_regions 50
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
from SChroDiT.model.Diffuser.training_utils import ConfigDataset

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
CGEN_DIR = Path('schrodit_data/conformations/ChromoGen/genome_wide/GM12878')


# ============================================================
# Data loading helpers
# ============================================================

def load_config_dataset(dipc_path):
    return ConfigDataset(
        str(dipc_path), segment_length=SEGMENT_LENGTH, remove_diagonal=False,
        batch_size=0, normalize_distances=False, geos=None, organisms=None,
        cell_types=None, cell_numbers=None, chroms=None, replicates=None,
        shuffle=False, allow_overlap=True, two_channels=False, try_GPU=False,
        mean_dist_fp=None, mean_sq_dist_fp=None,
    )


def preload_embeddings(embedding_dir, regions):
    cache = {}
    by_chrom = defaultdict(list)
    for chrom, idx, _ in regions:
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


def sample_distance_maps(model_path, embedding, n_samples, cond_scales, device='cuda'):
    diffuser = SChroDiTDiffuser.from_file(model_path)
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


def get_available_regions(config_ds, max_regions=None):
    import random
    if not CGEN_DIR.exists():
        raise FileNotFoundError(f'ChromoGen genome-wide data not found at {CGEN_DIR}')

    candidates = []
    for f in CGEN_DIR.rglob('start_idx_*_cond_scale_1.0_rescaled_phi_0.0.pt'):
        chrom = f.parent.name.split('_')[-1]
        if chrom == 'X':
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
            if n_dipc >= 10:
                regions.append((chrom, start_idx, n_dipc))
    return regions


# ============================================================
# Metric computation
# ============================================================

def compute_pcc(a, b):
    vx = a - a.mean()
    vy = b - b.mean()
    return (vx * vy).sum() / (vx.norm() * vy.norm() + 1e-10)


def compute_distance_pcc(model_median, dipc_median):
    n = model_median.num_beads
    i, j = torch.triu_indices(n, n, 1)
    a = model_median.values[0, i, j].float()
    b = dipc_median.values[0, i, j].float()
    return compute_pcc(a, b).item()


def compute_contact_pcc(model_hic, exp_hic):
    n = exp_hic.shape[-1]
    i, j = torch.triu_indices(n, n, 1)
    a = model_hic[i, j].float()
    b = exp_hic[i, j].float()
    valid = a.isfinite() & b.isfinite()
    if valid.sum() < 10:
        return float('nan')
    return compute_pcc(a[valid], b[valid]).item()


def compute_kl_by_separation(model_dists, gt_dists, seps=(1, 2, 5, 10, 20, 30)):
    """KL(model ‖ Dip-C) at each genomic separation, matching ChromoGen paper (Fig 2).

    Uses Rice rule for bin count: n_bins = int(2 * n^(1/3)).
    Bins range from 0 to gt_all.max(). Skips bins where P or Q is zero.
    """
    results = {}
    for sep in seps:
        gt_vals = []
        gen_vals = []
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

        # Rice rule for bin count
        n = min(gt_all.numel(), gen_all.numel())
        n_bins = int(2 * n ** (1 / 3))
        n_bins = max(n_bins, 10)

        # Bin range: 0 to ref (Dip-C) max, matching original get_KL_div
        vmax = gt_all.max()
        delta = vmax / n_bins
        bins = torch.arange(0, vmax + delta / 2, delta, dtype=gt_all.dtype)

        exp_probs = torch.histogram(gen_all, bins).hist  # model (ChromoGen)
        ref_probs = torch.histogram(gt_all, bins).hist    # Dip-C

        exp_probs = exp_probs / exp_probs.sum()
        ref_probs = ref_probs / ref_probs.sum()

        # Skip bins where either distribution is zero
        idx = torch.where((exp_probs != 0) & (ref_probs != 0))[0]
        exp_probs = exp_probs[idx]
        ref_probs = ref_probs[idx]

        # KL(model ‖ Dip-C) = Σ P_model * ln(P_model / P_dipc)
        kl = (exp_probs * (exp_probs.log() - ref_probs.log())).sum()
        results[f'kl_sep_{sep}'] = kl.item()
    return results


def compute_insulation_pcc(model_contact, gt_contact, window=7):
    n = model_contact.shape[-1]
    if n <= 2 * window:
        return float('nan')

    model_ins = []
    gt_ins = []
    for k in range(window, n - window):
        model_block = model_contact[k-window:k, k+1:k+1+window]
        gt_block = gt_contact[k-window:k, k+1:k+1+window]
        model_ins.append(model_block.sum().log2())
        gt_ins.append(gt_block.sum().log2())

    model_ins = torch.tensor(model_ins).float()
    gt_ins = torch.tensor(gt_ins).float()
    valid = model_ins.isfinite() & gt_ins.isfinite()
    if valid.sum() < 5:
        return float('nan')
    return compute_pcc(model_ins[valid], gt_ins[valid]).item()


def compute_rg_ks(model_coords_list, gt_coords_list):
    """KS statistic comparing Rg distributions."""
    model_rgs = []
    for c in model_coords_list:
        rg = compute_rg(c)
        if rg is not None and not torch.isnan(torch.tensor(rg)):
            model_rgs.append(rg)

    gt_rgs = []
    for c in gt_coords_list:
        rg = compute_rg(c)
        if rg is not None and not torch.isnan(torch.tensor(rg)):
            gt_rgs.append(rg)

    if len(model_rgs) < 10 or len(gt_rgs) < 10:
        return float('nan')

    from scipy.stats import ks_2samp
    stat, _ = ks_2samp(model_rgs, gt_rgs)
    return stat


def compute_rg(coords):
    """Radius of gyration from 3D coordinates."""
    if coords.dim() == 1:
        return None
    if coords.dim() == 2:
        center = coords.mean(0)
        return ((coords - center) ** 2).sum(1).mean().sqrt().item()
    # (N, 3) or (B, N, 3)
    center = coords.mean(-2, keepdim=True)
    return ((coords - center) ** 2).sum(-1).mean(-1).sqrt().mean().item()


def compute_rmsd_stats(model_coords, dipc_coords):
    """Compute RMSD between model and Dip-C conformations using Kabsch superposition.

    Matches ChromoGen Figure 3E:
    1. For each Dip-C reference, superpose all model conformations
    2. Compute pairwise RMSD matrix (n_dipc, n_model)
    3. Return both all-alignment and best-alignment (min) statistics

    Args:
        model_coords: Conformations object with model 3D coordinates
        dipc_coords: Conformations object with Dip-C 3D coordinates

    Returns:
        dict with 'rmsd_all_median', 'rmsd_min_median' (in nm, ×100)
    """
    # Center coordinates (clone to avoid in-place)
    model_centered = model_coords.center_coordinates().float_().cpu_()
    dipc_centered = dipc_coords.center_coordinates().float_().cpu_()

    n_model = len(model_centered)
    n_dipc = len(dipc_centered)
    if n_model == 0 or n_dipc == 0:
        return {'rmsd_all_median': float('nan'), 'rmsd_min_median': float('nan')}

    # Pairwise RMSD: (n_dipc, n_model)
    rmsds = []
    for i in range(min(n_dipc, 50)):  # Cap Dip-C samples for compute time
        ref = dipc_centered[i]
        # Clone before superpose (in-place operation)
        model_aligned = model_centered.clone().superpose(ref, use_mdtraj=True)
        rmsd_row = model_aligned.rmsd(ref, use_mdtraj=True)
        rmsds.append(rmsd_row)

    rmsds = torch.stack(rmsds, dim=0)

    # MDTraj returns 0 for NaN-containing conformations — fix
    nan_mask = model_centered.values.isnan().any(-1).any(-1)
    if nan_mask.any():
        rmsds[:, nan_mask] = float('nan')

    # Convert to nm (coordinates are in units of bond lengths ≈ 100nm)
    rmsds_nm = rmsds * 100

    # All-alignment statistics
    flat = rmsds_nm.flatten()
    valid = flat.isfinite()
    all_median = flat[valid].median().item() if valid.sum() > 0 else float('nan')

    # Best-alignment: min across model conformations for each Dip-C
    rmsds_temp = rmsds_nm.clone()
    rmsds_temp[rmsds_temp.isnan()] = float('inf')
    min_vals = rmsds_temp.min(dim=1).values
    valid_min = min_vals.isfinite()
    min_median = min_vals[valid_min].median().item() if valid_min.sum() > 0 else float('nan')

    return {
        'rmsd_all_median': all_median,
        'rmsd_min_median': min_median,
    }


def compute_boundary_stats(model_coords_list, dipc_coords_list):
    """Domain boundary analysis matching ChromoGen Figure 4B / PostAnalysisTools.py.

    Uses StandardBoundaryAnalysis parameters: gb=1, valley=1, su=10, sl=6.
    Computes boundary probability and boundary strength for model vs Dip-C.

    Args:
        model_coords_list: list of (N, 3) coordinate tensors
        dipc_coords_list: list of (N, 3) coordinate tensors

    Returns:
        dict with boundary probability correlation and strength statistics
    """
    from scipy.spatial.distance import pdist, squareform
    from scipy.ndimage import gaussian_filter

    gb = 1.0
    valley = 1
    su = 10
    sl = 6

    def nan_gaussian_filter(mat, sigma):
        U = np.array(mat, dtype=float)
        nan_mask = np.isnan(U)
        V = U.copy()
        V[nan_mask] = 0
        VV = gaussian_filter(V, sigma=sigma)
        W = np.ones_like(U)
        W[nan_mask] = 0
        WW = gaussian_filter(W, sigma=sigma)
        Z = VV / np.maximum(WW, 1e-10)
        Z[nan_mask] = np.nan
        return Z

    def get_boundaries_one(distance_mat):
        """Analyze boundaries in a single distance matrix."""
        n = distance_mat.shape[0]
        # Gaussian smooth
        smoothed = nan_gaussian_filter(distance_mat, gb)
        np.fill_diagonal(smoothed, np.nan)

        ratios = []
        centers = []
        for i in range(n):
            # Build index arrays for left and right blocks
            x_l, y_l = [], []
            x_r, y_r = [], []
            for j in range(sl):
                x_l.extend(i + j + np.arange(su).tolist())
                y_l.extend([i + j] * su)
                x_r.extend(i + j + sl + np.arange(su).tolist())
                y_r.extend([i + j + sl] * su)

            x_l, y_l = np.array(x_l), np.array(y_l)
            x_r, y_r = np.array(x_r), np.array(y_r)

            in_bounds = (
                np.all(x_l >= 0) and np.all(x_r >= 0) and
                np.all(y_l >= 0) and np.all(y_r >= 0) and
                np.all(x_l < n) and np.all(x_r < n) and
                np.all(y_l < n) and np.all(y_r < n)
            )
            if in_bounds:
                val_l = np.nanmean(smoothed[x_l, y_l])
                val_r = np.nanmean(smoothed[x_r, y_r])
                if np.isfinite(val_l) and np.isfinite(val_r) and val_r > 0:
                    ratios.append(val_l / val_r)
                    centers.append(i + sl)

        if not ratios:
            return np.array([]), np.array([])

        ratios = np.array(ratios)
        centers = np.array(centers)

        # Find local maxima (boundary positions)
        ratio_ext = np.concatenate([[1], ratios, [1]])
        local_max = np.where(
            ((ratio_ext[1:-1] - ratio_ext[:-2]) > 0) &
            ((ratio_ext[1:-1] - ratio_ext[2:]) > 0)
        )[0]

        # Filter by cutoff
        cutoff = 1.0
        local_max = local_max[ratios[local_max] > cutoff]

        # Non-maximum suppression within valley width
        good = []
        for idx in local_max:
            left = max(0, idx - valley)
            right = min(len(ratios), idx + valley + 1)
            if ratios[idx] == np.nanmax(ratios[left:right]):
                good.append(idx)

        good = np.array(good) if good else np.array([], dtype=int)
        boundary_positions = centers[good] if len(good) > 0 else np.array([])
        boundary_strengths = ratios[good] if len(good) > 0 else np.array([])

        return boundary_positions, boundary_strengths

    def analyze_group(coords_list):
        """Run boundary analysis on a group of conformations."""
        all_positions = []
        all_strengths = []
        n_cells = 0

        for coords in coords_list:
            if coords.dim() == 1:
                continue
            c = coords.float().numpy()
            if c.ndim == 2 and c.shape[1] == 3:
                # Single conformation: compute distance matrix
                dist_mat = squareform(pdist(c))
                positions, strengths = get_boundaries_one(dist_mat)
                all_positions.extend(positions.tolist())
                all_strengths.extend(strengths.tolist())
                n_cells += 1

        if n_cells == 0:
            return None, None

        # Boundary probability: fraction of cells with boundary at each position
        if all_positions:
            positions = np.array(all_positions)
            unique_pos, counts = np.unique(positions, return_counts=True)
            probability = counts / n_cells
        else:
            unique_pos = np.array([])
            probability = np.array([])

        strengths = np.array(all_strengths)
        strengths = strengths[np.isfinite(strengths)] if len(strengths) > 0 else np.array([])

        return probability, strengths

    model_prob, model_strengths = analyze_group(model_coords_list)
    dipc_prob, dipc_strengths = analyze_group(dipc_coords_list)

    results = {}
    # Boundary probability correlation (if both have positions)
    if (model_prob is not None and dipc_prob is not None and
            len(model_prob) > 2 and len(dipc_prob) > 2):
        min_len = min(len(model_prob), len(dipc_prob))
        from scipy.stats import pearsonr
        try:
            corr, _ = pearsonr(model_prob[:min_len], dipc_prob[:min_len])
            results['boundary_prob_corr'] = corr
        except Exception:
            results['boundary_prob_corr'] = float('nan')
    else:
        results['boundary_prob_corr'] = float('nan')

    # Boundary strength statistics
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


def distance_to_contact(distance, r_c=R_C, sigma=SIGMA, decay=DECAY_RATE):
    p = torch.where(
        distance < r_c,
        0.5 * (1 + torch.tanh(sigma * (r_c - distance))),
        (r_c / distance) ** decay
    )
    return p


# ============================================================
# Per-region evaluation
# ============================================================

def evaluate_region(
    chrom, genomic_index, config_ds,
    model_path=None, embedding_dir=None, cond_scales=None,
    pregenerated=False, hic_dataset=None, device='cuda', n_samples=200,
    emb_cache=None,
):
    # Load Dip-C ground truth
    result = config_ds.fetch_specific_coords(str(chrom), genomic_index)
    if result is None or result[1] is None:
        return None
    _, dipc_coords_tensor = result
    if dipc_coords_tensor is None:
        return None

    n_dipc = dipc_coords_tensor.shape[0]
    if n_dipc < 10:
        return None

    # --- Get model conformations ---
    if pregenerated:
        model_coords_obj = load_pregenerated_coords(chrom, genomic_index)
        if model_coords_obj is None:
            return None
        model_dists = model_coords_obj.distances
        n_model = len(model_coords_obj)
        model_coords_all = model_coords_obj
    else:
        if model_path is None or embedding_dir is None:
            return None
        emb = None
        if emb_cache and (str(chrom), genomic_index) in emb_cache:
            emb = emb_cache[(str(chrom), genomic_index)]
        else:
            return None  # Should be pre-loaded
        model_dists_raw = sample_distance_maps(
            model_path, emb, n_samples, cond_scales or [(1.0, 0.0), (5.0, 8.0)], device=device
        )
        model_dist_obj = Conformations(model_dists_raw.float())
        model_dists = model_dist_obj.distances
        n_model = len(model_dists_raw)
        model_coords_all = model_dist_obj.coordinates

    # Median distances
    model_median = model_dists.median

    # Dip-C distances
    dipc_coords = Conformations(dipc_coords_tensor.float())
    dipc_dists = dipc_coords.distances
    dipc_median = dipc_dists.median

    metrics = {'n_dipc': n_dipc, 'n_model': n_model}

    # --- 1. Median Distance PCC ---
    if n_dipc >= 80:
        metrics['distance_pcc'] = compute_distance_pcc(model_median, dipc_median)
    else:
        metrics['distance_pcc'] = float('nan')

    # --- 2-3. Contact PCC ---
    metrics['contact_pcc_model'] = float('nan')
    metrics['contact_pcc_dipc'] = float('nan')

    if hic_dataset is not None:
        try:
            model_hic = model_dists.compute_hic(R_C, SIGMA, DECAY_RATE)
            dipc_hic = dipc_dists.compute_hic(R_C, SIGMA, DECAY_RATE)
            stop = genomic_index + dipc_median.num_beads * RESOLUTION
            exp_hic = hic_dataset.fetch(str(chrom), genomic_index, stop, balance=True)

            dev = model_hic.values.device
            exp_vals = exp_hic.values.to(dev)
            dipc_vals = dipc_hic.values.to(dev)
            model_vals = model_hic.values.to(dev)

            metrics['contact_pcc_model'] = compute_contact_pcc(model_vals, exp_vals)
            metrics['contact_pcc_dipc'] = compute_contact_pcc(dipc_vals, exp_vals)
        except Exception as e:
            print(f'    Hi-C error: {e}', file=sys.stderr)

    # --- 4. KL by separation ---
    gt_dist_list = [dipc_dists.values[i] for i in range(min(n_dipc, 100))]
    model_dist_list = [model_dists.values[i] for i in range(min(n_model, 100))]
    kl_results = compute_kl_by_separation(model_dist_list, gt_dist_list)
    metrics.update(kl_results)

    # --- 5. Insulation Score PCC ---
    if n_dipc > 0 and n_model > 0:
        model_contact = distance_to_contact(model_median.values[0])
        dipc_contact = distance_to_contact(dipc_median.values[0])
        metrics['insulation_pcc'] = compute_insulation_pcc(model_contact, dipc_contact)
    else:
        metrics['insulation_pcc'] = float('nan')

    # --- 6. Rg KS test ---
    try:
        gt_coord_list = [dipc_coords_tensor[i] for i in range(min(n_dipc, 100))]
        if pregenerated:
            model_coord_list = [model_coords_all[i] for i in range(min(n_model, 100))]
        else:
            model_coord_list = [model_coords_all[i] for i in range(min(n_model, 100))]
        metrics['rg_ks'] = compute_rg_ks(model_coord_list, gt_coord_list)
    except Exception:
        metrics['rg_ks'] = float('nan')

    # --- 7. RMSD (Kabsch superposition, matching Fig 3E) ---
    try:
        # Need 3D coordinates for RMSD
        model_coord_obj = model_coords_all if hasattr(model_coords_all, 'values') else Conformations(
            torch.stack([c for c in model_coord_list if c.dim() == 2])[:100]
        )
        dipc_coord_obj = Conformations(dipc_coords_tensor[:min(n_dipc, 50)])
        rmsd_results = compute_rmsd_stats(model_coord_obj, dipc_coord_obj)
        metrics.update(rmsd_results)
    except Exception as e:
        metrics['rmsd_all_median'] = float('nan')
        metrics['rmsd_min_median'] = float('nan')

    # --- 8. Domain boundary analysis (matching Fig 4B) ---
    try:
        boundary_results = compute_boundary_stats(model_coord_list, gt_coord_list)
        metrics.update(boundary_results)
    except Exception:
        metrics['boundary_prob_corr'] = float('nan')

    return metrics


# ============================================================
# Main
# ============================================================

def run_single_eval(model_path, model_name, args, config_ds, hic_dataset, regions, emb_cache=None):
    """Evaluate a single model and return results dict."""
    cond_scales = []
    for pair in args.cond_scales.split(';'):
        scale, phi = pair.split(',')
        cond_scales.append((float(scale), float(phi)))

    pregenerated = (model_path is None)

    all_metrics = defaultdict(list)
    all_metrics['regions'] = []
    t_start = time.time()

    for i, (chrom, genomic_index, _) in enumerate(tqdm(regions, desc=f'  {model_name}')):
        result = evaluate_region(
            chrom, genomic_index, config_ds,
            model_path=model_path,
            embedding_dir=args.embedding_dir,
            cond_scales=None if pregenerated else cond_scales,
            pregenerated=pregenerated,
            hic_dataset=hic_dataset,
            device=args.device,
            n_samples=args.n_samples,
            emb_cache=emb_cache,
        )

        if result is None:
            continue

        for k, v in result.items():
            if k == 'regions':
                continue
            all_metrics[k].append(v)
        all_metrics['regions'].append((str(chrom), int(genomic_index)))

    # Convert to tensors
    for k in list(all_metrics.keys()):
        if k == 'regions':
            continue
        if all_metrics[k] and isinstance(all_metrics[k][0], (int, float)):
            all_metrics[k] = torch.tensor(all_metrics[k])

    elapsed = time.time() - t_start
    print(f'  {model_name}: {len(all_metrics["regions"])} regions evaluated in {elapsed/60:.1f}min', flush=True)

    return dict(all_metrics)


def print_summary(name, results, min_dipc=80):
    dpcc = results.get('distance_pcc', torch.tensor([]))
    fm = dpcc.isfinite()
    n_valid = int(fm.sum())
    print(f'\n  {name}:')
    if n_valid > 0:
        print(f'    Distance PCC:    mean={dpcc[fm].mean():.4f}  median={dpcc[fm].median():.4f}  (n={n_valid})')

    cpcc = results.get('contact_pcc_model', torch.tensor([]))
    if len(cpcc) > 0:
        fm2 = cpcc.isfinite()
        if fm2.sum() > 0:
            print(f'    Contact PCC:     mean={cpcc[fm2].mean():.4f}  median={cpcc[fm2].median():.4f}')

    ins = results.get('insulation_pcc', torch.tensor([]))
    if len(ins) > 0:
        fm3 = ins.isfinite()
        if fm3.sum() > 0:
            print(f'    Insulation PCC:  mean={ins[fm3].mean():.4f}  median={ins[fm3].median():.4f}')

    kl_keys = sorted([k for k in results if k.startswith('kl_sep_')])
    if kl_keys:
        kl_str = '  '.join(f'{k}={results[k][results[k].isfinite()].mean():.4f}' for k in kl_keys if results[k].isfinite().sum() > 0)
        if kl_str:
            print(f'    KL div:          {kl_str}')

    rg = results.get('rg_ks', torch.tensor([]))
    if len(rg) > 0 and rg.isfinite().sum() > 0:
        print(f'    Rg KS stat:      mean={rg[rg.isfinite()].mean():.4f}')

    rmsd_all = results.get('rmsd_all_median', torch.tensor([]))
    if len(rmsd_all) > 0 and rmsd_all.isfinite().sum() > 0:
        print(f'    RMSD all (nm):   mean={rmsd_all[rmsd_all.isfinite()].mean():.2f}  median={rmsd_all[rmsd_all.isfinite()].median():.2f}')

    rmsd_min = results.get('rmsd_min_median', torch.tensor([]))
    if len(rmsd_min) > 0 and rmsd_min.isfinite().sum() > 0:
        print(f'    RMSD best (nm):  mean={rmsd_min[rmsd_min.isfinite()].mean():.2f}  median={rmsd_min[rmsd_min.isfinite()].median():.2f}')

    bpc = results.get('boundary_prob_corr', torch.tensor([]))
    if len(bpc) > 0 and bpc.isfinite().sum() > 0:
        print(f'    Boundary corr:   mean={bpc[bpc.isfinite()].mean():.4f}  median={bpc[bpc.isfinite()].median():.4f}')


def main():
    parser = argparse.ArgumentParser(description='Unified evaluation for SChroDiT paper')
    # Model(s)
    parser.add_argument('--model', type=str, default=None, help='Single model checkpoint path')
    parser.add_argument('--models', nargs='+', default=None, help='Multiple model checkpoint paths')
    parser.add_argument('--model_name', type=str, default=None)
    parser.add_argument('--model_names', nargs='+', default=None)
    parser.add_argument('--use_pregenerated', action='store_true', help='U-Net baseline (pregenerated)')
    # Data
    parser.add_argument('--dipc_data', type=str, default='schrodit_data/dipc/processed_data.h5')
    parser.add_argument('--embedding_dir', type=str, default='schrodit_data/embeddings/GM12878/')
    parser.add_argument('--mcool', type=str, default='schrodit_data/hic/GM12878/GM12878_hg19_5kb.mcool')
    # Eval params
    parser.add_argument('--n_regions', type=int, default=50)
    parser.add_argument('--n_samples', type=int, default=200)
    parser.add_argument('--cond_scales', type=str, default='1.0,0.0;5.0,8.0')
    parser.add_argument('--min_dipc', type=int, default=80)
    parser.add_argument('--device', type=str, default='cuda')
    # Output
    parser.add_argument('--output_dir', type=str, default='schrodit_results/')
    args = parser.parse_args()

    # Resolve model list
    models = []
    if args.use_pregenerated:
        models.append((None, 'unet_baseline'))
    elif args.models:
        names = args.model_names or [Path(m).parent.name + '_' + Path(m).stem for m in args.models]
        models = list(zip(args.models, names))
    elif args.model:
        name = args.model_name or Path(args.model).parent.name + '_' + Path(args.model).stem
        models = [(args.model, name)]
    else:
        parser.error('Specify --model, --models, or --use_pregenerated')

    print('=' * 70)
    print(f'SChroDiT Unified Evaluation')
    print(f'  Models: {[n for _, n in models]}')
    print(f'  Samples/region: {args.n_samples}')
    print(f'  Max regions: {args.n_regions}')
    print('=' * 70)
    sys.stdout.flush()

    # Load data
    print(f'\nLoading Dip-C data from {args.dipc_data}...', flush=True)
    config_ds = load_config_dataset(args.dipc_data)

    hic_dataset = None
    if args.mcool and HAS_HIC:
        try:
            hic_dataset = HiCDataset(args.mcool, RESOLUTION)
            print(f'Hi-C loaded at {RESOLUTION}bp resolution', flush=True)
        except Exception as e:
            print(f'Warning: Could not load Hi-C: {e}', flush=True)

    # Find regions
    print('Finding valid regions...', flush=True)
    regions = get_available_regions(config_ds, max_regions=args.n_regions)
    regions.sort(key=lambda x: -x[2])
    regions = regions[:args.n_regions]
    print(f'  Found {len(regions)} regions', flush=True)
    for chrom, idx, n_dipc in regions[:5]:
        print(f'    chr{chrom}:{idx} ({n_dipc} Dip-C cells)')
    if len(regions) > 5:
        print(f'    ... and {len(regions) - 5} more')

    # Pre-load embeddings
    emb_cache = {}
    need_sampling = any(p is not None for p, _ in models)
    if need_sampling:
        print('Pre-loading embeddings...', flush=True)
        emb_cache = preload_embeddings(args.embedding_dir, regions)
        print(f'  Cached {len(emb_cache)} embeddings', flush=True)

    # Evaluate each model
    all_results = {}
    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)

    for model_path, model_name in models:
        print(f'\n--- Evaluating: {model_name} ---', flush=True)
        results = run_single_eval(
            model_path, model_name, args, config_ds, hic_dataset, regions, emb_cache
        )
        all_results[model_name] = results
        print_summary(model_name, results, args.min_dipc)

        # Save individual results
        save_data = {
            'results': results,
            'config': {
                'model': model_path or 'pregenerated_chromogen',
                'model_name': model_name,
                'n_samples': args.n_samples,
                'resolution': RESOLUTION,
                'segment_length': SEGMENT_LENGTH,
            }
        }
        torch.save(save_data, output_dir / f'results_{model_name}.pt')

    # Summary table
    print('\n' + '=' * 70)
    print('COMPARISON TABLE')
    print('=' * 70)

    dpcc_line = 'Distance PCC (median): '
    for name, results in all_results.items():
        dpcc = results.get('distance_pcc', torch.tensor([]))
        fm = dpcc.isfinite()
        if fm.sum() > 0:
            dpcc_line += f'  {name}={dpcc[fm].median():.4f}'
    print(dpcc_line)

    cpcc_line = 'Contact PCC (mean):    '
    for name, results in all_results.items():
        cpcc = results.get('contact_pcc_model', torch.tensor([]))
        fm = cpcc.isfinite()
        if fm.sum() > 0:
            cpcc_line += f'  {name}={cpcc[fm].mean():.4f}'
    print(cpcc_line)

    ins_line = 'Insulation PCC (mean): '
    for name, results in all_results.items():
        ins = results.get('insulation_pcc', torch.tensor([]))
        fm = ins.isfinite()
        if fm.sum() > 0:
            ins_line += f'  {name}={ins[fm].mean():.4f}'
    print(ins_line)

    print(f'\nResults saved to {output_dir}/', flush=True)


if __name__ == '__main__':
    main()
