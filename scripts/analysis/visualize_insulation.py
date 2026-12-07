#!/usr/bin/env python
"""Visualize Insulation Score profiles: DiT vs U-Net vs Dip-C vs Hi-C.

Generates side-by-side plots of IS curves + contact maps for a few regions
to diagnose why DiT has low InsPCC.

Usage:
    python scripts/analysis/visualize_insulation.py \
        --dit_model results/dit_base/model-120.pt \
        --n_regions 6 \
        --n_samples 200
"""
import sys, os, argparse, time, random
from pathlib import Path
from collections import defaultdict

import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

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

# Constants (matching eval_0531.py)
R_C, SIGMA, DECAY = 1.5, 3.72, 3.45
RESOLUTION = 20_000
SEGMENT_LENGTH = 64
MIN_DIPC = 80
CGEN_DIR = Path('schrodit_data/conformations/ChromoGen/genome_wide/GM12878')


def distance_to_contact(distance):
    return torch.where(
        distance < R_C,
        0.5 * (1 + torch.tanh(SIGMA * (R_C - distance))),
        (R_C / distance) ** DECAY
    )


def compute_insulation_profile(contact_map, window=7):
    """Return IS profile (same formula as paper Eq.3)."""
    n = contact_map.shape[-1]
    ins = []
    for k in range(window, n - window):
        block = contact_map[k-window:k, k+1:k+1+window]
        ins.append(block.sum().log2().item())
    return np.array(ins)


def get_available_regions(config_ds, max_regions=None):
    if not CGEN_DIR.exists():
        raise FileNotFoundError(f'ChromoGen data not found at {CGEN_DIR}')
    candidates = []
    for f in CGEN_DIR.rglob('start_idx_*_cond_scale_1.0_rescaled_phi_0.0.pt'):
        chrom = f.parent.name.split('_')[-1]
        if chrom == 'X': continue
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


def load_pregenerated_coords(chrom, genomic_index):
    start_k = genomic_index // 1000
    files = [
        CGEN_DIR / f'chrom_{chrom}/start_idx_{start_k}_cond_scale_1.0_rescaled_phi_0.0.pt',
        CGEN_DIR / f'chrom_{chrom}/start_idx_{start_k}_cond_scale_5.0_rescaled_phi_8.0.pt',
    ]
    all_coords = None
    for fp in files:
        if not fp.exists(): continue
        coords = Conformations(fp, drop_invalid_conformations=True)
        if all_coords is None:
            all_coords = coords
        else:
            all_coords = all_coords.cat(coords)
    return all_coords


def preload_embeddings(embedding_dir, regions):
    cache = {}
    extracted_dir = Path(embedding_dir) / 'extracted'
    if extracted_dir.exists():
        for chrom, idx, _ in regions:
            fp = extracted_dir / str(chrom) / f'{idx}.pt'
            if fp.exists():
                cache[(str(chrom), idx)] = torch.load(fp, map_location='cpu', weights_only=True)
    else:
        import pickle, tarfile, io
        by_chrom = defaultdict(list)
        for chrom, idx, _ in regions:
            by_chrom[chrom].append(idx)
        for chrom, indices in by_chrom.items():
            tar_path = f'{embedding_dir}/chrom_{chrom}.tar.gz'
            if not os.path.exists(tar_path): continue
            idx_set = set(indices)
            with tarfile.open(tar_path, 'r:gz') as tar:
                for member in tar.getmembers():
                    f = tar.extractfile(member)
                    if f is None: continue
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
                    if not idx_set: break
    return cache


def compute_pcc(a, b):
    vx = a - a.mean()
    vy = b - b.mean()
    return ((vx * vy).sum() / (vx.norm() * vy.norm() + 1e-10)).item()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dit_model', type=str, default='results/dit_base/model-120.pt')
    parser.add_argument('--dipc_data', type=str, default='schrodit_data/dipc/processed_data.h5')
    parser.add_argument('--embedding_dir', type=str, default='schrodit_data/embeddings/GM12878/')
    parser.add_argument('--mcool', type=str, default='schrodit_data/hic/GM12878/GM12878_hg19_5kb.mcool')
    parser.add_argument('--n_regions', type=int, default=6)
    parser.add_argument('--n_samples', type=int, default=100)
    parser.add_argument('--cond_scales', type=str, default='1.0,0.0;5.0,8.0')
    parser.add_argument('--output', type=str, default='schrodit_results/insulation_profiles.png')
    parser.add_argument('--device', type=str, default='cuda')
    args = parser.parse_args()

    cond_scales = []
    for pair in args.cond_scales.split(';'):
        s, p = pair.split(',')
        cond_scales.append((float(s), float(p)))

    # Load data
    print('Loading data...', flush=True)
    config_ds = ConfigDataset(
        args.dipc_data, segment_length=SEGMENT_LENGTH, remove_diagonal=False,
        batch_size=0, normalize_distances=False, geos=None, organisms=None,
        cell_types=None, cell_numbers=None, chroms=None, replicates=None,
        shuffle=False, allow_overlap=True, two_channels=False, try_GPU=False,
        mean_dist_fp=None, mean_sq_dist_fp=None,
    )
    hic_dataset = HiCDataset(args.mcool, RESOLUTION) if HAS_HIC and args.mcool else None

    regions = get_available_regions(config_ds, max_regions=args.n_regions)
    print(f'  Selected {len(regions)} regions', flush=True)

    emb_cache = preload_embeddings(args.embedding_dir, regions)
    print(f'  Cached {len(emb_cache)} embeddings', flush=True)

    # Load DiT model
    print(f'Loading DiT model: {args.dit_model}', flush=True)
    evaluator = FastEvaluator(args.dit_model, device=args.device, use_cfg_batch=True)

    # Prepare figure
    n = len(regions)
    fig = plt.figure(figsize=(24, 6 * n))
    gs = gridspec.GridSpec(n, 5, width_ratios=[1, 1, 1, 1, 2.5], wspace=0.35, hspace=0.4)

    window = 7
    global_min, global_max = float('inf'), float('-inf')

    for idx, (chrom, genomic_index, n_dipc) in enumerate(regions):
        print(f'\nRegion {idx+1}/{n}: chr{chrom}:{genomic_index} ({n_dipc} Dip-C)', flush=True)
        emb = emb_cache.get((str(chrom), genomic_index))
        if emb is None:
            print(f'  No embedding, skipping', flush=True)
            continue

        # --- Dip-C ground truth ---
        result = config_ds.fetch_specific_coords(str(chrom), genomic_index)
        dipc_coords_tensor = result[1]
        dipc_coords = Conformations(dipc_coords_tensor.float())
        dipc_dists = dipc_coords.distances
        dipc_median = dipc_dists.median
        dipc_contact = distance_to_contact(dipc_median.values[0])
        dipc_ins = compute_insulation_profile(dipc_contact, window)

        # --- Hi-C experimental ---
        exp_contact = None
        exp_ins = None
        if hic_dataset is not None:
            nb = dipc_median.num_beads
            stop = genomic_index + nb * RESOLUTION
            try:
                hic_map = hic_dataset.fetch(str(chrom), genomic_index, stop, balance=True)
                exp_contact = hic_map.values.float().cpu()
                exp_ins = compute_insulation_profile(exp_contact, window)
            except Exception as e:
                print(f'  Hi-C error: {e}', flush=True)

        # --- DiT model ---
        all_dits_dists = []
        n_per_scale = args.n_samples // len(cond_scales)
        for scale, phi in cond_scales:
            dists = evaluator.sample(
                emb, n_samples=n_per_scale,
                cond_scale=scale, rescaled_phi=phi,
                batch_size=n_per_scale,
            )
            all_dits_dists.append(dists)
        dit_dists_raw = torch.cat(all_dits_dists, dim=0)
        dit_dist_obj = Conformations(dit_dists_raw.float())
        dit_median = dit_dist_obj.distances.median
        dit_contact = distance_to_contact(dit_median.values[0])
        dit_ins = compute_insulation_profile(dit_contact, window)

        # --- U-Net baseline (pregenerated) ---
        unet_contact = None
        unet_ins = None
        unet_coords = load_pregenerated_coords(chrom, genomic_index)
        if unet_coords is not None and len(unet_coords) >= 10:
            # Subsample to match n_samples
            if len(unet_coords) > args.n_samples:
                idx_sel = torch.randperm(len(unet_coords))[:args.n_samples]
                unet_coords = unet_coords[idx_sel]
            unet_dists = unet_coords.distances
            unet_median = unet_dists.median
            unet_contact = distance_to_contact(unet_median.values[0])
            unet_ins = compute_insulation_profile(unet_contact, window)

        # --- Compute PCCs ---
        dit_dipc_pcc = compute_pcc(torch.tensor(dit_ins), torch.tensor(dipc_ins)) if dipc_ins is not None else float('nan')
        unet_dipc_pcc = compute_pcc(torch.tensor(unet_ins), torch.tensor(dipc_ins)) if unet_ins is not None else float('nan')

        # --- PLOT ---
        x = np.arange(len(dit_ins)) + window  # genomic position offset

        # Col 0: DiT contact map
        ax0 = fig.add_subplot(gs[idx, 0])
        im0 = ax0.imshow(dit_contact.numpy(), cmap='YlOrRd', vmin=0, vmax=1, aspect='equal')
        ax0.set_title(f'DiT contact\nchr{chrom}:{genomic_index}', fontsize=9)
        ax0.set_xlabel('bin')

        # Col 1: U-Net contact map
        ax1 = fig.add_subplot(gs[idx, 1])
        if unet_contact is not None:
            im1 = ax1.imshow(unet_contact.numpy(), cmap='YlOrRd', vmin=0, vmax=1, aspect='equal')
            ax1.set_title('U-Net contact', fontsize=9)
        else:
            ax1.text(0.5, 0.5, 'N/A', ha='center', va='center', transform=ax1.transAxes)
            ax1.set_title('U-Net contact', fontsize=9)
        ax1.set_xlabel('bin')

        # Col 2: Dip-C contact map
        ax2 = fig.add_subplot(gs[idx, 2])
        im2 = ax2.imshow(dipc_contact.numpy(), cmap='YlOrRd', vmin=0, vmax=1, aspect='equal')
        ax2.set_title('Dip-C contact', fontsize=9)
        ax2.set_xlabel('bin')

        # Col 3: Hi-C contact map
        ax3 = fig.add_subplot(gs[idx, 3])
        if exp_contact is not None:
            im3 = ax3.imshow(exp_contact.numpy(), cmap='YlOrRd', vmin=0, vmax=exp_contact[exp_contact.isfinite()].max().item(), aspect='equal')
            ax3.set_title('Hi-C exp.', fontsize=9)
        else:
            ax3.text(0.5, 0.5, 'N/A', ha='center', va='center', transform=ax3.transAxes)
            ax3.set_title('Hi-C exp.', fontsize=9)
        ax3.set_xlabel('bin')

        # Col 4: IS profiles
        ax4 = fig.add_subplot(gs[idx, 4])
        ax4.plot(x, dit_ins, 'b-', alpha=0.8, linewidth=1.5, label=f'DiT (PCC={dit_dipc_pcc:.3f})')
        if unet_ins is not None:
            ax4.plot(x[:len(unet_ins)], unet_ins, 'g-', alpha=0.8, linewidth=1.5, label=f'U-Net (PCC={unet_dipc_pcc:.3f})')
        ax4.plot(x[:len(dipc_ins)], dipc_ins, 'r-', alpha=0.8, linewidth=1.5, label='Dip-C')
        if exp_ins is not None:
            ax4.plot(x[:len(exp_ins)], exp_ins, 'k--', alpha=0.5, linewidth=1, label='Hi-C exp.')
        ax4.set_title(f'Insulation Score — chr{chrom}:{genomic_index}', fontsize=10)
        ax4.set_xlabel(f'Genomic bin (window={window})')
        ax4.set_ylabel('IS (log₂ sum)')
        ax4.legend(fontsize=8, loc='upper right')
        ax4.grid(True, alpha=0.3)

        print(f'  DiT InsPCC={dit_dipc_pcc:.4f}, U-Net InsPCC={unet_dipc_pcc:.4f}', flush=True)

    plt.suptitle('Insulation Score Profiles: DiT vs U-Net vs Dip-C vs Hi-C', fontsize=14, y=1.01)
    plt.tight_layout()

    out_path = Path(args.output)
    out_path.parent.mkdir(exist_ok=True, parents=True)
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f'\nFigure saved to {out_path}', flush=True)


if __name__ == '__main__':
    main()
