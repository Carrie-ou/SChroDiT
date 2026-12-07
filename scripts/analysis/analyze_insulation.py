#!/usr/bin/env python
"""Analyze why InsPCC is negative for DiT models.

Compare insulation profiles between model predictions and ground truth
for representative positive/negative InsPCC regions.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
os.chdir(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import torch
import numpy as np

R_C = 1.5
SIGMA = 3.72
DECAY = 3.45

def distance_to_contact(d):
    return torch.where(d < R_C, 0.5*(1+torch.tanh(SIGMA*(R_C-d))), (R_C/d)**DECAY)

def compute_insulation_curve(contact, window=7):
    n = contact.shape[-1]
    ins = []
    for k in range(window, n-window):
        ins.append(contact[k-window:k, k+1:k+1+window].sum().log2().item())
    return np.array(ins)

# Load results
models = {
    'Small ps=1 (80k)': 'schrodit_results/results_small_ps1_80k_fast.pt',
    'E13 ps=1 (40k)': 'schrodit_results/results_e13_shallow_base_ps1_40k_fast.pt',
}

for model_name, fpath in models.items():
    data = torch.load(fpath, map_location='cpu')
    ins_pcc = data['results']['insulation_pcc']

    vals = ins_pcc.tolist()
    indexed = [(i, v) for i, v in enumerate(vals) if np.isfinite(v)]
    indexed.sort(key=lambda x: x[1])

    worst_idx = indexed[0][0]
    best_idx = indexed[-1][0]
    mid_idx = indexed[len(indexed)//2][0]

    print(f"\n=== {model_name} ===")
    print(f"Worst region: idx={worst_idx}, InsPCC={vals[worst_idx]:.3f}")
    print(f"Best region:  idx={best_idx}, InsPCC={vals[best_idx]:.3f}")
    print(f"Mid region:   idx={mid_idx}, InsPCC={vals[mid_idx]:.3f}")

    # Distribution analysis
    pos = [v for v in vals if np.isfinite(v) and v >= 0]
    neg = [v for v in vals if np.isfinite(v) and v < 0]
    print(f"Positive: {len(pos)} regions, mean={np.mean(pos):.3f}")
    print(f"Negative: {len(neg)} regions, mean={np.mean(neg):.3f}")

    # Check if there's a pattern with n_dipc
    n_dipc = data['results']['n_dipc']
    if isinstance(n_dipc, torch.Tensor):
        n_dipc = n_dipc.tolist()
    if isinstance(n_dipc, (list, tuple)):
        # Correlation between n_dipc and InsPCC
        from scipy.stats import spearmanr
        valid_mask = [np.isfinite(v) for v in vals]
        nd = [n_dipc[i] for i in range(len(vals)) if valid_mask[i]]
        ip = [vals[i] for i in range(len(vals)) if valid_mask[i]]
        if len(nd) > 5:
            corr, pval = spearmanr(nd, ip)
            print(f"Spearman(n_dipc, InsPCC): r={corr:.3f}, p={pval:.4f}")

# Compare with U-Net
print("\n=== U-Net baseline ===")
f = 'eval_final/results/results_unet_baseline.pt'
data = torch.load(f, map_location='cpu')
ins_pcc = data['results']['insulation_pcc']
vals = ins_pcc.tolist()
pos = [v for v in vals if np.isfinite(v) and v >= 0]
neg = [v for v in vals if np.isfinite(v) and v < 0]
print(f"Positive: {len(pos)} regions, mean={np.mean(pos):.3f}")
print(f"Negative: {len(neg)} regions, mean={np.mean(neg):.3f}")
print(f"Overall mean: {np.mean([v for v in vals if np.isfinite(v)]):.3f}")
