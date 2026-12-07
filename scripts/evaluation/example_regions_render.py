"""Render the example-region comparison figure (offline, no GPU needed).

Reads exreg_{deca,unet,dit}.pt produced by example_regions.py and renders, per
region, a figure: top row = 4 contact maps (Exp Hi-C | DECA | U-Net | dit_base),
bottom = insulation profiles with experimental TAD boundaries. Metrics in panel
titles come from the saved per-region metrics (recomputed on the same sample
batch shown in the figure).

Output: schrodit_results/example_regions/fig_exreg_chr<C>_<start>.{pdf,png}
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.signal import find_peaks

MODELS = [('deca', 'DECA (ours)', '#0072B2'),
          ('unet', 'U-Net', '#E69F00'),
          ('dit', 'DiT-Base', '#999999')]


def as_map(t):
    a = torch.as_tensor(t).float().cpu().numpy()
    return np.squeeze(a)


def render_region(reg_by_tag, out_dir, fmts=('png', 'pdf')):
    chrom = reg_by_tag['deca']['chrom']
    start = reg_by_tag['deca']['start']
    exp = as_map(reg_by_tag['deca']['exp_hic'])
    n = exp.shape[-1]

    fig, axes = plt.subplots(2, 4, figsize=(15, 7.2),
                             gridspec_kw={'height_ratios': [3, 1.3]})

    # --- Row 1: contact maps ---
    panels = [('exp', 'Experimental Hi-C', None)] + [(t, lbl, None) for t, lbl, _ in MODELS]
    for col, (tag, label, _) in enumerate(panels):
        ax = axes[0, col]
        m = exp if tag == 'exp' else as_map(reg_by_tag[tag]['model_hic'])
        finite = m[np.isfinite(m)]
        vmin, vmax = np.percentile(finite, [2, 98])
        im = ax.imshow(m, cmap='magma', vmin=vmin, vmax=vmax, origin='upper')
        ax.set_title(label, fontsize=11)
        if tag != 'exp':
            mt = reg_by_tag[tag]['metrics']
            ax.text(0.03, 0.97,
                    f"InsPCC {mt['insulation_pcc']:.2f}\nsep8-15 {mt['contact_pcc_sep_8_15']:.2f}\n"
                    f"ContPCC {mt['contact_pcc_model']:.2f}",
                    transform=ax.transAxes, va='top', ha='left', fontsize=8,
                    bbox=dict(fc='white', ec='none', alpha=0.75))
        if col == 0:
            ax.set_ylabel('bead', fontsize=9)
        ax.set_xticks([]); ax.set_yticks([])

    # --- Row 2: insulation profiles ---
    ax = axes[1, 0]
    for col in range(1, 4):
        axes[1, col].remove()
    ax = fig.add_subplot(2, 1, 2)
    x = np.arange(n)
    exp_is = as_map(reg_by_tag['deca']['exp_IS'])
    ax.plot(x, exp_is, color='k', lw=2.2, label='Experimental Hi-C', zorder=5)
    for tag, label, color in MODELS:
        ax.plot(x, as_map(reg_by_tag[tag]['model_IS']), color=color, lw=1.5,
                label=label, alpha=0.9)
    # experimental TAD boundaries = insulation minima
    valid = np.isfinite(exp_is)
    peaks, _ = find_peaks(-np.where(valid, exp_is, 0))
    for p in peaks:
        ax.axvline(p, color='k', ls=':', lw=0.8, alpha=0.45)
    ax.set_xlabel('bead index (20 kb)')
    ax.set_ylabel('insulation score')
    ax.legend(fontsize=9, ncol=4, loc='upper center', frameon=False)
    ax.spines[['top', 'right']].set_visible(False)

    mb = n * 20 / 1000
    fig.suptitle(f'chr{chrom}:{start:,}–{start + n * 20000:,} ({mb:.1f} Mb, {n} beads)',
                 fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    stem = out_dir / f'fig_exreg_chr{chrom}_{start}'
    for fmt in fmts:
        fig.savefig(f'{stem}.{fmt}', dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f'[render] {stem}.png')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input_dir', default='schrodit_results/example_regions')
    args = ap.parse_args()

    in_dir = Path(args.input_dir)
    data = {}
    for tag, _, _ in MODELS:
        f = in_dir / f'exreg_{tag}.pt'
        d = torch.load(f, map_location='cpu', weights_only=False)
        data[tag] = {r['chrom'] + ':' + str(r['start']): r for r in d['regions']}

    keys = list(data['deca'].keys())
    for key in keys:
        render_region({t: data[t][key] for t, _, _ in MODELS}, in_dir)


if __name__ == '__main__':
    main()
