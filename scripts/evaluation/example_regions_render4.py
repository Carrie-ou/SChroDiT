"""4-column example-region render v2: dual-y-axis insulation panel.
Exp Hi-C IS and model IS use different references -> separate axes.
Left axis: model IS curves; right axis (mirrored): experimental IS (black).
New filenames fig_exreg4_* — existing 3-col figs untouched."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.signal import find_peaks

MODELS = [('deca', 'SChroDiT', '#0072B2'),
          ('unet', 'ChromoGen (U-Net)', '#E69F00'),
          ('dit', 'w/o DECA', '#999999')]

def as_map(t):
    return np.squeeze(torch.as_tensor(t).float().cpu().numpy())

in_dir = Path('schrodit_results/example_regions')
data = {}
for tag, _, _ in MODELS:
    d = torch.load(in_dir / f'exreg_{tag}.pt', map_location='cpu', weights_only=False)
    data[tag] = {r['chrom'] + ':' + str(r['start']): r for r in d['regions']}

for key in list(data['deca'].keys()):
    reg = {t: data[t][key] for t, _, _ in MODELS}
    chrom, start = reg['deca']['chrom'], reg['deca']['start']
    exp = as_map(reg['deca']['exp_hic']); n = exp.shape[-1]

    fig, axes = plt.subplots(2, 4, figsize=(15, 7.2),
                             gridspec_kw={'height_ratios': [3, 1.3]})
    panels = [('exp', 'Experimental Hi-C')] + [(t, lbl) for t, lbl, _ in MODELS]
    for col, (tag, label) in enumerate(panels):
        ax = axes[0, col]
        m = exp if tag == 'exp' else as_map(reg[tag]['model_hic'])
        finite = m[np.isfinite(m)]
        vmin, vmax = np.percentile(finite, [2, 98])
        ax.imshow(m, cmap='magma', vmin=vmin, vmax=vmax, origin='upper')
        ax.set_title(label, fontsize=11)
        if tag != 'exp':
            mt = reg[tag]['metrics']
            ax.text(0.03, 0.97,
                    f"InsPCC {mt['insulation_pcc']:.2f}\nsep8-15 {mt['contact_pcc_sep_8_15']:.2f}\n"
                    f"ContPCC {mt['contact_pcc_model']:.2f}",
                    transform=ax.transAxes, va='top', ha='left', fontsize=8,
                    bbox=dict(fc='white', ec='none', alpha=0.75))
        if col == 0:
            ax.set_ylabel('bead', fontsize=9)
        ax.set_xticks([]); ax.set_yticks([])

    for col in range(4):
        axes[1, col].remove()
    ax = fig.add_subplot(2, 1, 2)
    x = np.arange(n)
    # model-side curves on left axis
    lines, labels_ = [], []
    for tag, label, color in MODELS:
        ln, = ax.plot(x, as_map(reg[tag]['model_IS']), color=color, lw=1.6, label=label, alpha=0.95)
        lines.append(ln); labels_.append(label)
    ax.set_ylabel('model insulation score')
    ax2 = ax.twinx()
    exp_is = as_map(reg['deca']['exp_IS'])
    ln0, = ax2.plot(x, exp_is, color='k', lw=2.2, label='Experimental Hi-C', zorder=5)
    ax2.set_ylabel('experimental insulation score')
    lines.insert(0, ln0); labels_.insert(0, 'Experimental Hi-C')
    # experimental TAD boundaries = insulation minima (shared x)
    valid = np.isfinite(exp_is)
    peaks, _ = find_peaks(-np.where(valid, exp_is, 0))
    for p in peaks:
        ax.axvline(p, color='k', ls=':', lw=0.8, alpha=0.45)
    ax.set_xlabel('bead index (20 kb)')
    ax.legend(lines, labels_, fontsize=9, ncol=4, loc='upper center', frameon=False)
    ax.spines[['top']].set_visible(False); ax2.spines[['top']].set_visible(False)
    mb = n * 20 / 1000
    fig.suptitle(f'chr{chrom}:{start:,}\u2013{start + n * 20000:,} ({mb:.1f} Mb, {n} beads)', fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    stem = in_dir / f'fig_exreg4_chr{chrom}_{start}'
    for fmt in ('png', 'pdf'):
        fig.savefig(f'{stem}.{fmt}', dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f'[render4v2] {stem}.png')
