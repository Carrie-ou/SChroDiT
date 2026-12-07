"""Example-region render v5: overlay insulation panel.

Layout (rev2, per user decision): 4 contact maps on a shared log color scale,
then ONE full-width panel with all four insulation-score profiles overlaid on
a common z-scored axis — the primary reading is curve-vs-curve comparison
against the experimental reference, which separate per-model panels (rev1)
fragment.

0908 revision (writing-side, rebuilt after an accidental checkout):
- panel names moved BELOW the maps as one aligned row (an above-map title on
  the tick-bearing reference panel would be auto-raised and misalign);
- the reference panel (first map) carries the coordinate frame: y ticks on
  the left edge reading top-down, x ticks on the top edge reading left-right,
  so bead (0, 0) coincides at the top-left corner; the x-axis unit name sits
  above those tick numbers;
- the colorbar band (description above the bar, tick numbers below) lives
  between the map block and the curve block as their visual divider;
- the line legend is pinned to the top edge of the overlay panel it belongs
  to; the overlay x-axis is 0-based (xlim 0..n-1, ticks include 0) to match
  the map coordinates. Insulation profiles span the inner 50 beads (the
  score is undefined within 7 beads of a window edge — protocol, not data
  loss).

vs render4 (fig_exreg4_*):
- shared log color scale across the four maps + colorbar (render4 normalized
  each panel independently, so intensities were not comparable across models);
- z-scored overlay on one common axis replaces render4's dual left/right
  axes, whose crossings depended on the two independent ranges;
- fonts sized for ~6.9 in \\textwidth reproduction (render4 shrank to ~0.45x,
  i.e. ~4 pt annotation text in print);
- w/o DECA dash-coded for grayscale-print robustness; legend outside the
  curve panel (render4's legend overlapped the curves);
- fixed canvas (no bbox_inches='tight') so every region PDF has identical
  geometry and the rows stack cleanly.

New filenames fig_exreg5_* — existing fig_exreg4_* untouched."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, PowerNorm
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
import numpy as np
import torch
from scipy.signal import find_peaks

MODELS = [('deca', 'SChroDiT', '#2E86AB', '-'),
          ('unet', 'ChromoGen', '#E69F00', '-'),
          ('dit', 'SChroDiT w/o DHS', '#999999', '--')]
PANELS = [('exp', 'Experimental Hi-C', 'k', '-')] + MODELS

BOUND = '#66CCEE'  # TAD-boundary marks: cyan holds contrast on both ends of
#  the magma map (magma contains no cyan hues; white washes out on the
#  bright diagonal, black vanishes in the dark off-diagonal)

LOG_SCALE = True  # LogNorm across the shared vmin/vmax (Hi-C convention)

in_dir = Path('schrodit_results/example_regions')
out_dir = Path('schrodit_results/example_regions')

plt.rcParams.update({
    'font.size': 7.5,
    'axes.linewidth': 0.6,
    'xtick.major.width': 0.6,
    'ytick.major.width': 0.6,
})


def as_map(t):
    return np.squeeze(torch.as_tensor(t).float().cpu().numpy())


def zscore(v):
    v = np.asarray(v, dtype=float)
    return (v - np.nanmean(v)) / np.nanstd(v)


def render_region(reg, panel_label):
    exp = as_map(reg['deca']['exp_hic'])
    n = exp.shape[-1]
    x = np.arange(n)

    maps = {tag: (as_map(reg['deca']['dipc_hic']) if tag == 'exp'
                  else as_map(reg[tag]['model_hic']))
            for tag, _, _, _ in PANELS}
    # panel (a) shows the single-cell Dip-C ground truth (dipc_hic), whose
    # intensity normalization matches the model maps (diagonal = 1); the
    # balanced bulk reference (exp_hic) sits an order of magnitude lower and
    # rendered near-black on the shared scale. Curves/metrics stay on exp_IS
    # / exp_hic — the reference the tabulated InsPCC/ContPCC are computed
    # against.

    # fixed round limits shared by every region and figure: vmax = 1 is the
    # diagonal self-contact anchor (model and Dip-C maps are diagonal-
    # normalized to 1 by construction), vmin = 0.01 is a decade floor.
    # Replaces per-region 2/98-percentile limits, which made the chr2 and
    # chr6 rows differ slightly and contradicted the caption's "one shared
    # log intensity scale"; the geometric-mean middle tick becomes exactly
    # 0.1 at 50% of the bar.
    vmin, vmax = 0.01, 1.0
    norm = (LogNorm(vmin=vmin, vmax=vmax) if LOG_SCALE
            else PowerNorm(0.5, vmin=vmin, vmax=vmax))

    profiles = {tag: zscore(as_map(reg['deca']['exp_IS']) if tag == 'exp'
                            else as_map(reg[tag]['model_IS']))
                for tag, _, _, _ in PANELS}
    zlo = min(np.nanmin(p) for p in profiles.values())
    zhi = max(np.nanmax(p) for p in profiles.values())
    pad = 0.10 * (zhi - zlo)

    # experimental TAD boundaries = insulation minima (shared x). A minimum
    # needs valid neighbors on BOTH sides: the first/last valid beads
    # register as minima against the zero-padded NaN region (one-sided
    # artifacts, e.g. a 0.003 "dip" at chr6 bead 56)
    exp_raw = as_map(reg['deca']['exp_IS'])
    valid = np.isfinite(exp_raw)
    fv, lv = np.where(valid)[0][[0, -1]]
    peaks, _ = find_peaks(-np.where(valid, exp_raw, 0))
    peaks = [p for p in peaks if fv < p < lv]

    fig = plt.figure(figsize=(7.05, 4.65))
    # 3 rows: maps / colorbar band / insulation overlay. Tightened margins
    # (top/bottom/left hold only the text they must), rows sized so the maps
    # stay square and no element dangles into a neighbor; hspace 0.26 is the
    # floor for the maps-band gap (name row below the maps + band description
    # above the bar) and the band-curves gap (legend above the curves panel).
    gs = GridSpec(3, 4, figure=fig,
                  height_ratios=[1.0, 0.282, 1.0],
                  left=0.046, right=0.99, top=0.923, bottom=0.10,
                  wspace=0.14, hspace=0.26)

    im = None
    for col, (tag, label, color, _ls) in enumerate(PANELS):
        ax = fig.add_subplot(gs[0, col])
        im = ax.imshow(maps[tag], cmap='magma', norm=norm, origin='upper',
                       interpolation='nearest',
                       extent=(0, n, n, 0))  # edge coords: bead 0 = top-left
        # pixel (matplotlib's default is pixel-center, which insets both
        # zero ticks half a pixel and keeps them from meeting at the corner)
        # panel names live UNDER the maps as one aligned row (between the
        # maps and the colorbar band) — an above-map title would be
        # auto-raised on the tick-bearing panel and break the alignment
        ax.set_xlabel(label, fontsize=8, color=color, labelpad=1)
        if col == 0:
            # coordinate reference for all four maps: bead (0, 0) sits at the
            # TOP-LEFT (origin='upper') — y ticks read top-down on the left
            # edge, x ticks read left-right on the top edge so both zeros
            # coincide in that corner (unit lives in the y label)
            ax.set_xticks([0, 20, 40, 60])
            ax.set_yticks([0, 20, 40, 60])
            ax.tick_params(labelsize=6.5, length=2, width=0.6, pad=1.5)
            ax.xaxis.set_ticks_position('top')
            ax.xaxis.set_label_position('bottom')
            ax.set_ylabel('Bead index (20 kb)', fontsize=7, labelpad=1.5)
        else:
            ax.set_xticks([]), ax.set_yticks([])
        if tag != 'exp':
            mt = reg[tag]['metrics']
            ax.text(0.04, 0.965,
                    f"InsPCC {mt['insulation_pcc']:.2f}\n"
                    f"ContPCC {mt['contact_pcc_model']:.2f}\n"
                    f"sep 8\u201315 {mt['contact_pcc_sep_8_15']:.2f}",
                    transform=ax.transAxes, va='top', ha='left', fontsize=6.5,
                    linespacing=1.25,
                    bbox=dict(fc='white', ec='none', alpha=0.78, pad=1.5))
        for s in ax.spines.values():
            s.set_visible(False)

    # boundary crosses on the REFERENCE map only: the contact matrix is
    # symmetric, so a boundary at bead k is both a column and a row edge —
    # vertical + horizontal dotted lines meeting at the diagonal corner (k+0.5
    # = bead-center coords under the edge-coordinate extent)
    axa = fig.axes[0]
    for p in peaks:
        axa.axvline(p + 0.5, color=BOUND, ls=':', lw=0.8, alpha=0.95,
                    zorder=2.5)
        axa.axhline(p + 0.5, color=BOUND, ls=':', lw=0.8, alpha=0.95,
                    zorder=2.5)

    # x-axis unit name above the reference panel's top tick numbers — the
    # top edge was freed by moving the panel names below the maps
    apos = fig.axes[0].get_position()
    fig.text(apos.x0, apos.y1 + 0.039, 'Bead index (20 kb)',
             fontsize=7, va='bottom', ha='left')

    # colorbar band between the blocks: description above the bar, the bar,
    # tick numbers below — each element on its own line
    cax = fig.add_subplot(gs[1, :])
    cpos = cax.get_position()
    cax.set_position((cpos.x0, cpos.y0 + cpos.height * 0.40,
                      cpos.width, cpos.height * 0.30))
    cb = fig.colorbar(im, cax=cax, orientation='horizontal')
    # middle tick at the geometric mean — it sits at 50% of a log bar; the
    # linear mid would land near 85% and read as misplaced
    geo = float(np.sqrt(vmin * vmax))
    cb.set_ticks([vmin, geo, vmax])
    cb.ax.tick_params(labelsize=6.5, pad=1.5)
    cb.ax.set_xticklabels([f'{t:.2g}' for t in [vmin, geo, vmax]])
    # frameless: the rasterized gradient anchors ~0.3-0.9 pt off any outline,
    # so drop the outline instead of fighting the offset
    cb.outline.set_visible(False)
    cpos = cax.get_position()
    scale_desc = ('log intensity scale' if LOG_SCALE
                  else 'power-law scale ($\\gamma{=}0.5$)')
    fig.text(cpos.x0, cpos.y1 + 0.008,
             f'Contact intensity, shared across all panels ({scale_desc})',
             fontsize=7, va='bottom', ha='left')

    # overlay panel: all four z-scored profiles on one common axis; x + 0.5
    # puts bead centers on the same physical positions as the map pixels
    # (edge-coordinate extent), so curves, TAD lines, and map crosses align
    axc = fig.add_subplot(gs[2, :])
    for tag, _label, color, ls in PANELS:
        axc.plot(x + 0.5, profiles[tag], color=color, ls=ls,
                 lw=1.8 if tag == 'exp' else 1.4,
                 zorder=5 if tag == 'exp' else 3)
    for p in peaks:
        axc.axvline(p + 0.5, color=BOUND, ls=':', lw=0.8, alpha=0.95,
                    zorder=1)
    axc.set_xlim(0, n)
    axc.set_ylim(zlo - pad, zhi + pad)
    axc.set_xticks([0, 10, 20, 30, 40, 50, 60])
    axc.tick_params(labelsize=6.5, pad=1.5)
    axc.set_xlabel('Bead index (20 kb)', fontsize=7, loc='right')
    axc.set_ylabel('Insulation (z-score)', fontsize=7)
    axc.set_yticks([-2, -1, 0, 1, 2])
    axc.spines[['top', 'right']].set_visible(False)

    # line legend pinned just above the overlay panel it belongs to; the
    # fifth entry keys the cyan dotted boundary marks in BOTH panels
    handles = [Line2D([], [], color=color, ls=ls, lw=1.5)
               for _, _, color, ls in PANELS]
    handles.append(Line2D([], [], color=BOUND, ls=':', lw=1.2))
    labels = [lab for _, lab, _, _ in PANELS] + ['TAD boundary (Hi-C)']
    axc.legend(handles, labels, ncol=5,
               fontsize=7, frameon=False, loc='lower center',
               bbox_to_anchor=(0.5, 1.005), handlelength=1.8,
               columnspacing=1.4, handletextpad=0.5)

    # sub-figure label at the bottom-center spot the x-axis title vacated
    # (the title moved to the right end via loc='right'): letter + region
    # coordinates, so the caption no longer has to carry them
    fig.text(0.5, 0.018, panel_label, va='center', ha='center',
             fontsize=7.5, fontweight='bold')

    return fig


REGION_LABELS = {'2:42640000': '(a) chr2: 42.64\u201343.92 Mb',
                 '6:3320000': '(b) chr6: 3.32\u20134.60 Mb',
                 '12:102560000': '(a) chr12: 102.56\u2013103.84 Mb',
                 '13:28480000': '(b) chr13: 28.48\u201329.76 Mb'}


def main():
    data = {}
    for tag, _, _, _ in MODELS:
        d = torch.load(in_dir / f'exreg_{tag}.pt', map_location='cpu',
                       weights_only=False)
        data[tag] = {r['chrom'] + ':' + str(r['start']): r for r in d['regions']}

    for key in sorted(data['deca'].keys()):
        reg = {t: data[t][key] for t, _, _, _ in MODELS}
        chrom, start = reg['deca']['chrom'], reg['deca']['start']
        fig = render_region(reg, REGION_LABELS[f'{chrom}:{start}'])
        stem = out_dir / f'fig_exreg5_chr{chrom}_{start}'
        fig.savefig(f'{stem}.pdf')
        fig.savefig(f'{stem}.png', dpi=300)
        plt.close(fig)
        print(f'[render5] {stem}.png')


if __name__ == '__main__':
    main()
