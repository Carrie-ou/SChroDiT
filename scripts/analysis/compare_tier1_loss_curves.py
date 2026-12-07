#!/usr/bin/env python
"""Compare training loss curves of the three tier-1 long-range loss schemes vs dit_base.

Pure-CPU log analysis. Parses tqdm loss lines from multi-segment (resumed) training
logs, dedupes overlapping steps (later segment wins), and produces:
  1. schrodit_results/tier1_loss_curves.png         (full 0-600k + 0-100k zoom panels)
  2. schrodit_results/tier1_loss_curves_summary.json (per-run key statistics)

Logs use '\\r' (carriage return) as separator (tqdm); Python's universal-newlines
mode splits on '\\r' automatically when iterating lines, so streaming works.

Loss line format:
  loss: 0.9941:   0%|          | 0/600000 [00:00<?, ?it/s]
tqdm prints each value twice per step (set_description before update, and after
update). The first occurrence paired with counter N is the loss *of step N*
(after-update print); we keep the first occurrence per step within each segment.

Caveats (also stated in the conclusion doc):
  * loss curves != long-range quality; the tier-1 verdict comes from stratified
    contact PCC (sep>=8), not from these curves.
  * Absolute values are NOT cross-comparable except SepRamp vs dit_base:
    SepRamp normalizes mean(weight)=1 so its loss shares the baseline's scale,
    while MSL/FREQ contain additive auxiliary terms (higher terminal values by
    construction, not under-training).
"""

import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
LOG_DIR = ROOT / "logs"
OUT_PNG = ROOT / "schrodit_results" / "tier1_loss_curves.png"
OUT_JSON = ROOT / "schrodit_results" / "tier1_loss_curves_summary.json"

# Segments in chronological (job-id) order; later segments overwrite earlier on overlap.
RUNS = {
    "sepramp": {
        "files": ["sepramp_18990.log", "sepramp_19002.log", "sepramp_19060.log", "sepramp_19063.log"],
        "color": "#d62728",
        "label": "SepRamp (dist-ramp weight, mean(w)=1)",
    },
    "msl": {
        "files": ["msl_18991.log", "msl_19003.log", "msl_19061.log", "msl_19064.log"],
        "color": "#2ca02c",
        "label": "MSL (multi-scale aux loss)",
    },
    "freqloss": {
        "files": ["freqloss_18992.log", "freqloss_19004.log", "freqloss_19062.log", "freqloss_19065.log"],
        "color": "#9467bd",
        "label": "FREQ (freq-domain aux loss x0.5)",
    },
    "dit_base": {
        "files": ["train_dit_base.log"],
        "color": "#1f77b4",
        "label": "dit_base (no weighting)",
    },
}

LOSS_RE = re.compile(r"loss: ([0-9.eE+-]+):.*?\|\s*(\d+)/600000")
EMA_SPAN = 2000  # ~2000 steps


def parse_run(files):
    """Parse segments in order. Returns (steps ndarray sorted, losses ndarray).

    First occurrence per step within a segment (after-update tqdm print = loss of
    that step); later segments overwrite earlier ones in the overlap region.
    """
    step2loss = {}
    for fname in files:
        path = LOG_DIR / fname
        seen_this_segment = set()
        n_lines = 0
        with open(path, "r", encoding="utf-8", errors="replace") as fh:  # universal newlines splits \r
            for line in fh:
                if "loss:" not in line:
                    continue
                m = LOSS_RE.search(line)
                if m is None:
                    continue
                loss = float(m.group(1))
                step = int(m.group(2))
                if step in seen_this_segment:
                    continue
                seen_this_segment.add(step)
                step2loss[step] = loss
                n_lines += 1
        print(f"    {fname}: {n_lines} unique steps parsed")
    steps = np.array(sorted(step2loss.keys()), dtype=np.int64)
    losses = np.array([step2loss[s] for s in steps], dtype=np.float64)
    return steps, losses


def ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()


def main():
    curves = {}
    summary = {}

    for run, cfg in RUNS.items():
        print(f"[parse] {run}")
        steps, losses = parse_run(cfg["files"])
        s = pd.Series(losses, index=steps)
        s_ema = ema(s, EMA_SPAN)
        curves[run] = (steps, losses, s_ema.values)

        finite = np.isfinite(losses)
        last10k_mask = steps > steps.max() - 10_000
        last10k = losses[last10k_mask]
        summary[run] = {
            "files": cfg["files"],
            "n_points": int(len(steps)),
            "step_min": int(steps.min()),
            "step_max": int(steps.max()),
            "n_nonfinite": int((~finite).sum()),
            "final_loss_at_max_step": float(losses[-1]),
            "last_10k_mean": float(last10k.mean()),
            "last_10k_std": float(last10k.std()),
            "last_10k_max": float(last10k.max()),
            "last_10k_min": float(last10k.min()),
            "ema_final": float(s_ema.iloc[-1]),
        }
        print(
            f"    -> {len(steps)} pts, steps {steps.min()}..{steps.max()}, "
            f"final={losses[-1]:.4f}, last10k mean={last10k.mean():.4f}+-{last10k.std():.4f}, "
            f"nonfinite={(~finite).sum()}"
        )

    # Coverage sanity: no large holes (max gap between consecutive recorded steps).
    for run, (steps, _, _) in curves.items():
        gaps = np.diff(steps)
        summary[run]["max_step_gap"] = int(gaps.max()) if len(gaps) else 0
        assert steps.max() == 600000, f"{run}: does not reach 600k (max={steps.max()})"
        assert summary[run]["max_step_gap"] < 5000, f"{run}: hole of {gaps.max()} steps"

    # Steps for SepRamp to reach dit_base's terminal level (only meaningful comparison:
    # SepRamp mean(w)=1 normalization puts it on the same loss scale as dit_base).
    threshold = summary["dit_base"]["last_10k_mean"]
    se_steps, _, se_ema = curves["sepramp"]
    below = np.where(se_ema <= threshold)[0]
    steps_to_base_final = int(se_steps[below[0]]) if len(below) else None
    summary["sepramp"]["steps_to_reach_dit_base_final_ema"] = steps_to_base_final
    summary["sepramp"]["dit_base_final_threshold_last10k_mean"] = threshold
    # For context: when did dit_base itself reach its own terminal level.
    b_steps, _, b_ema = curves["dit_base"]
    below_b = np.where(b_ema <= threshold)[0]
    summary["dit_base"]["steps_to_reach_own_final_ema"] = int(b_steps[below_b[0]]) if len(below_b) else None

    summary["meta"] = {
        "ema_span_steps": EMA_SPAN,
        "dedup_rule": "first occurrence per step within segment; later segment overwrites on overlap",
        "note": "MSL/FREQ include additive auxiliary loss terms; absolute values not cross-comparable. "
        "Only SepRamp (mean weight normalized to 1) shares the dit_base loss scale.",
    }

    # ---- Plot ----
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    for ax, xlim, title in (
        (axes[0], (0, 600000), "Full training (0-600k steps)"),
        (axes[1], (0, 100000), "Zoom: first 100k steps"),
    ):
        for run, cfg in RUNS.items():
            steps, losses, s_ema = curves[run]
            # faint raw trace (downsampled) under the EMA curve
            sel = slice(None, None, 25)
            ax.plot(steps[sel], losses[sel], color=cfg["color"], alpha=0.12, lw=0.5, rasterized=True)
            ax.plot(
                steps,
                s_ema,
                color=cfg["color"],
                lw=1.8,
                label=f"{cfg['label']}  (final {summary[run]['last_10k_mean']:.4f})",
            )
        ax.set_xlim(*xlim)
        ax.set_xlabel("training step")
        ax.set_ylabel("loss")
        ax.set_title(title)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="upper right")
    axes[0].set_ylim(0, 0.35)  # clip the initial ~1.0 transient for readability of the tail
    axes[1].set_ylim(0, None)
    fig.suptitle(
        "Tier-1 long-range loss schemes vs dit_base (DiT-Base, 600k steps, EMA span=2000)\n"
        "Note: MSL/FREQ include additive aux terms - absolute values not cross-comparable; "
        "only SepRamp shares the dit_base loss scale (mean(w)=1)",
        fontsize=10,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    fig.savefig(OUT_PNG, dpi=150)
    print(f"[write] {OUT_PNG}")

    with open(OUT_JSON, "w") as fh:
        json.dump(summary, fh, indent=2)
    print(f"[write] {OUT_JSON}")


if __name__ == "__main__":
    main()
