"""Sample example regions for the paper figure and save figure-ready artifacts.

Reuses the eval_0531 protocol EXACTLY (same FastEvaluator, same compute_hic /
compute_insulation calls, same mcool ground truth) but saves the per-region maps
and insulation tracks instead of only scalars, so the offline renderer
(example_regions_render.py) can build the 3-model comparison figure without GPUs.

Regions are given as --regions '[["2",42640000],...]' (chrom, start_idx) — pick
them from the seed-42 pool via the identity map in
schrodit_results/pool_regions_seed42_n100.pt (merged array order = rank0 even +
rank1 odd, verified against n_dipc vectors).

Output: <output_dir>/exreg_<tag>.pt  — {'regions': [per-region dict]}
  per-region dict: chrom, start, n_dipc, n_model,
                   exp_hic / dipc_hic / model_hic   (HiCMap .values tensors),
                   exp_IS / dipc_IS / model_IS      (insulation profiles, 1-D),
                   metrics (contact_pcc_model, contact_pcc_sep_*, insulation_pcc,
                            insulation_pcc_dipc — same functions as eval_0531)

Usage (single GPU, no DDP needed):
  python scripts/evaluation/example_regions.py --model results/dit_base_deca/model-120.pt \
      --tag deca --regions '[["2",42640000],["6",3320000],["12",102560000],["13",28480000]]'
"""
import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'template'))
from eval_0531 import (R_C, SIGMA, DECAY_RATE, RESOLUTION, MIN_DIPC,
                       load_config_dataset, preload_embeddings,
                       compute_contact_pcc, compute_contact_pcc_by_separation,
                       compute_insulation_score_pcc)

from SChroDiT import Conformations
from SChroDiT.model.Diffuser.inference_utils import FastEvaluator
from SChroDiT.data_utils import HiCDataset


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--tag', required=True)
    ap.add_argument('--regions', required=True, help='JSON list of [chrom, start_idx]')
    ap.add_argument('--n_samples', type=int, default=100)
    ap.add_argument('--cond_scales', type=str, default='1.0,0.0')
    ap.add_argument('--sampling_timesteps', type=int, default=None,
                    help='None = full DDPM-1000 (main-table protocol)')
    ap.add_argument('--dipc_data', default='schrodit_data/dipc/processed_data.h5')
    ap.add_argument('--embedding_dir', default='schrodit_data/embeddings/GM12878/')
    ap.add_argument('--mcool', default='schrodit_data/hic/GM12878/GM12878_hg19_5kb.mcool')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--output_dir', default='schrodit_results/example_regions')
    args = ap.parse_args()

    spec = [tuple(r) for r in json.loads(args.regions)]
    chroms = sorted({str(c) for c, _ in spec})
    print(f'[exreg:{args.tag}] regions: {spec}')

    config_ds = load_config_dataset(args.dipc_data, chroms=chroms)
    hic_dataset = HiCDataset(args.mcool, RESOLUTION)
    emb_cache = preload_embeddings(args.embedding_dir, [(str(c), s, 0) for c, s in spec])
    evaluator = FastEvaluator(args.model, device=args.device,
                              use_cfg_batch=True, use_step_cache=False)

    scales = []
    for pair in args.cond_scales.split(';'):
        s, p = pair.split(',')
        scales.append((float(s), float(p)))

    out_regions = []
    for chrom, start in spec:
        chrom, start = str(chrom), int(start)
        result = config_ds.fetch_specific_coords(chrom, start)
        if result is None or result[1] is None:
            raise RuntimeError(f'no DIPC data for {chrom}:{start}')
        _, dipc_coords = result
        n_dipc = dipc_coords.shape[0]
        assert n_dipc >= MIN_DIPC, f'{chrom}:{start} n_dipc={n_dipc} < {MIN_DIPC}'
        emb = emb_cache[(chrom, start)]

        all_dists = []
        n_per = args.n_samples // len(scales)
        for scale, phi in scales:
            d = evaluator.sample(emb, n_samples=n_per, cond_scale=scale,
                                 rescaled_phi=phi, batch_size=n_per,
                                 sampling_timesteps=args.sampling_timesteps)
            all_dists.append(d)
        model_raw = torch.cat(all_dists, dim=0)

        model_dists = Conformations(model_raw.float()).distances
        dipc_dists = Conformations(dipc_coords.float()).distances

        model_hic = model_dists.compute_hic(R_C, SIGMA, DECAY_RATE)
        dipc_hic = dipc_dists.compute_hic(R_C, SIGMA, DECAY_RATE)
        n_beads = model_hic.values.shape[-1]
        stop = start + n_beads * RESOLUTION
        exp_hic = hic_dataset.fetch(chrom, start, stop, balance=True)

        model_IS = model_hic.compute_insulation(window_size=7)
        dipc_IS = dipc_hic.compute_insulation(window_size=7)
        exp_IS = exp_hic.compute_insulation(window_size=7)

        dev = model_hic.values.device
        metrics = {
            'contact_pcc_model': compute_contact_pcc(model_hic.values.to(dev), exp_hic.values.to(dev)),
            'insulation_pcc': compute_insulation_score_pcc(model_IS, exp_IS),
            'insulation_pcc_dipc': compute_insulation_score_pcc(model_IS, dipc_IS),
        }
        metrics.update(compute_contact_pcc_by_separation(model_hic.values.to(dev), exp_hic.values.to(dev)))

        out_regions.append({
            'chrom': chrom, 'start': start, 'n_dipc': n_dipc, 'n_model': int(model_raw.shape[0]),
            'exp_hic': exp_hic.values.cpu(), 'dipc_hic': dipc_hic.values.cpu(),
            'model_hic': model_hic.values.cpu(),
            'exp_IS': exp_IS.cpu(), 'dipc_IS': dipc_IS.cpu(), 'model_IS': model_IS.cpu(),
            'metrics': {k: float(v) for k, v in metrics.items()},
        })
        print(f'[exreg:{args.tag}] {chrom}:{start:,} contPCC={metrics["contact_pcc_model"]:.3f} '
              f'sep8-15={metrics["contact_pcc_sep_8_15"]:.3f} insPCC={metrics["insulation_pcc"]:.3f}')

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({
        'regions': out_regions,
        'config': {'model': args.model, 'tag': args.tag, 'n_samples': args.n_samples,
                   'cond_scales': args.cond_scales, 'sampling_timesteps': args.sampling_timesteps},
    }, out_dir / f'exreg_{args.tag}.pt')
    print(f'[exreg:{args.tag}] saved {len(out_regions)} regions -> {out_dir}/exreg_{args.tag}.pt')


if __name__ == '__main__':
    main()
