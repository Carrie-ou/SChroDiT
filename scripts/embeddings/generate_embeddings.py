#!/usr/bin/env python
"""Generate EPCOT embeddings for SChroDiT training data.

Uses the EPCOT model weights from chromogen.pt (or epcot_final.pt) to embed
DNA sequence + DNase-seq data for each genomic region.

Usage (single chromosome):
    python scripts/generate_embeddings.py --chromosome 1

"""

import argparse
import time
from pathlib import Path

import pandas as pd
import torch
from tqdm import tqdm

from SChroDiT.model import EPCOT
from SChroDiT.data_utils import EPCOTInputLoader


def parse_args():
    p = argparse.ArgumentParser(description='Generate EPCOT embeddings')
    p.add_argument('--chromosome', type=str, required=True,
                   help='Chromosome to process (e.g., "1", "22", "X")')
    p.add_argument('--cell_type', type=str, default='GM12878')
    p.add_argument('--model_fp', type=str, default='data/chromogen.pt')
    p.add_argument('--alignment_fp', type=str,
                   default='data/outside_data/inputs/hg19.h5')
    p.add_argument('--bigwig_fp', type=str,
                   default='data/inputs/DNase-seq/GM12878.bigWig')
    p.add_argument('--indices_fp', type=str,
                   default='recreate_results/generate_data/EPCOT/my_dict.pickle')
    p.add_argument('--save_dir', type=str, default='data/embeddings/GM12878/')
    p.add_argument('--single_precision', action='store_true', default=True)
    p.add_argument('--double_precision', action='store_false',
                   dest='single_precision')
    p.add_argument('--batch_size', type=int, default=1,
                   help='Batch size for EPCOT inference')
    return p.parse_args()


def main():
    args = parse_args()

    chrom = args.chromosome
    dtype = torch.float if args.single_precision else torch.double

    # Output path
    save_dir = Path(args.save_dir)
    save_dir.mkdir(exist_ok=True, parents=True)
    save_fp = save_dir / f'chrom_{chrom}.tar.gz'
    if save_fp.exists():
        print(f'[WARN] {save_fp} already exists, will overwrite.')

    # Load start indices
    start_indices = pd.read_pickle(args.indices_fp)
    if chrom not in start_indices:
        raise ValueError(f'Chromosome "{chrom}" not in indices file. '
                         f'Available: {list(start_indices.keys())}')
    starts = sorted([int(s * 1000) for s, _ in start_indices[chrom]])
    print(f'Chromosome {chrom}: {len(starts)} regions', flush=True)

    # Load EPCOT
    print('Loading EPCOT model...', flush=True)
    t0 = time.time()
    data = torch.load(args.model_fp, map_location='cpu')
    epcot = EPCOT.from_dict(data).as_sequence_embedder()
    epcot.eval()
    epcot.to(dtype)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    epcot.to(device)
    print(f'EPCOT loaded in {time.time()-t0:.1f}s, device={device}', flush=True)

    # Load data
    print('Loading genome data...', flush=True)
    dl = EPCOTInputLoader(
        args.alignment_fp,
        args.bigwig_fp,
        resolution=1000,
        num_bins=1280,
        pad_size=300,
        chroms=[chrom],
        batch_size=1,
        shuffle=False,
        dtype=dtype,
        device=None,
        store_in_memory=True,
        bigWig_nan_to=0,
    )

    # Generate embeddings
    region_length = 1_300_000
    embeddings = {}
    t0 = time.time()

    with torch.no_grad():
        for start in tqdm(starts, desc=f'chr{chrom}'):
            x = dl.fetch(chrom, start)
            emb = epcot(x.to(dtype=dtype, device=device))
            embeddings[(region_length, chrom, start)] = emb.cpu()

    elapsed = time.time() - t0
    print(f'Generated {len(embeddings)} embeddings in {elapsed:.1f}s '
          f'({elapsed/len(embeddings):.3f}s/sample)', flush=True)

    # Save — note: column name 'Data' (capital D) to match EmbeddedRegions
    df = pd.DataFrame({'Data': embeddings})
    df.index = df.index.set_names(['Region_Length', 'Chromosome', 'Genomic_Index'])
    df.to_pickle(save_fp)
    print(f'Saved to {save_fp}', flush=True)


if __name__ == '__main__':
    main()
