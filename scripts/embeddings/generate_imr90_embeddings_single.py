#!/usr/bin/env python
"""Generate EPCOT embeddings for IMR-90, one chromosome at a time.

Usage:
    python generate_imr90_embeddings_single.py <chromosome>

    chromosome: 1-22 or X
"""

import sys, time
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, BASE)

if len(sys.argv) < 2:
    print('Usage: python generate_imr90_embeddings_single.py <chromosome>')
    sys.exit(1)

chrom = sys.argv[1]
if chrom != 'X':
    try:
        assert 1 <= int(chrom) <= 22
    except (ValueError, AssertionError):
        print(f'Invalid chromosome: {chrom}. Must be 1-22 or X')
        sys.exit(1)

import pandas as pd
import torch
from tqdm import tqdm

from SChroDiT.model import EPCOT
from SChroDiT.data_utils import EPCOTInputLoader

save_dir = Path(f'{BASE}/schrodit_data/embeddings/IMR90')
save_dir.mkdir(exist_ok=True, parents=True)
save_fp = save_dir / f'chrom_{chrom}.tar.gz'

if save_fp.exists():
    print(f'[SKIP] chr{chrom} already exists: {save_fp}', flush=True)
    sys.exit(0)

print(f'Loading EPCOT model for chr{chrom}...', flush=True)
data = torch.load(f'{BASE}/schrodit_data/models/chromogen.pt', map_location='cpu')
epcot = EPCOT.from_dict(data).as_sequence_embedder()
epcot.eval()
epcot.float()

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
epcot.to(device)
print(f'EPCOT loaded, device={device}', flush=True)

start_indices = pd.read_pickle(f'{BASE}/recreate_results/generate_data/EPCOT/my_dict.pickle')
starts = sorted([int(s * 1000) for s, _ in start_indices[chrom]])
print(f'chr{chrom}: {len(starts)} regions', flush=True)

dl = EPCOTInputLoader(
    f'{BASE}/schrodit_data/genome/hg19.h5',
    f'{BASE}/schrodit_data/dnase_seq/IMR90.bigWig',
    resolution=1000,
    num_bins=1280,
    pad_size=300,
    chroms=[chrom],
    batch_size=1,
    shuffle=False,
    dtype=torch.float,
    device=None,
    store_in_memory=True,
    bigWig_nan_to=0,
)

region_length = 1_300_000
embeddings = {}
t0 = time.time()

with torch.no_grad():
    for start in tqdm(starts, desc=f'chr{chrom}'):
        x = dl.fetch(chrom, start)
        emb = epcot(x.to(dtype=torch.float, device=device))
        embeddings[(region_length, chrom, start)] = emb.cpu()

elapsed = time.time() - t0

df = pd.DataFrame({'Data': embeddings})
df.index = df.index.set_names(['Region_Length', 'Chromosome', 'Genomic_Index'])
df.to_pickle(save_fp)
print(f'chr{chrom}: {len(starts)} embeddings in {elapsed:.0f}s ({elapsed/len(starts):.3f}s/sample) -> {save_fp}', flush=True)
