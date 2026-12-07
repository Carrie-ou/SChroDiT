# SChroDiT

**SChroDiT: A Scalable Diffusion Transformer for Single-Cell Chromatin Conformation Generation**

English | [简体中文](README.zh-CN.md)

> **Status:** this repository is being prepared for public release. Pretrained checkpoints and
> additional data instructions will be added upon publication.

SChroDiT predicts single-cell 3D chromatin conformations from DNA sequence and chromatin
accessibility (DNase-seq). It pairs an EPCOT-based front-end for feature extraction with a
patch-based Diffusion Transformer (DiT) backbone for conformation generation.

## Overview

The pipeline has two stages:

1. **Front-end (EPCOT-based)** — `src/model/Embedder/` extracts per-segment features from DNA
   sequence + DNase-seq into embeddings.
2. **Diffusion backbone** — `src/model/Diffuser/` generates distance maps from the embeddings.

Key components:

- **DiT** (`DiT.py`) — patch tokenization of distance maps, position-resolved conditioning via
  cross-attention (PRC), genomic relative position bias (GRPB), AdaLN-Zero timestep modulation.
- **Parallel training** — METP ring tensor parallelism (`metp.py`) and Ulysses sequence
  parallelism (`sequence_parallel.py`) on top of data parallelism.
- **ChromoGen baseline** — the original U-Net backbone (`Unet.py`) and the legacy `ChromoGen`
  namespace are preserved for baseline comparison.
- `SChroDiT` (`src/model/SChroDiT.py`) — top-level model tying the two stages together.

## Installation

```bash
conda env create -f environment.yml   # creates the 'SChroDiT' environment
conda activate SChroDiT
pip install -e .
```

Python 3.12, PyTorch 2.6.0 (CUDA 12.1). Both `SChroDiT` and `ChromoGen` package names resolve to
`src/`: use `from SChroDiT...` in new code; the `ChromoGen...` namespace is kept for loading the
legacy baseline checkpoint.

## Data and checkpoints

Sequencing inputs follow the ChromoGen data pipeline. The public ChromoGen dataset (sequence
embeddings, conformations, and the pretrained U-Net baseline `chromogen.pt`) is preserved on
Zenodo: [https://zenodo.org/records/14218666](https://zenodo.org/records/14218666)

```bash
# examples — see the Zenodo record for the full file list
wget https://zenodo.org/records/14218666/files/chromogen.pt        # pretrained baseline (U-Net)
wget https://zenodo.org/records/14218666/files/embeddings.tar.gz   # GM12878 EPCOT embeddings
wget https://zenodo.org/records/14218666/files/outside_data.tar.gz # hg19.h5 + Dip-C data
```

- Genome assembly / DNase-seq source URLs used by the download utilities are listed in
  `src/_resources/download_links.json`.
- SChroDiT trained checkpoints: TODO (will be released on Zenodo).

## Quick start

A minimal end-to-end smoke test with the pretrained baseline (requires GPU; full version in
`scripts/testing/test_schrodit.py`):

```python
from ChromoGen.model.ChromoGen import ChromoGen

model = ChromoGen.from_file('data/chromogen.pt')
model.attach_data(
    alignment_filepath='data/inputs/hg19.h5',
    bigWig_filepath='data/inputs/DNase-seq/GM12878.bigWig',
    region_length=1_280_000, resolution=1000,
)
result = model.cuda()('chr6', 6000, samples_per_region=1,
                      cond_scales=[5.0], rescaled_phis=[8.0], silent=True)
print(result.compute_rg().item())   # radius of gyration
```

## Training and evaluation

All entry points are plain Python (use `torchrun` for multi-GPU); no scheduler-specific
submission scripts are included. See [`scripts/README.md`](scripts/README.md) and
[`scripts/template/README.md`](scripts/template/README.md):

```bash
# train the DiT-Base configuration
python scripts/training/train_ablation.py --config baseline \
    --config_fp schrodit_data/dipc/processed_data.h5 \
    --embedding_dir schrodit_data/embeddings/GM12878/ \
    --save_folder results/dit_base

# unified 8-metric evaluation
python scripts/evaluation/evaluate_unified.py --model results/dit_base/model-120.pt \
    --model_name dit_base --n_samples 200 --n_regions 50
```

## Repository structure

```
├── src/                 model code (SChroDiT + ChromoGen namespaces)
│   ├── model/           front-end, diffuser backbone, top-level model
│   ├── data_utils/      sequencing-input loaders
│   └── Conformations/   3D coordinates / distance maps / trajectories
├── scripts/             training, evaluation, embedding generation, analysis (see scripts/README.md)
├── environment.yml      conda environment
└── setup.py
```

## License

MIT — see [LICENSE](LICENSE). Portions of the code are adapted from third-party MIT-licensed
projects: ChromoGen (ZhangGroup-MITChemistry), denoising-diffusion-pytorch (lucidrains), EPCOT
(liu-bioinfo-lab), U-DiT, and ParaDySe. See `src/model/Diffuser/README.md` and per-file headers
for detailed attribution.

## Citation

To be added upon publication.
