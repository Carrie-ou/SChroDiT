#!/usr/bin/env python3

"""图1 前向数据第三批（2026-09-18）：t=150 单点补充。

与 t250/t500 批次（fig1_forward_batch2.py）完全同协议、同 ε 流（seed 42）：
chr2:42640000 起 64 bin、results/full_600k/model-120.pt、cond_scale=1.0、
构造链 C→D→Normalizer→fold→[-1,1]、x_t = √ᾱ·x_0 + √(1−ᾱ)·ε。
t=150 不在 DDIM 网格上无妨（单次前向，不经采样器）。
交付 `t150/x_t.npy`（64×64 [0,1] 视图）与 `t150/eps_hat.npy`（(2,32,32)）。
"""

import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'scripts' / 'template'))

from eval_0531 import preload_embeddings
from SChroDiT.model.Diffuser.inference_utils import FastEvaluator
from SChroDiT.model.Diffuser.helper_functions import normalize_to_neg_one_to_one
from SChroDiT.Conformations._Distances import Normalizer, Distances
from SChroDiT.Conformations._OrigamiTransform import OrigamiTransform

BASE = REPO / 'schrodit_results/example_regions/fig_attention'
CKPT = 'results/full_600k/model-120.pt'
T = 150


def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    torch.manual_seed(42)
    bundle = torch.load(REPO / 'schrodit_results/example_regions/exreg_deca.pt',
                        map_location='cpu', weights_only=False)
    C = [r for r in bundle['regions'] if str(r['chrom']) == '2'][0]['dipc_hic'].double()
    upper = 1.5 - torch.atanh((2 * C - 1).clamp(-1 + 1e-12, 1 - 1e-12)) / 3.72
    lower = 1.5 * (2 * C).clamp(min=1e-12) ** (-1.0 / 3.45)
    D = torch.where(C > 0.5, upper, lower)
    D = 0.5 * (D + D.transpose(0, 1))
    D.fill_diagonal_(0.)
    D01 = Normalizer().normalize(D.clamp(min=0.).clone())
    folded = OrigamiTransform()(D01)
    assert folded.shape[-3:] == (2, 32, 32)
    x0 = normalize_to_neg_one_to_one(folded).float().unsqueeze(0).to(device)

    evaluator = FastEvaluator(CKPT, device=device, use_cfg_batch=True, use_step_cache=False)
    gd = evaluator.diffuser
    assert gd.objective == 'pred_noise', gd.objective

    emb_cache = preload_embeddings('schrodit_data/embeddings/GM12878/', [('2', 42640000, 0)])
    emb = emb_cache[('2', 42640000)]
    if emb.dim() == 2:
        emb = emb.unsqueeze(0)
    if emb.dim() == 3:
        emb = emb.unsqueeze(0)
    emb_batch = emb.to(device).float().expand(1, -1, -1, -1)

    torch.manual_seed(42)                     # 与 t250/t500 批次同 ε 流
    eps = torch.randn_like(x0)
    t_t = torch.tensor([T], device=device)
    x_t = gd.q_sample(x0, t_t, noise=eps)
    eps_hat = evaluator._model_predictions(x_t, t_t, emb_batch, 1.0, 0.0).pred_noise

    abar = float(gd.alphas_cumprod[T].item())
    corr = float(np.corrcoef(eps_hat.detach().flatten().float().cpu().numpy(),
                             eps.flatten().float().cpu().numpy())[0, 1])
    std = float(eps_hat.std().item())
    print(f'[b3] t={T}: ᾱ={abar:.6f}  corr={corr:+.4f}  eps_hat std={std:.4f}', flush=True)

    out = BASE / f't{T}'
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / 'eps_hat.npy', eps_hat[0].detach().float().cpu().numpy())
    dd = Distances((x_t.detach() + 1.).div(2.).cpu().double())
    dd.unfold_()
    np.save(out / 'x_t.npy', dd.values[0].cpu().numpy())

    section = f"""
## 第三批：t=150 单点补充（2026-09-18，脚本 fig1_forward_batch3.py，作业 fig1fwd_b3）

与 t250/t500 批次同协议、同 ε 流（seed 42）；t=150 不在 DDIM 网格上（单次前向，不经采样器）。

| t | ᾱ_t | corr(ε̂, ε) | ε̂ std | 参考：t=50 corr=0.6291 / std=1.0879；t=250 corr=0.9470 / std=0.9527 |
|---|---|---|---|---|
| 150 | {abar:.6f} | {corr:+.4f} | {std:.4f} | |

文件：`t150/` 子目录（x_t.npy=64×64 [0,1] 视图；eps_hat.npy=(2,32,32)）。
"""
    with open(REPO / 'docs' / '2026-09-18-图1前向数据记录.md', 'a', encoding='utf-8') as f:
        f.write(section)
    print('[b3] 记录已追加', flush=True)


if __name__ == '__main__':
    main()
