#!/usr/bin/env python3

"""图1 前向数据 t=50 增量重跑（2026-09-18）：仅时间步 500→50，其余同 fig1_real_forward.py。

背景：t=500 的 ᾱ=0.492 使归一化空间信噪比 ~0.14，x_t 近乎纯噪声；t=50 的 ᾱ≈0.98，
信噪比 ≈1，结构清晰。交付与留档：eps_hat.npy 覆盖（旧 t=500 版 → eps_hat_t500.npy）；
x_t.npy 覆盖（旧版 → x_t_t500.npy，[0,1] 模型输入空间视图）；
记录 md 追加 t=50 段。自检 corr(ε̂, ε) > 0.5（t=50 预期 ≥0.9），不过即 exit 3。
"""

import math
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'scripts' / 'template'))

from eval_0531 import preload_embeddings
from SChroDiT.model.Diffuser.inference_utils import FastEvaluator
from SChroDiT.model.Diffuser.helper_functions import (
    normalize_to_neg_one_to_one, unnormalize_to_zero_to_one)
from SChroDiT.Conformations._Distances import Normalizer, Distances
from SChroDiT.Conformations._OrigamiTransform import OrigamiTransform

T = 50
SEED = 42
R_C, SIGMA, DECAY = 1.5, 3.72, 3.45
CKPT = 'results/full_600k/model-120.pt'
BUNDLE = REPO / 'schrodit_results/example_regions/exreg_deca.pt'
OUT_DIR = REPO / 'schrodit_results/example_regions/fig_attention'
RECORD = REPO / 'docs' / '2026-09-18-图1前向数据记录.md'


def inv_contact(C):
    upper = R_C - torch.atanh((2 * C - 1).clamp(-1 + 1e-12, 1 - 1e-12)) / SIGMA
    lower = R_C * (2 * C).clamp(min=1e-12) ** (-1.0 / DECAY)
    D = torch.where(C > 0.5, upper, lower)
    D = 0.5 * (D + D.transpose(0, 1))
    D.fill_diagonal_(0.)
    return D.clamp(min=0.)


def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.manual_seed(SEED)

    bundle = torch.load(BUNDLE, map_location='cpu', weights_only=False)
    reg = [r for r in bundle['regions'] if str(r['chrom']) == '2'][0]
    C = reg['dipc_hic'].double()
    assert C.shape == (64, 64)

    D = inv_contact(C)
    D01 = Normalizer().normalize(D.clone())
    folded = OrigamiTransform()(D01)
    assert folded.shape[-3:] == (2, 32, 32), f'folded {tuple(folded.shape)}'
    x0 = normalize_to_neg_one_to_one(folded).float().unsqueeze(0).to(device)  # (1,2,32,32)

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

    abar = float(gd.alphas_cumprod[T].item())
    eps = torch.randn_like(x0)                                   # seed 42 已设
    t_t = torch.tensor([T], device=device)
    x_t = gd.q_sample(x0, t_t, noise=eps)

    preds = evaluator._model_predictions(x_t, t_t, emb_batch, 1.0, 0.0)
    eps_hat = preds.pred_noise

    eh = eps_hat.detach().flatten().float().cpu().numpy()
    ef = eps.detach().flatten().float().cpu().numpy()
    corr = float(np.corrcoef(eh, ef)[0, 1])
    amp_std = float(eps_hat.std().item())
    amp_abs = float(eps_hat.abs().mean().item())
    print(f'[fig1:t50] ᾱ_t={abar:.6f}  eps_hat std={amp_std:.4f} mean|eps_hat|={amp_abs:.4f}  '
          f'corr={corr:+.4f}', flush=True)

    if not (corr > 0.5):
        print(f'[fig1:t50] SELF-CHECK FAILED: corr={corr:.3f} <= 0.5 — 停止，不产出交付物', flush=True)
        sys.exit(3)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for old_name, arch_name in (('eps_hat.npy', 'eps_hat_t500.npy'),
                                ('x_t.npy', 'x_t_t500.npy')):
        old = OUT_DIR / old_name
        if old.exists():
            old.rename(OUT_DIR / arch_name)
    np.save(OUT_DIR / 'eps_hat.npy', eps_hat[0].detach().float().cpu().numpy())

    # x_t 的 [0,1] 模型输入空间视图（unfold，不做 nm 反归一）
    xt01 = unnormalize_to_zero_to_one(x_t).cpu().double()
    dd = Distances(xt01)
    dd.unfold_()
    xt_real01 = dd.values[0].cpu().numpy()
    np.save(OUT_DIR / 'x_t.npy', xt_real01)
    print(f'[fig1:t50] x_t.npy ([0,1] 视图 64×64): min={xt_real01.min():.4f} max={xt_real01.max():.4f}', flush=True)

    section = f"""
## t=50 增量重跑（2026-09-18，脚本 fig1_real_forward_t50.py，作业 fig1fwd_t50）

背景：t=500 的 ᾱ=0.492 使归一化空间信噪比 ~0.14，x_t 近乎纯噪声；改用 t=50（其余全部不变：
seed 42、检查点 {CKPT}、chr2:42,640,000、EPCOT 冻结嵌入、cond_scale=1.0、构造链）。

| 项 | 值 |
|---|---|
| t | {T} |
| ᾱ_t | {abar:.6f} |
| √(1−ᾱ_t) | {math.sqrt(1. - abar):.6f} |
| Pearson corr(ε̂, ε) | {corr:+.4f}（阈值 0.5，t=50 预期 ≥0.9） |
| ε̂ 幅值 std / mean\\|ε̂\\| | {amp_std:.4f} / {amp_abs:.4f}（同 t=500 口径：≈ corr×std(ε)=1.0 为理论预期） |

交付与留档：`eps_hat.npy`（(2,32,32) 覆盖，旧 t=500 版 → `eps_hat_t500.npy`）；`x_t.npy`（64×64
**[0,1] 模型输入空间视图**覆盖，旧版 → `x_t_t500.npy`；上轮的 nm 重建未生效——输出实为 [0,1] 空间，
本轮起明确采用并标注 [0,1] 口径，nm 视图如需另按 Normalizer 链条专门生成）。注入与自检均在扩散空间。
"""
    with open(RECORD, 'a', encoding='utf-8') as f:
        f.write(section)
    print(f'[fig1:t50] 记录已追加 {RECORD}', flush=True)


if __name__ == '__main__':
    main()
