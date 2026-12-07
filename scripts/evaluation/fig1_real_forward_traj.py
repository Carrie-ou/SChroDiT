#!/usr/bin/env python3

"""图1 DDIM 去噪轨迹（2026-09-18，t50 增量的后续）。

从 t=50 的真实 x_t（构造链同 fig1_real_forward_t50.py）出发，时间步
t = [50, 40, 30, 20, 10, 0]，对相邻对做 DDIM 确定性更新（eta=0）：
  ε̂ᵢ    = 前向一次 _model_predictions(x_tᵢ, tᵢ, cond, 1.0, 0.0).pred_noise
  x0̂ᵢ   = (x_tᵢ − √(1−ᾱ_tᵢ)·ε̂ᵢ) / √ᾱ_tᵢ
  x_tᵢ₊₁ = √ᾱ_tᵢ₊₁·x0̂ᵢ + √(1−ᾱ_tᵢ₊₁)·ε̂ᵢ
交付：
  x_traj.npy  (6,64,64)  每帧的 [0,1] 空间 unfold 视图（首帧=t50 x_t，末帧=t0 预测）
  eps_traj.npy (5,2,32,32) 每步 ε̂（t=50,40,30,20,10）
  记录 md 追加每步 ᾱ / ε̂ 幅值 / corr(x0̂ᵢ, D)（应逐步上升）
自检：末帧视图与真实 D 的 Pearson 相关须明显高于首帧（不升反降即 exit 3）。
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

SEED = 42
R_C, SIGMA, DECAY = 1.5, 3.72, 3.45
CKPT = 'results/full_600k/model-120.pt'
BUNDLE = REPO / 'schrodit_results/example_regions/exreg_deca.pt'
OUT_DIR = REPO / 'schrodit_results/example_regions/fig_attention'
RECORD = REPO / 'docs' / '2026-09-18-图1前向数据记录.md'
TIMESTEPS = [50, 40, 30, 20, 10, 0]


def inv_contact(C):
    upper = R_C - torch.atanh((2 * C - 1).clamp(-1 + 1e-12, 1 - 1e-12)) / SIGMA
    lower = R_C * (2 * C).clamp(min=1e-12) ** (-1.0 / DECAY)
    D = torch.where(C > 0.5, upper, lower)
    D = 0.5 * (D + D.transpose(0, 1))
    D.fill_diagonal_(0.)
    return D.clamp(min=0.)


def to_view(x_diff):
    """[-1,1] 折叠帧 → [0,1] unfold 64×64 视图（模型输入空间）。"""
    dd = Distances(unnormalize_to_zero_to_one(x_diff).cpu().double())
    dd.unfold_()
    return dd.values[0].cpu().numpy()


def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.manual_seed(SEED)

    bundle = torch.load(BUNDLE, map_location='cpu', weights_only=False)
    reg = [r for r in bundle['regions'] if str(r['chrom']) == '2'][0]
    C = reg['dipc_hic'].double()
    assert C.shape == (64, 64)

    D_real = inv_contact(C)                       # 真实 D（nm，64×64）—— 相关性参照
    D01 = Normalizer().normalize(D_real.clone())
    folded = OrigamiTransform()(D01)
    x0 = normalize_to_neg_one_to_one(folded).float().unsqueeze(0).to(device)  # (1,2,32,32)

    evaluator = FastEvaluator(CKPT, device=device, use_cfg_batch=True, use_step_cache=False)
    gd = evaluator.diffuser
    assert gd.objective == 'pred_noise', gd.objective
    abar = gd.alphas_cumprod

    emb_cache = preload_embeddings('schrodit_data/embeddings/GM12878/', [('2', 42640000, 0)])
    emb = emb_cache[('2', 42640000)]
    if emb.dim() == 2:
        emb = emb.unsqueeze(0)
    if emb.dim() == 3:
        emb = emb.unsqueeze(0)
    emb_batch = emb.to(device).float().expand(1, -1, -1, -1)

    # t=50 的 x_t（与 fig1_real_forward_t50.py 完全一致：同 seed、同构造链）
    x = gd.q_sample(x0, torch.tensor([TIMESTEPS[0]], device=device),
                    noise=torch.randn_like(x0))

    # 参照系说明：Normalizer 的双重 sigmoid 归一使 D01 与 nm-D 的线性相关天然≈0，
    # 去噪进度必须在**归一化空间**度量（D01 的 unfold 视图为模型真实目标表征）。
    d_ref = D01.cpu().numpy().flatten()
    d_ref_nm = D_real.cpu().numpy().flatten()
    views, eps_rows, log_rows = [], [], []
    views.append(to_view(x))                       # 首帧：t=50 x_t 视图
    corr_first = float(np.corrcoef(views[0].flatten(), d_ref)[0, 1])

    with torch.no_grad():
        for i, t_cur in enumerate(TIMESTEPS[:-1]):
            t_nxt = TIMESTEPS[i + 1]
            t_c = torch.tensor([t_cur], device=device)
            preds = evaluator._model_predictions(x, t_c, emb_batch, 1.0, 0.0)
            eps_hat = preds.pred_noise
            ac, an = float(abar[t_cur]), float(abar[t_nxt])
            x0_pred = (x - math.sqrt(1. - ac) * eps_hat) / math.sqrt(ac)
            corr_x0 = float(np.corrcoef(
                to_view(x0_pred).flatten(), d_ref)[0, 1])
            x = math.sqrt(an) * x0_pred + math.sqrt(1. - an) * eps_hat
            eps_rows.append(eps_hat[0].detach().float().cpu().numpy())
            views.append(to_view(x))
            log_rows.append((t_cur, t_nxt, ac, an, float(eps_hat.std().item()),
                             corr_x0))
            print(f'[traj] t={t_cur:3d}->{t_nxt:3d}  ᾱ={ac:.6f}→{an:.6f}  '
                  f'eps_hat std={float(eps_hat.std().item()):.4f}  '
                  f'corr(x0̂,D01)={corr_x0:+.4f}', flush=True)

    x_traj = np.stack(views, axis=0)               # (6,64,64)
    eps_traj = np.stack(eps_rows, axis=0)          # (5,2,32,32)
    corr_last = float(np.corrcoef(views[-1].flatten(), d_ref)[0, 1])
    corr_first_nm = float(np.corrcoef(views[0].flatten(), d_ref_nm)[0, 1])
    corr_last_nm = float(np.corrcoef(views[-1].flatten(), d_ref_nm)[0, 1])
    print(f'[traj] 首帧 corr(x_t50, D01)={corr_first:+.4f}  末帧 corr(x̂0, D01)={corr_last:+.4f}', flush=True)
    print(f'[traj] （nm 空间参照因 Normalizer 非仿射压缩天然≈0，不作为判据：'
          f'首帧 {corr_first_nm:+.4f} / 末帧 {corr_last_nm:+.4f}）', flush=True)

    if not (corr_last > corr_first):
        print(f'[traj] SELF-CHECK FAILED: 末帧相关 {corr_last:.3f} 未高于首帧 {corr_first:.3f} — 停止', flush=True)
        sys.exit(3)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.save(OUT_DIR / 'x_traj.npy', x_traj)
    np.save(OUT_DIR / 'eps_traj.npy', eps_traj)

    rows = '\n'.join(
        f'| {tc}→{tn} | {ac:.6f}→{an:.6f} | {s:.4f} | {cx:+.4f} |'
        for tc, tn, ac, an, s, cx in log_rows)
    section = f"""
## DDIM 去噪轨迹（2026-09-18，脚本 fig1_real_forward_traj.py，作业 fig1fwd_traj）

从 t=50 真实 x_t（同 fig1_real_forward_t50.py 构造链与 seed）出发，t=[50,40,30,20,10,0]
DDIM 确定性更新（eta=0；x0̂ 未 clamp）。条件/检查点/seed 与 t50 版一致。

**参照系**：去噪进度在**归一化空间**度量（corr vs D01——Normalizer 逐分离度归一的 64×64
距离图，即模型的真实目标表征）。注意 nm 空间的 D 与 D01 线性相关天然≈0（双重 sigmoid
压缩非仿射），不能用 nm-D 做相关性判据。

| 步 | ᾱ（cur→next） | ε̂ std | corr(x0̂ᵢ, D01) |
|---|---|---|---|
{rows}

- 首帧视图 corr(x_t50, D01) = {corr_first:+.4f}；末帧视图 corr(x̂0, D01) = {corr_last:+.4f}
- nm 空间参考值（仅备注，不作判据）：首帧 {corr_first_nm:+.4f} / 末帧 {corr_last_nm:+.4f}
- 交付：`x_traj.npy` ({x_traj.shape}，[0,1] unfold 视图)、`eps_traj.npy` ({eps_traj.shape}，t=50/40/30/20/10 的 ε̂)
- 自检：末帧相关高于首帧 ✅
"""
    with open(RECORD, 'a', encoding='utf-8') as f:
        f.write(section)
    print(f'[traj] 记录已追加 {RECORD}', flush=True)


if __name__ == '__main__':
    main()
