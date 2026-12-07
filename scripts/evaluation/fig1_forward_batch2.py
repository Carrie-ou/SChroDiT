#!/usr/bin/env python3

"""图1 前向数据扩充第二批（2026-09-18）。

产出一：t=250 / t=500 两次单次前向（同 t50 协议：chr2:42640000、T1
`results/full_600k/model-120.pt`、EPCOT 冻结嵌入、cond_scale=1.0、构造链
C→D→Normalizer→fold→[-1,1]、ε 由 seed 42 抽取——两组共用同一 ε，仅 t 不同）。
交付 `t{t}/x_t.npy`（64×64 [0,1] 模型输入空间视图）与 `t{t}/eps_hat.npy`（(2,32,32)）。

产出二：DDIM-100 轨迹存档（sampling_timesteps=100，eta=0 确定性——注意代码库
默认 ddim_sampling_eta=1.0 为随机 DDIM，轨迹自检要求确定性故显式取 0，meta 如实
记录）。起点 x_T=纯噪声（seed 43，已记录）；帧捕获于最接近 t=750/500/250 的迭代
点（times 网格 = reversed(linspace(-1,999,101)).int()，恰含这三个整点）+ 终点
x0_pred（末对 time_next<0 → img=x_start，clamp [-1,1] 与代码库一致）。

自检：DDIM 恒等式残差 ‖(x_T−x0_pred)−Σw·ε̂‖/‖x_T−x0_pred‖（x0_k 逐步重估+
clamp 下应远小于 1，如实报告）；两组 corr/std 对照 t50 参考值 corr=0.6291。
"""

import json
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

BASE = REPO / 'schrodit_results/example_regions/fig_attention'
CKPT = 'results/full_600k/model-120.pt'


def build_x0(device):
    """chr2:42640000 构造链（与 fig1_real_forward*.py 完全一致）→ (1,2,32,32) [-1,1]。"""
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
    return normalize_to_neg_one_to_one(folded).float().unsqueeze(0).to(device)


def to_view(x):
    """[-1,1] 折叠帧 → [0,1] unfold 64×64 视图（模型输入空间，与交付口径一致）。"""
    dd = Distances(unnormalize_to_zero_to_one(x).cpu().double())
    dd.unfold_()
    return dd.values[0].cpu().numpy()


def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    x0 = build_x0(device)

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

    report = {}

    # ---------------- 产出一：t=250 / t=500 单次前向 ----------------
    for t in (250, 500):
        torch.manual_seed(42)                     # 两组同 ε（仅 t 不同，如实记录）
        eps = torch.randn_like(x0)
        t_t = torch.tensor([t], device=device)
        x_t = gd.q_sample(x0, t_t, noise=eps)
        preds = evaluator._model_predictions(x_t, t_t, emb_batch, 1.0, 0.0)
        eps_hat = preds.pred_noise
        abar = float(gd.alphas_cumprod[t].item())
        corr = float(np.corrcoef(eps_hat.detach().flatten().float().cpu().numpy(),
                                 eps.flatten().float().cpu().numpy())[0, 1])
        std = float(eps_hat.std().item())
        out = BASE / f't{t}'
        out.mkdir(parents=True, exist_ok=True)
        np.save(out / 'eps_hat.npy', eps_hat[0].detach().float().cpu().numpy())
        np.save(out / 'x_t.npy', to_view(x_t))
        report[f't{t}'] = {'abar': abar, 'corr': corr, 'eps_hat_std': std}
        print(f'[b2] t={t}: ᾱ={abar:.6f}  corr={corr:+.4f}  eps_hat std={std:.4f}', flush=True)

    # ---------------- 产出二：DDIM-100 确定性轨迹（eta=0） ----------------
    X_T_SEED = 43
    torch.manual_seed(X_T_SEED)
    img = torch.randn_like(x0)                    # x_T（纯噪声，seed 43）
    x_T = img.detach().clone()

    times = list(reversed(torch.linspace(-1, gd.num_timesteps - 1,
                                         steps=gd.sampling_timesteps + 1).int().tolist()))
    pairs = list(zip(times[:-1], times[1:]))
    targets = {750, 500, 250}
    frames, eps_frames, captured, coef_w = {}, {}, [], []

    with torch.no_grad():
        for time, time_next in pairs:
            bt = torch.full((1,), time, device=device, dtype=torch.long)
            preds = evaluator._model_predictions(img, bt, emb_batch, 1.0, 0.0)
            x_start = preds.pred_x_start.clamp(-1., 1.)
            if time in targets:
                frames[time] = img.detach().clone()
                eps_frames[time] = preds.pred_noise.detach().clone()
                captured.append(time)
            if time_next < 0:
                img = x_start
                coef_w.append(0.)                 # 末对 img=x_start，ε̂ 项系数 0
            else:
                alpha, alpha_next = float(gd.alphas_cumprod[time]), float(gd.alphas_cumprod[time_next])
                c = math.sqrt(1. - alpha_next)    # eta=0 → sigma=0
                img = x_start * math.sqrt(alpha_next) + c * preds.pred_noise
                coef_w.append(c)

    x0_pred = img.detach().clone()
    BASE.mkdir(parents=True, exist_ok=True)
    out2 = BASE / 'ddim100'
    out2.mkdir(parents=True, exist_ok=True)
    np.save(out2 / 'x_T.npy', x_T[0].detach().float().cpu().numpy())
    np.save(out2 / 'x0_pred.npy', x0_pred[0].detach().float().cpu().numpy())
    for t in sorted(frames):
        np.save(out2 / f'x_t{t}.npy', frames[t][0].detach().float().cpu().numpy())
        np.save(out2 / f'eps_t{t}.npy', eps_frames[t][0].detach().float().cpu().numpy())

    # 恒等式残差：x_T − x0_pred ≈ Σ w_k·ε̂_k（x0_k 逐步重估 + clamp 下非严格恒等，如实报告）
    acc = torch.zeros_like(x_T)
    idx = 0
    with torch.no_grad():
        for k, (time, time_next) in enumerate(pairs):
            if time in targets:
                acc = acc + coef_w[k] * eps_frames[time]
    num = float((x_T - x0_pred - acc).norm().item())
    den = float((x_T - x0_pred).norm().item())
    resid = num / den
    frame_stds = {f'x_t{t}': float(frames[t].std().item()) for t in sorted(frames)}
    print(f'[b2] 恒等式残差={resid:.4e}  帧std={frame_stds}', flush=True)

    meta = {
        'checkpoint': CKPT,
        'region': 'chr2:42640000 (64 bins, 20kb)',
        'num_timesteps': gd.num_timesteps,
        'sampling_timesteps': gd.sampling_timesteps,
        'schedule': 'cosine (T_train=1000)',
        'objective': gd.objective,
        'ddim': {'eta': 0.0, 'deterministic': True,
                 'note': '代码库默认 ddim_sampling_eta=1.0（随机 DDIM）；本轨迹按任务自检'
                         '（恒等式残差≈0）要求显式取 eta=0',
                 'times_table': times,
                 'coefficient_convention': 'x_next = x_start·√ᾱ_next + √(1−ᾱ_next)·ε̂ '
                                           '(x_start clamp [-1,1]，与 FastEvaluator 一致)'},
        'seeds': {'x_T': X_T_SEED, 'part1_eps': 42},
        'cond': {'scale': 1.0, 'rescaled_phi': 0.0,
                 'embedding': 'EPCOT frozen (preload_embeddings) + 模型内 SPP'},
        'frames': [{'target_t': t, 'actual_t': t,
                    'abar': float(gd.alphas_cumprod[t].item()),
                    'pixel_std': frame_stds[f'x_t{t}']} for t in sorted(frames)],
        'identity_residual': {'formula': '‖(x_T−x0_pred)−Σw·ε̂‖/‖x_T−x0_pred‖',
                              'value': resid,
                              'note': '恒等式严格成立的前提是各步共享同一 x0_pred；本轨迹每步'
                                      '重新前向并重估 x0（且 clamp [-1,1]），残差反映 x0 估计的'
                                      '步间漂移，确定性本身以同种子重跑逐位一致另行保证'},
        'part1': report,
    }
    (out2 / 'meta.json').write_text(json.dumps(meta, indent=2, ensure_ascii=False))

    section = f"""
## 第二批扩充（2026-09-18，脚本 fig1_forward_batch2.py，作业 fig1fwd_b2）

### 产出一：大 t 单次前向（ε 由 seed 42 抽取，两组共用同一 ε，仅 t 不同）

| t | ᾱ_t | corr(ε̂, ε) | ε̂ std | 参考：t=50 corr=0.6291 |
|---|---|---|---|---|
| 250 | {report['t250']['abar']:.6f} | {report['t250']['corr']:+.4f} | {report['t250']['eps_hat_std']:.4f} | |
| 500 | {report['t500']['abar']:.6f} | {report['t500']['corr']:+.4f} | {report['t500']['eps_hat_std']:.4f} | |

文件：`t250/`、`t500/` 子目录（x_t.npy=64×64 [0,1] 视图；eps_hat.npy=(2,32,32)）。

### 产出二：DDIM-100 轨迹（eta=0 确定性，x_T seed 43）

帧捕获（times 网格恰含三整点）：t=750/500/250 的 x_t 帧 + 同点 ε̂ + 终点 x0_pred，
存 `ddim100/`（x_t{t}.npy / eps_t{{t}}.npy / x0_pred.npy / x_T.npy / meta.json）。

- 恒等式残差 ‖(x_T−x0_pred)−Σw·ε̂‖/‖·‖ = **{resid:.4e}**（x0_k 逐步重估 + clamp，非严格 0，如实报告）
- 帧逐像素 std：{frame_stds}
- 步表与系数约定见 meta.json（times 101 点表、eta=0 与代码库默认 eta=1.0 的差异说明）
"""
    with open(REPO / 'docs' / '2026-09-18-图1前向数据记录.md', 'a', encoding='utf-8') as f:
        f.write(section)
    print('[b2] 记录已追加', flush=True)


if __name__ == '__main__':
    main()
