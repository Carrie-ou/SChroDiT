#!/usr/bin/env python3

"""图1 输出轨真实前向数据（2026-09-18）：输入轨与输出轨同源。

链路（全部复用评测管线自身对象，与 eval_0531/example_regions 同路径）：
  C     = exreg_deca.pt chr2:42640000 的 dipc_hic（64×64，单细胞 Dip-C 接触图）
  D     = 逆接触变换(C)   （C>0.5: d=r_c−arctanh(2C−1)/σ；否则 d=r_c·(2C)^(−1/decay)；
          r_c=1.5, σ=3.72, decay=3.45；对称化、置零对角 —— 与渲染脚本 0914 版逐项一致）
  D01   = Normalizer().normalize(D)        （逐分离度归一，与 eval unnormalize 互逆）
  x_0   = OrigamiTransform()(D01)          （折叠 (2,32,32)）
  x0n   = normalize_to_neg_one_to_one(x_0) （扩散空间 [-1,1]）
  x_t   = gd.q_sample(x0n, t=500, ε(seed=42))（模型自身 cosine 调度）
  ε̂     = T1 前向一次 _model_predictions(x_t, 500, cond, 1.0, 0.0).pred_noise

自检不过（corr≤0.5）即 exit 3，不产出交付物。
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

T = 500
SEED = 42
R_C, SIGMA, DECAY = 1.5, 3.72, 3.45
CKPT = 'results/full_600k/model-120.pt'
BUNDLE = REPO / 'schrodit_results/example_regions/exreg_deca.pt'
OUT_DIR = REPO / 'schrodit_results/example_regions/fig_attention'
RECORD = REPO / 'docs' / '2026-09-18-图1前向数据记录.md'
TODAY = '20260918'


def inv_contact(C):
    upper = R_C - torch.atanh((2 * C - 1).clamp(-1 + 1e-12, 1 - 1e-12)) / SIGMA
    lower = R_C * (2 * C).clamp(min=1e-12) ** (-1.0 / DECAY)
    D = torch.where(C > 0.5, upper, lower)
    D = 0.5 * (D + D.transpose(0, 1))          # 对称化
    D.fill_diagonal_(0.)                        # 置零对角
    return D.clamp(min=0.)


def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.manual_seed(SEED)

    bundle = torch.load(BUNDLE, map_location='cpu', weights_only=False)
    reg = [r for r in bundle['regions'] if str(r['chrom']) == '2'][0]
    C = reg['dipc_hic'].double()
    assert C.shape == (64, 64), f'chr2 dipc_hic shape {tuple(C.shape)} != (64,64)'

    D = inv_contact(C)
    print(f'[fig1] D(nm): min={D.min():.3f} max={D.max():.3f} mean={D.mean():.3f}', flush=True)

    D01 = Normalizer().normalize(D.clone())
    print(f'[fig1] after Normalizer: min={D01.min():.4f} max={D01.max():.4f}', flush=True)
    folded = OrigamiTransform()(D01)
    print(f'[fig1] folded: {tuple(folded.shape)}', flush=True)
    assert folded.shape[-3:] == (2, 32, 32), f'folded {tuple(folded.shape)} != (2,32,32)'
    x0 = normalize_to_neg_one_to_one(folded).float().unsqueeze(0).to(device)  # (1,2,32,32)

    evaluator = FastEvaluator(CKPT, device=device, use_cfg_batch=True, use_step_cache=False)
    gd = evaluator.diffuser
    assert gd.objective == 'pred_noise', gd.objective

    emb_cache = preload_embeddings('schrodit_data/embeddings/GM12878/', [('2', 42640000, 0)])
    emb = emb_cache[('2', 42640000)]
    print(f'[fig1] emb shape: {tuple(emb.shape)}', flush=True)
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
    ref = math.sqrt(1. - abar)
    print(f'[fig1] ᾱ_t={abar:.6f}  sqrt(1-abar)={ref:.4f}  '
          f'eps_hat std={amp_std:.4f} mean|eps_hat|={amp_abs:.4f}  corr={corr:+.4f}', flush=True)

    if not (corr > 0.5):
        print(f'[fig1] SELF-CHECK FAILED: corr={corr:.3f} <= 0.5 — 停止，不产出交付物', flush=True)
        sys.exit(3)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    old = OUT_DIR / 'eps_hat.npy'
    if old.exists():
        prev = np.load(old)
        print(f'[fig1] 旧 eps_hat.npy: shape={prev.shape} → 改名留档', flush=True)
        old.rename(OUT_DIR / f'eps_hat_old_{TODAY}.npy')
    np.save(OUT_DIR / 'eps_hat.npy', eps_hat[0].detach().float().cpu().numpy())

    xt01 = unnormalize_to_zero_to_one(x_t).cpu().double()
    dd = Distances(xt01)
    dd.unfold_()
    dd.unnormalize_()
    xt_real = dd.values[0].cpu().numpy()
    np.save(OUT_DIR / 'x_t.npy', xt_real)
    print(f'[fig1] x_t.npy (real nm 64×64): min={xt_real.min():.3f} max={xt_real.max():.3f}', flush=True)

    RECORD.write_text(f"""# 图1 前向数据记录（同源输入轨/输出轨）

生成：2026-09-18（scripts/evaluation/fig1_real_forward.py，单 GPU）。

## 采样设定

| 项 | 值 |
|---|---|
| 检查点 | `{CKPT}`（T1 统一协议 from-scratch，非 warm-start） |
| t | {T} |
| ᾱ_t（模型自身 cosine 调度，DDPM-1000） | {abar:.6f} |
| √(1−ᾱ_t) | {ref:.6f} |
| 噪声种子 | {SEED}（标准正态 ε，与训练同形 (2,32,32)） |
| 条件 | chr2:42,640,000 EPCOT 冻结嵌入（preload_embeddings）+ 模型内 SPP，cond_scale=1.0 纯条件 |
| objective | pred_noise（检查点 diffusion_config 默认） |

## 构造链（与训练数据准备逐项互逆）

1. C = `exreg_deca.pt` chr2 `dipc_hic`（64×64，float64，范围 [{C.min():.4f}, {C.max():.4f}]）
2. D = 逆接触变换(C)：C>0.5 → r_c−arctanh(2C−1)/σ；否则 r_c·(2C)^(−1/decay)；r_c=1.5, σ=3.72, decay=3.45；对称化、置零对角（与 render_0914_v2.py 一致）
3. D → Normalizer（逐分离度归一）→ OrigamiTransform 折叠 (2,32,32) → [-1,1] → 扩散空间 x_0
4. x_t = √ᾱ_t·x_0 + √(1−ᾱ_t)·ε（**注入发生在扩散空间**，与训练 q_sample 完全一致；`x_t.npy` 为其真实 nm 单位 64×64 视图，经 [0,1]→unfold→unnormalize 链还原）
5. ε̂ = 前向一次 ε_θ(x_t, 500, C)，取 pred_noise

## 自检结果

| 项 | 值 | 判定 |
|---|---|---|
| Pearson corr(ε̂, ε) | {corr:+.4f} | {'✅' if corr > 0.5 else '❌'}（要求 >0.5） |
| ε̂ 幅值 std | {amp_std:.4f} | 参考 √(1−ᾱ_t)={ref:.4f} |
| ε̂ mean\\|ε̂\\| | {amp_abs:.4f} | |

## 交付物

- `schrodit_results/example_regions/fig_attention/eps_hat.npy`（(2,32,32) float32，折叠 ε̂，覆盖；旧文件 → `eps_hat_old_{TODAY}.npy`）
- `schrodit_results/example_regions/fig_attention/x_t.npy`（64×64，真实 nm 单位 x_t 视图）
- 本记录

注：ε̂ 与 x_t 为同一次前向的输入/输出；ε̂ 与注入 ε 的相关在**扩散空间**度量（ε 在 (2,32,32) [-1,1]
表征上采样），x_t.npy 的 nm 视图经确定性线性链（[0,1] 缩放→unfold→逐分离度反归一）与扩散空间
互逆，可直接用于图 1 输入轨渲染。
""", encoding='utf-8')
    print(f'[fig1] 记录已写 {RECORD}', flush=True)


if __name__ == '__main__':
    main()
