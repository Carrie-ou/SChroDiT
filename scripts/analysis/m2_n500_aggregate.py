#!/usr/bin/env python3
"""M2（U-Net 统一协议重训）n500 评测三臂聚合。

三臂（同一 seed-42 分层 n500 池，500 区域 × 100 样本，DDPM-1000，纯条件 1.0/0.0）：
  dit_full600k  = results/full_600k/model-120.pt      我方主模型（Table 3 口径）
  unet600k      = results/unet_600k/model-120.pt      E2 统一协议重训 U-Net（seed42/lr1e-4/600K/
                                                      等效batch 256、无 EMA、bf16，从零）
  unet_released = data/chromogen.pt                    released U-Net（原配方）

配对比较（逐区域，n=500）：
  A（M2 主问）：dit_full600k vs unet600k —— 同编码器/同数据/同预算下 DiT 是否仍优
  B（基线侧）：unet600k vs unet_released —— 统一协议对 U-Net 自身是提升还是损伤
  C（复现参照）：dit_full600k vs unet_released —— 原论文口径差距

守卫：三臂 n_dipc 两两逐位相等（同池同序）；n_model 恒 100；boundary_prob_corr 恒 NaN。
Usage: python scripts/analysis/m2_n500_aggregate.py
"""
import itertools
from pathlib import Path

import torch
from scipy import stats

REPO = str(Path(__file__).resolve().parents[1])
FILES = {
    'dit_full600k': f'{REPO}/schrodit_results/results_full600k_stratified_n500_fast.pt',
    'unet600k': f'{REPO}/schrodit_results/results_unet600k_stratified_n500_fast.pt',
    'unet_released': f'{REPO}/schrodit_results/results_unet_stratified_n500_fast.pt',
}

HIGHER = {
    'distance_pcc': True, 'contact_pcc_model': True, 'contact_pcc_sep_1_3': True,
    'contact_pcc_sep_4_7': True, 'contact_pcc_sep_8_15': True,
    'contact_pcc_sep_16_31': True, 'contact_pcc_sep_32_63': True,
    'insulation_pcc': True, 'insulation_pcc_dipc': True,   # 模型 IS vs Dip-C IS（随臂变，2026-11-16 勘误：非数据侧常量）
    'rg_ks': False, 'kl_sep_1': False, 'kl_sep_2': False, 'kl_sep_5': False,
    'kl_sep_10': False, 'kl_sep_20': False, 'kl_sep_30': False,
    'rmsd_all_median': False, 'rmsd_min_median': False,
}
PAIRS = [('dit_full600k', 'unet600k', 'A(M2主问)'),
         ('unet600k', 'unet_released', 'B(基线侧)'),
         ('dit_full600k', 'unet_released', 'C(复现参照)')]


def main():
    arms = {k: torch.load(fp, map_location='cpu', weights_only=False)['results']
            for k, fp in FILES.items()}

    for a, b in itertools.combinations(arms, 2):
        assert torch.equal(arms[a]['n_dipc'], arms[b]['n_dipc']), f'{a}/{b} 池不一致'
    for k, r in arms.items():
        assert bool((r['n_model'] == 100).all()), f'{k}: n_model 非 100'
        assert int(torch.isnan(r['boundary_prob_corr']).sum()) == 500, f'{k}: boundary 非 NaN'

    # 表头注（2026-11-17，M2 §2 方向勘误教训）：Δ=左臂−右臂；↓ 指标取正=左臂更差；胜=左臂更优区域数
    print('注：↑=高优，↓=低优。Δ = 左臂 − 右臂（对 ↓ 指标取正 = 左臂更差）；p = 双侧 Wilcoxon；胜 = 左臂更优区域数（/500）。')
    print('| 指标 | 方向 | DiT full600k | U-Net 600k(重训) | U-Net released | A:Δ/p/胜 | B:Δ/p/胜 | C:Δ/p/胜 |')
    print('|---|---|---|---|---|---|---|---|')
    for m, higher in HIGHER.items():
        cells = []
        vals = {k: arms[k][m].double() for k in arms}
        base = [f'{vals[k].mean():.4f}（{vals[k].median():.4f}）' for k in
                ('dit_full600k', 'unet600k', 'unet_released')]
        for x, y, _ in PAIRS:
            d = vals[x] - vals[y]
            w = stats.wilcoxon(vals[x], vals[y], zero_method='wilcox',
                               alternative='two-sided', method='approx')
            win = int((d > 0).sum()) if higher else int((d < 0).sum())
            cells.append(f'{d.mean():+.4f}/{w.pvalue:.1e}/{win}')
        print(f'| {m} | {"↑" if higher else "↓"} | ' + ' | '.join(base + cells) + ' |')

    # contact_pcc_dipc = Dip-C vs mcool（纯数据侧，臂恒定，守卫保留）；
    # insulation_pcc_dipc 系模型 IS vs Dip-C IS（eval_0531.py:521），随臂变，已列入主表。
    v0 = arms['dit_full600k']['contact_pcc_dipc']
    for k in ('unet600k', 'unet_released'):
        assert torch.equal(v0, arms[k]['contact_pcc_dipc']), 'contact_pcc_dipc 两臂不同值（应为数据侧常量）'
    cd = v0.double()
    print(f'\n数据侧参考 contact_pcc_dipc（Dip-C vs mcool，臂恒定）: 均值 {cd.mean():.4f} 中位 {cd.median():.4f}')


if __name__ == '__main__':
    main()
