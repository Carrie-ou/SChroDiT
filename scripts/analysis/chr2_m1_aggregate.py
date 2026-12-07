#!/usr/bin/env python3
"""M1（chr2 held-out）评测结果聚合出数。

输入（59357 双臂 + 60877 in-dist 臂，同池同协议）：
  results_chr2holdout_chr2_n100_fast.pt   chr2h：chr2 训练时未见（held-out）
  results_unet_chr2_n100_fast.pt          unet：released，chr2 训练时见过（in-dist）
  results_full600k_chr2_n100_fast.pt      full6：我方主模型，chr2 训练时见过（in-dist）
  pool_regions_seed42_chr2_n100.pt        区域池记录（集合对照用）

配对比较（逐区域，n=100）：
  P1 = full6 − chr2h   2026-11-16 新增主问：我方自身 in-dist vs held-out，量化重叠效应
  P2 = chr2h − unet    M1 原主对比（回应 train/test overlap）
  P3 = full6 − unet    上下文（双方 in-dist）

守卫：三臂 n_dipc 逐位相等（同池同序）；n_model 恒 100；boundary_prob_corr 恒 NaN；
池 n_dipc 集合一致（顺序不保证：池文件按 (chrom,start) 排序、结果向量按 eval_0531.py
内部选区序——文档 §5 已澄清）。p 为双侧 Wilcoxon 符号秩（近似法），未做多重校正
（与 M1/M2 文档口径一致）。

Usage: python scripts/analysis/chr2_m1_aggregate.py
"""
import sys
from pathlib import Path

import torch
from scipy import stats

REPO = str(Path(__file__).resolve().parents[1])
FILES = {
    'chr2h': f'{REPO}/schrodit_results/results_chr2holdout_chr2_n100_fast.pt',
    'unet': f'{REPO}/schrodit_results/results_unet_chr2_n100_fast.pt',
    'full6': f'{REPO}/schrodit_results/results_full600k_chr2_n100_fast.pt',
}
POOL = f'{REPO}/schrodit_results/pool_regions_seed42_chr2_n100.pt'

# 指标方向：True = 越高越好。boundary_prob_corr 管线恒 NaN（历史 n500 同现象），不列入。
HIGHER = {
    'distance_pcc': True, 'contact_pcc_model': True, 'contact_pcc_sep_1_3': True,
    'contact_pcc_sep_4_7': True, 'contact_pcc_sep_8_15': True,
    'contact_pcc_sep_16_31': True, 'contact_pcc_sep_32_63': True,
    'insulation_pcc': True, 'insulation_pcc_dipc': True,   # 模型 IS vs Dip-C IS（随臂变）
    'rg_ks': False, 'kl_sep_1': False, 'kl_sep_2': False, 'kl_sep_5': False,
    'kl_sep_10': False, 'kl_sep_20': False, 'kl_sep_30': False,
    'rmsd_all_median': False, 'rmsd_min_median': False,
}
PAIRS = [('full6', 'chr2h', 'P1:full6−chr2h'), ('chr2h', 'unet', 'P2:chr2h−unet'),
         ('full6', 'unet', 'P3:full6−unet')]


def main():
    arms = {k: torch.load(fp, map_location='cpu', weights_only=False)['results']
            for k, fp in FILES.items()}

    # ---- 守卫 ----
    ks = list(arms)
    for i in range(len(ks)):
        for j in range(i + 1, len(ks)):
            assert torch.equal(arms[ks[i]]['n_dipc'], arms[ks[j]]['n_dipc']), \
                f'{ks[i]}/{ks[j]} n_dipc 不一致：区域池/顺序不同，禁止出数'
    for k, r in arms.items():
        assert bool((r['n_model'] == 100).all()), f'{k}: n_model 非 100'
        assert int(torch.isnan(r['boundary_prob_corr']).sum()) == 100, \
            f'{k}: boundary_prob_corr 出现非 NaN 值（与历史管线不符）'
    pool = torch.load(POOL, map_location='cpu', weights_only=False)
    assert sorted(float(p[2]) for p in pool) == sorted(float(x) for x in arms['chr2h']['n_dipc']), \
        '池 n_dipc 集合与结果不一致'

    # ---- 主表 ----
    # 表头注（2026-11-17，与 m2_n500_aggregate.py 同型防误读）：Δ=左臂−右臂；↓ 指标取正=左臂更差
    print('注：↑=高优，↓=低优。Δ = 左臂 − 右臂（对 ↓ 指标取正 = 左臂更差）；p = 双侧 Wilcoxon；胜 = 左臂更优区域数（/100）。')
    print('| 指标 | 方向 | full6 in-dist | chr2h held-out | unet in-dist | ' +
          ' | '.join(t for _, _, t in PAIRS) + ' |')
    print('|---|---|---|---|---|---|---|---|')
    for m, higher in HIGHER.items():
        cells = []
        vals = {k: arms[k][m].double() for k in ks}
        base = [f'{vals[k].mean():.4f}（{vals[k].median():.4f}）' for k in ('full6', 'chr2h', 'unet')]
        for x, y, _ in PAIRS:
            d = vals[x] - vals[y]
            w = stats.wilcoxon(vals[x], vals[y], zero_method='wilcox',
                               alternative='two-sided', method='approx')
            win = int((d > 0).sum()) if higher else int((d < 0).sum())
            cells.append(f'{d.mean():+.4f}/{w.pvalue:.1e}/{win}')
        print(f'| {m} | {"↑" if higher else "↓"} | ' + ' | '.join(base + cells) + ' |')

    # ---- 数据侧参考（Dip-C 观测对 mcool 的天花板，臂恒定）----
    assert torch.equal(arms['chr2h']['contact_pcc_dipc'], arms['unet']['contact_pcc_dipc'])
    assert torch.equal(arms['chr2h']['contact_pcc_dipc'], arms['full6']['contact_pcc_dipc'])
    cd = arms['chr2h']['contact_pcc_dipc'].double()
    print(f'\n数据侧参考（臂恒定）：contact_pcc_dipc 均值 {cd.mean():.4f} 中位 {cd.median():.4f}')
    print(f'池：{len(pool)} 区域（chr2），n_dipc 集合一致（顺序不同属预期，见文档 §5）')


if __name__ == '__main__':
    sys.exit(main())
