#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""E1 增补：unet600k（E2 统一协议重训 U-Net）臂的 MDS 逐样本统计聚合（2026-11-17）。

数据：schrodit_results/e1_embed_stats/unet600k_done.pt（61314 单片 100/100 区，2026-11-17）。
口径与 scripts/analysis/e1_aggregate.py 完全一致（池化仅有限样本；逐区域中位配对
t + Wilcoxon；镜像 flip 占优与 min(orig,flip) 敏感性口径），不重采样只聚合。
新增配对（受控口径）：
  unet600k − unet(released) ：统一协议对 MDS 嵌入质量的净效应
  schrodit − unet600k       ：受控口径下的 DiT vs 重训 U-Net
Usage: python scripts/analysis/e1_unet600k_addendum.py
"""
import numpy as np
import torch
from scipy import stats as sps

from pathlib import Path
BASE = Path(__file__).resolve().parents[1] / 'schrodit_results' / 'e1_embed_stats'
ARMS = ['schrodit', 'unet', 'unet600k']


def q(x, p):
    return float(np.percentile(np.asarray(x, dtype=np.float64), p))


data = {a: torch.load(f'{BASE}/{a}_done.pt', map_location='cpu', weights_only=False)
        for a in ARMS}

# ---- 守卫：三臂区域键完全一致（同池同序）----
keysets = [[tuple(x) for x in data[a]['regions_done']] for a in ARMS]
assert keysets[0] == keysets[1] == keysets[2], '三臂 regions_done 顺序不一致，禁止出数'
regions = list(keysets[0])   # (chrom, start_idx) 元组；per_region 键 = f'{chrom}_{start}'

# ---- 0. 数据质量 ----
print('#' * 20, '0. unet600k 数据质量（对照原两臂口径）', '#' * 20)
for a in ARMS:
    d = data[a]
    vals = [v for v in d['per_region'].values()]
    n_err = sum(1 for v in vals if 'error' in v)
    ok = [v for v in vals if 'error' not in v]
    n_model = sorted({int(v['n_model']) for v in ok})
    bad = sum(int(((v['coord_nan_count'] > 0) | (v['coord_inf_count'] > 0)).sum()) for v in ok)
    r2nan = sum(int(torch.isnan(v['r2']).sum()) for v in ok)
    wall = [v['wall_time_s'] for v in ok]
    print(f'[{a}] 区={len(ok)} err区={n_err} n_model={n_model} '
          f'坐标非有限样本={bad} r2NaN样本={r2nan}（应相等） '
          f'wall[min,med,max]=[{min(wall):.0f},{np.median(wall):.0f},{max(wall):.0f}]s')

# ---- 1. 池化分布 ----
print('#' * 20, '1. 池化 err/R² 分布（仅有限样本）', '#' * 20)
pooled = {}
for a in ARMS:
    r2 = torch.cat([v['r2'] for v in data[a]['per_region'].values() if 'error' not in v])
    r2 = r2[torch.isfinite(r2)].numpy()
    pooled[a] = r2
    print(f'[{a}] n={len(r2)}  R² median={q(r2,50):.6f} mean={r2.mean():.6f} '
          f'p10={q(r2,10):.6f} p25={q(r2,25):.6f} p75={q(r2,75):.6f} min={r2.min():.6f}')

# ---- 2. 逐区域配对（n=100，区域中位）----
print('#' * 20, '2. 逐区域配对（R² 区域中位，n=100）', '#' * 20)


def per_region_med(a, field='r2'):
    out = []
    for k in regions:
        v = data[a]['per_region'][f'{k[0]}_{k[1]}']   # worker 键格式 f'{chrom}_{start}'
        if 'error' in v:
            out.append(np.nan)
            continue
        x = v[field]
        x = x[torch.isfinite(x)].numpy()
        out.append(np.median(x) if len(x) else np.nan)
    return np.array(out)


med = {a: per_region_med(a) for a in ARMS}
for x_a, y_a in [('unet600k', 'unet'), ('schrodit', 'unet600k'), ('schrodit', 'unet')]:
    x, y = med[x_a], med[y_a]
    dif = x - y
    t, p = sps.ttest_rel(x, y)
    w, pw = sps.wilcoxon(x, y)
    print(f'[{x_a} − {y_a}] mean 差={dif.mean():+.5f} SD={dif.std(ddof=1):.5f} '
          f'95%CI=[{dif.mean()-1.984*dif.std(ddof=1)/10:.5f},{dif.mean()+1.984*dif.std(ddof=1)/10:.5f}] '
          f'配对t t={t:.2f} p={p:.3e}  Wilcoxon p={pw:.3e}')

# ---- 3. 镜像敏感性（unet600k，同原口径）----
print('#' * 20, '3. 镜像反射敏感性', '#' * 20)
for a in ['unet600k']:
    o_all, m_all, med_orig, med_min, flip_share = [], [], [], [], []
    for k in regions:
        v = data[a]['per_region'][f'{k[0]}_{k[1]}']
        if 'error' in v:
            continue
        o, m = v['rmsd_orig_nm'], v['rmsd_mirror_nm']
        fin = torch.isfinite(o) & torch.isfinite(m)
        o, m = o[fin].numpy(), m[fin].numpy()
        o_all.append(o)
        m_all.append(m)
        med_orig.append(np.median(o))
        med_min.append(np.median(np.minimum(o, m)))
        flip_share.append((m < o).mean())
    o = np.concatenate(o_all)
    m = np.concatenate(m_all)
    rel = (np.mean(med_min) - np.mean(med_orig)) / np.mean(med_orig) * 100
    print(f'[{a}] 对数={len(o)}  flip更优占比={(m < o).mean()*100:.2f}%  '
          f'逐区flip份额mean={np.mean(flip_share)*100:.2f}%  '
          f'min(orig,flip)较orig区域中位均值变化={rel:+.2f}% '
          f'(orig均值={np.mean(med_orig):.1f}nm, min均值={np.mean(med_min):.1f}nm)')
