#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""E1 聚合：从 schrodit_results/e1_embed_stats/{schrodit,unet}_done.pt 一手复算全部统计。

口径与 scripts/evaluation/embedding_stats_e1.py 完全一致（不重采样，只聚合已落盘的
逐样本统计）；rmsd_all_median 的复算口径与 eval_0531.compute_rmsd_stats 一致
（逐区域 (n_dipc_used×n_model) 对展平取中位，×100 已在落盘前完成 → nm）。
纯 CPU 只读，不写任何仓库文件。
"""
import torch
import numpy as np
from scipy import stats as sps

from pathlib import Path
BASE = Path(__file__).resolve().parents[1] / 'schrodit_results' / 'e1_embed_stats'
ARMS = ['schrodit', 'unet']

def q(x, p):
    return float(np.percentile(np.asarray(x, dtype=np.float64), p))

def fmt(x, nd=4):
    return f'{x:.{nd}f}'

def load(arm):
    return torch.load(f'{BASE}/{arm}_done.pt', map_location='cpu', weights_only=False)

data = {a: load(a) for a in ARMS}

# ============ 0. 数据质量核查 ============
print('#' * 30, '0 数据质量核查', '#' * 30)
for a in ARMS:
    d = data[a]
    keys = list(d['per_region'].keys())
    n_err = sum(1 for v in d['per_region'].values() if 'error' in v)
    n_model = sorted({int(v['n_model']) for v in d['per_region'].values() if 'error' not in v})
    ndipc = [int(v['n_dipc']) for v in d['per_region'].values() if 'error' not in v]
    ndu = [int(v['n_dipc_used']) for v in d['per_region'].values() if 'error' not in v]
    conds = torch.cat([v['cond_of_sample'] for v in d['per_region'].values() if 'error' not in v]).unique().tolist()
    wall = [v['wall_time_s'] for v in d['per_region'].values() if 'error' not in v]
    print(f'[{a}] regions={len(d["regions_done"])} per_region={len(keys)} error_regions={n_err} '
          f'n_model={n_model} n_dipc[min,max]=[{min(ndipc)},{max(ndipc)}] '
          f'n_dipc_used[min,max]=[{min(ndu)},{max(ndu)}] unique_used={sorted(set(ndu))} '
          f'cond_unique={conds} config={d["config"]} '
          f'wall_time_s[min,med,max]=[{min(wall):.0f},{np.median(wall):.0f},{max(wall):.0f}]')
ks = [list(data[a]['per_region'].keys()) for a in ARMS]
print('两臂区域键完全一致(按 regions_done 顺序):',
      [tuple(x) for x in data['schrodit']['regions_done']] == [tuple(x) for x in data['unet']['regions_done']])
print('两臂 per_region 键集合一致:', set(ks[0]) == set(ks[1]))
# 一致性：err/r2 的 NaN 样本数 应等于 坐标非有限样本数
for a in ARMS:
    d = data[a]
    bad = errnan = r2nan = 0
    for v in d['per_region'].values():
        if 'error' in v:
            continue
        b = int(((v['coord_nan_count'] > 0) | (v['coord_inf_count'] > 0)).sum())
        bad += b
        errnan += int(torch.isnan(v['err']).sum())
        r2nan += int(torch.isnan(v['r2']).sum())
    print(f'[{a}] 坐标非有限样本={bad}  err=NaN样本={errnan}  r2=NaN样本={r2nan}  (应相等)')

# ============ (a) 逐样本失败率 ============
print('#' * 30, '(a) 逐样本解析嵌入 NaN/inf', '#' * 30)
for a in ARMS:
    d = data[a]
    nan_s = inf_s = anybad = 0
    tot = 0
    nan_elems_max = 0
    worst = []
    for k, v in d['per_region'].items():
        if 'error' in v:
            continue
        bad = (v['coord_nan_count'] > 0) | (v['coord_inf_count'] > 0)
        nb = int(bad.sum())
        anybad += nb
        tot += int(v['n_model'])
        nan_s += int((v['coord_nan_count'] > 0).sum())
        inf_s += int((v['coord_inf_count'] > 0).sum())
        nan_elems_max = max(nan_elems_max, int(v['coord_nan_count'].max()), int(v['coord_inf_count'].max()))
        if nb:
            worst.append((k, nb))
    print(f'[{a}] 总样本={tot}  非有限坐标样本={anybad} ({100*anybad/tot:.3f}%)  '
          f'含NaN={nan_s} ({100*nan_s/tot:.3f}%)  含inf={inf_s} ({100*inf_s/tot:.3f}%)  '
          f'单样本最大非有限元素数={nan_elems_max}(/192)  有失败样本的区域={len(worst)} {worst[:5]}')
# 目标图侧伪影（背景对照，不计失败）
for a in ARMS:
    d = data[a]
    tn = ti = 0
    for v in d['per_region'].values():
        if 'error' in v:
            continue
        tn += int((v['target_nan_count'] > 0).sum())
        ti += int((v['target_inf_count'] > 0).sum())
    tinf_tot = float(torch.cat([v['target_inf_count'] for v in d['per_region'].values() if 'error' not in v]).sum())
    tnan_tot = float(torch.cat([v['target_nan_count'] for v in d['per_region'].values() if 'error' not in v]).sum())
    print(f'[{a}] 目标图: 含NaN样本={tn}  含+inf样本={ti} (logit(1)伪影, 元素总数 inf={tinf_tot:.0f}/6.4e7, nan={tnan_tot:.0f})')

# ============ (b) err 与 (c) R² 分布 ============
print('#' * 30, '(b) err / (c) R2 分布（仅有限样本）', '#' * 30)
pooled = {}
for a in ARMS:
    d = data[a]
    err = torch.cat([v['err'] for v in d['per_region'].values() if 'error' not in v])
    r2 = torch.cat([v['r2'] for v in d['per_region'].values() if 'error' not in v])
    err = err[torch.isfinite(err)].numpy()
    r2 = r2[torch.isfinite(r2)].numpy()
    pooled[a] = (err, r2)
    print(f'[{a}] n(err)={len(err)} n(r2)={len(r2)}')
    print(f'  err(bond长度²): median={fmt(q(err,50),5)} p75={fmt(q(err,75),5)} p90={fmt(q(err,90),5)} '
          f'max={fmt(err.max(),5)} mean={fmt(err.mean(),5)}  |  nm²: median={fmt(q(err,50)*1e4,1)} '
          f'p90={fmt(q(err,90)*1e4,1)} max={fmt(err.max()*1e4,1)}')
    print(f'  R2: median={fmt(q(r2,50),6)} p10={fmt(q(r2,10),6)} min={fmt(r2.min(),6)} mean={fmt(r2.mean(),6)} '
          f'p25={fmt(q(r2,25),6)} p75={fmt(q(r2,75),6)}')

# ============ (d) 镜像反射敏感性 ============
print('#' * 30, '(d) 镜像反射敏感性（逐 (样本,参考) 对）', '#' * 30)
pairstats = {}
for a in ARMS:
    d = data[a]
    o_all, m_all = [], []
    per_region_med_orig, per_region_med_min = [], []
    per_sample_flipshare = []
    for v in d['per_region'].values():
        if 'error' in v:
            continue
        o, m = v['rmsd_orig_nm'], v['rmsd_mirror_nm']  # (n_ref, n_model)
        fin = torch.isfinite(o) & torch.isfinite(m)
        o_all.append(o[fin])
        m_all.append(m[fin])
        of, mf = o[fin].numpy(), m[fin].numpy()
        per_region_med_orig.append(float(np.median(of)))
        per_region_med_min.append(float(np.median(np.minimum(of, mf))))
        # 逐样本 flip 占优份额（每列 ≤50 对中 flip<orig 的比例）
        ofm = np.where(fin.numpy(), o.numpy(), np.nan)
        mfm = np.where(fin.numpy(), m.numpy(), np.nan)
        better = (mfm < ofm)
        share = np.nanmean(better, axis=0)
        per_sample_flipshare.append(share)
    o = torch.cat(o_all).numpy()
    m = torch.cat(m_all).numpy()
    better = m < o
    worse = m > o
    tie = ~better & ~worse
    diff = o - m
    pairstats[a] = dict(o=o, m=m, better=better, diff=diff,
                        med_orig=per_region_med_orig, med_min=per_region_med_min,
                        flipshare=np.concatenate(per_sample_flipshare))
    print(f'[{a}] 总对数={len(o)}  flip更优={better.sum()} ({100*better.mean():.2f}%)  '
          f'orig更优={worse.sum()} ({100*worse.mean():.2f}%)  并列={tie.sum()} ({100*tie.mean():.2f}%)')
    print(f'  全对 signed diff orig-flip (nm): median={fmt(np.median(diff),3)} mean={fmt(diff.mean(),3)} '
          f'|flip更优子集| median改进={fmt(np.median(diff[better]),3)} p90={fmt(q(diff[better],90),3)} max={fmt(diff[better].max(),3)} '
          f'|orig更优子集| median退化={fmt(np.median(-diff[worse]),3)}')
    fs = pairstats[a]['flipshare']
    print(f'  逐样本 flip 占优份额: median={fmt(np.median(fs),3)} '
          f'|share-0.5| median={fmt(np.median(np.abs(fs-0.5)),3)} p90={fmt(q(np.abs(fs-0.5),90),3)} '
          f'share<0.1或>0.9 的样本占比={100*np.mean((fs<0.1)|(fs>0.9)):.1f}%')
    mo, mm = np.array(per_region_med_orig), np.array(per_region_med_min)
    print(f'  rmsd_all_median 复算（区域中位的区域间均值）: orig={fmt(mo.mean(),2)}nm  min(orig,flip)={fmt(mm.mean(),2)}nm  '
          f'Δ={fmt(mm.mean()-mo.mean(),2)}nm ({100*(mm.mean()-mo.mean())/mo.mean():.2f}%)')
    print(f'  med-of-med: orig={fmt(np.median(mo),2)}  min={fmt(np.median(mm),2)}')

# 合并两臂
o = np.concatenate([pairstats[a]['o'] for a in ARMS])
m = np.concatenate([pairstats[a]['m'] for a in ARMS])
d_ = o - m
print(f'[pooled 两臂] 对数={len(o)}  flip更优占比={100*(m<o).mean():.2f}%  '
      f'signed diff median={fmt(np.median(d_),3)}nm  |flip更优子集| median={fmt(np.median(d_[m<o]),3)}nm')

# ============ (e) 两臂配对对比（区域级配对，n=100） ============
print('#' * 30, '(e) 两臂对比（逐区域配对，n=100）', '#' * 30)
regions = list(data['schrodit']['per_region'].keys())
def per_region_med(a, field):
    out = []
    for k in regions:
        v = data[a]['per_region'][k]
        if 'error' in v:
            out.append(np.nan)
            continue
        x = v[field]
        x = x[torch.isfinite(x)].numpy()
        out.append(np.median(x) if len(x) else np.nan)
    return np.array(out)

for field, label in [('err', 'err 中位 (bond²)'), ('r2', 'R2 中位'), ]:
    x = per_region_med('schrodit', field)
    y = per_region_med('unet', field)
    dif = x - y
    t, p = sps.ttest_rel(x, y)
    try:
        w, pw = sps.wilcoxon(x, y)
    except ValueError:
        w, pw = np.nan, np.nan
    print(f'[{label}] schrodit mean±SD={x.mean():.5f}±{x.std(ddof=1):.5f}  '
          f'unet mean±SD={y.mean():.5f}±{y.std(ddof=1):.5f}')
    print(f'   配对差 schrodit-unet: mean={dif.mean():.5f} SD={dif.std(ddof=1):.5f} '
          f'95%CI=[{dif.mean()-1.984*dif.std(ddof=1)/10:.5f},{dif.mean()+1.984*dif.std(ddof=1)/10:.5f}] '
          f'配对t t={t:.2f} p={p:.3e}  Wilcoxon p={pw:.3e}')

# rmsd 区域中位（orig 口径）配对对比
mo_s = np.array(pairstats['schrodit']['med_orig'])
mo_u = np.array(pairstats['unet']['med_orig'])
dif = mo_s - mo_u
t, p = sps.ttest_rel(mo_s, mo_u)
w, pw = sps.wilcoxon(mo_s, mo_u)
print(f'[rmsd_all_median(orig) 区域中位] schrodit mean±SD={mo_s.mean():.2f}±{mo_s.std(ddof=1):.2f}  '
      f'unet mean±SD={mo_u.mean():.2f}±{mo_u.std(ddof=1):.2f}')
print(f'   配对差: mean={dif.mean():.2f}±{dif.std(ddof=1):.2f}nm  t={t:.2f} p={p:.3e}  Wilcoxon p={pw:.3e}')

# 逐区域 flip 占优份额的配对对比
shares = {}
for a in ARMS:
    rows = []
    for k in regions:
        v = data[a]['per_region'][k]
        if 'error' in v:
            rows.append(np.nan)
            continue
        o, m = v['rmsd_orig_nm'], v['rmsd_mirror_nm']
        fin = torch.isfinite(o) & torch.isfinite(m)
        rows.append(float((m[fin] < o[fin]).float().mean()))
    shares[a] = np.array(rows)
dif = shares['schrodit'] - shares['unet']
t, p = sps.ttest_rel(shares['schrodit'], shares['unet'])
print(f'[逐区域 flip占优份额] schrodit mean±SD={100*shares["schrodit"].mean():.2f}±{100*shares["schrodit"].std(ddof=1):.2f}%  '
      f'unet mean±SD={100*shares["unet"].mean():.2f}±{100*shares["unet"].std(ddof=1):.2f}%')
print(f'   配对差: mean={100*dif.mean():.2f}%  t={t:.2f} p={p:.3e}')

# err/R² 极差补充：每臂最差 5 样本定位（区域,样本索引）
print('#' * 30, '补充：最差样本定位', '#' * 30)
for a in ARMS:
    rows = []
    for k, v in data[a]['per_region'].items():
        if 'error' in v:
            continue
        r2 = v['r2']
        fin = torch.isfinite(r2)
        if fin.sum():
            i = int(torch.argmin(torch.where(fin, r2, torch.tensor(float('inf')))))
            rows.append((float(r2[i]), k, i))
    rows.sort()
    print(f'[{a}] R2 最低 3 样本: ' + ', '.join(f'{k}:sample{j}={r:.4f}' for r, k, j in rows[:3]))
    rows_e = []
    for k, v in data[a]['per_region'].items():
        if 'error' in v:
            continue
        e = v['err']
        fin = torch.isfinite(e)
        if fin.sum():
            i = int(torch.argmax(torch.where(fin, e, torch.tensor(float('-inf')))))
            rows_e.append((float(e[i]), k, i))
    rows_e.sort(reverse=True)
    print(f'[{a}] err 最大 3 样本: ' + ', '.join(f'{k}:sample{j}={r:.4f}' for r, k, j in rows_e[:3]))
print('DONE')
