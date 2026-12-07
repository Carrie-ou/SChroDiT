"""E3 前置: 构造 chr2 held-out 评测区域池 (schrodit_results/pool_regions_seed42_chr2_n100.pt).

完全复用 scripts/template/eval_0531.py 的选区协议, 与既有
schrodit_results/pool_regions_seed42_n100.pt / pool_regions_seed42_n500.pt 同源:
  - get_available_regions: CGEN_DIR rglob 枚举候选 -> random.seed(42) 固定洗牌 ->
    ConfigDataset.fetch_specific_coords 逐区数 n_dipc -> MIN_DIPC=80 过滤;
  - 以 allowed_chroms=['2'] 调用, 候选只来自 chrom_2/ 目录中
    cond_scale_1.0_rescaled_phi_0.0 变体 (223 个唯一起始位点; 目录里另有 223 个
    cond_scale_5.0/phi_8.0 变体文件不参与枚举, 故"目录文件总数 446"不等于
    "候选区域数 223" -- 以仓库事实为准, 见运行输出与 notes);
  - n_dipc 统计走 eval_0531.load_config_dataset / ConfigDataset 机制
    (数据 schrodit_data/dipc/processed_data.h5, 仅加载 chr2, CPU).

直接 import eval_0531 复用函数 (导入方式与 scripts/evaluation/example_regions.py 一致);
eval_0531 模块级副作用仅为 sys.path.insert(仓库根) 与 os.chdir(仓库根)
(eval_0531.py:41-42), 本脚本本就从仓库根运行, 无害, 故无需搬运函数.

输出池格式与既有 pool_regions_seed42_n100.pt 完全一致:
[(chrom:str, gidx:int, n_dipc:int), ...] (get_available_regions 返回的元组列表原样落盘).

一致性自检 (结果打印到 stdout):
  (a) chr2 候选总数 (rglob 口径);
  (b) 既有 n500 池中全部 chr2 区域应落在候选集内;
  (c) n_dipc 范围 (过滤后全体 + 最终入池切片);
  (d) 过滤后不足 100 则如实取全部并声明.

用法 (仓库根执行, CPU, 223 次逐区计数约数分钟):
  python scripts/evaluation/make_chr2_pool.py
"""
import argparse
import os
import sys
import time
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))            # 供 SChroDiT 包解析 (与 eval_0531 自身行为一致)
sys.path.insert(0, str(REPO_ROOT / 'scripts' / 'template'))

from eval_0531 import CGEN_DIR, MIN_DIPC, get_available_regions, load_config_dataset


def enumerate_chr2_candidates():
    """独立复核 get_available_regions 内部的候选枚举口径 (同一 rglob 模式, 仅 chrom_2).

    sorted() 仅为本函数输出稳定; 函数内部 rglob 顺序为文件系统顺序,
    random.seed(42) 洗牌基于该顺序 (与既有 n100/n500 池生成时同一 NAS 文件系统).
    """
    cands = []
    for f in sorted(CGEN_DIR.rglob('start_idx_*_cond_scale_1.0_rescaled_phi_0.0.pt')):
        chrom = f.parent.name.split('_')[-1]
        if chrom != '2':
            continue
        cands.append((chrom, int(f.name.split('_')[2]) * 1000))
    return cands


def main():
    ap = argparse.ArgumentParser(description='构造 chr2 held-out 评测区域池 (seed=42, MIN_DIPC=80)')
    ap.add_argument('--n', type=int, default=100, help='入池区域数上限 (过滤后不足则取全部)')
    ap.add_argument('--dipc_data', default='schrodit_data/dipc/processed_data.h5')
    ap.add_argument('--out', default='schrodit_results/pool_regions_seed42_chr2_n100.pt')
    ap.add_argument('--ref_n500', default='schrodit_results/pool_regions_seed42_n500.pt',
                    help='用于自检 (b) 的既有全基因组池')
    ap.add_argument('--ref_n100', default='schrodit_results/pool_regions_seed42_n100.pt',
                    help='用于格式比对的既有池')
    args = ap.parse_args()

    os.chdir(REPO_ROOT)  # eval_0531.CGEN_DIR 为相对路径, 统一以仓库根为 cwd

    # ---------- 候选枚举与自检 (a) ----------
    candidates = enumerate_chr2_candidates()
    cand_set = set(candidates)
    n_files_total = sum(1 for _ in (REPO_ROOT / CGEN_DIR / 'chrom_2').iterdir())
    print(f'[chr2-pool] CGEN_DIR = {CGEN_DIR}')
    print(f'[chr2-pool] (a) chrom_2/ 目录文件总数 (含 cond_scale_5.0/phi_8.0 变体) = {n_files_total}')
    print(f'[chr2-pool] (a) rglob cond_scale_1.0_rescaled_phi_0.0 候选区域数 = {len(candidates)} '
          f'(唯一 (chrom,gidx) = {len(cand_set)}; 目录文件总数口径, '
          f'get_available_regions 实际只枚举 phi_0.0 变体)')

    # ---------- 加载 chr2 DIPC 数据并逐区过滤 (复用 eval_0531 机制) ----------
    t0 = time.time()
    config_ds = load_config_dataset(args.dipc_data, chroms=['2'])
    print(f'[chr2-pool] ConfigDataset(仅 chr2) 加载耗时 {time.time()-t0:.1f}s', flush=True)

    t0 = time.time()
    regions_all = get_available_regions(config_ds, max_regions=None, allowed_chroms=['2'])
    print(f'[chr2-pool] get_available_regions(allowed_chroms=["2"], max_regions=None, '
          f'MIN_DIPC={MIN_DIPC}) 耗时 {time.time()-t0:.1f}s', flush=True)
    print(f'[chr2-pool] 过滤后 chr2 区域数 = {len(regions_all)} / 候选 {len(candidates)}')

    # ---------- 自检 (b): n500 池中 chr2 区域应全部在候选集内 ----------
    ref = torch.load(args.ref_n500, map_location='cpu', weights_only=False)
    ref_chr2 = [(str(r[0]), int(r[1])) for r in ref if str(r[0]) == '2']
    missing = [r for r in ref_chr2 if r not in cand_set]
    print(f'[chr2-pool] (b) 既有 {Path(args.ref_n500).name} 共 {len(ref)} 区域, 其中 chr2 = {len(ref_chr2)}; '
          f'不在 chr2 候选集内的 = {len(missing)} {missing if missing else "(全部命中)"}')

    # ---------- 切片入池与自检 (c)/(d) ----------
    pool = list(regions_all[:args.n])
    truncated = len(regions_all) < args.n
    if truncated:
        print(f'[chr2-pool] (d) 过滤后仅 {len(regions_all)} < {args.n}, 如实取全部 {len(pool)} 个')
    nd_all = [r[2] for r in regions_all]
    nd_pool = [r[2] for r in pool]
    print(f'[chr2-pool] (c) n_dipc 范围: 过滤后全体 [{min(nd_all)}, {max(nd_all)}] (n={len(nd_all)}); '
          f'入池前 {len(pool)} 个 [{min(nd_pool)}, {max(nd_pool)}]')

    # ---------- 落盘 (格式对齐 ref_n100: 元组列表) 并复读校验 ----------
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(pool, out)

    saved = torch.load(out, map_location='cpu', weights_only=False)
    ref_n100 = torch.load(args.ref_n100, map_location='cpu', weights_only=False)
    same_shape = (isinstance(saved, list) and len(saved) == len(pool)
                  and all(isinstance(r, tuple) and len(r) == 3 for r in saved))
    type_match = ({type(r).__name__ for r in saved} == {type(r).__name__ for r in ref_n100}
                  and {type(r[0]).__name__ for r in saved} == {type(r[0]).__name__ for r in ref_n100}
                  and {type(r[1]).__name__ for r in saved} == {type(r[1]).__name__ for r in ref_n100}
                  and {type(r[2]).__name__ for r in saved} == {type(r[2]).__name__ for r in ref_n100})
    print(f'[chr2-pool] 已保存 {out} (len={len(saved)}, 元素结构={type(saved[0]).__name__}'
          f'({type(saved[0][0]).__name__},{type(saved[0][1]).__name__},{type(saved[0][2]).__name__})); '
          f'结构与 {Path(args.ref_n100).name} (len={len(ref_n100)}) 一致: {same_shape and type_match}')
    print(f'[chr2-pool] 池前 5: {saved[:5]}')
    print(f'[chr2-pool] 池后 2: {saved[-2:]}')
    print(f'[chr2-pool] 与 n500 池 chr2 区域交集 = '
          f'{len(set((str(r[0]), int(r[1])) for r in saved) & set(ref_chr2))} / {len(ref_chr2)} '
          f'(chr2 独立洗牌, 顺序与交集不要求等于 n500 子序列)')
    print('[chr2-pool] DONE')


if __name__ == '__main__':
    main()
