#!/usr/bin/env python
"""E1 前置（M4）：逐样本嵌入统计 + 镜像反射枚举。

背景：188 个 results_*.pt 只有逐区域
向量，无逐样本嵌入数据；M4 回答"解析嵌入（距离几何）失败频率/镜像简并"必须重采样。
本脚本对两个模型臂逐区域采样并逐样本记录四组统计：
  (a) 解析嵌入坐标 NaN/inf 计数 —— Conformations(dists).uncorrected_coordinates，即
      _Distances.dists_to_coords 的解析距离几何嵌入（多起点尝试取最优，未做 Adagrad 校正）；
  (b) 嵌入重建误差 err = mean((cdist(coords,coords) - 目标距离图)^2)；
  (c) 距离空间 R² = 1 - SS_res/SS_tot（cdist(coords) vs 目标距离图）；
  (d) 镜像敏感性：每 (模型样本, Dip-C 参考≤50 条) 保存原始与 z→-z 反射两套 Kabsch RMSD
      （复用 evaluate_unified/eval_0531 compute_rmsd_stats 的 mdtraj superpose 口径，逐对
      保存双值矩阵而非只存中位数）。

【口径声明（评审可直引）】
1. 目标距离图 = 采样输出经与主评测完全相同的逆变换：FastEvaluator._sample_batch /
   ChromoGenDiffuser.sample 内部已完成 unfold_().unnormalize_()（归一化逆变换见
   _Distances.Normalizer.__unnormalize），本脚本拿到的即物理距离（单位≈键长，×100=nm）。
2. err/R² 只在 (pred, target) 均为有限值的矩阵元素上计算（目标图 +inf 是 logit(1) 伪影，
   与 dists_to_coords 选起点时 inf_mask 置零的处置一致；含对角元，双方对角均为 0）。
   若某样本坐标含 NaN/inf（嵌入失败），该样本 err/R² 记 NaN，不参与部分重建。
3. R² 为手写公式 1 - SS_res/SS_tot（SS_tot 围绕目标图有限元素均值）；本环境 torcheval
   不可用（importlib 探测为 None），若运行环境存在则对首个区域做交叉核对并打印。
4. 两臂协议与主表一致：DDPM-1000（--sampling_timesteps 不传即全步）、每区 100 样本、
   seed 42（每 区×臂 采样前 torch.manual_seed(42) 重置，保证续跑/复算确定）；
   cond_scales 对齐主表口径（主评测协议
   "纯条件 cond_scales 1.0,0.0" 单对，同 eval_chr2_n100 评测臂）：全部样本
   cond_scale=1.0、rescaled_phi=0.0，无 CFG、无无条件对照臂（条件值逐样本存档备查）。
5. 断点续跑：按区域原子落盘 <out_dir>/<arm>_done.pt，已完成区域跳过、不重复计数；
   嵌入缺失/Dip-C 拉取失败的区域记 {'error': ...} 并计入已完成（避免自链死循环）。

用法：
  # 正式（GPU 作业内，两臂全池 100 区）
  python scripts/evaluation/embedding_stats_e1.py --arms schrodit unet

  # 冒烟（CPU，1 区 × 2 样本 × DDIM-10，产物写 /tmp）
  CUDA_VISIBLE_DEVICES= python scripts/evaluation/embedding_stats_e1.py \
      --arms schrodit unet --max_regions 1 --n_samples 2 \
      --sampling_timesteps 10 --out_dir /tmp/e1_smoke
"""
import argparse
import importlib.util
import os
import sys
import time
from pathlib import Path

import torch

# 复用仓库现有评测代码，不重造轮子：eval_0531 提供 load_config_dataset /
# preload_embeddings（extracted 快路径）；模型加载分别复用 FastEvaluator 与 ChromoGen 类。
_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO))
os.chdir(_REPO)  # 与 eval_0531.py 一致：评测脚本一律以仓库根为工作目录

_spec = importlib.util.spec_from_file_location(
    'eval_0531', _REPO / 'scripts' / 'template' / 'eval_0531.py')
eval_0531 = importlib.util.module_from_spec(_spec)
sys.modules['eval_0531'] = eval_0531
_spec.loader.exec_module(eval_0531)  # 模块级会 os.chdir 到仓库根，副作用与需求一致

from SChroDiT import Conformations  # noqa: E402
from SChroDiT.model.ChromoGen import ChromoGen  # noqa: E402
from SChroDiT.model.Diffuser.inference_utils import FastEvaluator  # noqa: E402

try:
    from torcheval.metrics.regression import R2Score
    HAS_TORCHEVAL = True
except ImportError:
    HAS_TORCHEVAL = False

# 两臂固定协议：主表口径单对纯条件（cond_scales '1.0,0.0'，无 CFG、无无条件臂）。
# 2026-11-10 复核改口径：原 (1.0,0.0)/(0.0,0.0) 两条件各半会令半数样本成为
# cond_scale=0.0 无条件采样，直接聚合 100 样本会掺入无条件分布，与主表不符。
COND_SCALES = ((1.0, 0.0),)
MAX_DIPC_REFS = 50  # 镜像 RMSD 的 Dip-C 参考上限，同 compute_rmsd_stats


# ============================================================
# 采样（两臂各自复用仓库既有加载/采样路径）
# ============================================================

def sample_schrodit(evaluator, emb, per_cond, batch_size, sampling_timesteps):
    """SChroDiT 系：FastEvaluator（模型加载一次 + CFG 批并行，eval_0531 同款）。"""
    dists = []
    for scale, phi in COND_SCALES:
        d = evaluator.sample(
            emb, n_samples=per_cond, cond_scale=scale, rescaled_phi=phi,
            batch_size=batch_size, sampling_timesteps=sampling_timesteps)
        dists.append(d)
    return torch.cat(dists, dim=0)  # (n_samples, 64, 64) 已 unfold+unnormalize


def sample_unet(model, emb, per_cond, batch_size, sampling_timesteps):
    """ChromoGen 类：data/chromogen.pt 经 ChromoGen.from_file 加载，_diffuse 直收
    预计算 EPCOT 嵌入（与 ChromoGen.sample 内部同一私有路径，绕开重复前端前向）。"""
    if sampling_timesteps is not None:
        # 与 FastEvaluator.sample 相同的 DDIM 提速开关（冒烟用；正式跑不传）
        model.diffuser.sampling_timesteps = sampling_timesteps
        model.diffuser.is_ddim_sampling = sampling_timesteps < model.diffuser.num_timesteps
    dists = []
    for scale, phi in COND_SCALES:
        done = 0
        while done < per_cond:
            bs = min(batch_size, per_cond - done)
            emb_batch = emb.unsqueeze(0).expand(bs, -1, -1, -1)  # (bs,1,256,256)
            conf = model._diffuse(emb_batch, scale, phi, False, False)
            dists.append(conf.values.cpu())  # 已 unfold+unnormalize，_diffuse 已回 CPU
            done += bs
    return torch.cat(dists, dim=0)


# ============================================================
# 逐样本统计
# ============================================================

def embed_error_stats(coords, target):
    """(b) err 与 (c) R²。coords (B,N,3)，target (B,N,N) 物理距离图。

    只在 (pred,target) 均有限的元素上计算（口径见文件头 §2）；坐标含 NaN/inf 的样本
    err/R² 置 NaN。double 精度，CPU 即可（64×64 规模）。
    """
    pred = torch.cdist(coords.double(), coords.double())
    tgt = target.double()
    finite = torch.isfinite(pred) & torch.isfinite(tgt)
    diff2 = torch.where(finite, (pred - tgt).square(), torch.zeros_like(pred))
    n_fin = finite.sum(dim=(-2, -1)).clamp(min=1)
    ss_res = diff2.sum(dim=(-2, -1))
    tgt_mean = torch.where(finite, tgt, torch.zeros_like(tgt)).sum(dim=(-2, -1)) / n_fin
    ss_tot = torch.where(finite, (tgt - tgt_mean[..., None, None]).square(),
                         torch.zeros_like(tgt)).sum(dim=(-2, -1))
    err = ss_res / n_fin
    r2 = 1 - ss_res / ss_tot
    bad = ~coords.isfinite().all(-1).all(-1)  # 嵌入失败样本：err/R² 无意义
    err[bad] = float('nan')
    r2[bad] = float('nan')
    return err.float(), r2.float()


def _torcheval_crosscheck(coords, target, r2_hand, tag):
    """torcheval 可用时对手写 R² 交叉核对（每臂首个区域调用一次）。"""
    if not HAS_TORCHEVAL:
        return
    pred = torch.cdist(coords.double(), coords.double())
    m = torch.isfinite(pred) & torch.isfinite(target.double())
    for b in range(coords.shape[0]):
        if not coords[b].isfinite().all():
            continue
        met = R2Score()
        met.update(pred[b][m[b]].unsqueeze(-1), target[b][m[b]].double().unsqueeze(-1))
        r2_ref = met.compute().item()
        if abs(r2_ref - r2_hand[b].item()) > 1e-6 * max(1.0, abs(r2_ref)):
            print(f'[e1] WARNING torcheval R2 mismatch {tag} sample{b}: '
                  f'hand={r2_hand[b].item():.6f} torcheval={r2_ref:.6f}', flush=True)
        else:
            print(f'[e1] torcheval R2 crosscheck OK {tag} sample{b}: {r2_ref:.6f}', flush=True)
        break  # 核对一个样本即可


def mirror_rmsd_pair(model_coords, dipc_coords, max_refs=MAX_DIPC_REFS):
    """(d) 镜像敏感性：原始与 z→-z 反射两套逐对 Kabsch RMSD（nm）。

    复用 compute_rmsd_stats 的口径（center_coordinates → 逐条 Dip-C 参考 superpose →
    rmsd，mdtraj 对含 NaN 构象返回 0 的伪影按非有限坐标掩掉，×100 转 nm），但不聚合
    中位数，逐对返回 (n_ref, n_model) 双矩阵。
    """
    model_centered = model_coords.center_coordinates().float_().cpu()
    dipc_centered = dipc_coords.center_coordinates().float_().cpu()
    # z→-z 反射（center 后反射与反射后 center 等价，Kabsch 平移自由度无碍）
    mirrored = model_centered.clone()
    v = mirrored.values
    v[..., 2] = -v[..., 2]

    rows_orig, rows_mirr = [], []
    for i in range(min(len(dipc_centered), max_refs)):
        ref = dipc_centered[i]
        rows_orig.append(model_centered.clone().superpose(ref, use_mdtraj=True).rmsd(ref, use_mdtraj=True))
        rows_mirr.append(mirrored.clone().superpose(ref, use_mdtraj=True).rmsd(ref, use_mdtraj=True))
    rmsd_orig = torch.stack(rows_orig, dim=0)
    rmsd_mirr = torch.stack(rows_mirr, dim=0)

    # mdtraj 对 NaN 构象返回 0 的伪影修正（对齐 compute_rmsd_stats，含 inf 一并掩掉）
    bad = ~model_centered.values.isfinite().all(-1).all(-1)
    if bad.any():
        rmsd_orig[:, bad] = float('nan')
        rmsd_mirr[:, bad] = float('nan')
    return rmsd_orig * 100, rmsd_mirr * 100  # 键长单位 ×100 → nm


def region_stats(dists_raw, dipc_coords_tensor):
    """单区域全部逐样本统计。dists_raw (n_samples,64,64)，dipc (n_dipc,64,3)。"""
    n_model = dists_raw.shape[0]
    dist_obj = Conformations(dists_raw.float())
    coords_obj = dist_obj.uncorrected_coordinates          # (a) 解析嵌入坐标
    coords = coords_obj.values                             # (n_model, N, 3)

    coord_nan = coords.isnan().sum(dim=(-2, -1)).float()
    coord_inf = coords.isinf().sum(dim=(-2, -1)).float()
    tgt_nan = dists_raw.isnan().sum(dim=(-2, -1)).float()
    tgt_inf = dists_raw.isinf().sum(dim=(-2, -1)).float()

    err, r2 = embed_error_stats(coords, dists_raw)         # (b)(c)
    rmsd_o, rmsd_m = mirror_rmsd_pair(                     # (d)
        Conformations(coords.float()), Conformations(dipc_coords_tensor[:MAX_DIPC_REFS].float()))

    cond_of_sample = torch.tensor(
        [s for s, _ in COND_SCALES for _ in range(n_model // len(COND_SCALES))],
        dtype=torch.float32)

    rec = {
        'n_model': n_model,
        'n_dipc': int(dipc_coords_tensor.shape[0]),
        'n_dipc_used': int(min(dipc_coords_tensor.shape[0], MAX_DIPC_REFS)),
        'cond_of_sample': cond_of_sample,
        'coord_nan_count': coord_nan,
        'coord_inf_count': coord_inf,
        'target_nan_count': tgt_nan,
        'target_inf_count': tgt_inf,
        'err': err,
        'r2': r2,
        'rmsd_orig_nm': rmsd_o,
        'rmsd_mirror_nm': rmsd_m,
    }
    return rec, coords  # coords 仅供 torcheval 交叉核对，不落盘


# ============================================================
# 断点续跑的落盘（原子写，防 timeout 截断产生半文件）
# ============================================================

def load_done(path):
    if not path.exists():
        return {'config': None, 'regions_done': [], 'per_region': {}}
    try:
        return torch.load(path, map_location='cpu', weights_only=False)
    except Exception as e:  # 损坏文件：备份后从空重开（按区域粒度损失最小）
        print(f'[e1] done 文件损坏({e})，备份后重开: {path}', flush=True)
        os.replace(path, str(path) + '.corrupt')
        return {'config': None, 'regions_done': [], 'per_region': {}}


def save_done(path, data):
    tmp = str(path) + '.tmp'
    torch.save(data, tmp)
    os.replace(tmp, path)


# ============================================================
# 主流程
# ============================================================

def run_arm(arm, args, pool, config_ds, emb_cache, device):
    """跑一个模型臂的全部未完成区域。返回 (新完成数, 是否全部完成)。"""
    out_dir = Path(args.out_dir)
    out_dir.mkdir(exist_ok=True, parents=True)
    done_path = out_dir / f'{arm}_done.pt'
    done = load_done(done_path)
    done.setdefault('regions_done', [])
    done.setdefault('per_region', {})
    done_key = {(str(c), int(s)) for c, s in done['regions_done']}
    pending = [(str(c), int(s)) for c, s, _ in pool if (str(c), int(s)) not in done_key]

    print(f'[e1:{arm}] device={device} 已完成 {len(done["regions_done"])}/{len(pool)}，'
          f'待跑 {len(pending)}', flush=True)
    if not pending:
        return 0, True

    # 模型按臂加载一次（正式臂在 GPU 上；unet 臂 = ChromoGen 类；
    # unet600k 臂 2026-11-17 增：我方 Trainer 存的 U-Net 检查点走 FastEvaluator 路径
    # ——与 n500/chr2 评测同加载路径（SChroDiTDiffuser.from_dict 按 config 分发），实证兼容）
    t0 = time.time()
    if arm == 'schrodit':
        worker = FastEvaluator(args.model_schrodit, device=device,
                               use_cfg_batch=True, use_step_cache=False)
    elif arm == 'unet600k':
        worker = FastEvaluator(args.model_unet600k, device=device,
                               use_cfg_batch=True, use_step_cache=False)
    else:
        worker = ChromoGen.from_file(args.model_unet)
        worker = worker.to(device)
    print(f'[e1:{arm}] 模型加载 {time.time()-t0:.1f}s', flush=True)

    crosschecked = False
    n_new = 0
    t_arm = time.time()
    for k, (chrom, start_idx) in enumerate(pending):
        torch.manual_seed(args.seed)  # 每 区×臂 重置种子，续跑可复算
        t0 = time.time()
        emb = emb_cache.get((chrom, start_idx))
        rec = None
        if emb is None:
            rec = {'error': 'embedding missing'}
        else:
            try:
                fetch = config_ds.fetch_specific_coords(chrom, start_idx)
                dipc = None if fetch is None else fetch[1]
                if dipc is None or dipc.shape[0] == 0:
                    rec = {'error': 'dipc missing'}
            except Exception as e:
                rec = {'error': f'dipc fetch failed: {e}'}

        if rec is None:
            if arm in ('schrodit', 'unet600k'):
                # FastEvaluator 路径（unet600k 同为 SChroDiTDiffuser 包装，sample 接口一致）
                dists = sample_schrodit(worker, emb, args.n_samples // len(COND_SCALES),
                                        args.batch_size, args.sampling_timesteps)
            else:
                dists = sample_unet(worker, emb, args.n_samples // len(COND_SCALES),
                                    args.batch_size, args.sampling_timesteps)
            rec, coords = region_stats(dists, dipc)
            if not crosschecked and HAS_TORCHEVAL:
                _torcheval_crosscheck(coords, dists, rec['r2'], f'{arm}:{chrom}:{start_idx}')
                crosschecked = True

        rec['wall_time_s'] = time.time() - t0
        key = f'{chrom}_{start_idx}'
        done['per_region'][key] = rec
        done['regions_done'].append((chrom, start_idx))
        n_new += 1
        save_done(done_path, done)  # 每区域原子落盘，55min 切片随时可断

        if 'error' in rec:
            print(f'[e1:{arm}] ({k+1}/{len(pending)}) {chrom}:{start_idx} '
                  f'跳过({rec["error"]})', flush=True)
        else:
            fin = rec['r2'].isfinite().sum().item()
            print(f'[e1:{arm}] ({k+1}/{len(pending)}) {chrom}:{start_idx} '
                  f'n={rec["n_model"]} dipc={rec["n_dipc_used"]} '
                  f'R2有限={fin} err_med={rec["err"].nanmedian().item():.4g} '
                  f'nan坐标样本={int((rec["coord_nan_count"] > 0).sum())} '
                  f't={rec["wall_time_s"]:.0f}s', flush=True)

    print(f'[e1:{arm}] 本片新增 {n_new} 区，用时 {(time.time()-t_arm)/60:.1f}min，'
          f'累计 {len(done["regions_done"])}/{len(pool)}', flush=True)
    del worker
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return n_new, len(done['regions_done']) >= len(pool)


def main():
    parser = argparse.ArgumentParser(description='E1 逐样本嵌入统计+镜像反射枚举（M4）')
    parser.add_argument('--arms', nargs='+', default=['schrodit', 'unet'],
                        choices=['schrodit', 'unet', 'unet600k'])
    parser.add_argument('--model_schrodit', type=str, default='results/full_600k/model-120.pt')
    parser.add_argument('--model_unet', type=str, default='data/chromogen.pt')
    parser.add_argument('--model_unet600k', type=str, default='results/unet_600k/model-120.pt',
                        help='E2 统一协议重训 U-Net（2026-11-17 增臂，受控口径 MDS 统计）')
    parser.add_argument('--pool', type=str, default='schrodit_results/pool_regions_seed42_n100.pt',
                        help='seed-42 主表 100 区域池 (chrom, start_idx, n_dipc)')
    parser.add_argument('--dipc_data', type=str, default='schrodit_data/dipc/processed_data.h5')
    parser.add_argument('--embedding_dir', type=str, default='schrodit_data/embeddings/GM12878/')
    parser.add_argument('--n_samples', type=int, default=100,
                        help='每区样本数（全部为纯条件 cond_scale=1.0，主表口径）')
    parser.add_argument('--batch_size', type=int, default=50, help='单次采样批大小')
    parser.add_argument('--sampling_timesteps', type=int, default=None,
                        help='DDIM 步数；不传=DDPM-1000 全步（主表协议）')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--max_regions', type=int, default=None, help='冒烟限区域数')
    parser.add_argument('--device', type=str, default='cuda', help="cuda 或 'cpu'")
    parser.add_argument('--out_dir', type=str, default='schrodit_results/e1_embed_stats')
    args = parser.parse_args()

    pool = [(str(c), int(s), int(n)) for c, s, n in
            torch.load(args.pool, map_location='cpu', weights_only=False)]
    if args.max_regions is not None:
        pool = pool[:args.max_regions]
    print(f'[e1] 区域池 {len(pool)} 区，样本/区 {args.n_samples}，'
          f'条件 {COND_SCALES}（每条件 {args.n_samples // len(COND_SCALES)} 样本，主表纯条件口径），'
          f'sampling_timesteps={args.sampling_timesteps or "DDPM全步"}，'
          f'seed={args.seed}，torcheval={HAS_TORCHEVAL}', flush=True)

    device = args.device
    if device.startswith('cuda') and not torch.cuda.is_available():
        print('[e1] CUDA 不可用，回退 CPU', flush=True)
        device = 'cpu'
    n_gpu = torch.cuda.device_count() if device.startswith('cuda') else 0

    # 数据加载（复用 eval_0531：ConfigDataset 只装池内染色体，嵌入 extracted 快路径）
    needed = sorted({c for c, _, _ in pool})
    config_ds = eval_0531.load_config_dataset(args.dipc_data, chroms=needed)
    emb_cache = eval_0531.preload_embeddings(args.embedding_dir, pool)
    print(f'[e1] 嵌入缓存 {len(emb_cache)}/{len(pool)}', flush=True)

    summary = {}
    try:
        for i, arm in enumerate(args.arms):
            arm_device = f'cuda:{i % n_gpu}' if n_gpu else 'cpu'  # 两臂分占两卡
            n_new, complete = run_arm(arm, args, pool, config_ds, emb_cache, arm_device)
            summary[arm] = (n_new, complete)
    except Exception:
        import traceback
        traceback.print_exc()
        sys.exit(3)  # 真实故障：非 0 退出，交给 trampoline/afterany 续链重试

    print('[e1] 本片汇总: ' + ', '.join(
        f'{a}: 新增{n} {"全池完成" if c else "未完"}' for a, (n, c) in summary.items()),
        flush=True)
    # 正常收尾一律 exit 0（中途片未完属预期）；"是否全池完成"由 trampoline 读
    # <arm>_done.pt 的 regions_done 判定，不用本进程退出码。
    sys.exit(0)


if __name__ == '__main__':
    main()
