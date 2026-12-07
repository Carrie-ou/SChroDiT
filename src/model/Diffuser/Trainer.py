'''
Adapted from https://github.com/lucidrains/denoising-diffusion-pytorch/blob/main/denoising_diffusion_pytorch/denoising_diffusion_pytorch.py
Greg Schuette 2023-2024
'''
import math
from collections import OrderedDict
from pathlib import Path
from multiprocessing import cpu_count
from concurrent.futures import ThreadPoolExecutor
import warnings
import torch
from torch.optim import Adam
from tqdm.auto import tqdm
from accelerate import Accelerator
import sys
sys.path.insert(0,'./')
from .helper_functions import *
sys.path.insert(1,'../data_utils')
from ...Conformations._OrigamiTransform import OrigamiTransform
origami_transform = OrigamiTransform()

###
def divisible_by(numer, denom):
    return (numer % denom) == 0

class Trainer(object):
    def __init__(
        self,
        diffusion_model,
        dataloader,
        *,
        gradient_accumulate_every = 1,
        train_lr = 1e-4,
        train_num_steps = 100000,
        adam_betas = (0.9, 0.99),
        save_and_sample_every = 1000,
        results_folder = './results',
        amp = False,
        mixed_precision_type = 'fp16',
        split_batches = True,
        max_grad_norm = 1.,
        save_latest_only = True,
        load_and_save_in_parallel = False,
        sp_world_size = 1,
        compile_model = True,
    ):
        super().__init__()

        self.sp_world_size = sp_world_size

        # Whether to save/load data in parallel. Helpful/saves time if on a distributed system where these files are likely on different drives.
        self.load_and_save_in_parallel = load_and_save_in_parallel

        # SP requires all ranks in the SP group to see the same batch
        if sp_world_size > 1:
            split_batches = False

        # accelerator, to help distribute the model across resources/GPUs (didn't really do anything in the ChromoGen work due to our cluster's setup)
        self.accelerator = Accelerator(
            split_batches = split_batches,
            mixed_precision = mixed_precision_type if amp else 'no'
        )

        # model

        self.model = diffusion_model
        self.channels = diffusion_model.channels
        is_ddim_sampling = diffusion_model.is_ddim_sampling

        # sampling and training hyperparameters
        self.save_and_sample_every = save_and_sample_every

        self.gradient_accumulate_every = gradient_accumulate_every
        assert (dataloader.batch_size * gradient_accumulate_every) >= 16, (
            'Your effective batch size (dataloader.batch_size x gradient_accumulate_every) should be at least 16, but the provided parameters '
            f'yield ({dataloader.batch_size}x{gradient_accumulate_every}) = {dataloader.batch_size*gradient_accumulate_every}.'
        )

        self.train_num_steps = train_num_steps
        self.image_size = diffusion_model.image_size

        self.max_grad_norm = max_grad_norm

        # dataset/dataloader (all under one hood in the ChromoGen repo)
        self.dl = dataloader

        # optimizer
        self.opt = Adam(diffusion_model.parameters(), lr = train_lr, betas = adam_betas)

        # Save directory
        self.results_folder = Path(results_folder)
        self.results_folder.mkdir(exist_ok = True, parents=True)

        # step counter state
        self.step = 0

        # [ACCEL] torch.compile: compile inner model BEFORE DDP wrapper (per PyTorch docs)
        if compile_model:
            self.model = torch.compile(self.model)

        # prepare model, dataloader, optimizer with accelerator
        self.model, self.opt, self.dl = self.accelerator.prepare(self.model, self.opt, self.dl)

        # Set up data-parallel sharding for custom DataLoader
        if hasattr(self.dl, 'set_distributed'):
            num_processes = self.accelerator.num_processes
            dp_size = num_processes // self.sp_world_size
            if dp_size > 1:
                dp_rank = self.accelerator.process_index // self.sp_world_size
                self.dl.set_distributed(dp_size, dp_rank)

        # Whether to preserve all versions of the model (each milestone) or to overwrite them. 
        self.save_latest_only = save_latest_only

    @property
    def device(self):
        return self.accelerator.device

    def save(self, milestone,parallel_save=None):
        # If files are on different drives, it can save time to save the model and trainer in parallel. 
        parallel_save = self.load_and_save_in_parallel if parallel_save is None else parallel_save
        
        if not self.accelerator.is_local_main_process:
            return

        unwrapped = self.accelerator.unwrap_model(self.model)
        state_dict = self.accelerator.get_state_dict(self.model)
        # Strip torch.compile _orig_mod. prefix so checkpoints are portable
        state_dict = OrderedDict(
            (k.replace('_orig_mod.', '', 1) if k.startswith('_orig_mod.') else k, v)
            for k, v in state_dict.items()
        )
        model_data = {
            'model': state_dict,
            'unet_config': unwrapped.model.config,
            'diffusion_config': unwrapped.config
        }
        trainer_data = {
            'step': self.step,
            'opt': self.opt.state_dict(),
            'scaler': self.accelerator.scaler.state_dict() if exists(self.accelerator.scaler) else None,
        }
        with ThreadPoolExecutor(max_workers=int(parallel_save) + 1) as executor:
            # Submit the save jobs. 
            future1 = executor.submit(torch.save,model_data, str(self.results_folder / f'model-{milestone}.pt'))
            future2 = executor.submit(torch.save,trainer_data, str(self.results_folder / f'trainer-{milestone}.pt'))

            # Raise exception if one appeared in either of the processes
            future1.result()
            future2.result()
            
        # If desired, delete the prior version of the model now that the new version has successfully saved
        if self.save_latest_only and milestone > 1:
            if (prior_save:= Path(self.results_folder  / f'model-{milestone-1}.pt')).exists():
                prior_save.unlink()
            if (prior_save:= Path(self.results_folder  / f'trainer-{milestone-1}.pt')).exists():
                prior_save.unlink()
    
    def load(self, milestone=-1, parallel_load=None):
        # If files are on different drives, it can save time to load the model and trainer files in parallel. 
        parallel_load = self.load_and_save_in_parallel if parallel_load is None else parallel_load
        
        accelerator = self.accelerator
        device = accelerator.device

        if milestone == -1:
            milestones = {int(fn[6:-3]) for fn1 in self.results_folder.glob('*.pt') if (fn:=fn1.name)[:6] == 'model-'}
            milestones = sorted(milestones.intersection({
                int(fn[8:-3]) for fn1 in self.results_folder.glob('*.pt') if (fn:=fn1.name)[:8] == 'trainer-'
            }))
            if milestones:
                milestone = milestones[-1]
            else:
                warnings.warn(f'No model/trainer file pairs located in save directory {self.results_folder}. Skipping load.')
                return

        f = self.results_folder / f'model-{milestone}.pt'
        f1 = self.results_folder / f'trainer-{milestone}.pt'
        if not f.is_file():
            if not f1.is_file():
                warnings.warn(f'Specified milestone, {milestone}, has neither model file {f.name} nor trainer file {f1.name} inside save directory {f.parent}. Skipping load.')
            else:
                warnings.warn(f'Specified milestone, {milestone}, does not have associated model file {f.name} inside save directory {f.parent}. Skipping load.')
            return
        if not f1.is_file():
            warnings.warn(f'Specified milestone, {milestone}, does not have associated trainer file {f1.name} inside save directory {f.parent}. Skipping load.')
            return
        
        print(f'Loading model and trainer files with milestone {milestone} from save directory {f.parent}.',flush=True)
        with ThreadPoolExecutor(max_workers=int(parallel_load)+1) as executor:

            # Load model data. Unwrap DDP to reach the model with .load()
            unwrapped = self.accelerator.unwrap_model(self.model)
            future1 = executor.submit(unwrapped.load, str(f))

            # Load trainer data 
            future2 = executor.submit(torch.load, str(f1), map_location=device)

            # Fetch the fully loaded trainer data once the future is complete. 
            data = future2.result()

            # Place trainer data into the relevant objects
            self.step = data['step']
            self.opt.load_state_dict(data['opt'])
            if exists(self.accelerator.scaler) and exists(data.get('scaler')):
                self.accelerator.scaler.load_state_dict(data['scaler'])

            # If a version is specified (not relevant in version 1), then tell the user which version was loaded. 
            if 'version' in data:
                print(f"loaded from version {data['version']}",flush=True)

            # Raises exception if something went wrong in that process. 
            future1.result()
                
        print('Model and trainer successfully loaded',flush=True)
        

    def train(self):
        # [DIAG] Per-rank instrumentation to localize the deterministic ~13458-step
        # NCCL timeout (16308/16319: rank 3 stops enqueuing collectives after
        # SeqNum 161500 while others reach 161508 -> rank 3 wedges mid-step, almost
        # certainly in next(self.dl)). Three orthogonal probes, all zero-cost on the
        # happy path:
        #   (1) per-segment wall-time (fetch/fwd/bwd) + slow-segment (>30s) alert
        #       that dumps all thread stacks via faulthandler -> pinpoints the wedge.
        #   (2) a 30s background watchdog writing rank/step/phase to a heartbeat
        #       file -> on timeout, the last phase + stack reveal where it stuck.
        #   (3) faulthandler SIGUSR1 registration -> `kill -USR1 <pid>` dumps all
        #       thread stacks on demand for a live-hung rank.
        import time as _time, signal as _signal, threading as _threading, faulthandler as _fh
        import os as _os
        accelerator = self.accelerator
        device = accelerator.device
        rank = accelerator.process_index

        _fh.enable()
        try:
            _fh.register(_signal.SIGUSR1, all_threads=True, chain=False)
        except (ValueError, OSError):
            pass

        _diag = {'step': int(self.step), 'phase': 'init', 'pid': _os.getpid(),
                 'phase_start': _time.perf_counter(), 'wedged_dumped': False}
        _stop_wd = _threading.Event()
        def _watchdog():
            while not _stop_wd.wait(30):
                try:
                    _ps = _diag.get('phase_start')
                    _phase = _diag['phase']
                    _line = (f'{_time.time():.0f} pid={_diag["pid"]} rank={rank} '
                             f'step={_diag["step"]} phase={_phase}')
                    if _ps is not None:
                        _line += f' phase_elapsed={_time.perf_counter()-_ps:.0f}s'
                    with open(self.results_folder / f'heartbeat_r{rank}.log', 'a') as _fh2:
                        _fh2.write(_line + '\n')
                    # [DIAG] Auto-dump all-thread stacks if ANY single phase
                    # (fetch/origami/fwd/bwd/barrier1/clip/opt/barrier2/save)
                    # runs >60s. The
                    # 16308/16319 crash wedged in BACKWARD (NCCL allreduce), NOT
                    # fetch, so a fetch-only gate would miss the headline case. A
                    # collective wedge in backward/barrier/clip blocks in C++ and
                    # RELEASES the GIL, so this daemon CAN acquire it to dump and
                    # pinpoint whether main is in accelerator.backward /
                    # wait_for_everyone / clip_grad_norm_ vs a fetch pop(0).result().
                    if _ps is not None and not _diag.get('wedged_dumped') \
                            and (_time.perf_counter() - _ps) > 60:
                        _diag['wedged_dumped'] = True
                        _el = _time.perf_counter() - _ps
                        with open(self.results_folder /
                                  f'fault_auto_r{rank}_step{_diag["step"]}_{_phase}.log', 'w') as _fh3:
                            _fh.dump_traceback(_fh3, all_threads=True)
                        print(f'[DIAG rank{rank}] AUTO-DUMP phase={_phase} wedged {_el:.0f}s '
                              f'@step={_diag["step"]}', flush=True)
                except Exception:
                    pass
        _threading.Thread(target=_watchdog, daemon=True).start()

        def _slow_warn(seg, t):
            # Append DataLoader-internal segment times if the custom loader exposes them
            # (see DataLoader.__next instrumentation). self.dl may be the raw loader.
            dl = self.dl
            dl_t = ''
            if hasattr(dl, '_t_idx'):
                dl_t = (f' [dl idx={getattr(dl,"_t_idx",-1):.3f}'
                        f' emb_fetch={getattr(dl,"_t_emb_fetch",-1):.3f}'
                        f' emb_to={getattr(dl,"_t_emb",-1):.3f}'
                        f' cfg_fetch={getattr(dl,"_t_cfg_fetch",-1):.3f}'
                        f' cfg_to={getattr(dl,"_t_cfg",-1):.3f}]')
            ga = (torch.cuda.memory_allocated()/1e9) if torch.cuda.is_available() else -1
            gr = (torch.cuda.memory_reserved()/1e9) if torch.cuda.is_available() else -1
            print(f'[DIAG rank{rank}] SLOW {seg}={t:.1f}s @step={_diag["step"]} '
                  f'phase={_diag["phase"]}{dl_t} gpu_alloc={ga:.1f}G gpu_res={gr:.1f}G',
                  flush=True)
            try:
                with open(self.results_folder / f'fault_r{rank}_step{_diag["step"]}_{seg}.log', 'w') as _fh3:
                    _fh.dump_traceback(_fh3, all_threads=True)
            except Exception:
                pass

        def _set_phase(name):
            # [DIAG] Centralize phase transitions so the watchdog's per-phase
            # deadline (auto-dump at >60s) covers EVERY phase, not just fetch.
            # The 16308/16319 crash wedged in BACKWARD (NCCL allreduce), where a
            # fetch-only gate is blind. Collective wedges (backward/barrier/clip)
            # block in C++ and release the GIL, so the daemon can still dump.
            _diag['phase'] = name
            _diag['phase_start'] = _time.perf_counter()
            _diag['wedged_dumped'] = False

        with tqdm(initial = self.step, total = self.train_num_steps, disable = not accelerator.is_main_process, leave=None) as pbar:

            while self.step < self.train_num_steps:

                total_loss = 0.

                for _ in range(self.gradient_accumulate_every):
                    # Get next batch
                    _set_phase('fetch')
                    _t0 = _time.perf_counter()
                    dist_maps, embeddings = next(self.dl)
                    _t_fetch = _time.perf_counter() - _t0

                    # SP: broadcast batch so all SP ranks process the same data
                    if self.sp_world_size > 1:
                        import torch.distributed as dist
                        from .sequence_parallel import get_sp_group
                        group = get_sp_group()
                        dist.broadcast(dist_maps, src=0, group=group)
                        dist.broadcast(embeddings, src=0, group=group)

                    # Perform the origami transform
                    _set_phase('origami')
                    dist_maps = origami_transform(dist_maps)

                    _set_phase('fwd')
                    _t0 = _time.perf_counter()
                    with self.accelerator.autocast():
                        loss = self.model(dist_maps,embeddings)
                        loss = loss / self.gradient_accumulate_every
                        total_loss += loss.item()
                    _t_fwd = _time.perf_counter() - _t0

                    _set_phase('bwd')
                    _t0 = _time.perf_counter()
                    self.accelerator.backward(loss)
                    _t_bwd = _time.perf_counter() - _t0

                    # [DIAG] slow-segment alerts + periodic per-rank timing line
                    for _seg, _t in (('fetch', _t_fetch), ('fwd', _t_fwd), ('bwd', _t_bwd)):
                        if _t > 30:
                            _slow_warn(_seg, _t)
                    if self.step % 500 == 0:
                        _dlt = ''
                        if hasattr(self.dl, '_t_idx'):
                            _dlt = (f' [idx={getattr(self.dl,"_t_idx",-1):.3f}'
                                    f' ef={getattr(self.dl,"_t_emb_fetch",-1):.3f}'
                                    f' et={getattr(self.dl,"_t_emb",-1):.3f}'
                                    f' cf={getattr(self.dl,"_t_cfg_fetch",-1):.3f}'
                                    f' ct={getattr(self.dl,"_t_cfg",-1):.3f}]')
                        print(f'[DIAG rank{rank}] step={self.step} fetch={_t_fetch:.3f} '
                              f'fwd={_t_fwd:.3f} bwd={_t_bwd:.3f} loss={total_loss:.4f}{_dlt}',
                              flush=True)

                pbar.set_description(f'loss: {total_loss:.4f}')

                _set_phase('barrier1')
                accelerator.wait_for_everyone()
                _set_phase('clip')
                accelerator.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)

                _set_phase('opt')
                self.opt.step()
                self.opt.zero_grad()

                _set_phase('barrier2')
                accelerator.wait_for_everyone()

                self.step += 1
                _diag['step'] = int(self.step)
                if accelerator.is_main_process:

                    if self.step != 0 and divisible_by(self.step, self.save_and_sample_every):
                        with torch.inference_mode():
                            milestone = self.step // self.save_and_sample_every
                        _set_phase('save')
                        self.save(milestone)

                pbar.update(1)

        _stop_wd.set()
        accelerator.print('training complete')
