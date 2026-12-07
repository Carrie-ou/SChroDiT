'''
Adapted from https://github.com/lucidrains/denoising-diffusion-pytorch/blob/main/denoising_diffusion_pytorch/classifier_free_guidance.py
Greg Schuette 2023-2024
'''
import math
from functools import partial
from collections import namedtuple
import warnings

import torch
from torch import nn
import torch.nn.functional as F
from torch.cuda.amp import autocast

from einops import rearrange, reduce

from tqdm.auto import tqdm

import sys
sys.path.insert(0,'./')
from .helper_functions import *
from .Unet import Unet
from pathlib import Path

ModelPrediction =  namedtuple('ModelPrediction', ['pred_noise', 'pred_x_start'])

# [INS-AWARE] Distance-domain insulation loss
def distance_insulation_loss(pred_dist, target_dist, window_size=7):
    """
    Auxiliary loss that encourages the model to preserve TAD boundary signals
    in the distance map's insulation profile.

    Args:
        pred_dist:   (B, N, N) predicted distance matrix (unfolded from Origami)
        target_dist: (B, N, N) ground truth distance matrix
        window_size: int, sliding window radius (default 7, matches evaluation)
    Returns:
        loss: scalar, MSE of distance insulation profiles
    """
    B, N, _ = pred_dist.shape
    ws = window_size

    # Pre-compute index meshgrid for the sliding window
    i_idx = torch.arange(-ws, 0, device=pred_dist.device).unsqueeze(1)  # (ws, 1)
    j_idx = torch.arange(1, ws + 1, device=pred_dist.device).unsqueeze(0)  # (1, ws)

    pred_di = []
    target_di = []
    for k in range(ws, N - ws):
        # Mean distance between left block [k-w:k] and right block [k+1:k+w]
        pred_block = pred_dist[:, i_idx + k, j_idx + k]    # (B, ws, ws)
        target_block = target_dist[:, i_idx + k, j_idx + k]

        pred_di.append(pred_block.mean(dim=(-2, -1)))       # (B,)
        target_di.append(target_block.mean(dim=(-2, -1)))    # (B,)

    pred_di = torch.stack(pred_di, dim=1)      # (B, N-2w)
    target_di = torch.stack(target_di, dim=1)  # (B, N-2w)

    return F.mse_loss(pred_di, target_di)


# [DISTILL] Contact-domain losses aligned with evaluation metrics
def distance_to_contact(dist_map, r_c=1.5, sigma=3.72, decay=3.45):
    """
    Convert distance map (nm) to contact probability, matching the corrected
    evaluation script (scripts/template/eval_0531.py). Both branches are
    divided by 2 so the function is continuous at r_c.

    Args:
        dist_map: (B, N, N) distance matrix in nm
    Returns:
        contact: (B, N, N) contact probability
    """
    return torch.where(
        dist_map < r_c,
        0.5 * (1 + torch.tanh(sigma * (r_c - dist_map))),
        0.5 * (r_c / dist_map) ** decay,
    )


def compute_log2_insulation(contact_map, window_size=7):
    """
    Compute log2 sliding-window insulation score from a contact map,
    matching HiCMap.compute_insulation (the eval ground truth).

    Uses the CROSS-DIAGONAL block rows [k-ws,k), cols (k,k+ws] -- the single
    block straddling the boundary at k -- exactly as
    src/data_utils/HiCMap.py:compute_insulation (i in [-ws,0), j in (1,ws],
    v[i+k,j+k].mean().log2()). Mean (not sum) is PCC-equivalent to both
    HiCMap.compute_insulation (mean) and eval_0531.compute_insulation_pcc
    (sum, differs only by additive log2(ws*ws), PCC-invariant).

    [BUGFIX] The previous implementation used log2(right_self_block /
    left_self_block) -- a ratio of two ON-diagonal self-blocks -- which is a
    different statistic from the cross-diagonal block the eval metric uses.
    All insulation/contact+insulation distillation was optimizing the wrong
    objective. This fix aligns training with eval index-for-index.

    Args:
        contact_map: (B, N, N) contact probability matrix (real-nm-derived)
        window_size: int, sliding window radius (default 7, matches eval)
    Returns:
        ins: (B, N - 2*window_size) log2 insulation score vector
    """
    B, N, _ = contact_map.shape
    ws = window_size
    i_idx = torch.arange(-ws, 0, device=contact_map.device).unsqueeze(1)   # (ws, 1) -> [-ws, 0)
    j_idx = torch.arange(1, ws + 1, device=contact_map.device).unsqueeze(0)  # (1, ws) -> (0, ws]
    scores = []
    for k in range(ws, N - ws):
        block = contact_map[:, i_idx + k, j_idx + k]            # (B, ws, ws) cross-diagonal block
        # log2 in fp32: 1e-12 is below fp16 min-normal (~6e-8) and would underflow
        # to 0 -> log2(0)=-inf -> NaN grad. mean().float() forces fp32 for the log2.
        scores.append(block.mean(dim=(-2, -1)).float().clamp(min=1e-12).log2())
    return torch.stack(scores, dim=1)                            # (B, N - 2*ws)


# [DISTILL] Feature-layer distillation helpers
class ActivationHook:
    """Capture intermediate layer outputs during forward passes."""
    def __init__(self):
        self.activations = {}
        self._handles = []

    def register(self, model, layer_name, key):
        module = model.get_submodule(layer_name)

        def hook(mod, inp, out):
            self.activations[key] = out
            return out

        self._handles.append(module.register_forward_hook(hook))

    def clear(self):
        self.activations.clear()

    def remove(self):
        for h in self._handles:
            h.remove()
        self._handles.clear()


class FeatureAdapter(nn.Module):
    """
    Project a student feature map to a teacher feature map's shape.

    Supports two student input layouts:
      - Token sequence: (B, N, D) -> reshape to (B, D, H, W)
      - Spatial feature: (B, C, H, W) -> kept as-is
    Output is always (B, C_teacher, H_teacher, W_teacher).
    """
    def __init__(self, in_shape, out_shape):
        super().__init__()
        self.in_is_token = len(in_shape) == 2
        if self.in_is_token:
            n_tokens, in_dim = in_shape
            gh = int(n_tokens ** 0.5)
            gw = n_tokens // gh
            assert gh * gw == n_tokens, (
                f"FeatureAdapter: token count {n_tokens} is not a perfect square"
            )
            self.grid_h = gh
            self.grid_w = gw
            in_channels = in_dim
            in_h, in_w = gh, gw
        else:
            in_channels, in_h, in_w = in_shape

        out_channels, out_h, out_w = out_shape

        self.proj = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        if (in_h, in_w) != (out_h, out_w):
            self.pool = nn.AdaptiveAvgPool2d((out_h, out_w))
        else:
            self.pool = nn.Identity()

    def forward(self, x):
        if self.in_is_token:
            b, n, d = x.shape
            x = x.transpose(1, 2).reshape(b, d, self.grid_h, self.grid_w)
        x = self.proj(x)
        x = self.pool(x)
        return x

    @staticmethod
    def _shape_of(act):
        # Drop batch dimension to get feature descriptor
        shape = tuple(act.shape[1:])
        if len(shape) == 2:
            return shape  # (N, D)
        elif len(shape) == 3:
            # (C, H, W) or (H, W, C); assume channels-first for conv features
            return shape
        elif len(shape) == 4:
            return shape[1:]
        else:
            raise ValueError(f"Unsupported activation shape {act.shape}")


# For printing errors
def format_item(item):
    if isinstance(item,tuple) and len(item)==2:
        return f'{item[0]} ({item[1]})'
    else:
        return format(item)
        
def format_list(l):
    l = [format_item(item) for item in l]
    match len(l):
        case 0:
            return ''
        case 1:
            return f'{l[0]}'
        case 2:
            return f'{l[0]} and l{[1]}'
        case _:
            l[-1] = f'and {l[-1]}'
            return ', '.join(l)

# gaussian diffusion trainer class

def extract(a, t, x_shape):
    b, *_ = t.shape
    out = a.gather(-1, t)
    return out.reshape(b, *((1,) * (len(x_shape) - 1)))

def linear_beta_schedule(timesteps):
    scale = 1000 / timesteps
    beta_start = scale * 0.0001
    beta_end = scale * 0.02
    return torch.linspace(beta_start, beta_end, timesteps, dtype = torch.float64)

def cosine_beta_schedule(timesteps, s = 0.008):
    """
    cosine schedule
    as proposed in https://openreview.net/forum?id=-NEXDKk8gZ
    """
    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps, dtype = torch.float64)
    alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clip(betas, 0, 0.999)

class GaussianDiffusion(nn.Module):
    __version__ = 1.0
    def __init__(
        self,
        model,
        *,
        image_size,
        timesteps = 1000,
        sampling_timesteps = None,
        objective = 'pred_noise',
        beta_schedule = 'cosine',
        ddim_sampling_eta = 1.,
        offset_noise_strength = 0.,
        min_snr_loss_weight = False,
        min_snr_gamma = 5,
        # [INS-AWARE] Insulation-aware loss parameters
        use_insulation_loss = False,
        lambda_ins = 0.1,
        # [INS-EVAL] Eval-aligned insulation aux loss on TARGET (x_start), contact-domain
        use_insulation_eval_loss = False,
        lambda_ins_eval = 0.0,
        # [DISTILL] Knowledge distillation from a teacher diffuser
        distill_teacher = None,
        lambda_distill = 0.0,
        distill_mode = 'x0',
        distill_feature_pairs = None,
        # [LRW] Long-range-weighted primary diffusion loss (SepRamp ablation).
        # See build block below + p_losses. alpha=0 recovers uniform (baseline).
        sep_weight = False,
        sep_alpha = 3.0,
        # [MSL] Multi-scale auxiliary loss (Tier-1 Scheme 2): avg-pool the folded
        # [C,image_size,image_size] prediction/target at kernel sizes 2/4/8 and
        # add per-resolution MSE as auxiliary terms. Coarse resolutions (pool8
        # -> image_size/8) aggregate large genomic blocks and supervise the
        # long-range structure that the single-resolution MSE underweights.
        multiscale_loss = False,
        multiscale_weights = (0.5, 0.5, 0.5),   # pool2 / pool4 / pool8 aux weights
        # [FREQ] Frequency-domain auxiliary loss (Tier-1 Scheme 3): weighted MSE
        # on the 2D FFT magnitude spectrum, low frequencies (long-range spatial
        # patterns) upweighted via w(u,v) ∝ 1/(u²+v²+eps), mean-normalized to 1.
        # Run in fp32 (fft2 is not fp16/bf16-safe).
        freq_loss = False,
        freq_lambda = 0.5,
        freq_eps = 1e-3,
        embedding_dimensions = (1, 256, 256),
    ):
        super().__init__()

        # Used to save the config in the relevant file while training the model.
        self.config = locals()
        self.config.pop('self')
        self.config.pop('model')
        self.config.pop('__class__')
        # Teacher is a separate model; do not serialize its weights in student checkpoints.
        self.config.pop('distill_teacher', None)

        assert not (type(self) == GaussianDiffusion and model.channels != model.out_dim)
        assert not model.random_or_learned_sinusoidal_cond

        self.model = model
        self.channels = self.model.channels

        self.image_size = image_size
        self.embedding_dimensions = embedding_dimensions

        self.objective = objective

        assert objective in {'pred_noise', 'pred_x0', 'pred_v'}, 'objective must be either pred_noise (predict noise) or pred_x0 (predict image start) or pred_v (predict v [v-parameterization as defined in appendix D of progressive distillation paper, used in imagen-video successfully])'

        # [DISTILL] Validate distillation settings
        self.distill_teacher = distill_teacher
        self.lambda_distill = lambda_distill
        self.distill_mode = distill_mode
        assert distill_mode in {'noise', 'x0', 'contact', 'insulation', 'x0+noise', 'feature', 'contact+insulation', 'contact+feature'}, (
            f"distill_mode must be one of noise/x0/contact/insulation/x0+noise/feature/contact+insulation/contact+feature, got {distill_mode}"
        )
        if self.distill_teacher is not None:
            self.distill_teacher.eval()
            self.distill_teacher.requires_grad_(False)
            # Ensure the teacher uses the same objective/parameterization as the student
            assert self.distill_teacher.objective == self.objective, (
                f"Teacher objective {self.distill_teacher.objective} must match student objective {self.objective}"
            )

        # [DISTILL] Feature-layer distillation: hook intermediate activations and
        # build learnable adapters that map student features to teacher shapes.
        self.distill_feature_pairs = distill_feature_pairs or []
        self.feature_hooks = ActivationHook()
        self.feature_adapters = nn.ModuleDict()
        if self.distill_teacher is not None and 'feature' in self.distill_mode:
            assert len(self.distill_feature_pairs) > 0, (
                "distill_mode containing 'feature' requires at least one entry in distill_feature_pairs"
            )
            for pair in self.distill_feature_pairs:
                self.feature_hooks.register(
                    self.model, pair['student'], f"student:{pair['student']}"
                )
                self.feature_hooks.register(
                    self.distill_teacher.model, pair['teacher'], f"teacher:{pair['teacher']}"
                )
            self._build_feature_adapters()

        if beta_schedule == 'linear':
            betas = linear_beta_schedule(timesteps)
        elif beta_schedule == 'cosine':
            betas = cosine_beta_schedule(timesteps)
        else:
            raise ValueError(f'unknown beta schedule {beta_schedule}')

        alphas = 1. - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value = 1.)

        timesteps, = betas.shape
        self.num_timesteps = int(timesteps)

        # sampling related parameters

        self.sampling_timesteps = default(sampling_timesteps, timesteps) # default num sampling timesteps to number of timesteps at training

        assert self.sampling_timesteps <= timesteps
        self.is_ddim_sampling = self.sampling_timesteps < timesteps
        self.ddim_sampling_eta = ddim_sampling_eta

        # helper function to register buffer from float64 to float32

        register_buffer = lambda name, val: self.register_buffer(name, val.to(torch.float32))

        register_buffer('betas', betas)
        register_buffer('alphas_cumprod', alphas_cumprod)
        register_buffer('alphas_cumprod_prev', alphas_cumprod_prev)

        # calculations for diffusion q(x_t | x_{t-1}) and others

        register_buffer('sqrt_alphas_cumprod', torch.sqrt(alphas_cumprod))
        register_buffer('sqrt_one_minus_alphas_cumprod', torch.sqrt(1. - alphas_cumprod))
        register_buffer('log_one_minus_alphas_cumprod', torch.log(1. - alphas_cumprod))
        register_buffer('sqrt_recip_alphas_cumprod', torch.sqrt(1. / alphas_cumprod))
        register_buffer('sqrt_recipm1_alphas_cumprod', torch.sqrt(1. / alphas_cumprod - 1))

        # calculations for posterior q(x_{t-1} | x_t, x_0)

        posterior_variance = betas * (1. - alphas_cumprod_prev) / (1. - alphas_cumprod)

        # above: equal to 1. / (1. / (1. - alpha_cumprod_tm1) + alpha_t / beta_t)

        register_buffer('posterior_variance', posterior_variance)

        # below: log calculation clipped because the posterior variance is 0 at the beginning of the diffusion chain

        register_buffer('posterior_log_variance_clipped', torch.log(posterior_variance.clamp(min =1e-20)))
        register_buffer('posterior_mean_coef1', betas * torch.sqrt(alphas_cumprod_prev) / (1. - alphas_cumprod))
        register_buffer('posterior_mean_coef2', (1. - alphas_cumprod_prev) * torch.sqrt(alphas) / (1. - alphas_cumprod))

        # offset noise strength - 0.1 was claimed ideal

        self.offset_noise_strength = offset_noise_strength

        # loss weight

        snr = alphas_cumprod / (1 - alphas_cumprod)

        maybe_clipped_snr = snr.clone()
        if min_snr_loss_weight:
            maybe_clipped_snr.clamp_(max = min_snr_gamma)

        if objective == 'pred_noise':
            loss_weight = maybe_clipped_snr / snr
        elif objective == 'pred_x0':
            loss_weight = maybe_clipped_snr
        elif objective == 'pred_v':
            loss_weight = maybe_clipped_snr / (snr + 1)

        register_buffer('loss_weight', loss_weight)

        # [LRW] Long-range-weighted primary diffusion MSE (SepRamp). A fixed
        # per-pixel weight that upweights large genomic separation (sep>=4) to
        # test hypothesis #1 (training loss dominated by short-range contacts due
        # to the ~1/r contact decay). Built in the UNFOLDED 64x64 domain as
        # w(s=|i-j|), folded through the SAME OrigamiTransform the Trainer applies
        # to data (default: 1 reduction step, drop lower triangle -> [2,32,32]),
        # then mean-normalized to 1.0 so the global loss scale is bit-identical to
        # baseline at step 0 -- mean(w)=1 makes loss.mean() == sum(loss*w)/sum(w),
        # isolating the per-sep gradient distribution as the only changed variable.
        self.sep_weight = sep_weight
        self.sep_alpha = float(sep_alpha)
        if sep_weight:
            from ...Conformations._OrigamiTransform import OrigamiTransform as _OT
            N = self.image_size * 2                       # segment_length = 64 beads
            idx = torch.arange(N)
            seps = (idx.unsqueeze(0) - idx.unsqueeze(1)).abs().float()   # [64,64]
            upper = torch.triu(torch.ones(N, N), diagonal=1).bool()
            w_up = torch.where(
                seps <= 3,
                torch.ones_like(seps),                                  # short range: w=1
                1.0 + self.sep_alpha * (seps - 3.0) / float(N - 1 - 3),  # ramp 1 -> 1+alpha
            )
            w_up = torch.where(upper, w_up, torch.zeros_like(seps))     # upper-tri only
            w_sym = w_up + w_up.transpose(-1, -2)                       # symmetric [64,64]
            w_fold = _OT()(w_sym.unsqueeze(0).unsqueeze(0)).squeeze(0)  # -> [2,32,32]
            assert w_fold.shape == (2, self.image_size, self.image_size), \
                f"sep_weight_map shape {tuple(w_fold.shape)} != (2,{self.image_size},{self.image_size})"
            w_fold = w_fold * (w_fold.numel() / w_fold.sum())           # normalize mean -> 1.0
            self.register_buffer('sep_weight_map', w_fold.float())
        else:
            # Always register so strict state-dict load is stable across flag settings.
            self.register_buffer('sep_weight_map',
                torch.ones(2, self.image_size, self.image_size))

        # [MSL] Multi-scale auxiliary loss config (Tier-1 Scheme 2). Kernel sizes
        # 2/4/8 downsample the folded [C,H,W] map to 16/8/4 (for image_size=32);
        # the coarsest scale aggregates an 8x8 block == long-range genomic block.
        self.multiscale_loss = multiscale_loss
        ms_kernels = (2, 4, 8)
        if multiscale_loss:
            assert len(multiscale_weights) == len(ms_kernels), \
                f"multiscale_weights len {len(multiscale_weights)} != kernels {len(ms_kernels)}"
            for k in ms_kernels:
                assert self.image_size % k == 0, \
                    f"image_size {self.image_size} not divisible by multiscale kernel {k}"
        self.ms_kernels = ms_kernels
        self.ms_weights = tuple(float(w) for w in multiscale_weights)

        # [FREQ] Frequency-domain auxiliary loss (Tier-1 Scheme 3). Precompute a
        # fixed [H,W] weight map on the 2D FFT grid: w(u,v) ∝ 1/(u²+v²+eps) so
        # low frequencies (DC = large-scale / long-range spatial structure) get
        # the largest weight, mean-normalized to 1.0 to keep the auxiliary scale
        # comparable to the primary MSE (cf. SepRamp normalization).
        self.freq_loss = freq_loss
        self.freq_lambda = float(freq_lambda)
        self.freq_eps = float(freq_eps)
        _N = self.image_size
        _freqs = torch.fft.fftshift(torch.fft.fftfreq(_N, d=1.0))   # [-0.5, 0.5)
        _f2 = _freqs.unsqueeze(0) ** 2 + _freqs.unsqueeze(1) ** 2     # [_N,_N], 0 at DC (center)
        _w_freq = 1.0 / (_f2 + self.freq_eps)
        _w_freq = _w_freq * (_w_freq.numel() / _w_freq.sum())         # mean -> 1.0
        self.register_buffer('freq_weight_map', _w_freq.float())

        # [INS-AWARE] Insulation-aware loss: optimizes distance insulation profile
        self.use_insulation_loss = use_insulation_loss
        self.lambda_ins = lambda_ins
        # [INS-EVAL] Eval-aligned insulation aux loss on TARGET (x_start), contact-domain
        self.use_insulation_eval_loss = use_insulation_eval_loss
        self.lambda_ins_eval = lambda_ins_eval
        if (use_insulation_loss or use_insulation_eval_loss
                or (self.distill_teacher is not None
                    and ('contact' in self.distill_mode or 'insulation' in self.distill_mode))):
            from ...Conformations._OrigamiTransform import OrigamiTransform
            from ...Conformations._Distances import Normalizer
            self._origami_inverse = OrigamiTransform()
            self._normalizer = Normalizer(
                mean_dist_fp=str(Path(__file__).parent / 'support_data' / 'mean_distance_by_separation.pt'),
                mean_sq_dist_fp=str(Path(__file__).parent / 'support_data' / 'mean_square_distance_by_separation.pt'),
            )

    @property
    def device(self):
        return self.betas.device

    def state_dict(self, *args, destination=None, prefix='', keep_vars=False):
        """Exclude frozen teacher weights from saved checkpoints."""
        state = super().state_dict(*args, destination=destination, prefix=prefix, keep_vars=keep_vars)
        if self.distill_teacher is not None:
            teacher_prefix = prefix + 'distill_teacher.'
            for key in list(state.keys()):
                if key.startswith(teacher_prefix):
                    del state[key]
        return state

    def load_state_dict(self, state_dict, strict=True, assign=False):
        """Load state while tolerating distill-only keys.

        Student checkpoints intentionally omit the frozen teacher weights, and
        inference-time diffusers do not instantiate feature adapters. We still
        want strict loading for all real model parameters, so we filter out
        missing/unexpected keys that belong to optional teacher or adapter
        submodules before deciding whether to raise.
        """
        missing, unexpected = super().load_state_dict(state_dict, strict=False)

        # Teacher weights are intentionally omitted from saved checkpoints, and
        # feature adapters are only present during feature distillation. Tolerate
        # missing/unexpected keys under those prefixes while keeping the rest strict.
        skip_prefixes = ['distill_teacher.', 'feature_adapters.']

        missing = [k for k in missing if not any(k.startswith(p) for p in skip_prefixes)]
        unexpected = [k for k in unexpected if not any(k.startswith(p) for p in skip_prefixes)]

        # sep_weight_map / freq_weight_map are deterministic buffers (computed
        # from image_size + (sep_alpha | freq_eps) at init, not learned params).
        # Checkpoints trained before these were added (e.g. dit_base/model-120.pt)
        # lack these keys; the constructed default is the correct value, so a
        # missing entry is not a real incompatibility -- drop it silently.
        missing = [k for k in missing if k not in ('sep_weight_map', 'freq_weight_map')]

        if strict and (missing or unexpected):
            errors = []
            if missing:
                errors.append(f"Missing key(s) in state_dict: {missing}")
            if unexpected:
                errors.append(f"Unexpected key(s) in state_dict: {unexpected}")
            raise RuntimeError('\n'.join(errors))

        # Return the (filtered) incompatible keys so callers (e.g. SChroDiTDiffuser.load
        # with strict=False) can report which newly-added modules kept their init.
        return missing, unexpected

    def _feature_shape(self, act):
        """Return a feature descriptor (channels/spatial or tokens/dim) for an activation."""
        shape = tuple(act.shape[1:])
        if len(shape) == 2:
            return shape  # (N, D) token sequence
        elif len(shape) == 3:
            # (C, H, W) conv feature; keep as-is
            return shape
        elif len(shape) == 4:
            return shape[1:]  # drop the channel dim if somehow (B included)?
        else:
            raise ValueError(f"Unsupported activation shape {act.shape}")

    @torch.no_grad()
    def _build_feature_adapters(self):
        """Run dummy forwards to infer shapes and instantiate feature adapters."""
        b = 1
        dummy_x = torch.randn(
            b, self.channels, self.image_size, self.image_size,
            device=self.device, dtype=torch.float32,
        )
        dummy_t = torch.zeros(b, device=self.device, dtype=torch.long)
        dummy_emb = torch.randn(b, *self.embedding_dimensions, device=self.device, dtype=torch.float32)

        # Student forward (captures student features)
        _ = self.model(dummy_x, dummy_emb, dummy_t)
        # Teacher forward in full precision (captures teacher features)
        with autocast(enabled=False):
            _ = self.distill_teacher.model(dummy_x, dummy_emb, dummy_t)

        for pair in self.distill_feature_pairs:
            s_key = f"student:{pair['student']}"
            t_key = f"teacher:{pair['teacher']}"
            assert s_key in self.feature_hooks.activations, (
                f"Student layer {pair['student']} did not produce an activation"
            )
            assert t_key in self.feature_hooks.activations, (
                f"Teacher layer {pair['teacher']} did not produce an activation"
            )
            s_shape = self._feature_shape(self.feature_hooks.activations[s_key])
            t_shape = self._feature_shape(self.feature_hooks.activations[t_key])
            key = f"{pair['student'].replace('.', '_')}->{pair['teacher'].replace('.', '_')}"
            self.feature_adapters[key] = FeatureAdapter(s_shape, t_shape).to(self.device)

        self.feature_hooks.clear()

    def predict_start_from_noise(self, x_t, t, noise):
        return (
            extract(self.sqrt_recip_alphas_cumprod, t, x_t.shape) * x_t -
            extract(self.sqrt_recipm1_alphas_cumprod, t, x_t.shape) * noise
        )

    def _x0_to_real_nm_contact(self, x0):
        """Map a folded-normalized x0 prediction (B,2,32,32) in [-1,1] to a
        real-nm contact map (B,64,64), matching eval's unfold_().unnormalize_()
        then compute_hic. Preserves gradient w.r.t. x0 for the student.

        Mirrors SChroDiTDiffuser.sample (SChroDiTDiffuser.py:226-227) which does
        Distances(...).unfold_().unnormalize_() before compute_hic.

        [BUGFIX] The prior contact/insulation distill paths unfolded x0 WITHOUT
        unnormalizing, so distance_to_contact saw [-1,1] values against r_c=1.5 nm
        and saturated to ~1.0 -- the contact map was meaningless and gradients
        near-zero. This helper inverts BOTH normalizations: [-1,1] -> [0,1]
        (unnormalize_to_zero_to_one) -> unfold -> real nm (Normalizer.unnormalize)
        -> contact probability.
        """
        orig_dtype, orig_device = x0.dtype, x0.device
        # [-1,1] -> [0,1]  (inverts normalize_to_neg_one_to_one applied in forward)
        x0 = unnormalize_to_zero_to_one(x0)
        # Network output is unclipped (clip_x_start=False); Normalizer.unnormalize
        # short-circuits to no-op if NOT is_normalized (any value > 1). Force into a
        # STRICT interior of (0,1): Normalizer.__unnormalize applies logit_() (sigmoid
        # inverse), and logit(0)=-inf / logit(1)=+inf carry INFINITE gradients
        # (d/dx logit = 1/(x(1-x)) -> inf at the endpoints). A hard clamp(0,1) yields
        # exact 0/1 whenever the unclipped pred_x0 exceeds [-1,1] (common at high t),
        # and the inf gradient accumulates and detonates the weights at ~6k steps --
        # reproduced identically on A6000 AND H100 (37316384 NaN elements). The
        # isfinite() guard on the forward loss never caught it because
        # distance_to_contact maps the +-inf distance back to a finite [0,1] contact.
        # eps=1e-2 keeps the logit gradient <= 100 (finite, tameable by max_grad_norm)
        # at negligible contact-probability distortion (0.01 vs 0.0 < eval resolution).
        _logit_eps = 1e-2
        x0 = x0.clamp(_logit_eps, 1.0 - _logit_eps)
        # Unfold Origami: (B,2,32,32) -> (B,1,64,64) -> (B,64,64), still [0,1] normalized
        x0 = self._origami_inverse.inverse(x0, final_imsize=64).squeeze(1)
        # [0,1] -> real nm (inverts per-separation sigmoid). Clone: unnormalize mutates
        # in place (dists[...,i,j]=...); cloning preserves the autograd graph to x0.
        x0 = self._normalizer.unnormalize(x0.clone())
        x0 = x0.to(dtype=orig_dtype, device=orig_device)
        # distance (nm) -> contact probability, bit-identical to eval compute_hic
        return distance_to_contact(x0)

    def predict_noise_from_start(self, x_t, t, x0):
        return (
            (extract(self.sqrt_recip_alphas_cumprod, t, x_t.shape) * x_t - x0) / \
            extract(self.sqrt_recipm1_alphas_cumprod, t, x_t.shape)
        )

    def predict_v(self, x_start, t, noise):
        return (
            extract(self.sqrt_alphas_cumprod, t, x_start.shape) * noise -
            extract(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape) * x_start
        )

    def predict_start_from_v(self, x_t, t, v):
        return (
            extract(self.sqrt_alphas_cumprod, t, x_t.shape) * x_t -
            extract(self.sqrt_one_minus_alphas_cumprod, t, x_t.shape) * v
        )

    def q_posterior(self, x_start, x_t, t):
        posterior_mean = (
            extract(self.posterior_mean_coef1, t, x_t.shape) * x_start +
            extract(self.posterior_mean_coef2, t, x_t.shape) * x_t
        )
        posterior_variance = extract(self.posterior_variance, t, x_t.shape)
        posterior_log_variance_clipped = extract(self.posterior_log_variance_clipped, t, x_t.shape)
        return posterior_mean, posterior_variance, posterior_log_variance_clipped

    def model_predictions(self, x, t, embeddings, cond_scale = 6., rescaled_phi = 0.7, clip_x_start = False):
        if cond_scale == 0:
            model_output = self.model(x, embeddings, t, cond_drop_prob=1.)
        else:
            model_output = self.model.forward_with_cond_scale(x, embeddings, t, cond_scale = cond_scale, rescaled_phi = rescaled_phi)
        maybe_clip = partial(torch.clamp, min = -1., max = 1.) if clip_x_start else identity

        if self.objective == 'pred_noise':
            pred_noise = model_output
            x_start = self.predict_start_from_noise(x, t, pred_noise)
            x_start = maybe_clip(x_start)

        elif self.objective == 'pred_x0':
            x_start = model_output
            x_start = maybe_clip(x_start)
            pred_noise = self.predict_noise_from_start(x, t, x_start)

        elif self.objective == 'pred_v':
            v = model_output
            x_start = self.predict_start_from_v(x, t, v)
            x_start = maybe_clip(x_start)
            pred_noise = self.predict_noise_from_start(x, t, x_start)

        return ModelPrediction(pred_noise, x_start)

    def p_mean_variance(self, x, t, embeddings, cond_scale, rescaled_phi, clip_denoised = True):
        preds = self.model_predictions(x, t, embeddings, cond_scale, rescaled_phi)
        x_start = preds.pred_x_start

        if clip_denoised:
            x_start.clamp_(-1., 1.)

        model_mean, posterior_variance, posterior_log_variance = self.q_posterior(x_start = x_start, x_t = x, t = t)
        return model_mean, posterior_variance, posterior_log_variance, x_start

    @torch.no_grad()
    def p_sample(self, x, t: int, embeddings, cond_scale = 6., rescaled_phi = 0.7, clip_denoised = True):
        b, *_, device = *x.shape, x.device
        batched_times = torch.full((x.shape[0],), t, device = x.device, dtype = torch.long)
        model_mean, _, model_log_variance, x_start = self.p_mean_variance(x = x, t = batched_times, embeddings = embeddings, cond_scale = cond_scale, rescaled_phi = rescaled_phi, clip_denoised = clip_denoised)
        noise = torch.randn_like(x) if t > 0 else 0. # no noise if t == 0
        pred_img = model_mean + (0.5 * model_log_variance).exp() * noise
        return pred_img, x_start

    @torch.no_grad()
    def p_sample_loop(self, embeddings, shape, cond_scale = 6., rescaled_phi = 0.7):
        batch, device = shape[0], self.betas.device

        img = torch.randn(shape, device=device)

        x_start = None

        for t in tqdm(reversed(range(0, self.num_timesteps)), desc = 'sampling loop time step', total = self.num_timesteps):
            img, x_start = self.p_sample(img, t, embeddings, cond_scale, rescaled_phi)

        img = unnormalize_to_zero_to_one(img)
        return img

    @torch.no_grad()
    def ddim_sample(self, classes, shape, cond_scale = 6., rescaled_phi = 0.7, clip_denoised = True):
        batch, device, total_timesteps, sampling_timesteps, eta, objective = shape[0], self.betas.device, self.num_timesteps, self.sampling_timesteps, self.ddim_sampling_eta, self.objective

        times = torch.linspace(-1, total_timesteps - 1, steps=sampling_timesteps + 1)   # [-1, 0, 1, 2, ..., T-1] when sampling_timesteps == total_timesteps
        times = list(reversed(times.int().tolist()))
        time_pairs = list(zip(times[:-1], times[1:])) # [(T-1, T-2), (T-2, T-3), ..., (1, 0), (0, -1)]

        img = torch.randn(shape, device = device)

        x_start = None

        for time, time_next in tqdm(time_pairs, desc = 'sampling loop time step'):
            time_cond = torch.full((batch,), time, device=device, dtype=torch.long)
            pred_noise, x_start, *_ = self.model_predictions(img, time_cond, classes, cond_scale = cond_scale, rescaled_phi = rescaled_phi, clip_x_start = clip_denoised)

            if time_next < 0:
                img = x_start
                continue

            alpha = self.alphas_cumprod[time]
            alpha_next = self.alphas_cumprod[time_next]

            sigma = eta * ((1 - alpha / alpha_next) * (1 - alpha_next) / (1 - alpha)).sqrt()
            c = (1 - alpha_next - sigma ** 2).sqrt()

            noise = torch.randn_like(img)

            img = x_start * alpha_next.sqrt() + \
                  c * pred_noise + \
                  sigma * noise

        img = unnormalize_to_zero_to_one(img)
        return img

    @torch.no_grad()
    def sample(self, embeddings, cond_scale = 6., rescaled_phi = 0.7):
        if isinstance(embeddings,int):
            # Unguided generation, this should simply indicate the number of samples to generate. 
            # Basically, draw samples according to P(x) rather than P(x|c) or P(x|c)*P(c|x)^w
            embeddings = self.model.null_classes_emb.unsqueeze(0).expand(embeddings,-1)
            cond_scale = 0. 
        batch_size, image_size, channels = embeddings.shape[0], self.image_size, self.channels
        sample_fn = self.p_sample_loop if not self.is_ddim_sampling else self.ddim_sample
        return sample_fn(embeddings, (batch_size, channels, image_size, image_size), cond_scale, rescaled_phi)

    @torch.no_grad()
    def repaint(self,input_image,keep_mask,*,num_trials=1,n_repeats=20):
        # Modified from p_sample_loop
        image_size, channels = self.image_size, self.channels
        device = self.betas.device
        
        shape = (num_trials, channels, image_size, image_size)

        keep_mask = keep_mask.to(device)
        while len(keep_mask.shape) < 4:
            keep_mask = keep_mask.unsqueeze(0)
        keep_idx = torch.where(keep_mask.to(bool).repeat(num_trials,1,1,1))
        
        input_image = normalize_to_neg_one_to_one(input_image.to(device=device,dtype=torch.float))
        input_image = input_image.repeat(num_trials,1,1,1)
        
        embeddings = self.model.null_classes_emb.detach()
        while len(embeddings.shape) < 4: 
            embeddings = embeddings.unsqueeze(0)
        embeddings = embeddings.repeat(num_trials,1,1,1)

        img = torch.randn(shape, device=device)

        x_start = None
        
        for time in tqdm(reversed(range(0, self.num_timesteps)), desc = 'Repainting loop time step', total = self.num_timesteps):
            # Parameters to take a step back
            rt_beta = torch.sqrt( self.betas[time] )
            rt_beta_complement = torch.sqrt(1-self.betas[time])
            std = self.sqrt_one_minus_alphas_cumprod[time] #torch.sqrt(1-model.alphas_cumprod[t])
            mu0 = -self.sqrt_alphas_cumprod[time]
            mu1 = self.sqrt_alphas_cumprod[time]
            
            t = torch.full((num_trials,), time, device=device, dtype=torch.long)
            for n in range(n_repeats):
                img, x_start = self.p_sample(img, time, embeddings, cond_scale=0., rescaled_phi=0.)
                x_start[keep_idx] = input_image[keep_idx]
                img[keep_idx] = self.q_sample(x_start, t)[keep_idx].clamp(-1,1)
                if n < n_repeats-1:
                    img*= rt_beta_complement
                    img+= torch.randn_like(img)*rt_beta
                #img = img

        img = unnormalize_to_zero_to_one(img)
        return img
        

    @torch.no_grad()
    def interpolate(self, x1, x2, embeddings, t = None, lam = 0.5):
        b, *_, device = *x1.shape, x1.device
        t = default(t, self.num_timesteps - 1)

        assert x1.shape == x2.shape

        t_batched = torch.stack([torch.tensor(t, device = device)] * b)
        xt1, xt2 = map(lambda x: self.q_sample(x, t = t_batched), (x1, x2))

        img = (1 - lam) * xt1 + lam * xt2

        for i in tqdm(reversed(range(0, t)), desc = 'interpolation sample time step', total = t):
            img, _ = self.p_sample(img, i, embeddings)

        return img

    @autocast(enabled = False)
    def q_sample(self, x_start, t, noise=None):
        noise = default(noise, lambda: torch.randn_like(x_start))

        if self.offset_noise_strength > 0.:
            offset_noise = torch.randn(x_start.shape[:2], device = self.device)
            noise += self.offset_noise_strength * rearrange(offset_noise, 'b c -> b c 1 1')

        return (
            extract(self.sqrt_alphas_cumprod, t, x_start.shape) * x_start +
            extract(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape) * noise
        )
    
    def p_losses(self, x_start, embeddings, t, *, noise = None):
        b, c, h, w = x_start.shape
        noise = default(noise, lambda: torch.randn_like(x_start))

        # noise sample

        x = self.q_sample(x_start = x_start, t = t, noise = noise)

        # predict and take gradient step

        model_out = self.model(x, embeddings, t)

        if self.objective == 'pred_noise':
            target = noise
        elif self.objective == 'pred_x0':
            target = x_start
        elif self.objective == 'pred_v':
            v = self.predict_v(x_start, t, noise)
            target = v
        else:
            raise ValueError(f'unknown objective {self.objective}')

        loss = F.mse_loss(model_out, target, reduction = 'none')
        if getattr(self, 'sep_weight', False):
            # [LRW] SepRamp: weight the primary MSE by the folded sep map (broadcast
            # over the batch dim) then average over (C,H,W). mean(w)=1.0 makes this
            # equal to the weighted mean sum(loss*w)/sum(w); cast to loss dtype so the
            # multiply stays in the AMP autocast dtype (no fp32 upcast, no overflow:
            # w_max~2.1 << fp16 max 65504).
            w = self.sep_weight_map.to(dtype = loss.dtype)
            loss = (loss * w).mean(dim = (1, 2, 3))
        else:
            loss = reduce(loss, 'b ... -> b', 'mean')

        loss = loss * extract(self.loss_weight, t, loss.shape)
        L_diff = loss.mean()

        # [INS-AWARE] Auxiliary insulation loss: encourage correct TAD boundary signals
        if self.use_insulation_loss and self.objective == 'pred_noise':
            # Reconstruct x_0 from predicted noise
            x_0_pred = self.predict_start_from_noise(x, t, model_out)

            # Unfold Origami: (B, 2, 32, 32) -> (B, 1, 64, 64) -> (B, 64, 64)
            x_0_pred_unfolded = self._origami_inverse.inverse(x_0_pred, final_imsize=64).squeeze(1)
            x_start_unfolded = self._origami_inverse.inverse(x_start, final_imsize=64).squeeze(1)

            L_ins = distance_insulation_loss(x_0_pred_unfolded, x_start_unfolded)
            L_diff = L_diff + self.lambda_ins * L_ins

        # [INS-EVAL] Auxiliary loss aligned with the EVAL insulation metric:
        # cross-diagonal log2-insulation of the contact map, supervised against
        # the TARGET (experimental ground-truth x_start), not the teacher.
        # Inverts both normalizations so the contact map is in real nm (matching
        # eval), unlike the legacy contact/insulation distill paths which ran in
        # the [-1,1] normalized domain and saturated.
        if self.use_insulation_eval_loss and self.objective == 'pred_noise':
            # fp16-unsafe under amp autocast: distance_to_contact / log2-insulation
            # overflow in fp16 and produce NaN gradients that poison the weights
            # (observed: the B arm's weights went NaN at ~6k steps, corrupting all
            # downstream checkpoints). Run the full x0->contact->insulation chain in
            # fp32 -- same guard the distill branch uses (see "not fp16-safe" below).
            with autocast(enabled=False):
                pred_x0 = self.predict_start_from_noise(x.float(), t, model_out.float())
                pred_contact   = self._x0_to_real_nm_contact(pred_x0)
                target_contact = self._x0_to_real_nm_contact(x_start.float())
                pred_ins   = compute_log2_insulation(pred_contact)
                target_ins = compute_log2_insulation(target_contact)
                L_ins_eval = F.mse_loss(pred_ins, target_ins)
            # Defensive: if the term still went non-finite on some batch, contribute
            # zero gradient rather than let NaN backprop corrupt the weights.
            if not torch.isfinite(L_ins_eval):
                L_ins_eval = torch.zeros_like(L_ins_eval)
            L_diff = L_diff + self.lambda_ins_eval * L_ins_eval

        # [DISTILL] Knowledge distillation from a teacher diffuser
        if self.distill_teacher is not None and self.lambda_distill > 0:
            L_feature = 0.
            L_pred = 0.

            # Feature-layer distillation: hook intermediate activations and
            # align with learned adapters.
            if 'feature' in self.distill_mode:
                # Student features are already captured by the hooks during the
                # student forward above. Run teacher forward (fp32) to capture
                # teacher features, then align with learned adapters.
                with torch.no_grad(), autocast(enabled=False):
                    _ = self.distill_teacher.model(x.float(), embeddings.float(), t)

                for pair in self.distill_feature_pairs:
                    s_key = f"student:{pair['student']}"
                    t_key = f"teacher:{pair['teacher']}"
                    s_act = self.feature_hooks.activations[s_key].float()
                    t_act = self.feature_hooks.activations[t_key].float()
                    adapter_key = f"{pair['student'].replace('.', '_')}->{pair['teacher'].replace('.', '_')}"
                    s_proj = self.feature_adapters[adapter_key](s_act)
                    L_feature = L_feature + F.mse_loss(s_proj, t_act)

            # Prediction-space distillation (noise / x0 / contact / insulation).
            if 'noise' in self.distill_mode or 'x0' in self.distill_mode or 'contact' in self.distill_mode or 'insulation' in self.distill_mode:
                # Run teacher in full precision. The pretrained U-Net teacher is not
                # fp16-safe; running it under autocast produces NaN from step 0.
                with torch.no_grad(), autocast(enabled=False):
                    teacher_preds = self.distill_teacher.model_predictions(
                        x.float(), t, embeddings.float(),
                        cond_scale = 1., rescaled_phi = 0., clip_x_start = False
                    )

                if 'noise' in self.distill_mode:
                    L_pred = L_pred + F.mse_loss(model_out, teacher_preds.pred_noise)

                if 'x0' in self.distill_mode or 'contact' in self.distill_mode or 'insulation' in self.distill_mode:
                    if self.objective == 'pred_noise':
                        x_0_pred = self.predict_start_from_noise(x, t, model_out)
                    elif self.objective == 'pred_x0':
                        x_0_pred = model_out
                    elif self.objective == 'pred_v':
                        x_0_pred = self.predict_start_from_v(x, t, model_out)
                    else:
                        raise ValueError(f'unknown objective {self.objective}')

                    if 'x0' in self.distill_mode:
                        L_pred = L_pred + F.mse_loss(x_0_pred, teacher_preds.pred_x_start)

                    if 'contact' in self.distill_mode or 'insulation' in self.distill_mode:
                        # Unfold Origami: (B, 2, 32, 32) -> (B, 1, 64, 64) -> (B, 64, 64)
                        x_0_pred_unfolded = self._origami_inverse.inverse(x_0_pred, final_imsize=64).squeeze(1)
                        teacher_x0_unfolded = self._origami_inverse.inverse(teacher_preds.pred_x_start, final_imsize=64).squeeze(1)

                        if 'contact' in self.distill_mode:
                            pred_contact = distance_to_contact(x_0_pred_unfolded)
                            teacher_contact = distance_to_contact(teacher_x0_unfolded)
                            L_pred = L_pred + F.mse_loss(pred_contact, teacher_contact)

                        if 'insulation' in self.distill_mode:
                            pred_contact = distance_to_contact(x_0_pred_unfolded)
                            teacher_contact = distance_to_contact(teacher_x0_unfolded)
                            pred_ins = compute_log2_insulation(pred_contact)
                            teacher_ins = compute_log2_insulation(teacher_contact)
                            L_pred = L_pred + F.mse_loss(pred_ins, teacher_ins)

            # Normalize prediction-space loss when multiple prediction-space objectives are active.
            active_pred_modes = sum(m in self.distill_mode for m in ('noise', 'x0', 'contact', 'insulation'))
            if active_pred_modes > 1:
                L_pred = L_pred / active_pred_modes

            L_distill = L_feature + L_pred

            if torch.isnan(L_distill).any() or torch.isinf(L_distill).any():
                warnings.warn(f'Distillation loss is NaN/Inf (mode={self.distill_mode}). Skipping distill term.')
            else:
                L_diff = L_diff + self.lambda_distill * L_distill

        # [MSL] Multi-scale auxiliary loss (Tier-1 Scheme 2): avg-pool the
        # prediction/target at kernels 2/4/8 and add weighted per-resolution
        # MSE. Coarse scales aggregate large genomic blocks -> supervise the
        # long-range structure the single-resolution MSE underweights. Applied
        # in the same (model_out, target) domain as SepRamp for consistency.
        if self.multiscale_loss:
            L_ms = 0.
            for _k, _w_ms in zip(self.ms_kernels, self.ms_weights):
                _pred_p = F.avg_pool2d(model_out, kernel_size=_k)
                _tgt_p = F.avg_pool2d(target, kernel_size=_k)
                L_ms = L_ms + _w_ms * F.mse_loss(_pred_p, _tgt_p)
            if not torch.isfinite(L_ms):
                L_ms = torch.zeros_like(L_diff)
            L_diff = L_diff + L_ms

        # [FREQ] Frequency-domain auxiliary loss (Tier-1 Scheme 3): weighted MSE
        # on the 2D FFT magnitude spectrum (|FFT|), low frequencies upweighted.
        # fft2 is not fp16/bf16-safe -> run in fp32 (cf. insulation_eval_loss).
        if self.freq_loss:
            with autocast(enabled=False):
                # norm='ortho' keeps |FFT|² energy-conserved so the magnitude-
                # spectrum MSE is on the same scale as the spatial MSE (without
                # it the unnormalized FFT makes L_freq ~100x larger and the term
                # dominates training).
                _P = torch.fft.fftshift(
                    torch.fft.fft2(model_out.float(), norm='ortho'), dim=(-2, -1)).abs()
                _T = torch.fft.fftshift(
                    torch.fft.fft2(target.float(), norm='ortho'), dim=(-2, -1)).abs()
                _wf = self.freq_weight_map.to(dtype=_P.dtype)        # [H,W]
                L_freq = ((_P - _T) ** 2 * _wf).mean()
            if not torch.isfinite(L_freq):
                L_freq = torch.zeros_like(L_diff)
            L_diff = L_diff + self.freq_lambda * L_freq

        return L_diff

    def forward(self, img, embeddings, *args, **kwargs):
        b, c, h, w, device, img_size, = *img.shape, img.device, self.image_size
        assert h == img_size and w == img_size, f'height and width of image must be {img_size}'
        t = torch.randint(0, self.num_timesteps, (b,), device=device).long()

        img = normalize_to_neg_one_to_one(img)
        return self.p_losses(img, embeddings, t, *args, **kwargs)

    ##################
    # Save, load

    def save(self,filepath):
        data = {
            'model': self.state_dict(),
            'unet_config':self.model.config,
            'diffusion_config':self.config
        }
        torch.save(data, filepath)

    def load(self,filepath):
        # Load the data from the file
        data = torch.load(filepath,map_location=self.device)

        # Ensure configurations agree. Raise exception otherwise. 
        err_msg = ''

        unet_config = self.model.config
        load_unet_config = data.pop('unet_config')
        unet_config = {
            key:(val, val1) for key,val in load_unet_config.items()
            if val != (val1:=unet_config.get(key)) and not (val is None and val1 is None)
        }
        if unet_config:
            s = 's' if len(unet_config) > 1 else ''
            err_msg+= (
                f"The U-Net model's config values in load file {filepath} and (this instance) disagree at key{s} "
                f"{format_list(unet_config.keys())}, for which the value{s} {'are' if s else 'is'} {format_list(unet_config.values())}."
            )
        del load_unet_config, unet_config

        config = self.config
        load_config = data.pop('diffusion_config')
        config = {
            key:(val, val1) for key,val in load_config.items()
            if val != (val1:=config.get(key)) and not (val is None and val1 is None)
        }
        if config:
            err_msg+= '\nAdditionally, t' if err_msg else 'T'
            s = 's' if len(config) > 1 else ''
            err_msg+= (
                f"he diffusion model's config in load file {filepath} and (this instance) disagree at key{s} "
                f"{format_list(config.keys())}, for which the value{s} {'are' if s else 'is'} {format_list(config.values())}."
            )
        del load_config, config
            
        if err_msg:
            raise Exception(err_msg)

        # Load the values into the model. 
        self.load_state_dict(data['model'])

    @staticmethod
    def from_file(filepath,device='cpu',dtype=torch.float):
        data = torch.load(filepath, map_location='cpu')
        model = Unet(**data['unet_config'])
        gaussian_diffusion = __class__(
            model=model,
            **data['diffusion_config']
        )
        gaussian_diffusion.load_state_dict(data['model'])
        return gaussian_diffusion.to(device=device,dtype=dtype)

        