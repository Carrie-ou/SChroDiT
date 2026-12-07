'''
DiT: Diffusion Transformer backbone for chromatin 3D conformation generation.
  - Patch-based distance map tokenization
  - Conditioning modes: PRC (cross-attention) or Flatten (scale+shift)
  - Position bias modes: GRPB, Standard 2D RPB, or None
  - Optional CNN Stem for local feature extraction before patchify
  - Optional Long Skip Connections (Skip-DiT style, Chen et al., ICCV 2025)
  - Optional Global Residual (U-Net style)
  - AdaLN-Zero modulation for diffusion timestep
'''

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat
from functools import partial

from .helper_functions import exists, default


# ============================================================
# Sinusoidal timestep embedding
# ============================================================

class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        device = x.device
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = x[:, None] * emb[None, :]
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)
        return emb


# ============================================================
# CNN Stem: local feature extraction before patchify
# ============================================================

class CNNStem(nn.Module):
    def __init__(self, in_channels=2, stem_dim=64):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, stem_dim, 3, padding=1),
            nn.BatchNorm2d(stem_dim),
            nn.GELU(),
            nn.Conv2d(stem_dim, stem_dim, 3, padding=1),
            nn.BatchNorm2d(stem_dim),
            nn.GELU(),
        )

    def forward(self, x):
        return self.layers(x)


# ============================================================
# Long Skip Connection branch (Skip-DiT, Chen et al., ICCV 2025)
# ============================================================

class SkipBranch(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim * 2)
        self.proj = nn.Linear(hidden_dim * 2, hidden_dim)

    def forward(self, x_shallow, x_deep):
        return self.proj(self.norm(torch.cat([x_shallow, x_deep], dim=-1)))


# ============================================================
# Global Residual: output = proj(cat(output, identity))
# Mirrors U-Net's init_conv -> final cat pattern.
# ============================================================

class GlobalResidual(nn.Module):
    """U-Net-style global residual: a full-resolution local high-frequency pathway.

    The vanilla DiT discards sub-patch diagonal detail at patchify
    (DistanceMapPatchEmbed uses Conv2d kernel=stride=patch_size=4, averaging each
    4x4 cell into one token); global self-attention cannot reconstruct that
    sub-patch structure, which is exactly what insulation (read along the
    diagonal with window ws=7) measures -- the diagnosed root cause of DiT
    InsPCC~=0 vs U-Net 0.745 (insulation-mechanism diagnosis).

    Mirrors U-Net's init_conv -> final cat pattern (Unet.py L388-389, L419): a
    small 3x3 CNN operates on cat([decoder_output, identity]) at the full 32x32
    resolution (the domain insulation is read on), giving the network a pathway
    with a real spatial receptive field. The 1x1 proj this replaces had no
    spatial receptive field and thus could not recover sub-patch detail.

    Three stacked 3x3 convs -> 7x7 receptive field ~= insulation window ws=7.
    The final layer is zero-initialized so the module outputs 0 at the start of
    finetuning: the prediction is unchanged from the loaded dit_base (safe warm
    start); the bypass only starts contributing once gradients flow.
    """
    def __init__(self, out_channels, identity_channels, hidden=64, depth=3):
        super().__init__()
        in_c = out_channels + identity_channels
        layers = [nn.Conv2d(in_c, hidden, kernel_size=3, padding=1), nn.GELU()]
        for _ in range(depth - 2):
            layers += [nn.Conv2d(hidden, hidden, kernel_size=3, padding=1), nn.GELU()]
        final = nn.Conv2d(hidden, out_channels, kernel_size=3, padding=1)
        nn.init.zeros_(final.weight)
        nn.init.zeros_(final.bias)
        layers.append(final)
        self.net = nn.Sequential(*layers)

    def forward(self, output, identity):
        # Residual add: initial output (dit_base prediction) + zero-init bypass.
        # identity = the full-resolution noisy input x (set in DiT.forward before
        # patchify); the 3x3 CNN extracts local high-freq structure that patchify
        # averaged away. output and identity are both (B, C, 32, 32).
        return output + self.net(torch.cat([output, identity], dim=1))


# ============================================================
# Hybrid U-Net Decoder (§12.1): the last architecture-side lever.
# A U-Net-style multi-scale DECODER on the DiT token output, with an
# identity skip that bypasses patchify -- mirroring U-Net's
# init_conv -> final cat (the diagnosed source of U-Net's InsPCC edge).
# ============================================================

class _DecResBlock(nn.Module):
    """Self-contained ResBlock (no conditioning) for the hybrid decoder.

    Mirrors Unet.ResnetBlock (Unet.py L122-150) but drops scale_shift (the
    decoder runs AFTER the DiT body, so no time/cond injection is needed):
        block1: Conv3x3 -> GN(groups) -> SiLU
        block2: Conv3x3 -> GN(groups) -> SiLU
        res_conv: Conv1x1 if dim_in != dim_out else Identity
        out = block2(block1(x)) + res_conv(x)
    Defined locally to avoid an Unet.py import dependency in DiT.py.
    """
    def __init__(self, dim_in, dim_out, groups=8):
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv2d(dim_in, dim_out, 3, padding=1),
            nn.GroupNorm(groups, dim_out),
            nn.SiLU(),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(dim_out, dim_out, 3, padding=1),
            nn.GroupNorm(groups, dim_out),
            nn.SiLU(),
        )
        self.res_conv = nn.Conv2d(dim_in, dim_out, 1) if dim_in != dim_out else nn.Identity()

    def forward(self, x):
        h = self.block2(self.block1(x))
        return h + self.res_conv(x)


class UNetDecoder(nn.Module):
    """U-Net-style multi-scale decoder on the DiT token output (§12.1).

    Pipeline (defaults: image_size=32, patch_size=4, hidden_dim=384, C=2):

      tokens (B, 64, 384)
        -> reshape (B, 384, 8, 8)
        -> dec_in_proj Conv(384->256,3x3)+GN+SiLU        ........  8x8
        -> up1 Upsample(x2)+Conv(256->256); Res(256->192)         16x16
        -> up2 Upsample(x2)+Conv(192->192); Res(192->96)          32x32
        -> cat SKIP with identity_conv(identity) (96+48=144)
        -> refine1 Res(144->64); refine2 Res(64->48)
        -> final_conv Conv(48->2,3x3) ZERO-INIT

    The identity skip (a small CNN on the raw full-res input) is the key
    piece: it gives the decoder direct access to PRE-patchify structure --
    the sub-patch diagonal detail that patchify (Conv k=stride=4) averaged
    away and global self-attention cannot reconstruct, which is exactly
    what insulation (read along the diagonal, window ws=7) measures. This
    mirrors U-Net's init_conv -> final cat (Unet.py L388-389, L419).

    final_conv is zero-initialized so the whole decoder outputs 0 at step 0:
    the hybrid prediction == dit_base prediction (safe warm start), and the
    bypass only starts contributing once gradients flow.
    """
    def __init__(self, hidden_dim=384, in_channels=2, identity_channels=2,
                 patch_h=8, patch_w=8, groups=8):
        super().__init__()
        self.patch_h = patch_h
        self.patch_w = patch_w
        self.hidden_dim = hidden_dim

        c_id = 48  # identity feature channels

        # identity (full-res noisy input) -> feature map for the skip
        self.identity_conv = nn.Sequential(
            nn.Conv2d(identity_channels, c_id, 3, padding=1),
            nn.GroupNorm(groups, c_id),
            nn.SiLU(),
        )

        # tokens -> spatial feature map at patch resolution (8x8)
        self.dec_in_proj = nn.Sequential(
            nn.Conv2d(hidden_dim, 256, 3, padding=1),
            nn.GroupNorm(groups, 256),
            nn.SiLU(),
        )

        # 8x8 -> 16x16
        self.up1 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='nearest'),
            nn.Conv2d(256, 256, 3, padding=1),
        )
        self.up1_block = _DecResBlock(256, 192, groups)

        # 16x16 -> 32x32
        self.up2 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='nearest'),
            nn.Conv2d(192, 192, 3, padding=1),
        )
        self.up2_block = _DecResBlock(192, 96, groups)

        # skip cat at 32x32: decoder(96) + identity(48) = 144
        self.refine1 = _DecResBlock(96 + c_id, 64, groups)
        self.refine2 = _DecResBlock(64, 48, groups)

        # zero-init: decoder output = 0 at start -> hybrid == dit_base
        self.final_conv = nn.Conv2d(48, in_channels, 3, padding=1)
        nn.init.zeros_(self.final_conv.weight)
        nn.init.zeros_(self.final_conv.bias)

    def forward(self, tokens, identity):
        # tokens: (B, patch_h*patch_w, hidden_dim)
        # patch_embed uses 'b d h w -> b (h w) d' (row-major), so reshape back
        # to (B, hidden_dim, patch_h, patch_w) recovers the spatial layout.
        B = tokens.shape[0]
        x = tokens.transpose(1, 2).reshape(B, self.hidden_dim, self.patch_h, self.patch_w)

        x = self.dec_in_proj(x)                 # (B,256,8,8)
        x = self.up1_block(self.up1(x))         # (B,192,16,16)
        x = self.up2_block(self.up2(x))         # (B,96,32,32)

        id_feat = self.identity_conv(identity)  # (B,48,32,32)
        x = torch.cat([x, id_feat], dim=1)      # (B,144,32,32)
        x = self.refine2(self.refine1(x))       # (B,48,32,32)
        return self.final_conv(x)               # (B,in_channels,32,32)


# ============================================================
# Patch embedding: distance map -> token sequence
# ============================================================

class DistanceMapPatchEmbed(nn.Module):
    def __init__(self, in_channels=2, hidden_dim=384, patch_size=4):
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Conv2d(in_channels, hidden_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        x = self.proj(x)
        x = rearrange(x, 'b d h w -> b (h w) d')
        return x


# ============================================================
# 2D sinusoidal positional embedding (fixed, non-learnable)
# ============================================================

class SinusoidalPositionalEmbedding2D(nn.Module):
    def __init__(self, hidden_dim, num_patches_h, num_patches_w):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.npH = num_patches_h
        self.npW = num_patches_w
        self.register_buffer('pos_embed', self._build_embed(), persistent=False)

    def _build_embed(self):
        half = self.hidden_dim // 2
        freq = torch.exp(torch.arange(half, dtype=torch.float32) * -(math.log(10000.0) / (half - 1)))

        row_pos = torch.arange(self.npH, dtype=torch.float32).unsqueeze(1)
        col_pos = torch.arange(self.npW, dtype=torch.float32).unsqueeze(1)

        row_emb = torch.cat([torch.sin(row_pos * freq), torch.cos(row_pos * freq)], dim=-1)
        col_emb = torch.cat([torch.sin(col_pos * freq), torch.cos(col_pos * freq)], dim=-1)

        pos = row_emb.unsqueeze(1) + col_emb.unsqueeze(0)
        pos = rearrange(pos, 'h w d -> (h w) d')
        return pos.unsqueeze(0)

    def forward(self, x):
        return x + self.pos_embed


# ============================================================
# Genomic Relative Position Bias (GRPB) — default position bias
# ============================================================

class GenomicRelativePositionBias(nn.Module):
    def __init__(self, num_heads, num_patches_h, num_patches_w, buckets=32, max_exact=16):
        super().__init__()
        self.num_heads = num_heads
        self.npH = num_patches_h
        self.npW = num_patches_w
        self.max_exact = max_exact
        self.num_buckets = buckets
        self.max_distance = max(num_patches_h, num_patches_w) * 2

        self.rel_pos_emb_row = nn.Embedding(buckets, num_heads)
        self.rel_pos_emb_col = nn.Embedding(buckets, num_heads)

        self.register_buffer('bucket_indices', self._compute_buckets(), persistent=False)

    def _to_bucket(self, rel_pos):
        abs_pos = rel_pos.abs()
        exact_pos = abs_pos.clamp(max=self.max_exact - 1).long()

        log_pos = torch.log(abs_pos.float() / self.max_exact) / math.log(
            self.max_distance / self.max_exact
        )
        log_pos = (log_pos * (self.num_buckets - self.max_exact)).long().clamp(
            0, self.num_buckets - self.max_exact - 1
        )

        use_log = abs_pos >= self.max_exact
        return torch.where(use_log, log_pos + self.max_exact, exact_pos)

    def _compute_buckets(self):
        rows = torch.arange(self.npH)
        cols = torch.arange(self.npW)
        patch_coords = torch.stack(
            torch.meshgrid(rows, cols, indexing='ij'), dim=-1
        ).reshape(-1, 2)

        rel_row = patch_coords[:, 0:1] - patch_coords[:, 0:1].t()
        rel_col = patch_coords[:, 1:2] - patch_coords[:, 1:2].t()

        row_buckets = self._to_bucket(rel_row.reshape(-1)).reshape_as(rel_row)
        col_buckets = self._to_bucket(rel_col.reshape(-1)).reshape_as(rel_col)

        return torch.stack([row_buckets, col_buckets], dim=0)

    def forward(self):
        row_bias = self.rel_pos_emb_row(self.bucket_indices[0])
        col_bias = self.rel_pos_emb_col(self.bucket_indices[1])
        return (row_bias + col_bias).permute(2, 0, 1)


# ============================================================
# Standard 2D Relative Position Bias (Swin-style) — ablation A3b
# ============================================================

class RelativePositionBias2D(nn.Module):
    def __init__(self, num_heads, num_patches_h, num_patches_w):
        super().__init__()
        self.num_heads = num_heads
        self.npH = num_patches_h
        self.npW = num_patches_w

        table_size = (2 * num_patches_h - 1) * (2 * num_patches_w - 1)
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros(table_size, num_heads)
        )
        nn.init.trunc_normal_(self.relative_position_bias_table, std=0.02)

        self.register_buffer('relative_position_index', self._compute_indices(), persistent=False)

    def _compute_indices(self):
        coords_h = torch.arange(self.npH)
        coords_w = torch.arange(self.npW)
        coords = torch.stack(torch.meshgrid(coords_h, coords_w, indexing='ij'), dim=-1)
        coords_flat = coords.reshape(-1, 2)

        rel = coords_flat[:, None, :] - coords_flat[None, :, :]
        rel[:, :, 0] += self.npH - 1
        rel[:, :, 1] += self.npW - 1
        rel[:, :, 0] *= 2 * self.npW - 1
        return rel.sum(-1)

    def forward(self):
        return self.relative_position_bias_table[self.relative_position_index].permute(2, 0, 1)


# ============================================================
# Flatten Conditioner — ablation A2 (w/o PRC)
# ============================================================

class FlattenConditioner(nn.Module):
    def __init__(self, embedding_dimensions=(1, 256, 256), hidden_dim=384):
        super().__init__()
        emb_c, emb_h, emb_w = embedding_dimensions
        self.flatten_dim = emb_c * emb_h * emb_w
        self.proj = nn.Sequential(
            nn.Linear(self.flatten_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, embeddings):
        B = embeddings.shape[0]
        return self.proj(embeddings.reshape(B, -1))


# ============================================================
# AdaLN-Zero modulation
# ============================================================

class AdaLNZero(nn.Module):
    def __init__(self, hidden_dim, num_modulations=9):
        super().__init__()
        self.num_mod = num_modulations
        self.mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_dim, num_modulations * hidden_dim)
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, t_emb):
        return self.mlp(t_emb).chunk(self.num_mod, dim=-1)


# ============================================================
# Self-Attention with position bias
# ============================================================

class SelfAttentionGRPB(nn.Module):
    def __init__(self, hidden_dim, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.qkv = nn.Linear(hidden_dim, 3 * hidden_dim)
        self.proj = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, x, grpb_bias=None):
        B, N, D = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)

        attn_mask = grpb_bias.unsqueeze(0).expand(B, -1, -1, -1) if exists(grpb_bias) else None
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, scale=self.scale)
        out = out.transpose(1, 2).reshape(B, N, D)
        return self.proj(out)


# ============================================================
# Local Window Attention: centered local mask + GRPB bias
# Drops into SelfAttentionGRPB's slot for local inductive bias.
# Each token attends only to its (2w+1) x (2w+1) spatial neighborhood.
# ============================================================

class LocalWindowAttention(nn.Module):
    def __init__(self, hidden_dim, num_heads, num_patches_h, num_patches_w,
                 window_size=2):
        """
        Args:
            hidden_dim:     model dimension
            num_heads:      number of attention heads
            num_patches_h:  grid height in patches
            num_patches_w:  grid width in patches
            window_size:    half-side of the local window. Each token attends
                            to a (2*window_size+1) x (2*window_size+1) neighborhood.
        """
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.scale = self.head_dim ** -0.5

        # Same weight structure as SelfAttentionGRPB for checkpoint compat
        self.qkv = nn.Linear(hidden_dim, 3 * hidden_dim)
        self.proj = nn.Linear(hidden_dim, hidden_dim)

        # Pre-compute local mask (not saved in state_dict)
        self.register_buffer('local_mask',
            self._build_local_mask(num_patches_h, num_patches_w, window_size),
            persistent=False)

    @staticmethod
    def _build_local_mask(npH, npW, window_size):
        """Build boolean mask (N, N) where True = inside local window."""
        rows = torch.arange(npH)
        cols = torch.arange(npW)
        coords = torch.stack(
            torch.meshgrid(rows, cols, indexing='ij'), dim=-1
        ).reshape(-1, 2)  # (N, 2)

        row_diff = (coords[:, 0:1] - coords[:, 0:1].t()).abs()  # (N, N)
        col_diff = (coords[:, 1:2] - coords[:, 1:2].t()).abs()  # (N, N)
        return (row_diff <= window_size) & (col_diff <= window_size)

    def forward(self, x, grpb_bias=None):
        B, N, D = x.shape

        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)

        if exists(grpb_bias):
            if grpb_bias.shape[-1] != N:
                # Fallback: grid size mismatch (e.g. SP), use global attention
                attn_mask = grpb_bias.unsqueeze(0).expand(B, -1, -1, -1)
            else:
                # Keep GRPB values where local, -inf elsewhere
                local_expanded = self.local_mask.unsqueeze(0).unsqueeze(0)  # (1,1,N,N)
                grpb_expanded = grpb_bias.unsqueeze(0)                      # (1,H,N,N)
                neg_inf = torch.tensor(float('-inf'), device=x.device, dtype=x.dtype)
                attn_mask = torch.where(
                    local_expanded,
                    grpb_expanded.expand(B, -1, -1, -1),
                    neg_inf,
                )
        else:
            # Pure local mask without GRPB
            attn_mask = torch.zeros(1, 1, N, N, device=x.device, dtype=x.dtype)
            attn_mask = attn_mask.masked_fill(
                ~self.local_mask.unsqueeze(0).unsqueeze(0), float('-inf'))

        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, scale=self.scale)
        out = out.transpose(1, 2).reshape(B, N, D)
        return self.proj(out)


# ============================================================
# Cross-Attention: patch tokens attend to EPCOT segment embeddings (PRC)
#
# DECA (decoupled local/global heads):
# the first `num_local_heads` heads are local-alignment heads restricted by an
# additive -inf mask to the EPCOT segments of the beads each patch token
# actually covers in the origami-folded distance map (position hard
# constraint); the remaining heads are global-context heads that keep the
# baseline soft alignment to all segments. num_heads (the TOTAL) is unchanged
# so checkpoints stay compatible -- num_local_heads only gates which existing
# heads get the mask, adding 0 new parameters.
# ============================================================

class CrossAttention(nn.Module):
    def __init__(self, hidden_dim, num_heads, cond_dim=None,
                 num_local_heads=0, num_patches_h=None, num_patches_w=None,
                 image_size=None, num_kv=None, local_delta=2):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.scale = self.head_dim ** -0.5
        cond_dim = default(cond_dim, hidden_dim)

        self.q = nn.Linear(hidden_dim, hidden_dim)
        self.kv = nn.Linear(cond_dim, 2 * hidden_dim)
        self.proj = nn.Linear(hidden_dim, hidden_dim)

        assert 0 <= num_local_heads <= num_heads
        self.num_local_heads = num_local_heads
        if num_local_heads > 0:
            assert exists(num_patches_h) and exists(num_patches_w) \
                and exists(image_size) and exists(num_kv), (
                'num_local_heads > 0 needs the geometry args '
                '(num_patches_h, num_patches_w, image_size, num_kv)')
            self.register_buffer('local_seg_mask',
                self._build_local_seg_mask(
                    num_patches_h, num_patches_w, image_size, num_kv, local_delta),
                persistent=False)
        else:
            self.local_seg_mask = None

    @staticmethod
    def _build_local_seg_mask(npH, npW, image_size, num_kv, local_delta):
        """Boolean (N_p, S) matrix: EPCOT segments each token's local heads may attend.

        Option A (bead-pair anchored): token (R, C) covers folded rows
        [patch*R, patch*(R+1)) x cols [patch*C, patch*(C+1)) in BOTH channels.
        Inverse of the origami fold the pipeline applies (OrigamiTransform()
        defaults; verified numerically by scripts/testing/test_deca_offline.py):

          ch0[r, w] = D[r, image_size + w]                          (cross-half)
          ch1[r, w] = D[r, image_size-1-w]        if r+w <= image_size-1
                    = D[2*image_size-1-r, image_size + w]          (same-half)

        Collect every bead index appearing in those pairs, widen each bead by
        +/- local_delta beads, map bead b -> segments [b*spb, (b+1)*spb).
        Token order is row-major (R*npW + C), matching patch_embed's
        'b d h w -> b (h w) d'.
        """
        num_beads = 2 * image_size
        seg_per_bead, rem = divmod(num_kv, num_beads)
        assert rem == 0, \
            f'KV length {num_kv} is not divisible by {num_beads} distance-map beads'
        patch = image_size // npH
        assert patch * npH == image_size, \
            f'image_size {image_size} not divisible by {npH} patches'

        allowed = torch.zeros(npH * npW, num_kv, dtype=torch.bool)
        for R in range(npH):
            for C in range(npW):
                beads = set()
                for r in range(patch * R, patch * (R + 1)):
                    for w in range(patch * C, patch * (C + 1)):
                        beads.update((r, image_size + w))
                        if r + w <= image_size - 1:
                            beads.update((r, image_size - 1 - w))
                        else:
                            beads.update((2 * image_size - 1 - r, image_size + w))
                seg_row = torch.zeros(num_kv, dtype=torch.bool)
                for b in beads:
                    lo = max(0, b - local_delta)
                    hi = min(num_beads, b + local_delta + 1)
                    seg_row[lo * seg_per_bead: hi * seg_per_bead] = True
                allowed[R * npW + C] = seg_row
        return allowed

    def forward(self, x, cond):
        B, N, D = x.shape
        _, L, _ = cond.shape

        q = self.q(x).reshape(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        kv = self.kv(cond).reshape(B, L, 2, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        k, v = kv.unbind(0)

        attn_mask = None
        if self.num_local_heads > 0:
            # Additive mask in x.dtype (masked_fill idiom per LocalWindowAttention);
            # -inf only on the local heads' rows, global heads keep all-zero rows.
            add = torch.zeros(N, L, device=x.device, dtype=x.dtype)
            add = add.masked_fill(~self.local_seg_mask, float('-inf'))
            attn_mask = torch.zeros(self.num_heads, N, L, device=x.device, dtype=x.dtype)
            attn_mask[:self.num_local_heads] = add
            attn_mask = attn_mask.unsqueeze(0)  # (1, H, N, L), broadcast over batch

        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, scale=self.scale)
        out = out.transpose(1, 2).reshape(B, N, D)
        return self.proj(out)


# ============================================================
# SwiGLU MLP
# ============================================================

class SwiGLUMLP(nn.Module):
    def __init__(self, hidden_dim, mlp_hidden):
        super().__init__()
        self.fc1 = nn.Linear(hidden_dim, 2 * mlp_hidden)
        self.fc2 = nn.Linear(mlp_hidden, hidden_dim)

    def forward(self, x):
        x, gate = self.fc1(x).chunk(2, dim=-1)
        return self.fc2(F.silu(gate) * x)


# ============================================================
# DiT Block (PRC): Self-Attn -> Cross-Attn -> MLP  [9 adaLN params]
# ============================================================

class DiTBlock(nn.Module):
    def __init__(self, hidden_dim, num_heads, mlp_ratio=4.0,
                 num_local_heads=0, num_patches_h=None, num_patches_w=None,
                 image_size=None, num_kv=None, local_delta=2):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_dim, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(hidden_dim, elementwise_affine=False)
        self.norm3 = nn.LayerNorm(hidden_dim, elementwise_affine=False)

        self.self_attn = SelfAttentionGRPB(hidden_dim, num_heads)
        self.cross_attn = CrossAttention(
            hidden_dim, num_heads,
            num_local_heads=num_local_heads,
            num_patches_h=num_patches_h, num_patches_w=num_patches_w,
            image_size=image_size, num_kv=num_kv, local_delta=local_delta,
        )
        self.mlp = SwiGLUMLP(hidden_dim, int(hidden_dim * mlp_ratio))

    def forward(self, x, cond, modulation_params, bias=None):
        s1, sc1, g1, s2, sc2, g2, s3, sc3, g3 = modulation_params

        h = self.norm1(x) * (1 + sc1.unsqueeze(1)) + s1.unsqueeze(1)
        h = self.self_attn(h, bias)
        x = x + g1.unsqueeze(1) * h

        h = self.norm2(x) * (1 + sc2.unsqueeze(1)) + s2.unsqueeze(1)
        h = self.cross_attn(h, cond)
        x = x + g2.unsqueeze(1) * h

        h = self.norm3(x) * (1 + sc3.unsqueeze(1)) + s3.unsqueeze(1)
        h = self.mlp(h)
        x = x + g3.unsqueeze(1) * h

        return x


# ============================================================
# DiT Block (Flatten): Self-Attn -> MLP  [6 adaLN params]
# ============================================================

class DiTBlockFlatten(nn.Module):
    def __init__(self, hidden_dim, num_heads, mlp_ratio=4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_dim, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(hidden_dim, elementwise_affine=False)

        self.self_attn = SelfAttentionGRPB(hidden_dim, num_heads)
        self.mlp = SwiGLUMLP(hidden_dim, int(hidden_dim * mlp_ratio))

    def forward(self, x, modulation_params, bias=None):
        s1, sc1, g1, s2, sc2, g2 = modulation_params

        h = self.norm1(x) * (1 + sc1.unsqueeze(1)) + s1.unsqueeze(1)
        h = self.self_attn(h, bias)
        x = x + g1.unsqueeze(1) * h

        h = self.norm2(x) * (1 + sc2.unsqueeze(1)) + s2.unsqueeze(1)
        h = self.mlp(h)
        x = x + g2.unsqueeze(1) * h

        return x


# ============================================================
# CFG helper
# ============================================================

def prob_mask_like(shape, prob, device):
    if prob == 1:
        return torch.ones(shape, device=device, dtype=torch.bool)
    elif prob == 0:
        return torch.zeros(shape, device=device, dtype=torch.bool)
    else:
        return torch.zeros(shape, device=device).float().uniform_(0, 1) < prob


# ============================================================
# DiT: Main model
# ============================================================

class DiT(nn.Module):
    def __init__(
        self,
        patch_size=4,
        in_channels=2,
        hidden_dim=384,
        depth=12,
        num_heads=6,
        mlp_ratio=4.0,
        channels=2,
        conditioning_mode='prc',
        position_bias='grpb',
        grpb_buckets=32,
        grpb_max_exact=16,
        use_cnn_stem=False,
        stem_dim=64,
        use_skip=False,
        use_global_residual=False,
        use_hybrid_decoder=False,
        use_sp=False,
        sp_world_size=1,
        cond_drop_prob=0.5,
        embedding_dimensions=(1, 256, 256),
        null_parameter=None,
        image_size=32,
        # Local Window Attention
        use_local_attention=False,
        local_window_size=2,
        local_attention_layers=4,
        # Decoupled local/global cross-attention heads (DECA). None -> 0: no
        # mask, bit-identical to the baseline. NOT None -> num_heads: that
        # would hard-mask ALL heads, the one-size-fits-all constraint already
        # rejected (design document section 2.4), and would silently change
        # baseline/warm-start runs that don't pass this arg.
        num_local_heads=None,
        local_delta=2,
    ):
        super().__init__()

        self.config = locals()
        self.config.pop('self')
        self.config.pop('__class__')

        # Interface contract with GaussianDiffusion
        self.channels = channels
        self.out_dim = channels
        self.cond_drop_prob = cond_drop_prob
        self.random_or_learned_sinusoidal_cond = False

        self.hidden_dim = hidden_dim
        self.patch_size = patch_size
        self.in_channels = in_channels
        self.image_size = image_size
        self.conditioning_mode = conditioning_mode

        num_patches_h = image_size // patch_size
        num_patches_w = image_size // patch_size
        self.num_patches = num_patches_h * num_patches_w

        emb_channels, emb_h, emb_w = embedding_dimensions
        self.num_beads = emb_h

        # DECA: normalize before building blocks (self.config above keeps the
        # raw arg; None reconstructs to 0 on checkpoint reload, semantically
        # identical).
        num_local_heads = default(num_local_heads, 0)
        assert 0 <= num_local_heads <= num_heads
        if conditioning_mode != 'prc':
            assert num_local_heads == 0, \
                'num_local_heads applies only to conditioning_mode="prc" (cross-attention)'
        self.num_local_heads = num_local_heads
        self.local_delta = local_delta

        # CNN Stem (optional, ablation A4)
        self.use_cnn_stem = use_cnn_stem
        if use_cnn_stem:
            self.cnn_stem = CNNStem(in_channels, stem_dim)
            patch_in_channels = stem_dim
        else:
            patch_in_channels = in_channels

        # Patch embedding
        self.patch_embed = DistanceMapPatchEmbed(patch_in_channels, hidden_dim, patch_size)

        # Positional embedding
        self.pos_embed = SinusoidalPositionalEmbedding2D(hidden_dim, num_patches_h, num_patches_w)

        # Conditioning setup
        if conditioning_mode == 'prc':
            self.bead_proj = nn.Linear(emb_w, hidden_dim)
            if null_parameter is None:
                self.null_bead_emb = nn.Parameter(torch.randn(1, self.num_beads, hidden_dim))
            else:
                self.null_bead_emb = nn.Parameter(
                    torch.full((1, self.num_beads, hidden_dim), null_parameter),
                    requires_grad=False
                )
            self.adaln = AdaLNZero(hidden_dim, num_modulations=9)
        elif conditioning_mode == 'flatten':
            self.flatten_cond = FlattenConditioner(embedding_dimensions, hidden_dim)
            self.null_flatten_emb = nn.Parameter(torch.randn(1, hidden_dim))
            self.adaln = AdaLNZero(hidden_dim, num_modulations=6)
        else:
            raise ValueError(f"Unknown conditioning_mode: {conditioning_mode}. Use 'prc' or 'flatten'.")

        # Timestep embedding
        self.time_embed = nn.Sequential(
            SinusoidalPosEmb(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        # Position bias
        if position_bias == 'grpb':
            self.pos_bias = GenomicRelativePositionBias(
                num_heads, num_patches_h, num_patches_w,
                buckets=grpb_buckets, max_exact=grpb_max_exact
            )
        elif position_bias == 'standard_rpb':
            self.pos_bias = RelativePositionBias2D(num_heads, num_patches_h, num_patches_w)
        elif position_bias == 'none':
            self.pos_bias = None
        else:
            raise ValueError(f"Unknown position_bias: {position_bias}. Use 'grpb', 'standard_rpb', or 'none'.")
        self.position_bias_type = position_bias

        # Transformer blocks
        if conditioning_mode == 'prc':
            BlockClass = DiTBlock
            block_kwargs = dict(
                num_local_heads=num_local_heads,
                num_patches_h=num_patches_h, num_patches_w=num_patches_w,
                image_size=image_size, num_kv=emb_h, local_delta=local_delta,
            )
        else:
            BlockClass = DiTBlockFlatten
            block_kwargs = {}
        self.blocks = nn.ModuleList([
            BlockClass(hidden_dim, num_heads, mlp_ratio, **block_kwargs)
            for _ in range(depth)
        ])

        # Sequence Parallelism: replace self_attn with SP version
        self.use_sp = use_sp
        self.sp_world_size = sp_world_size
        if use_sp:
            from .sequence_parallel import SPSelfAttention
            for block in self.blocks:
                old_attn = block.self_attn
                block.self_attn = SPSelfAttention(hidden_dim, num_heads)
                block.self_attn.qkv.weight.data.copy_(old_attn.qkv.weight.data)
                block.self_attn.qkv.bias.data.copy_(old_attn.qkv.bias.data)
                block.self_attn.proj.weight.data.copy_(old_attn.proj.weight.data)
                block.self_attn.proj.bias.data.copy_(old_attn.proj.bias.data)

        # Local Window Attention: replace self_attn in first N layers
        self.use_local_attention = use_local_attention
        if use_local_attention:
            n_local = min(local_attention_layers, len(self.blocks))
            for i in range(n_local):
                old_attn = self.blocks[i].self_attn
                local_attn = LocalWindowAttention(
                    hidden_dim=hidden_dim,
                    num_heads=num_heads,
                    num_patches_h=num_patches_h,
                    num_patches_w=num_patches_w,
                    window_size=local_window_size,
                )
                local_attn.qkv.weight.data.copy_(old_attn.qkv.weight.data)
                local_attn.qkv.bias.data.copy_(old_attn.qkv.bias.data)
                local_attn.proj.weight.data.copy_(old_attn.proj.weight.data)
                local_attn.proj.bias.data.copy_(old_attn.proj.bias.data)
                self.blocks[i].self_attn = local_attn

        # Long Skip Connections (Skip-DiT style)
        self.use_skip = use_skip
        if use_skip:
            num_skip = depth // 2
            self.skip_branches = nn.ModuleList([
                SkipBranch(hidden_dim) for _ in range(num_skip)
            ])

        # Global Residual
        self.use_global_residual = use_global_residual
        if use_global_residual:
            self.global_residual = GlobalResidual(in_channels, in_channels)

        # Hybrid U-Net Decoder (§12.1): multi-scale decoder + identity skip that
        # bypasses patchify. Mutually exclusive with the global residual (both add
        # a full-res bypass; hybrid is the strictly more expressive superset).
        self.use_hybrid_decoder = use_hybrid_decoder
        assert not (use_hybrid_decoder and use_global_residual), \
            "use_hybrid_decoder and use_global_residual are mutually exclusive"
        if use_hybrid_decoder:
            self.unet_decoder = UNetDecoder(
                hidden_dim=hidden_dim, in_channels=in_channels,
                identity_channels=in_channels,
                patch_h=num_patches_h, patch_w=num_patches_w,
            )

        # Final norm + output projection
        self.final_norm = nn.LayerNorm(hidden_dim, elementwise_affine=False)
        self.output_proj = nn.Linear(hidden_dim, patch_size * patch_size * in_channels)
        nn.init.zeros_(self.output_proj.weight)
        nn.init.zeros_(self.output_proj.bias)

    def _prepare_bead_embeddings(self, embeddings, cond_drop_prob, batch, device, cond_mask=None):
        if embeddings.dim() == 4 and embeddings.shape[1] == 1:
            embeddings = embeddings.squeeze(1)
        bead_emb = self.bead_proj(embeddings)

        if cond_mask is not None:
            null_emb = self.null_bead_emb.expand(batch, -1, -1)
            bead_emb = torch.where(
                rearrange(cond_mask, 'b -> b 1 1'),
                bead_emb,
                null_emb
            )
        elif cond_drop_prob > 0:
            keep_mask = prob_mask_like((batch,), 1 - cond_drop_prob, device=device)
            null_emb = self.null_bead_emb.expand(batch, -1, -1)
            bead_emb = torch.where(
                rearrange(keep_mask, 'b -> b 1 1'),
                bead_emb,
                null_emb
            )
        return bead_emb

    def _prepare_flatten_cond(self, embeddings, cond_drop_prob, batch, device, cond_mask=None):
        flatten_emb = self.flatten_cond(embeddings)

        if cond_mask is not None:
            null_emb = self.null_flatten_emb.expand(batch, -1)
            flatten_emb = torch.where(
                rearrange(cond_mask, 'b -> b 1'),
                flatten_emb,
                null_emb
            )
        elif cond_drop_prob > 0:
            keep_mask = prob_mask_like((batch,), 1 - cond_drop_prob, device=device)
            null_emb = self.null_flatten_emb.expand(batch, -1)
            flatten_emb = torch.where(
                rearrange(keep_mask, 'b -> b 1'),
                flatten_emb,
                null_emb
            )
        return flatten_emb

    def _get_position_bias(self):
        if exists(self.pos_bias):
            return self.pos_bias()
        return None

    def _unpatchify(self, x):
        Hp = self.image_size // self.patch_size
        Wp = self.image_size // self.patch_size
        return rearrange(
            x, 'b (h w) (p1 p2 c) -> b c (h p1) (w p2)',
            h=Hp, w=Wp, p1=self.patch_size, p2=self.patch_size, c=self.in_channels
        )

    def forward(self, x, embeddings, time, cond_drop_prob=None, cond_mask=None):
        B, device = x.shape[0], x.device
        cond_drop_prob = default(cond_drop_prob, self.cond_drop_prob)

        # cond_mask: per-sample boolean (True=keep cond, False=drop to null).
        # Enables CFG Batch Parallelism (xDiT-style): batch cond + uncond in one forward.
        # When cond_mask is provided, cond_drop_prob is ignored.

        identity = x

        if self.use_cnn_stem:
            x = self.cnn_stem(x)
        tokens = self.patch_embed(x)
        tokens = self.pos_embed(tokens)

        t_emb = self.time_embed(time)
        bias = self._get_position_bias()

        # SP: scatter tokens across ranks before transformer
        if self.use_sp:
            from .sequence_parallel import scatter_tokens, get_sp_world_size
            assert self.num_patches % get_sp_world_size() == 0, \
                f"num_patches ({self.num_patches}) must be divisible by sp_world_size ({get_sp_world_size()})"
            tokens = scatter_tokens(tokens, dim=1)

        if self.conditioning_mode == 'prc':
            cond = self._prepare_bead_embeddings(embeddings, cond_drop_prob, B, device, cond_mask)
            mod_params = self.adaln(t_emb)

            if self.use_skip:
                block_outputs = []
                for i, block in enumerate(self.blocks):
                    if i >= len(self.blocks) // 2:
                        skip_idx = len(self.blocks) - 1 - i
                        tokens = self.skip_branches[skip_idx](block_outputs[skip_idx], tokens)
                    tokens = block(tokens, cond, mod_params, bias)
                    block_outputs.append(tokens)
            else:
                for block in self.blocks:
                    tokens = block(tokens, cond, mod_params, bias)
        else:
            flatten_emb = self._prepare_flatten_cond(embeddings, cond_drop_prob, B, device, cond_mask)
            mod_params = self.adaln(t_emb + flatten_emb)

            if self.use_skip:
                block_outputs = []
                for i, block in enumerate(self.blocks):
                    if i >= len(self.blocks) // 2:
                        skip_idx = len(self.blocks) - 1 - i
                        tokens = self.skip_branches[skip_idx](block_outputs[skip_idx], tokens)
                    tokens = block(tokens, mod_params, bias)
                    block_outputs.append(tokens)
            else:
                for block in self.blocks:
                    tokens = block(tokens, mod_params, bias)

        # SP: gather tokens after transformer
        if self.use_sp:
            from .sequence_parallel import gather_tokens
            tokens = gather_tokens(tokens, dim=1)

        tokens = self.final_norm(tokens)
        output = self.output_proj(tokens)
        output = self._unpatchify(output)

        if self.use_hybrid_decoder:
            # zero-init decoder: at step 0 this adds 0 -> hybrid == dit_base.
            # tokens here are post-final_norm, pre-output_proj (the DiT body's
            # final representation); identity is the full-res noisy input x.
            output = output + self.unet_decoder(tokens, identity)

        if self.use_global_residual:
            output = self.global_residual(output, identity)

        return output

    def forward_with_cond_scale(self, *args, cond_scale=1., rescaled_phi=0., **kwargs):
        if cond_scale == 1:
            return self.forward(*args, cond_drop_prob=0., **kwargs)
        elif cond_scale == 0:
            return self.forward(*args, cond_drop_prob=1., **kwargs)

        logits = self.forward(*args, cond_drop_prob=0., **kwargs)
        null_logits = self.forward(*args, cond_drop_prob=1., **kwargs)

        scaled_logits = null_logits + (logits - null_logits) * cond_scale

        if rescaled_phi == 0.:
            return scaled_logits

        std_fn = partial(torch.std, dim=tuple(range(1, scaled_logits.ndim)), keepdim=True)
        rescaled_logits = scaled_logits * (std_fn(logits) / std_fn(scaled_logits))
        return rescaled_logits * rescaled_phi + scaled_logits * (1. - rescaled_phi)

    def setup_sp(self, group=None):
        if not self.use_sp:
            return
        from .sequence_parallel import init_sp
        init_sp(group=group)
