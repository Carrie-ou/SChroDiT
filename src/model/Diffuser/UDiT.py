"""
U-DiT: U-Shaped Diffusion Transformer for SChroDiT.

Adapted from "U-DiTs: Downsample Tokens in U-Shaped Diffusion Transformers"
(NeurIPS 2024, arXiv 2405.02730).

Key innovations adapted for SChroDiT:
1. U-shaped encoder-decoder with skip connections
2. DownSample_Attn: token downsampling within attention (checkerboard grouping)
3. Depthwise conv local mixing before attention grouping

Architecture: Encoder (8x8) → Downsample → Bottleneck (4x4) → Upsample → Decoder (8x8)
All levels share hidden_dim=384 to match DiT-Base parameter budget.

CLI usage: --use_u_dit --u_dit_depth_enc 3 --u_dit_depth_mid 6 --u_dit_depth_dec 3
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from functools import partial
from einops import rearrange

from .DiT import (
    SinusoidalPosEmb,
    CNNStem,
    SkipBranch,
    GlobalResidual,
    DistanceMapPatchEmbed,
    SinusoidalPositionalEmbedding2D,
    CrossAttention,
    SwiGLUMLP,
    AdaLNZero,
    DiTBlock,
    DiTBlockFlatten,
    FlattenConditioner,
    prob_mask_like,
)
from .helper_functions import default, exists


# ============================================================
# DownSample Attention (U-DiT key innovation)
# Groups tokens by spatial position (checkerboard pattern),
# applies depthwise conv for local mixing, then grouped attention.
# ============================================================

class DownSampleAttn(nn.Module):
    """
    Self-attention with token downsampling via spatial grouping.

    For an 8x8 grid with down_factor=2:
    - 4 groups of 4x4=16 tokens each (checkerboard pattern)
    - Each group does independent attention → implicit local bias
    - 5x5 depthwise conv before grouping for learned local mixing
    """

    def __init__(self, hidden_dim, num_heads, H, W, down_factor=2, use_dwconv=True):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.down_factor = down_factor
        self.H = H
        self.W = W

        # Depthwise conv for local mixing before grouping
        self.use_dwconv = use_dwconv
        if use_dwconv:
            self.dwconv = nn.Conv2d(hidden_dim, hidden_dim, 5, padding=2, groups=hidden_dim)
            self.down_shortcut = True

        # QKV projection
        self.to_qkv = nn.Linear(hidden_dim, 3 * hidden_dim)

        # Output projection
        self.to_out = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, x):
        """
        Args:
            x: (B, N, D) token sequence where N = H*W
        Returns:
            (B, N, D) after grouped attention
        """
        B, N, D = x.shape
        H, W, df = self.H, self.W, self.down_factor

        # Reshape to spatial: (B, N, D) → (B, D, H, W)
        x_spatial = rearrange(x, 'b (h w) d -> b d h w', h=H, w=W)

        # Depthwise conv for local mixing
        if self.use_dwconv:
            x_mixed = self.dwconv(x_spatial)
            if self.down_shortcut:
                x_mixed = x_mixed + x_spatial
        else:
            x_mixed = x_spatial

        # Rearrange into sub-groups: (B, D, H, W) → (B, df*df, N_group, D)
        x_grouped = rearrange(
            x_mixed, 'b d (h dh) (w dw) -> b (dh dw) (h w) d',
            dh=df, dw=df
        )

        # QKV projection
        qkv = self.to_qkv(x_grouped)  # (B, groups, N_group, 3*D)
        q, k, v = rearrange(
            qkv, 'b g n (three h d) -> three b g h n d',
            three=3, h=self.num_heads
        ).unbind(0)

        # Attention within each group
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        out = attn @ v  # (B, groups, heads, N_group, head_dim)

        # Reshape back: merge heads → (B, groups, N_group, D)
        out = rearrange(out, 'b g h n d -> b g n (h d)')

        # Rearrange back to spatial: (B, groups, N_group, D) → (B, D, H, W)
        H_new, W_new = H // df, W // df
        out = rearrange(
            out, 'b (dh dw) (h w) d -> b d (h dh) (w dw)',
            dh=df, dw=df, h=H_new, w=W_new
        )

        # Back to token domain: (B, D, H, W) → (B, N, D)
        out = rearrange(out, 'b d h w -> b (h w) d')

        return self.to_out(out)


# ============================================================
# UDiTBlock: DownSampleAttn + CrossAttention + MLP
# Same interface as DiTBlock but uses grouped attention.
# ============================================================

class UDiTBlock(nn.Module):
    """
    U-DiT block with token-downsampled self-attention + PRC cross-attention.

    Same modulation signature as DiTBlock: 9 AdaLN params.
    (s1, sc1, g1) for DownSample Attn
    (s2, sc2, g2) for Cross Attn
    (s3, sc3, g3) for MLP
    """

    def __init__(self, hidden_dim, num_heads, H, W, mlp_ratio=4.0,
                 down_factor=2, use_dwconv=True):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_dim, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(hidden_dim, elementwise_affine=False)
        self.norm3 = nn.LayerNorm(hidden_dim, elementwise_affine=False)

        self.self_attn = DownSampleAttn(
            hidden_dim, num_heads, H, W,
            down_factor=down_factor, use_dwconv=use_dwconv
        )
        self.cross_attn = CrossAttention(hidden_dim, num_heads)
        self.mlp = SwiGLUMLP(hidden_dim, int(hidden_dim * mlp_ratio))

    def forward(self, x, cond, modulation_params):
        s1, sc1, g1, s2, sc2, g2, s3, sc3, g3 = modulation_params

        # DownSample self-attention
        h = self.norm1(x) * (1 + sc1.unsqueeze(1)) + s1.unsqueeze(1)
        h = self.self_attn(h)
        x = x + g1.unsqueeze(1) * h

        # PRC cross-attention
        h = self.norm2(x) * (1 + sc2.unsqueeze(1)) + s2.unsqueeze(1)
        h = self.cross_attn(h, cond)
        x = x + g2.unsqueeze(1) * h

        # MLP
        h = self.norm3(x) * (1 + sc3.unsqueeze(1)) + s3.unsqueeze(1)
        h = self.mlp(h)
        x = x + g3.unsqueeze(1) * h

        return x


# ============================================================
# UDiTBlockFlatten: DownSampleAttn + MLP (no cross-attention)
# For flatten conditioning mode, 6 AdaLN params.
# ============================================================

class UDiTBlockFlatten(nn.Module):
    """
    U-DiT block without cross-attention (for flatten conditioning).

    6 AdaLN params: (s1, sc1, g1, s2, sc2, g2) for DownSampleAttn + MLP.
    """

    def __init__(self, hidden_dim, num_heads, H, W, mlp_ratio=4.0,
                 down_factor=2, use_dwconv=True):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_dim, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(hidden_dim, elementwise_affine=False)

        self.self_attn = DownSampleAttn(
            hidden_dim, num_heads, H, W,
            down_factor=down_factor, use_dwconv=use_dwconv
        )
        self.mlp = SwiGLUMLP(hidden_dim, int(hidden_dim * mlp_ratio))

    def forward(self, x, modulation_params):
        s1, sc1, g1, s2, sc2, g2 = modulation_params

        # DownSample self-attention
        h = self.norm1(x) * (1 + sc1.unsqueeze(1)) + s1.unsqueeze(1)
        h = self.self_attn(h)
        x = x + g1.unsqueeze(1) * h

        # MLP
        h = self.norm2(x) * (1 + sc2.unsqueeze(1)) + s2.unsqueeze(1)
        h = self.mlp(h)
        x = x + g2.unsqueeze(1) * h

        return x


# ============================================================
# Token Downsample / Upsample for U-structure transitions
# ============================================================

class TokenDownsample(nn.Module):
    """Downsample tokens spatially: e.g. 8×8 (64 tokens) → 4×4 (16 tokens)."""

    def __init__(self, hidden_dim):
        super().__init__()
        self.proj = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, x, H, W):
        B, N, D = x.shape
        x = rearrange(x, 'b (h w) d -> b d h w', h=H, w=W)
        x = F.avg_pool2d(x, kernel_size=2, stride=2)  # (B, D, H//2, W//2)
        x = rearrange(x, 'b d h w -> b (h w) d')
        return self.proj(x)


class TokenUpsample(nn.Module):
    """Upsample tokens spatially: e.g. 4×4 (16 tokens) → 8×8 (64 tokens)."""

    def __init__(self, hidden_dim):
        super().__init__()
        self.proj = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, x, H_out, W_out):
        B, N, D = x.shape
        H_in = int(N ** 0.5)
        x = rearrange(x, 'b (h w) d -> b d h w', h=H_in, w=H_in)
        x = F.interpolate(x, size=(H_out, W_out), mode='nearest')
        x = rearrange(x, 'b d h w -> b (h w) d')
        return self.proj(x)


# ============================================================
# UDiT: Main U-shaped Diffusion Transformer model
# ============================================================

class UDiT(nn.Module):
    """
    U-shaped Diffusion Transformer with token downsampling in attention.

    Same interface as DiT:
        forward(x, embeddings, time, cond_drop_prob) → (B, C, H, W)
        forward_with_cond_scale(...)

    Config dispatch: 'u_dit': True in unet_config → SChroDiTDiffuser loads UDiT.
    """

    def __init__(
        self,
        patch_size=4,
        in_channels=2,
        hidden_dim=384,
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
        use_sp=False,
        sp_world_size=1,
        cond_drop_prob=0.5,
        embedding_dimensions=(1, 256, 256),
        null_parameter=None,
        image_size=32,
        # U-DiT specific parameters
        u_dit=True,
        u_dit_depth_enc=3,
        u_dit_depth_mid=6,
        u_dit_depth_dec=3,
        u_dit_down_factor=2,
        u_dit_use_dwconv=True,
    ):
        super().__init__()

        # Store config for checkpoint saving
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
        self.position_bias_type = position_bias

        num_patches_h = image_size // patch_size
        num_patches_w = image_size // patch_size
        self.num_patches = num_patches_h * num_patches_w

        emb_channels, emb_h, emb_w = embedding_dimensions
        self.num_beads = emb_h

        # U-DiT dimensions
        self.H_enc = num_patches_h
        self.W_enc = num_patches_w
        self.H_mid = num_patches_h // 2
        self.W_mid = num_patches_w // 2

        # CNN Stem (optional)
        self.use_cnn_stem = use_cnn_stem
        if use_cnn_stem:
            self.cnn_stem = CNNStem(in_channels, stem_dim)
            patch_in_channels = stem_dim
        else:
            patch_in_channels = in_channels

        # Patch embedding
        self.patch_embed = DistanceMapPatchEmbed(patch_in_channels, hidden_dim, patch_size)

        # Positional embedding (for 8×8 encoder/decoder level)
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
            self.adaln_enc = AdaLNZero(hidden_dim, num_modulations=9)
            self.adaln_mid = AdaLNZero(hidden_dim, num_modulations=9)
            self.adaln_dec = AdaLNZero(hidden_dim, num_modulations=9)
        elif conditioning_mode == 'flatten':
            self.flatten_cond = FlattenConditioner(embedding_dimensions, hidden_dim)
            self.null_flatten_emb = nn.Parameter(torch.randn(1, hidden_dim))
            self.adaln_enc = AdaLNZero(hidden_dim, num_modulations=6)
            self.adaln_mid = AdaLNZero(hidden_dim, num_modulations=6)
            self.adaln_dec = AdaLNZero(hidden_dim, num_modulations=6)
        else:
            raise ValueError(f"Unknown conditioning_mode: {conditioning_mode}")

        # Timestep embedding (shared across all levels)
        self.time_embed = nn.Sequential(
            SinusoidalPosEmb(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        # ---- Encoder blocks (8×8 with DownSample_Attn) ----
        EncBlockClass = UDiTBlock if conditioning_mode == 'prc' else UDiTBlockFlatten
        self.encoder_blocks = nn.ModuleList([
            EncBlockClass(
                hidden_dim, num_heads, num_patches_h, num_patches_w,
                mlp_ratio=mlp_ratio,
                down_factor=u_dit_down_factor,
                use_dwconv=u_dit_use_dwconv,
            )
            for _ in range(u_dit_depth_enc)
        ])

        # ---- Downsample: 8×8 → 4×4 ----
        self.downsample = TokenDownsample(hidden_dim)

        # ---- Bottleneck blocks (4×4 with standard attention) ----
        MidBlockClass = DiTBlock if conditioning_mode == 'prc' else DiTBlockFlatten
        self.bottleneck_blocks = nn.ModuleList([
            MidBlockClass(hidden_dim, num_heads, mlp_ratio)
            for _ in range(u_dit_depth_mid)
        ])

        # ---- Upsample: 4×4 → 8×8 ----
        self.upsample = TokenUpsample(hidden_dim)

        # ---- Skip connection: cat(enc_out, dec_in) → Linear(2D → D) ----
        self.skip = SkipBranch(hidden_dim)

        # ---- Decoder blocks (8×8 with DownSample_Attn) ----
        self.decoder_blocks = nn.ModuleList([
            EncBlockClass(
                hidden_dim, num_heads, num_patches_h, num_patches_w,
                mlp_ratio=mlp_ratio,
                down_factor=u_dit_down_factor,
                use_dwconv=u_dit_use_dwconv,
            )
            for _ in range(u_dit_depth_dec)
        ])

        # Global Residual
        self.use_global_residual = use_global_residual
        if use_global_residual:
            self.global_residual = GlobalResidual(in_channels, in_channels)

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

        identity = x

        if self.use_cnn_stem:
            x = self.cnn_stem(x)

        tokens = self.patch_embed(x)      # (B, N_enc, D)
        tokens = self.pos_embed(tokens)     # Add sinusoidal position

        t_emb = self.time_embed(time)       # (B, D)

        if self.conditioning_mode == 'prc':
            cond = self._prepare_bead_embeddings(embeddings, cond_drop_prob, B, device, cond_mask)

            # ---- Encoder ----
            mod_enc = self.adaln_enc(t_emb)
            for block in self.encoder_blocks:
                tokens = block(tokens, cond, mod_enc)
            enc_out = tokens  # Save for skip connection

            # ---- Downsample: 8×8 → 4×4 ----
            tokens = self.downsample(tokens, self.H_enc, self.W_enc)

            # ---- Bottleneck (no GRPB bias for 4×4) ----
            mod_mid = self.adaln_mid(t_emb)
            for block in self.bottleneck_blocks:
                tokens = block(tokens, cond, mod_mid, bias=None)

            # ---- Upsample: 4×4 → 8×8 ----
            tokens = self.upsample(tokens, self.H_enc, self.W_enc)

            # ---- Skip connection ----
            tokens = self.skip(enc_out, tokens)

            # ---- Decoder ----
            mod_dec = self.adaln_dec(t_emb)
            for block in self.decoder_blocks:
                tokens = block(tokens, cond, mod_dec)

        else:
            # Flatten conditioning
            flatten_emb = self._prepare_flatten_cond(embeddings, cond_drop_prob, B, device, cond_mask)
            t_cond = t_emb + flatten_emb

            # ---- Encoder ----
            mod_enc = self.adaln_enc(t_cond)
            for block in self.encoder_blocks:
                tokens = block(tokens, mod_enc)

            enc_out = tokens

            # ---- Downsample ----
            tokens = self.downsample(tokens, self.H_enc, self.W_enc)

            # ---- Bottleneck ----
            mod_mid = self.adaln_mid(t_cond)
            for block in self.bottleneck_blocks:
                tokens = block(tokens, mod_mid, bias=None)

            # ---- Upsample ----
            tokens = self.upsample(tokens, self.H_enc, self.W_enc)

            # ---- Skip connection ----
            tokens = self.skip(enc_out, tokens)

            # ---- Decoder ----
            mod_dec = self.adaln_dec(t_cond)
            for block in self.decoder_blocks:
                tokens = block(tokens, mod_dec)

        # Final output
        tokens = self.final_norm(tokens)
        output = self.output_proj(tokens)
        output = self._unpatchify(output)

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
