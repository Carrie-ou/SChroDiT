"""
DiTMETP: sequence-parallel DiT variant with METP self-attention.

ISOLATION NOTE (project constraint, 2026-08-18): the scalability/METP
experiments must NOT modify the main experiment code. ``DiT.py`` is shared
with the active DECA session (decoupled cross-attention), so this variant
lives in its own file as a subclass -- zero edits to ``DiT.py``,
``Trainer.py``, or ``train_0531.py``. Benchmark/eval harnesses construct
``DiTMETP`` directly.

What it changes relative to DiT:
  1. every block's self_attn -> METPSelfAttention (fused weight+bias,
     ring KV, blocked-GRPB; see metp.py). GRPB module / qkv+proj biases /
     every other component are retained verbatim.
  2. forward(): after patch_embed+pos_embed, slice the contiguous token
     block owned by this METP rank ([g*s/p, (g+1)*s/p) of the row-major
     token grid); after the blocks, a SUMMED autograd all_gather
     reassembles the full token sequence so the diffuser still sees a
     normal "full image in, full image out" model (GaussianDiffusion
     unchanged). Paired with DDP's gradient averaging, replicated
     parameters receive the exact full-batch gradient.
  3. position bias is consumed lazily per ring block (bias=None through
     the block stack; METPSelfAttention holds a reference to the shared
     GRPB module).

Single-rank (group size 1 / dist not initialized): degenerates to a path
bit-exact vs SelfAttentionGRPB (verified in scripts/testing/test_metp.py).

"""

import torch
import torch.distributed as dist

from .DiT import DiT
from .metp import (METPSelfAttention, fuse_self_attn, metp_gather_tokens)

__all__ = ['DiTMETP', 'convert_baseline_state_dict']


class DiTMETP(DiT):
    """METP sequence-parallel DiT. Accepts all DiT.__init__ kwargs except the
    incompatible flags (asserted off): use_sp / use_skip /
    use_global_residual / use_hybrid_decoder / use_local_attention /
    num_local_heads (DECA). ``metp_group`` selects the METP process group
    (default: WORLD group at runtime; pass an explicit subgroup for
    METP x DP composition)."""

    def __init__(self, *args, metp_group=None, **kwargs):
        assert kwargs.get('conditioning_mode', 'prc') == 'prc', \
            "DiTMETP supports conditioning_mode='prc'"
        assert kwargs.get('position_bias', 'grpb') in ('grpb', 'none'), \
            "DiTMETP supports 'grpb' (blocked consumption) or 'none'"
        for flag in ('use_sp', 'use_skip', 'use_global_residual',
                     'use_hybrid_decoder', 'use_local_attention'):
            assert not kwargs.get(flag, False), f"DiTMETP is incompatible with {flag}"
        assert not kwargs.get('num_local_heads', None), \
            "DiTMETP and DECA (num_local_heads) are mutually exclusive " \
            "(attribution hygiene; technically composable)"

        super().__init__(*args, **kwargs)

        self.use_metp = True
        self.config['use_metp'] = True

        num_heads = self.config['num_heads']
        num_patches_hw = self.image_size // self.patch_size
        grpb_ref = self.pos_bias if self.position_bias_type == 'grpb' else None
        for block in self.blocks:
            metp_attn = METPSelfAttention(
                self.hidden_dim, num_heads, num_patches_hw, num_patches_hw,
                grpb=grpb_ref)
            metp_attn.load_from_self_attention(block.self_attn)
            block.self_attn = metp_attn

        self._metp_group = metp_group

    # ------------------------------------------------------------------
    # Process-group plumbing
    # ------------------------------------------------------------------

    def setup_metp(self, group=None):
        """Set (or replace) the METP process group on every block."""
        if group is not None:
            self._metp_group = group
        for block in self.blocks:
            block.self_attn.group = self._metp_group

    def _metp_pg(self):
        """Returns (p, group_rank, group) and lazily propagates the effective
        group to every block's METPSelfAttention (they are built with
        group=None; unresolved group + initialized dist would otherwise take
        the single-rank path on a sharded input)."""
        if dist.is_available() and dist.is_initialized():
            group = self._metp_group if self._metp_group is not None else dist.group.WORLD
            for blk in self.blocks:
                if blk.self_attn.group is not group:
                    blk.self_attn.group = group
            return dist.get_world_size(group), dist.get_rank(group), group
        return 1, 0, None

    # ------------------------------------------------------------------
    # Forward (prc path with METP token sharding; mirrors DiT.forward for
    # the allowed flag combination)
    # ------------------------------------------------------------------

    def forward(self, x, embeddings, time, cond_drop_prob=None, cond_mask=None):
        B, device = x.shape[0], x.device
        cond_drop_prob = self.cond_drop_prob if cond_drop_prob is None else cond_drop_prob

        # RNG-sensitivity note for trainers: t (sampled by the diffuser) and
        # any cond_drop mask must be IDENTICAL across METP ranks -- sync RNG
        # state per step in the training harness (Phase 3 wiring).

        p, _g, group = self._metp_pg()
        num_heads = self.config['num_heads']
        assert num_heads % p == 0, \
            f"METP needs p | num_heads; got p={p}, H={num_heads}"
        assert self.num_patches % p == 0, \
            f"METP needs p | num_patches; got p={p}, num_patches={self.num_patches}"

        if self.use_cnn_stem:
            x = self.cnn_stem(x)          # full image, identical on all ranks
        tokens = self.patch_embed(x)      # full tokens (cheap conv)
        tokens = self.pos_embed(tokens)

        s_loc = self.num_patches // p
        if p > 1:
            tokens = tokens[:, _g * s_loc:(_g + 1) * s_loc].contiguous()

        cond = self._prepare_bead_embeddings(
            embeddings, cond_drop_prob, B, device, cond_mask)
        mod_params = self.adaln(self.time_embed(time))

        # bias=None: METPSelfAttention consumes GRPB lazily per ring block
        for block in self.blocks:
            tokens = block(tokens, cond, mod_params, bias=None)

        if p > 1:
            tokens = metp_gather_tokens(tokens, dim=1, group=group)

        tokens = self.final_norm(tokens)
        output = self.output_proj(tokens)
        return self._unpatchify(output)


def convert_baseline_state_dict(state_dict, num_heads):
    """Convert a baseline DiT state_dict (possibly with a 'model.' prefix on
    every key) into DiTMETP layout: fuse each block's self_attn qkv/proj
    nn.Linear weights into the fused [4h, h]+[4h] parameters. Other keys pass
    through untouched. Used for warm-starting DiTMETP from dit_base."""
    out = {}
    fused_prefixes = set()
    for k, v in state_dict.items():
        if '.self_attn.qkv.weight' in k:
            prefix = k[:k.rindex('self_attn.')]
            if prefix in fused_prefixes:
                continue
            W, b = fuse_self_attn(
                state_dict[prefix + 'self_attn.qkv.weight'],
                state_dict[prefix + 'self_attn.qkv.bias'],
                state_dict[prefix + 'self_attn.proj.weight'],
                state_dict[prefix + 'self_attn.proj.bias'],
                num_heads)
            out[prefix + 'self_attn.weight'] = W
            out[prefix + 'self_attn.bias'] = b
            fused_prefixes.add(prefix)
        elif ('.self_attn.qkv.bias' in k or '.self_attn.proj.weight' in k
                or '.self_attn.proj.bias' in k):
            continue
        else:
            out[k] = v
    return out
