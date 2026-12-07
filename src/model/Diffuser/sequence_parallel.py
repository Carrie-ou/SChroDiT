"""
Sequence Parallelism (Ulysses) for SChroDiT.

Extracted from ParaDySe's AllToAll communication primitives.
Provides SPSelfAttention as a drop-in replacement for SelfAttentionGRPB.

Usage:
    from .sequence_parallel import init_sp, SPSelfAttention

    # After distributed init
    init_sp()

    # Replace SelfAttentionGRPB with SPSelfAttention
    block.self_attn = SPSelfAttention(hidden_dim, num_heads)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist


# ============================================================
# AllToAll 4D communication (from ParaDySe)
# ============================================================

def all_to_all_4d(input_tensor, scatter_idx=2, gather_idx=1, group=None):
    seq_world_size = dist.get_world_size(group)

    if scatter_idx == 2 and gather_idx == 1:
        bs, shard_seqlen, hc, hs = input_tensor.shape
        seqlen = shard_seqlen * seq_world_size
        shard_hc = hc // seq_world_size

        input_t = (
            input_tensor.reshape(bs, shard_seqlen, seq_world_size, shard_hc, hs)
            .transpose(0, 2)
            .contiguous()
        )

        output = torch.empty_like(input_t)
        if seq_world_size > 1:
            dist.all_to_all_single(output, input_t, group=group)
        else:
            output = input_t

        output = output.reshape(seqlen, bs, shard_hc, hs)
        output = output.transpose(0, 1).contiguous().reshape(bs, seqlen, shard_hc, hs)
        return output

    elif scatter_idx == 1 and gather_idx == 2:
        bs, seqlen, shard_hc, hs = input_tensor.shape
        hc = shard_hc * seq_world_size
        shard_seqlen = seqlen // seq_world_size

        input_t = (
            input_tensor.reshape(bs, seq_world_size, shard_seqlen, shard_hc, hs)
            .transpose(0, 3)
            .transpose(0, 1)
            .contiguous()
            .reshape(seq_world_size, shard_hc, shard_seqlen, bs, hs)
        )

        output = torch.empty_like(input_t)
        if seq_world_size > 1:
            dist.all_to_all_single(output, input_t, group=group)
        else:
            output = input_t

        output = output.reshape(hc, shard_seqlen, bs, hs)
        output = output.transpose(0, 2).contiguous().reshape(bs, shard_seqlen, hc, hs)
        return output
    else:
        raise RuntimeError("scatter_idx must be 1 or 2 and gather_idx must be 1 or 2")


class SeqAllToAll4D(torch.autograd.Function):
    @staticmethod
    def forward(ctx, group, input_tensor, scatter_idx, gather_idx, use_sync=False):
        ctx.group = group
        ctx.scatter_idx = scatter_idx
        ctx.gather_idx = gather_idx
        ctx.use_sync = use_sync
        return all_to_all_4d(input_tensor, scatter_idx, gather_idx, group=group)

    @staticmethod
    def backward(ctx, *grad_output):
        return (
            None,
            SeqAllToAll4D.apply(
                ctx.group, *grad_output, ctx.gather_idx, ctx.scatter_idx, ctx.use_sync
            ),
            None, None, None,
        )


# ============================================================
# SP Communicator (singleton)
# ============================================================

_sp_group = None
_sp_rank = 0
_sp_world_size = 1


def init_sp(group=None):
    global _sp_group, _sp_rank, _sp_world_size
    _sp_group = group
    _sp_world_size = dist.get_world_size(group)
    _sp_rank = dist.get_rank(group)


def get_sp_rank():
    return _sp_rank


def get_sp_world_size():
    return _sp_world_size


def get_sp_group():
    return _sp_group


# ============================================================
# Token scatter / gather (outside transformer blocks, autograd-aware)
# ============================================================

class _ScatterTokens(torch.autograd.Function):
    @staticmethod
    def forward(ctx, tokens, dim, rank, world_size, group):
        ctx.dim = dim
        ctx.rank = rank
        ctx.world_size = world_size
        ctx.group = group
        if world_size == 1:
            return tokens
        return tokens.chunk(world_size, dim=dim)[rank]

    @staticmethod
    def backward(ctx, grad_output):
        if ctx.world_size == 1:
            return grad_output, None, None, None, None
        gathered = [torch.empty_like(grad_output) for _ in range(ctx.world_size)]
        dist.all_gather(gathered, grad_output.contiguous(), group=ctx.group)
        return torch.cat(gathered, dim=ctx.dim), None, None, None, None


class _GatherTokens(torch.autograd.Function):
    @staticmethod
    def forward(ctx, tokens, dim, rank, world_size, group):
        ctx.dim = dim
        ctx.rank = rank
        ctx.world_size = world_size
        ctx.group = group
        if world_size == 1:
            return tokens
        gathered = [torch.empty_like(tokens) for _ in range(world_size)]
        dist.all_gather(gathered, tokens.contiguous(), group=group)
        return torch.cat(gathered, dim=dim)

    @staticmethod
    def backward(ctx, grad_output):
        if ctx.world_size == 1:
            return grad_output, None, None, None, None
        return grad_output.chunk(ctx.world_size, dim=ctx.dim)[ctx.rank], None, None, None, None


def scatter_tokens(tokens, dim=1):
    return _ScatterTokens.apply(tokens, dim, _sp_rank, _sp_world_size, _sp_group)


def gather_tokens(tokens, dim=1):
    return _GatherTokens.apply(tokens, dim, _sp_rank, _sp_world_size, _sp_group)


# ============================================================
# SP Self-Attention (replaces SelfAttentionGRPB)
# ============================================================

class SPSelfAttention(nn.Module):
    def __init__(self, hidden_dim, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.qkv = nn.Linear(hidden_dim, 3 * hidden_dim)
        self.proj = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, x, grpb_bias=None):
        B, N_local, D = x.shape

        qkv = self.qkv(x).reshape(B, N_local, 3, self.num_heads, self.head_dim)
        # (B, N_local, 3, heads, head_dim) -> (B, N_local, heads, 3*head_dim)
        qkv = qkv.permute(0, 1, 3, 2, 4).reshape(B, N_local, self.num_heads, 3 * self.head_dim)

        # AllToAll: scatter seq (dim 2), gather heads (dim 1)
        # (B, N_local, heads, 3*head_dim) -> (B, N_full, heads/P, 3*head_dim)
        qkv = SeqAllToAll4D.apply(get_sp_group(), qkv, 2, 1)

        # Split QKV
        q, k, v = qkv.chunk(3, dim=-1)
        # Each: (B, N_full, heads/P, head_dim)

        local_heads = self.num_heads // _sp_world_size

        if grpb_bias is not None and local_heads > 0:
            # Slice GRPB for local head range: (heads/P, N_full, N_full)
            head_start = _sp_rank * local_heads
            head_end = head_start + local_heads
            local_bias = grpb_bias[head_start:head_end]  # (heads/P, N, N)

            # Transpose to (B, heads/P, N, head_dim) for sdp
            q = q.transpose(1, 2)
            k = k.transpose(1, 2)
            v = v.transpose(1, 2)

            # local_bias: (heads/P, N, N) -> (1, heads/P, N, N) -> broadcast to B
            attn_mask = local_bias.unsqueeze(0) * self.scale
            attn_mask = attn_mask.expand(B, -1, -1, -1)

            out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
            out = out.transpose(1, 2)  # (B, N_full, heads/P, head_dim)
        else:
            # No bias: use flash attention path
            q = q.transpose(1, 2)
            k = k.transpose(1, 2)
            v = v.transpose(1, 2)
            out = F.scaled_dot_product_attention(q, k, v)
            out = out.transpose(1, 2)

        # AllToAll: gather seq (dim 1), scatter heads (dim 2)
        # (B, N_full, heads/P, head_dim) -> (B, N_local, heads, head_dim)
        out = SeqAllToAll4D.apply(get_sp_group(), out, 1, 2)

        out = out.reshape(B, N_local, D)
        return self.proj(out)
