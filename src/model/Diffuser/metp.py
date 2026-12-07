"""
METP (Memory-Efficient Tensor Parallelism) self-attention for SChroDiT.

Ported from ParaDySe (arXiv:2511.13198), with four SChroDiT-specific extensions:

1. Process-group parameterization: every collective takes an explicit
   ``group`` so METP composes with data parallelism (METP x DP).
2. Bias-preserving fused projection: the qkv/out ``nn.Linear`` biases of
   ``SelfAttentionGRPB`` are fused into one parameter pair
   (weight [4h, h] + bias [4h]) -- every component is retained
   (design doc D3; checkpoint defuses back to standard keys).
3. Blocked-GRPB consumption: the ``GenomicRelativePositionBias`` module is
   kept as-is (same embeddings, same bucketization); its values are
   materialized lazily per ring step as (H/p, s/p, s/p) blocks ->
   O(s^2/p^3) memory, matching the paper's attention-memory claim. The
   biased inner attention uses a manual online-softmax path (flash kernels
   cannot take arbitrary additive bias). GRPB embedding weights are passed
   as explicit autograd inputs so their gradients flow.
4. Replicated-weight mode (Braion-style): every rank holds the full fused
   weight; backward assembles the complete LOCAL gradient and the outer
   DDP all-reduce sums the cross-rank terms. DDP-compatible: no parameter
   exclusion needed (simplifies design decision D6). The paradyse-style
   sharded-weight mode is future work.

Weight-layout convention (the D4 landmine): ``SelfAttentionGRPB``'s qkv
output is [3, H, hd] (all q rows, then k, then v); METP requires per-head
interleaved [H, 3, hd]. ``fuse_self_attn`` permutes rows accordingly. A
wrong permutation silently computes wrong head pairings -- test_metp.py
asserts fp32 bit-exact equivalence against ``SelfAttentionGRPB``.

Sequence sharding convention: rank g of the METP group owns the contiguous
token block [g*s/p, (g+1)*s/p) of the row-major (npH x npW) token grid.
The DiT integration (Phase 2) must slice tokens accordingly.

"""

import math
import operator
from functools import reduce
from typing import Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.amp import custom_bwd, custom_fwd

# ---------------------------------------------------------------------------
# Optional flash_attn (fast path for the bias-free inner attention)
# ---------------------------------------------------------------------------

try:
    from flash_attn.flash_attn_interface import (
        _flash_attn_forward,
        _flash_attn_backward,
    )
    _FLASH_ATTN_AVAILABLE = True
except Exception:
    _FLASH_ATTN_AVAILABLE = False

# Flash fast path (bias-free inner blocks, fp16/bf16 CUDA). The private-API
# call convention was REVALIDATED on H100 / flash_attn 2.8.3 under a
# scale-normalized error metric (2026-08-18): correct. An earlier
# "silently wrong (0.81 rel err)" verdict was a test artifact -- elementwise
# relative error on bf16 near-zero outputs is meaningless; see test_f's
# corrected metric. Set SCHRODIT_METP_FLASH=0 to force the manual path.
import os
_FLASH_ENABLED = (_FLASH_ATTN_AVAILABLE
                  and os.environ.get('SCHRODIT_METP_FLASH', '1') != '0')


# ---------------------------------------------------------------------------
# Global memory buffer (reused comm scratch; caller ensures no same-name
# concurrent use). Ported from Braion with a device argument so CPU+gloo
# tests work.
# ---------------------------------------------------------------------------

class GlobalMemoryBuffer:
    def __init__(self):
        self.buffer = {}

    def get_tensor(self, tensor_shape, dtype, name, device):
        required_len = reduce(operator.mul, tensor_shape, 1)
        key = (name, dtype, str(device))
        if key not in self.buffer or self.buffer[key].numel() < required_len:
            self.buffer[key] = torch.empty(
                required_len, dtype=dtype, device=device, requires_grad=False
            )
        return self.buffer[key][0:required_len].view(*tensor_shape)


_GLOBAL_MEMORY_BUFFER = None


def get_global_memory_buffer() -> GlobalMemoryBuffer:
    global _GLOBAL_MEMORY_BUFFER
    if _GLOBAL_MEMORY_BUFFER is None:
        _GLOBAL_MEMORY_BUFFER = GlobalMemoryBuffer()
    return _GLOBAL_MEMORY_BUFFER


# ---------------------------------------------------------------------------
# Async ring exchange (send to group-next, recv from group-prev)
# ---------------------------------------------------------------------------

def async_ring_forward(tensor_send_next: Tensor, tensor_recv_prev: Tensor, group=None):
    """Ring P2P within ``group``: send local buffer to the next group rank,
    receive the previous group rank's buffer. Group ranks are mapped to
    global ranks for the P2P calls. Deadlock avoidance: even GROUP ranks
    post recv before send (batch order swapped)."""
    import torch.distributed as dist

    if group is not None:
        group_ranks = dist.get_process_group_ranks(group)
        g = dist.get_rank(group)
        p = len(group_ranks)
        next_rank = group_ranks[(g + 1) % p]
        prev_rank = group_ranks[(g - 1) % p]
        parity = g % 2
    else:
        g = dist.get_rank()
        p = dist.get_world_size()
        next_rank = (g + 1) % p
        prev_rank = (g - 1) % p
        parity = g % 2

    ops = [
        torch.distributed.P2POp(torch.distributed.isend, tensor_send_next, next_rank),
        torch.distributed.P2POp(torch.distributed.irecv, tensor_recv_prev, prev_rank),
    ]
    if parity == 0:
        ops = ops[::-1]
    return torch.distributed.batch_isend_irecv(ops)


# ---------------------------------------------------------------------------
# Inner block attention: flash fast path (no bias) / manual path (any
# dtype/device, optional additive bias of shape (H_blk, Sq, Sk))
# ---------------------------------------------------------------------------

def _manual_attn_forward(q: Tensor, kv: Tensor, scale: float, bias: Optional[Tensor] = None):
    """q: (B, Sq, H, D); kv: (2, B, Sk, H, D); bias: (H, Sq, Sk) or None.
    Returns (out (B, Sq, H, D), lse (B, H, Sq))."""
    qt = q.transpose(1, 2)
    kt = kv[0].transpose(1, 2)
    vt = kv[1].transpose(1, 2)
    scores = qt @ kt.transpose(-1, -2) * scale
    if bias is not None:
        scores = scores + bias.unsqueeze(0)
    lse = torch.logsumexp(scores, dim=-1)
    p = torch.exp(scores - lse.unsqueeze(-1))
    out = (p @ vt).transpose(1, 2)
    return out, lse


def _manual_attn_backward(dout: Tensor, q: Tensor, kv: Tensor, scale: float,
                          bias: Optional[Tensor] = None):
    """Recompute-inside-autograd backward. ``bias`` may carry a graph (e.g.
    to GRPB embedding leaves) so its gradients accumulate on those leaves."""
    with torch.enable_grad():
        q_ = q.detach().requires_grad_(True)
        k_ = kv[0].detach().requires_grad_(True)
        v_ = kv[1].detach().requires_grad_(True)
        out, _ = _manual_attn_forward(q_, torch.stack([k_, v_], dim=0), scale, bias)
        out.backward(dout)
    return q_.grad, torch.stack([k_.grad, v_.grad], dim=0)


class FlashAttnKVPackedFunc:
    """flash_attn fast path for fp16/bf16 CUDA inputs without bias, with a
    manual fallback that also supports additive bias and CPU/fp32."""

    @staticmethod
    def forward(q, kv, bias=None, dropout_p=0.0, softmax_scale=None):
        if softmax_scale is None:
            softmax_scale = q.shape[-1] ** (-0.5)
        if (bias is None and _FLASH_ENABLED and q.is_cuda
                and q.dtype in (torch.float16, torch.bfloat16)):
            out, softmax_lse, _, rng_state = _flash_attn_forward(
                q, kv[0], kv[1],
                dropout_p, softmax_scale,
                causal=False,
                window_size_left=-1,
                window_size_right=-1,
                softcap=0,
                alibi_slopes=None,
                return_softmax=False,
            )
            return out, softmax_lse, rng_state
        else:
            out, lse = _manual_attn_forward(q, kv, softmax_scale, bias)
            return out, lse, None

    @staticmethod
    def backward(dout, q, kv, out, softmax_lse, rng_state, bias=None):
        if (bias is None and _FLASH_ENABLED and q.is_cuda
                and q.dtype in (torch.float16, torch.bfloat16)):
            dq = torch.empty_like(q)
            dkv = torch.empty(kv.shape, dtype=kv.dtype, device=kv.device)
            _flash_attn_backward(
                dout, q, kv[0], kv[1], out, softmax_lse,
                dq, dkv[0], dkv[1],
                dropout_p=0,
                softmax_scale=q.shape[-1] ** (-0.5),
                causal=False,
                window_size_right=-1,
                window_size_left=-1,
                softcap=0,
                alibi_slopes=None,
                deterministic=False,
                rng_state=rng_state,
            )
            dq = dq[..., :dout.shape[-1]]
            dkv = dkv[..., :dout.shape[-1]]
            return dq, dkv
        else:
            return _manual_attn_backward(dout, q, kv, q.shape[-1] ** (-0.5), bias)


# ---------------------------------------------------------------------------
# Blocked-GRPB: lazily materialize (H_blk, s/p, s/p) bias blocks from the
# GenomicRelativePositionBias module. Reuses the module's learned embeddings
# and bucketizer verbatim (component preservation); only the consumption
# granularity changes (design doc section 1.2).
# ---------------------------------------------------------------------------

def compute_grpb_block(emb_row_w: Tensor, emb_col_w: Tensor, grpb,
                       npH: int, npW: int, head_lo: int, head_hi: int,
                       q_idx: Tensor, kv_idx: Tensor) -> Tensor:
    """emb_row_w/emb_col_w: (buckets, H) embedding weight tensors (may be
    autograd leaves so gradients flow). grpb: the GenomicRelativePositionBias
    module (used only for its bucketizer). q_idx/kv_idx: 1-D LongTensors of
    token indices into the row-major npH x npW grid. Returns
    (head_hi-head_lo, len(q_idx), len(kv_idx)) additive bias."""
    rq, cq = torch.div(q_idx, npW, rounding_mode='floor'), q_idx % npW
    rk, ck = torch.div(kv_idx, npW, rounding_mode='floor'), kv_idx % npW
    d_r = (rq.unsqueeze(1) - rk.unsqueeze(0)).to(emb_row_w.device)
    d_c = (cq.unsqueeze(1) - ck.unsqueeze(0)).to(emb_row_w.device)
    bucket_r = grpb._to_bucket(d_r.reshape(-1)).reshape(d_r.shape)
    bucket_c = grpb._to_bucket(d_c.reshape(-1)).reshape(d_c.shape)
    row_bias = F.embedding(bucket_r, emb_row_w)   # (Sq, Sk, H)
    col_bias = F.embedding(bucket_c, emb_col_w)
    return (row_bias + col_bias).permute(2, 0, 1)[head_lo:head_hi]


def _make_bias_fn(grpb, emb_row_w, emb_col_w, npH, npW, head_lo, head_hi,
                  my_g, p, s_loc, device):
    """Returns fn(j, emb_r=None, emb_c=None) -> bias block for ring step j.
    At ring step j the KV buffer originated from group rank (my_g - j) % p.
    ``emb_r``/``emb_c`` overrides allow attaching autograd leaves in backward."""
    q_idx = torch.arange(my_g * s_loc, (my_g + 1) * s_loc, device=device)
    kv_indices = [torch.arange(((my_g - j) % p) * s_loc,
                               ((my_g - j) % p + 1) * s_loc, device=device)
                  for j in range(p)]

    def fn(j, emb_r=None, emb_c=None):
        return compute_grpb_block(
            emb_row_w if emb_r is None else emb_r,
            emb_col_w if emb_c is None else emb_c,
            grpb, npH, npW, head_lo, head_hi, q_idx, kv_indices[j]
        )

    return fn


# ---------------------------------------------------------------------------
# Ring attention forward / backward
# ---------------------------------------------------------------------------

def ring_attention_forward(sub_q, sub_kv, batch_size, num_attention_heads,
                           sub_seq_length, attention_head_size,
                           bias_fn=None, group=None, async_op=True,
                           skip_comm=False, no_comm=False):
    """sub_q: (B, s/p, H/p, hd); sub_kv: (2, B, s/p, H/p, hd).
    bias_fn: optional fn(j) -> (H/p, s/p, s/p) additive bias block for ring
    step j. Returns (output (B, s/p, H/p, hd), L (B, H/p, s/p), rng_list)."""
    import torch.distributed as dist

    scale = attention_head_size ** (-0.5)
    kwargs = {"dtype": sub_q.dtype, "device": sub_q.device}
    softmax_row_sum = torch.zeros(
        batch_size, num_attention_heads, sub_seq_length, **kwargs).float()
    output = torch.zeros(
        batch_size, sub_seq_length, num_attention_heads, attention_head_size,
        **kwargs).float()

    initialized = dist.is_available() and dist.is_initialized()
    local_world_size = dist.get_world_size(group) if (initialized and not no_comm) else 1
    if no_comm:
        skip_comm = True

    buf = get_global_memory_buffer()
    sub_kv_list = [
        buf.get_tensor(sub_kv.shape, sub_kv.dtype, f"ring_attention_{i}", sub_kv.device)
        for i in range(2)
    ]
    sub_kv_list[0].copy_(sub_kv)
    op = [None, None]
    cur = 0
    rng_state_list = []

    for i in range(local_world_size):
        if op[cur] is not None:
            for req in op[cur]:
                req.wait()
        if i < local_world_size - 1:
            op[1 - cur] = (
                async_ring_forward(sub_kv_list[cur], sub_kv_list[1 - cur], group)
                if not skip_comm else None
            )
            if op[1 - cur] is not None and not async_op:
                for req in op[1 - cur]:
                    req.wait()

        bias_blk = bias_fn(i) if bias_fn is not None else None
        out, lse, rng_state = FlashAttnKVPackedFunc.forward(
            sub_q, sub_kv_list[cur], bias=bias_blk, softmax_scale=scale)
        rng_state_list.append(rng_state)
        softmax_row_sum += torch.exp(lse.float())
        output += out.float() * torch.exp(
            lse.float().unsqueeze(-1).transpose(1, 2))

        cur = 1 - cur

    L = torch.log(softmax_row_sum)
    output = output / softmax_row_sum.unsqueeze(-1).transpose(1, 2)
    if output.dtype != sub_q.dtype:
        output = output.to(sub_q.dtype)
    return output, L, rng_state_list


def ring_attention_backward(grad_output, sub_q, sub_kv, L, output,
                            rng_state_list, bias_fn=None,
                            emb_r_leaf=None, emb_c_leaf=None,
                            group=None, async_op=True, skip_comm=False,
                            no_comm=False):
    """Ring backward. Two paths:

    flash path (no bias, CUDA fp16/bf16): Braion/paradyse rotation protocol;
    _flash_attn_backward uses (output, L) so it correctly back-propagates the
    accumulated online softmax.

    manual path (bias / CPU / fp32): the per-block ``out.backward(dout)``
    fallback in the Braion port is NOT a correct gradient of the accumulated
    ring softmax (it misses the denominator coupling). Instead we collect all
    p KV blocks, recompute the full accumulation inside autograd (bias built
    from the GRPB embedding leaves so their grads flow), take one backward,
    then deliver each block's dkv to its owner with point-to-point sends.
    """
    import torch.distributed as dist

    initialized = dist.is_available() and dist.is_initialized()
    p = dist.get_world_size(group) if (initialized and not no_comm) else 1
    my_g = dist.get_rank(group) if (initialized and not no_comm) else 0
    if no_comm:
        skip_comm = True
    scale = sub_q.shape[-1] ** (-0.5)

    use_flash = (bias_fn is None and _FLASH_ATTN_AVAILABLE and sub_q.is_cuda
                 and sub_q.dtype in (torch.float16, torch.bfloat16))

    if use_flash:
        buf = get_global_memory_buffer()
        sub_kv_dkv = torch.zeros((2, *sub_kv.shape), dtype=sub_q.dtype,
                                 device=sub_q.device)
        sub_kv_dkv[0] = sub_kv
        sub_dq = torch.zeros_like(sub_q)
        sub_kv_dkv_list = [sub_kv_dkv, torch.zeros_like(sub_kv_dkv)]
        op = [None, None]
        cur = 0

        for i in range(p):
            if i == 0:
                op[1 - cur] = (async_ring_forward(sub_kv_dkv_list[cur][0],
                                                  sub_kv_dkv_list[1 - cur][0], group)
                               if not skip_comm else None)
            elif i == p - 1:
                op[1 - cur] = (async_ring_forward(sub_kv_dkv_list[cur][1],
                                                  sub_kv_dkv_list[1 - cur][1], group)
                               if not skip_comm else None)
            else:
                op[1 - cur] = (async_ring_forward(sub_kv_dkv_list[cur],
                                                  sub_kv_dkv_list[1 - cur], group)
                               if not skip_comm else None)
            if op[1 - cur] is not None and not async_op:
                for req in op[1 - cur]:
                    req.wait()

            dq_, dkv_ = FlashAttnKVPackedFunc.backward(
                grad_output, sub_q, sub_kv_dkv_list[cur][0], output, L,
                rng_state_list[i])
            sub_dq += dq_

            if op[1 - cur] is not None:
                for req in op[1 - cur]:
                    req.wait()
            sub_kv_dkv_list[1 - cur][1] += dkv_

            cur = 1 - cur

        ops = (async_ring_forward(sub_kv_dkv_list[cur][1],
                                  sub_kv_dkv_list[1 - cur][1], group)
               if not skip_comm else None)
        if ops:
            for req in ops:
                req.wait()
        return sub_dq, sub_kv_dkv_list[1 - cur][1]

    # ---- manual path: collect blocks, one full-recompute autograd pass ----
    blocks = [sub_kv]
    if p > 1:
        scratch = torch.empty_like(sub_kv)
        carry = sub_kv
        for _ in range(p - 1):
            ops = (async_ring_forward(carry, scratch, group)
                   if not skip_comm else None)
            if ops:
                for req in ops:
                    req.wait()
            blocks.append(scratch.clone())
            carry = blocks[-1]

    with torch.enable_grad():
        q_ = sub_q.detach().requires_grad_(True)
        kv_leaves = [b.detach().requires_grad_(True) for b in blocks]
        out_acc, row_sum = None, None
        for j in range(p):
            bias_blk = (bias_fn(j, emb_r_leaf, emb_c_leaf)
                        if bias_fn is not None else None)
            qt = q_.transpose(1, 2)
            kt = kv_leaves[j][0].transpose(1, 2)
            vt = kv_leaves[j][1].transpose(1, 2)
            scores = qt @ kt.transpose(-1, -2) * scale
            if bias_blk is not None:
                scores = scores + bias_blk.unsqueeze(0)
            lse = torch.logsumexp(scores.float(), dim=-1)          # (B,Hp,s)
            w = torch.exp(lse)
            p_j = torch.exp(scores.float() - lse.unsqueeze(-1))
            out_j = (p_j @ vt.float()).transpose(1, 2)            # (B,s,Hp,hd)
            term = out_j * w.unsqueeze(-1).transpose(1, 2)
            out_acc = term if out_acc is None else out_acc + term
            row_sum = w if row_sum is None else row_sum + w
        out_final = out_acc / row_sum.unsqueeze(-1).transpose(1, 2)
        out_final.backward(grad_output.float())

    sub_dq = q_.grad
    own_dkv = kv_leaves[0].grad

    if p > 1:
        # blocks[j] originated from group rank (my_g - j) % p; deliver dkv.
        if group is not None:
            group_ranks = dist.get_process_group_ranks(group)
        else:
            group_ranks = list(range(p))
        ops = []
        recv_bufs = []
        for j in range(1, p):
            owner = group_ranks[(my_g - j) % p]
            ops.append(torch.distributed.P2POp(
                torch.distributed.isend, kv_leaves[j].grad.contiguous(), owner))
        for r in range(p):
            if r == my_g:
                continue
            # rank r holds exactly one block owned by us: its index j' = (r - my_g) % p
            buf_ = torch.empty_like(sub_kv)
            recv_bufs.append(buf_)
            ops.append(torch.distributed.P2POp(
                torch.distributed.irecv, buf_, group_ranks[r]))
        reqs = torch.distributed.batch_isend_irecv(ops)
        for req in reqs:
            req.wait()
        own_dkv = own_dkv + torch.stack(recv_bufs, dim=0).sum(dim=0)

    return sub_dq, own_dkv


# ---------------------------------------------------------------------------
# METP attention core autograd function
# ---------------------------------------------------------------------------

class METPFunction(torch.autograd.Function):
    """Outer loop over weight shards (head groups), inner loop ring attention.
    Replicated-weight mode: every rank holds the full fused weight; backward
    returns the complete LOCAL gradient; DDP's all-reduce sums cross-rank
    terms (so a DDP wrapper is REQUIRED for multi-rank correctness)."""

    @staticmethod
    @custom_fwd(device_type="cuda")
    def forward(ctx, hidden_states, fused_w, fused_b,
                emb_row_w, emb_col_w,
                batch_size, hidden_size, seq_length, num_attention_heads,
                npH, npW, grpb_ref, group, async_op):
        import torch.distributed as dist

        ctx.batch_size = batch_size
        ctx.hidden_size = hidden_size
        ctx.seq_length = seq_length
        ctx.num_attention_heads = num_attention_heads
        ctx.npH = npH
        ctx.npW = npW
        ctx.grpb_ref = grpb_ref
        ctx.group = group
        ctx.async_op = async_op
        ctx.use_grpb = npH > 0

        initialized = dist.is_available() and dist.is_initialized()
        p = dist.get_world_size(group) if (initialized and group is not None) else 1
        my_g = dist.get_rank(group) if (initialized and group is not None) else 0
        ctx.p = p
        ctx.my_g = my_g

        H = num_attention_heads
        hd = hidden_size // H
        sh = hidden_size // p          # hidden per shard (head-major slice)
        sub_head_num = H // p

        output = torch.zeros(batch_size, seq_length, hidden_size,
                             dtype=hidden_states.dtype, device=hidden_states.device)

        cur_w3 = 3 * sh                # qkv bias entries per shard
        w1_numel = 3 * sh * hidden_size
        out_off = 3 * hidden_size      # bias offset (1-D [4h] fused bias)

        flat_w = fused_w.reshape(-1)   # qkv shards are contiguous in flat order
        # Out projection: the fused [4h, h] stores proj in F.Linear layout
        # (rows = output dims). The METP loop needs the COLUMN block for head
        # group i (its attention features -> all h outputs), i.e.
        # proj_weight[:, i*sh:(i+1)*sh] -- NOT a contiguous row slice.
        proj_cols = fused_w[3 * hidden_size:].view(hidden_size, p, sh)

        L_list, attn_output_list, rng_list_list = [], [], []

        for i in range(p):
            sub_qkv_proj = flat_w[i * w1_numel:(i + 1) * w1_numel].view(3 * sh, hidden_size)
            sub_out_proj = proj_cols[:, i, :]              # (h, sh)
            sub_qkv_b = fused_b[i * cur_w3:(i + 1) * cur_w3]

            sub_qkv = torch.matmul(hidden_states, sub_qkv_proj.t()) + sub_qkv_b
            sub_qkv = sub_qkv.view(batch_size, seq_length, sub_head_num, 3, hd)
            sub_q, sub_k, sub_v = sub_qkv.unbind(dim=-2)
            sub_kv = torch.stack([sub_k, sub_v], dim=0)

            bias_fn = None
            if ctx.use_grpb:
                bias_fn = _make_bias_fn(grpb_ref, emb_row_w, emb_col_w,
                                        npH, npW, i * sub_head_num,
                                        (i + 1) * sub_head_num,
                                        my_g, p, seq_length,
                                        hidden_states.device)

            sub_attn, L, rng_state_list = ring_attention_forward(
                sub_q, sub_kv, batch_size, sub_head_num, seq_length, hd,
                bias_fn=bias_fn, group=group, async_op=async_op,
                no_comm=(p == 1))
            rng_list_list.append(rng_state_list)

            out_proj_input = sub_attn.reshape(batch_size, seq_length, -1)
            output = output + torch.matmul(out_proj_input, sub_out_proj.t())
            L_list.append(L)
            attn_output_list.append(sub_attn)

        output = output + fused_b[out_off:]          # proj bias, once

        ctx.save_for_backward(hidden_states, fused_w, fused_b,
                              emb_row_w, emb_col_w)
        ctx.L_list = L_list
        ctx.attn_output_list = attn_output_list
        ctx.rng_list_list = rng_list_list
        return output

    @staticmethod
    @custom_bwd(device_type="cuda")
    def backward(ctx, grad_output):
        import torch.distributed as dist

        (hidden_states, fused_w, fused_b,
         emb_row_w, emb_col_w) = ctx.saved_tensors
        batch_size = ctx.batch_size
        hidden_size = ctx.hidden_size
        seq_length = ctx.seq_length
        H = ctx.num_attention_heads
        p, my_g = ctx.p, ctx.my_g
        group, async_op = ctx.group, ctx.async_op
        use_grpb = ctx.use_grpb

        hd = hidden_size // H
        sh = hidden_size // p
        sub_head_num = H // p
        cur_w3 = 3 * sh
        w1_numel = 3 * sh * hidden_size
        out_off = 3 * hidden_size

        d_input = torch.zeros(batch_size * seq_length, hidden_size,
                              dtype=hidden_states.dtype, device=hidden_states.device)
        d_full_w = torch.zeros(fused_w.numel(),
                               dtype=fused_w.dtype, device=fused_w.device)
        d_full_b = torch.zeros_like(fused_b)

        # Autograd leaves for GRPB embeddings (grads accumulate across blocks)
        if use_grpb:
            emb_r_leaf = emb_row_w.detach().requires_grad_(True)
            emb_c_leaf = emb_col_w.detach().requires_grad_(True)
        else:
            emb_r_leaf = emb_c_leaf = None

        flat_w = fused_w.reshape(-1)
        proj_cols = fused_w[3 * hidden_size:].view(hidden_size, p, sh)
        d_proj_grad = d_full_w[3 * hidden_size * hidden_size:] \
            .view(hidden_size, p, sh)
        grad_output_2d = grad_output.reshape(seq_length * batch_size, hidden_size)

        for i in range(p):
            sub_qkv_proj = flat_w[i * w1_numel:(i + 1) * w1_numel].view(3 * sh, hidden_size)
            sub_out_proj = proj_cols[:, i, :]              # (h, sh)

            sub_qkv = torch.matmul(hidden_states, sub_qkv_proj.t()) \
                + fused_b[i * cur_w3:(i + 1) * cur_w3]
            sub_qkv = sub_qkv.view(batch_size, seq_length, sub_head_num, 3, hd)
            sub_q, sub_k, sub_v = sub_qkv.unbind(dim=-2)
            sub_kv = torch.stack([sub_k, sub_v], dim=0)

            # out projection backward
            out_project_input = ctx.attn_output_list[i].reshape(-1, sh)
            d_sub_out_proj = torch.matmul(grad_output_2d.t(), out_project_input)  # (h, sh)
            sub_delta_attn = torch.matmul(grad_output, sub_out_proj)              # (B,S,sh)
            sub_delta_attn = sub_delta_attn.reshape(
                batch_size, seq_length, sub_head_num, hd)

            bias_fn = None
            if use_grpb:
                bias_fn = _make_bias_fn(ctx.grpb_ref, emb_row_w, emb_col_w,
                                        ctx.npH, ctx.npW, i * sub_head_num,
                                        (i + 1) * sub_head_num,
                                        my_g, p, seq_length,
                                        hidden_states.device)

            sub_d_q, sub_d_kv = ring_attention_backward(
                sub_delta_attn, sub_q, sub_kv, ctx.L_list[i],
                ctx.attn_output_list[i], ctx.rng_list_list[i],
                bias_fn=bias_fn, emb_r_leaf=emb_r_leaf, emb_c_leaf=emb_c_leaf,
                group=group, async_op=async_op, no_comm=(p == 1))
            sub_dk, sub_dv = sub_d_kv

            sub_d_qkv = torch.cat([sub_d_q, sub_dk, sub_dv], dim=-1) \
                .reshape(-1, 3 * sh)

            d_input += torch.matmul(sub_d_qkv, sub_qkv_proj)

            d_sub_in_proj = torch.matmul(
                sub_d_qkv.t(), hidden_states.reshape(-1, hidden_size))
            d_full_w[i * w1_numel:(i + 1) * w1_numel] = d_sub_in_proj.flatten()
            d_proj_grad[:, i, :] = d_sub_out_proj
            d_full_b[i * cur_w3:(i + 1) * cur_w3] = sub_d_qkv.sum(dim=0)

        # proj bias grad (full h, local partial)
        d_full_b[out_off:] = grad_output_2d.sum(dim=0)

        d_input = d_input.reshape(batch_size, seq_length, hidden_size)
        d_full_w = d_full_w.view_as(fused_w)

        d_emb_row = emb_r_leaf.grad if (use_grpb and emb_r_leaf.grad is not None) \
            else torch.zeros_like(emb_row_w)
        d_emb_col = emb_c_leaf.grad if (use_grpb and emb_c_leaf.grad is not None) \
            else torch.zeros_like(emb_col_w)

        return (d_input, d_full_w, d_full_b, d_emb_row, d_emb_col,
                None, None, None, None, None, None, None, None, None)


# ---------------------------------------------------------------------------
# Autograd-aware token gather (sequence-parallel exit of the DiT body).
# Backward SUMS the incoming full gradients across ranks (all_reduce) before
# taking the local chunk. Combined with DDP's gradient averaging, every
# replicated parameter then receives the exact full-batch gradient:
# rank-local grad = p * (own-shard term); DDP avg = sum over shards = exact.
# (The SP path's _GatherTokens chunks WITHOUT summing, which under-scales
# in-block gradients by 1/p -- harmless there because its equivalence checks
# were loss-based, but we do not inherit that here.)
# ---------------------------------------------------------------------------

class MetpGatherTokens(torch.autograd.Function):
    @staticmethod
    def forward(ctx, tokens, dim, group):
        import torch.distributed as dist

        p = dist.get_world_size(group) \
            if (dist.is_available() and dist.is_initialized()) else 1
        ctx.dim = dim
        ctx.group = group
        ctx.p = p
        if p == 1:
            return tokens
        parts = [torch.empty_like(tokens) for _ in range(p)]
        dist.all_gather(parts, tokens.contiguous(), group=group)
        return torch.cat(parts, dim=dim)

    @staticmethod
    def backward(ctx, grad_output):
        import torch.distributed as dist

        if ctx.p == 1:
            return grad_output, None, None
        g = grad_output.contiguous()
        summed = torch.empty_like(g)
        summed.copy_(g)
        dist.all_reduce(summed, group=ctx.group)
        rank = dist.get_rank(ctx.group)
        return summed.chunk(ctx.p, dim=ctx.dim)[rank].contiguous(), None, None


def metp_gather_tokens(tokens, dim=1, group=None):
    return MetpGatherTokens.apply(tokens, dim, group)


# ---------------------------------------------------------------------------
# Fused-weight <-> nn.Linear conversion (D4 head-interleave permutation)
# ---------------------------------------------------------------------------

def fuse_self_attn(qkv_weight, qkv_bias, proj_weight, proj_bias, num_heads):
    """SelfAttentionGRPB layout -> METP fused layout.
    qkv_weight [3h, h] rows = [q(h) | k(h) | v(h)], each head-major;
    returns fused W [4h, h] whose first 3h rows are per-head interleaved
    [H, 3, hd] followed by out rows [h, h]; fused b [4h] likewise."""
    h = qkv_weight.shape[1]
    H = num_heads
    hd = h // H
    q = qkv_weight[:h].reshape(H, hd, h)
    k = qkv_weight[h:2 * h].reshape(H, hd, h)
    v = qkv_weight[2 * h:].reshape(H, hd, h)
    w_qkv = torch.stack([q, k, v], dim=1).reshape(3 * h, h)
    bq = qkv_bias[:h].reshape(H, hd)
    bk = qkv_bias[h:2 * h].reshape(H, hd)
    bv = qkv_bias[2 * h:].reshape(H, hd)
    b_qkv = torch.stack([bq, bk, bv], dim=1).reshape(3 * h)
    W = torch.cat([w_qkv, proj_weight.reshape(h, h)], dim=0)
    b = torch.cat([b_qkv, proj_bias.reshape(h)])
    return W, b


def defuse_self_attn(fused_w, fused_b, num_heads):
    """Inverse of fuse_self_attn (used at checkpoint save)."""
    h = fused_w.shape[1]
    H = num_heads
    hd = h // H
    w_qkv = fused_w[:3 * h].reshape(H, 3, hd, h)
    q = w_qkv[:, 0].reshape(h, h)
    k = w_qkv[:, 1].reshape(h, h)
    v = w_qkv[:, 2].reshape(h, h)
    qkv_w = torch.cat([q, k, v], dim=0)
    b_qkv = fused_b[:3 * h].reshape(H, 3, hd)
    bq = b_qkv[:, 0].reshape(h)
    bk = b_qkv[:, 1].reshape(h)
    bv = b_qkv[:, 2].reshape(h)
    qkv_b = torch.cat([bq, bk, bv], dim=0)
    return qkv_w, qkv_b, fused_w[3 * h:].reshape(h, h), fused_b[3 * h:]


# ---------------------------------------------------------------------------
# METPSelfAttention — drop-in for SelfAttentionGRPB's slot in DiTBlock
# ---------------------------------------------------------------------------

class METPSelfAttention(nn.Module):
    """Self-attention with METP sequence+weight-ring parallelism.

    Holds the fused projection (weight [4h, h] + bias [4h], equivalent to
    SelfAttentionGRPB's qkv/proj Linears via fuse/defuse). ``grpb`` is the
    shared GenomicRelativePositionBias module (same instance the DiT owns)
    consumed lazily as per-ring blocks; pass grpb=None for position_bias='none'.

    Single-rank (group size 1 or dist not initialized) degenerates to a
    standard-attention path that is bit-exact vs SelfAttentionGRPB.
    Multi-rank requires a DDP wrapper to complete gradient reduction.
    """

    def __init__(self, hidden_dim, num_heads, num_patches_h=0, num_patches_w=0,
                 grpb=None, group=None, async_op=True):
        super().__init__()
        assert hidden_dim % num_heads == 0
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.npH = num_patches_h if grpb is not None else 0
        self.npW = num_patches_w if grpb is not None else 0
        if grpb is not None:
            assert self.npH > 0 and self.npW > 0, \
                "grpb set but token grid (num_patches_h/w) missing"
        self.grpb = grpb
        self.group = group
        self.async_op = async_op
        self.register_buffer(
            '_dummy', torch.zeros(1, 1), persistent=False)

        self.weight = nn.Parameter(torch.empty(4 * hidden_dim, hidden_dim))
        self.bias = nn.Parameter(torch.zeros(4 * hidden_dim))
        self.reset_parameters()

    def reset_parameters(self):
        # Matches nn.Linear default (kaiming_uniform a=sqrt(5); bias uniform
        # by fan-in). Exact-match runs should use load_from_self_attention.
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        fan_in = self.weight.shape[1]
        bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
        nn.init.uniform_(self.bias, -bound, bound)

    @torch.no_grad()
    def load_from_self_attention(self, sa):
        """Copy weights+biases from a SelfAttentionGRPB into fused form."""
        W, b = fuse_self_attn(sa.qkv.weight.data, sa.qkv.bias.data,
                              sa.proj.weight.data, sa.proj.bias.data,
                              sa.num_heads)
        self.weight.data.copy_(W)
        self.bias.data.copy_(b)

    def forward(self, x, grpb_bias=None):
        import torch.distributed as dist

        p = 1
        if dist.is_available() and dist.is_initialized() and self.group is not None:
            p = dist.get_world_size(self.group)
        if p > 1:
            assert self.num_heads % p == 0, \
                f"METP requires p | num_heads, got p={p}, H={self.num_heads}"
            assert grpb_bias is None, \
                "METP consumes GRPB lazily per block; pass grpb_bias=None"
            if self.grpb is not None:
                emb_row_w = self.grpb.rel_pos_emb_row.weight
                emb_col_w = self.grpb.rel_pos_emb_col.weight
            else:
                emb_row_w = emb_col_w = self._dummy
            return METPFunction.apply(
                x, self.weight, self.bias, emb_row_w, emb_col_w,
                x.shape[0], self.hidden_dim, x.shape[1], self.num_heads,
                self.npH, self.npW, self.grpb, self.group, self.async_op)
        return self._forward_standard(x)

    def _forward_standard(self, x):
        """Single-rank path, bit-exact vs SelfAttentionGRPB (same GEMM shapes
        and the same SDPA call with the full GRPB bias tensor)."""
        B, N, D = x.shape
        feats = F.linear(x, self.weight[:3 * D], self.bias[:3 * D])
        t = feats.view(B, N, self.num_heads, 3, self.head_dim).permute(3, 0, 2, 1, 4)
        q, k, v = t.unbind(0)

        attn_mask = None
        if self.grpb is not None:
            grpb_bias = self.grpb()
            attn_mask = grpb_bias.unsqueeze(0).expand(B, -1, -1, -1)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask,
                                             scale=self.scale)
        out = out.transpose(1, 2).reshape(B, N, D)
        return F.linear(out, self.weight[3 * D:], self.bias[3 * D:])
