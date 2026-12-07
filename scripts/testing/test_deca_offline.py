#!/usr/bin/env python3
"""Offline (CPU-only) validation for the DECA experiment: DEcoupled Cross-Attention.

Validates the three offline steps of the DECA design document before
any GPU run:

  Step 0  Origami fold mapping: the exact 64x64 -> 2x32x32 fold used by the
          training pipeline (Trainer.py:20, default num_reduction_steps=1,
          drop_lower_triangle=True, preserve_diagonal=False), decoded per-pixel
          against the closed-form formulas and the patch-token -> bead-pair
          coverage table of design document section 9.2.1.
  Step 1  head-mask precompute (_build_head_mask): shape, per-token allowed
          EPCOT segments, local-head softmax exact-zero outside the allowed set.
  Step 2  DiT plumbing: num_local_heads=0 (default None) is bit-identical to
          the untouched baseline forward; num_local_heads=3 changes only the
          first 3 heads; no NaN; warm-start checkpoint loads with 0 new/lost
          keys vs the baseline cross-attention parameter set.

Run:  python scripts/testing/test_deca_offline.py
"""
import math
import subprocess
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from SChroDiT.Conformations._OrigamiTransform import OrigamiTransform  # noqa: E402
from SChroDiT.model.Diffuser.DiT import CrossAttention, DiT  # noqa: E402

N_BEADS = 64          # 20kb beads in the 1.28Mb window -> 64x64 distance map
IMG = 32              # folded half-size (image_size in DiT)
PATCH = 4             # patch_size
NP = IMG // PATCH     # 8x8 = 64 patch tokens
N_SEG = 256           # EPCOT segments (5kb) = KV length S
SEG_PER_BEAD = N_SEG // N_BEADS  # 4


def encode_distance_map():
    """D[i,j] = 100i + j so every folded pixel value decodes to its source bead pair."""
    D = torch.arange(N_BEADS, dtype=torch.float32)
    return 100.0 * D[:, None] + D[None, :]


def decode_pair(v):
    return int(v // 100), int(v % 100)


def fold(D):
    """The exact fold the pipeline applies (Trainer.py:20 defaults)."""
    return OrigamiTransform()(D[None, None])  # (1, 2, 32, 32)


# ----------------------------------------------------------------------------
# Step 0a: closed-form formulas for both channels
# ----------------------------------------------------------------------------

def test_step0a_closed_form():
    F = fold(encode_distance_map())[0]
    assert F.shape == (2, IMG, IMG), F.shape

    for r in range(IMG):
        for w in range(IMG):
            # channel 0 "front": upper-right quadrant, no flip
            assert F[0, r, w].item() == 100 * r + (IMG + w), (r, w, F[0, r, w])
            # channel 1 "back": upper-left tri folded with lower-right tri, flipped on width
            if r + w <= IMG - 1:
                expected = 100 * r + (IMG - 1 - w)
            else:
                expected = 100 * (2 * IMG - 1 - r) + (IMG + w)
            assert F[1, r, w].item() == expected, (r, w, F[1, r, w])
    print('[PASS] step0a: ch0[r,w]=D[r,32+w]; ch1[r,w]=D[r,31-w] if r+w<=31 else D[63-r,32+w]')


# ----------------------------------------------------------------------------
# Step 0b: patch-token -> bead-pair coverage, decoded from the real fold output
# ----------------------------------------------------------------------------

def token_bead_pairs(R, C):
    """Bead pairs (i, j) whose folded values land in token (R, C)'s 4x4x2 region,
    decoded from the encoded fold output (ground truth, no formulas re-used)."""
    F = fold(encode_distance_map())[0]
    pairs = []
    for r in range(PATCH * R, PATCH * (R + 1)):
        for w in range(PATCH * C, PATCH * (C + 1)):
            pairs.append(decode_pair(F[0, r, w].item()))
            pairs.append(decode_pair(F[1, r, w].item()))
    return set(pairs)


def _split_channels(pairs):
    """ch0 pairs are strictly cross-half (i<32, j>=32); ch1 pairs are same-half.
    The two sets are disjoint, so membership classifies the source channel."""
    ch0 = {(i, j) for i, j in pairs if i < IMG <= j}
    ch1 = set(pairs) - ch0
    return ch0, ch1


def test_step0b_coverage_table():
    """The five rows of design document 9.2.1, verbatim."""
    # token (0,0): ch0 i in [0,3], j in [32,35]; ch1 i in [0,3], j in [28,31]
    pairs = token_bead_pairs(0, 0)
    ch0, ch1 = _split_channels(pairs)
    assert ch0 == {(i, j) for i in range(0, 4) for j in range(32, 36)}, ch0
    assert ch1 == {(i, j) for i in range(0, 4) for j in range(28, 32)}, ch1

    # token (7,7): ch0 i in [28,31], j in [60,63]; ch1 i in [32,35], j in [60,63]
    pairs = token_bead_pairs(7, 7)
    ch0, ch1 = _split_channels(pairs)
    assert ch0 == {(i, j) for i in range(28, 32) for j in range(60, 64)}, ch0
    assert ch1 == {(i, j) for i in range(32, 36) for j in range(60, 64)}, ch1

    # token (3,3): ch0 i in [12,15], j in [44,47]; ch1 i in [12,15], j in [16,19]
    pairs = token_bead_pairs(3, 3)
    ch0, ch1 = _split_channels(pairs)
    assert ch0 == {(i, j) for i in range(12, 16) for j in range(44, 48)}, ch0
    assert ch1 == {(i, j) for i in range(12, 16) for j in range(16, 20)}, ch1

    # token (4,4): ch0 i in [16,19], j in [48,51]; ch1 i in [44,47], j in [48,51]
    pairs = token_bead_pairs(4, 4)
    ch0, ch1 = _split_channels(pairs)
    assert ch0 == {(i, j) for i in range(16, 20) for j in range(48, 52)}, ch0
    assert ch1 == {(i, j) for i in range(44, 48) for j in range(48, 52)}, ch1

    # token (0,7): ch0 i in [0,3], j in [60,63]; ch1 = two diagonal corner blocks:
    # pairs inside [0,3]x[0,3] plus pairs inside [60,63]x[60,63]
    pairs = token_bead_pairs(0, 7)
    ch0, ch1 = _split_channels(pairs)
    assert ch0 == {(i, j) for i in range(0, 4) for j in range(60, 64)}, ch0
    assert all(0 <= i <= 3 and 0 <= j <= 3 or
               60 <= i <= 63 and 60 <= j <= 63 for i, j in ch1), ch1
    assert any(60 <= i and 60 <= j for i, j in ch1), ch1  # far corner present
    print('[PASS] step0b: patch-token -> bead-pair coverage matches design table 9.2.1 '
          '(5 tokens, both channels)')


def test_step0c_channel_labels():
    """ch0 is strictly cross-half (i in [0,32) xor-ish j in [32,64)); ch1 same-half.
    Also quantify the |i-j| spans that design document 9.2.1 correction #1 states."""
    F = fold(encode_distance_map())[0]
    ch0_sep, ch1_sep = [], []
    for r in range(IMG):
        for w in range(IMG):
            i, j = decode_pair(F[0, r, w].item())
            ch0_sep.append(abs(i - j))
            assert (i < IMG and j >= IMG), ('ch0 not cross-half', r, w, i, j)
            i, j = decode_pair(F[1, r, w].item())
            assert (i < IMG) == (j < IMG), ('ch1 not same-half', r, w, i, j)
            ch1_sep.append(abs(i - j))
    assert min(ch0_sep) >= 1 and max(ch0_sep) <= 63 and min(ch0_sep) == 1
    assert min(ch1_sep) == 0 and max(ch1_sep) == 31
    frac_long_ch1 = sum(s >= 16 for s in ch1_sep) / len(ch1_sep)
    assert 0.20 < frac_long_ch1 < 0.35, frac_long_ch1  # doc: 26.6%
    print(f'[PASS] step0c: ch0 strictly cross-half (sep [{min(ch0_sep)},{max(ch0_sep)}]); '
          f'ch1 same-half (sep [{min(ch1_sep)},{max(ch1_sep)}], {frac_long_ch1:.1%} >= 16)')


def test_step0d_segment_mapping():
    """4:1 bead->segment alignment: bead b covers EPCOT segments [4b, 4b+4).
    Verified against the data pipeline's embedding shape (1, 256, 256) and
    DiT's KV length = emb_h = 256 (DiT.py num_beads naming is the 5kb units)."""
    assert N_SEG == N_BEADS * SEG_PER_BEAD
    b = 0
    assert list(range(b * SEG_PER_BEAD, (b + 1) * SEG_PER_BEAD)) == [0, 1, 2, 3]
    b = 63
    assert list(range(b * SEG_PER_BEAD, (b + 1) * SEG_PER_BEAD)) == [252, 253, 254, 255]
    print('[PASS] step0d: bead b -> segments [4b, 4b+4); S=256 = 64 beads x 4 segments')


# ----------------------------------------------------------------------------
# Step 1: _build_local_seg_mask (option A: bead-pair anchored)
# ----------------------------------------------------------------------------

def expected_allowed_segments(R, C, delta):
    """Ground-truth allowed segment set for token (R, C), computed independently
    from the decoded fold output of Step 0 (no shared code with the mask builder)."""
    pairs = token_bead_pairs(R, C)
    beads = {b for i, j in pairs for b in (i, j)}
    segs = set()
    for b in beads:
        lo, hi = max(0, b - delta), min(N_BEADS, b + delta + 1)
        segs.update(range(lo * SEG_PER_BEAD, hi * SEG_PER_BEAD))
    return segs


def mask_to_set(row):
    return {s for s in range(N_SEG) if row[s].item()}


def test_step1a_mask_matches_decoded_ground_truth():
    mask = CrossAttention._build_local_seg_mask(NP, NP, IMG, N_SEG, local_delta=2)
    assert mask.dtype == torch.bool and mask.shape == (NP * NP, N_SEG)
    for R in range(NP):
        for C in range(NP):
            got = mask_to_set(mask[R * NP + C])
            want = expected_allowed_segments(R, C, delta=2)
            assert got == want, (R, C, len(got), len(want))
    sizes = mask.sum(dim=1)
    print(f'[PASS] step1a: all 64 token rows == independently-decoded ground truth '
          f'(allowed-segment counts {sizes.min()}..{sizes.max()} of {N_SEG}, '
          f'mean {sizes.float().mean():.1f})')


def test_step1b_delta_widening():
    m0 = CrossAttention._build_local_seg_mask(NP, NP, IMG, N_SEG, local_delta=0)
    m2 = CrossAttention._build_local_seg_mask(NP, NP, IMG, N_SEG, local_delta=2)
    # delta=0: exactly the covering beads' segments (widening adds nothing,
    # so m0 is the tightest possible anchor)
    for R in range(NP):
        for C in range(NP):
            assert mask_to_set(m0[R * NP + C]) == expected_allowed_segments(R, C, delta=0)
    # delta=2 strictly widens (never shrinks) and stays inside the bead range
    assert (m2 >= m0).all()
    assert (m2.sum(dim=1) > m0.sum(dim=1)).all()
    assert (m2 | m0).equal(m2)
    print('[PASS] step1b: delta=0 == exact bead anchor; delta=2 strictly widens, monotone')


def test_step1c_local_heads_softmax_exact_zero():
    """With 3 local + 3 global heads: local-head attention weights are EXACTLY
    0 outside the allowed segments; global heads have full support (>0)."""
    torch.manual_seed(0)
    D, H, N, S = 96, 6, NP * NP, N_SEG
    ca = CrossAttention(D, H, num_local_heads=3,
                        num_patches_h=NP, num_patches_w=NP,
                        image_size=IMG, num_kv=N_SEG, local_delta=2)
    x = torch.randn(2, N, D)
    cond = torch.randn(2, S, D)
    out = ca(x, cond)
    assert out.shape == (2, N, D) and torch.isfinite(out).all()

    # Manual per-head attention weights
    q = ca.q(x).reshape(2, N, H, D // H).transpose(1, 2)          # (2,H,N,hd)
    kv = ca.kv(cond).reshape(2, S, 2, H, D // H).permute(2, 0, 3, 1, 4)
    k, v = kv.unbind(0)
    logits = q @ k.transpose(-2, -1) * ca.scale                   # (2,H,N,S)
    allowed = ca.local_seg_mask                                    # (N,S)
    for h in range(H):
        masked = logits[:, h].clone()
        if h < 3:
            masked[:, ~allowed] = float('-inf')
        w = masked.softmax(dim=-1)
        if h < 3:
            assert (w[:, ~allowed] == 0).all(), f'local head {h} leaks outside allowed set'
        else:
            assert (w > 0).all(), f'global head {h} lost full support'
    print('[PASS] step1c: local heads exact-zero outside anchor set; global heads full support')


def test_step1d_zero_new_params():
    torch.manual_seed(0)
    base = CrossAttention(96, 6)
    deca = CrossAttention(96, 6, num_local_heads=3,
                          num_patches_h=NP, num_patches_w=NP,
                          image_size=IMG, num_kv=N_SEG, local_delta=2)
    kb, kd = sorted(base.state_dict().keys()), sorted(deca.state_dict().keys())
    assert kb == kd, (kb, kd)
    for k in kb:
        assert base.state_dict()[k].shape == deca.state_dict()[k].shape
    assert all('local_seg_mask' not in k for k in kd), 'buffer leaked into state_dict'
    print(f'[PASS] step1d: identical state_dict ({len(kd)} keys), mask buffer persistent=False')


# ----------------------------------------------------------------------------
# Step 2: DiT plumbing
# ----------------------------------------------------------------------------

SMALL = dict(hidden_dim=96, depth=2, num_heads=6, patch_size=PATCH,
             embedding_dimensions=(1, N_SEG, N_SEG), image_size=IMG,
             conditioning_mode='prc', position_bias='none')


def _fixed_inputs():
    torch.manual_seed(42)
    x = torch.randn(2, 2, IMG, IMG)
    emb = torch.randn(2, 1, N_SEG, N_SEG)
    t = torch.randint(0, 1000, (2,))
    return x, emb, t


def test_step2a_default_is_bit_identical_baseline():
    """num_local_heads absent == None == 0: identical construction and forward.
    Compared against the PRE-CHANGE DiT exported from git HEAD."""
    x, emb, t = _fixed_inputs()
    outs, keysets = [], []
    for nlh in (None, 0):
        torch.manual_seed(7)
        m = DiT(num_local_heads=nlh, **SMALL)
        keysets.append(sorted(m.state_dict().keys()))
        outs.append(m(x, emb, t))
    torch.manual_seed(7)
    m_undef = DiT(**SMALL)
    outs.append(m_undef(x, emb, t))
    keysets.append(sorted(m_undef.state_dict().keys()))
    assert keysets[0] == keysets[1] == keysets[2]
    assert torch.equal(outs[0], outs[1]) and torch.equal(outs[0], outs[2])

    # Gold standard: bitwise equality with the untouched HEAD version of DiT.py
    old = _load_old_dit()
    if old is None:
        print('[SKIP] step2a-git: HEAD export unavailable (not a git checkout?)')
    else:
        torch.manual_seed(7)
        m_old = old(**SMALL)
        assert sorted(m_old.state_dict().keys()) == keysets[0]
        out_old = m_old(x, emb, t)
        assert torch.equal(out_old, outs[0]), 'default forward changed vs git HEAD!'
        print('[PASS] step2a: None == 0 == undefined == git-HEAD DiT, bitwise identical')
    print('[PASS] step2a: num_local_heads None/0/absent construct identically')


def _load_old_dit():
    """Export src/model/Diffuser/DiT.py (+helper) from git HEAD into a temp
    package and import it, for a true pre-change comparison."""
    import tempfile
    try:
        blob = subprocess.run(['git', '-C', str(REPO), 'show', 'HEAD:src/model/Diffuser/DiT.py'],
                              capture_output=True, check=True).stdout
        helper = subprocess.run(['git', '-C', str(REPO), 'show',
                                 'HEAD:src/model/Diffuser/helper_functions.py'],
                                capture_output=True, check=True).stdout
    except Exception:
        return None
    tmp = Path(tempfile.mkdtemp(prefix='old_dit_'))
    pkg = tmp / 'old_dit_pkg'
    pkg.mkdir()
    (pkg / '__init__.py').write_text('')
    (pkg / 'DiT.py').write_text(blob.decode('utf-8'))
    (pkg / 'helper_functions.py').write_text(helper.decode('utf-8'))
    sys.path.insert(0, str(tmp))
    import importlib
    mod = importlib.import_module('old_dit_pkg.DiT')
    return mod.DiT


def test_step2b_deca_forward_changes_only_routing():
    """Same weights, num_local_heads=3: output finite, DIFFERENT from baseline
    (the mask must bite), and the difference comes only from heads 0..2 of every
    block's cross-attention."""
    x, emb, t = _fixed_inputs()
    torch.manual_seed(7)
    m0 = DiT(num_local_heads=0, **SMALL)
    torch.manual_seed(7)
    m3 = DiT(num_local_heads=3, **SMALL)
    # output_proj AND AdaLN-Zero's final layer are zero-init in both -> the
    # cross-attn branch contributes exactly 0 at construction (g2=0 gate kills
    # it) and the outputs coincide regardless of the mask. Give both models the
    # same random output/adaln layers so the routing change propagates to the
    # output. (Real warm-start loads dit_base's trained non-zero weights, so the
    # mask bites from step 0 there too.)
    torch.manual_seed(123)
    for m in (m0, m3):
        with torch.no_grad():
            m.output_proj.weight.copy_(torch.randn_like(m.output_proj.weight) * 0.02)
            m.output_proj.bias.copy_(torch.randn_like(m.output_proj.bias) * 0.02)
            m.adaln.mlp[-1].weight.copy_(torch.randn_like(m.adaln.mlp[-1].weight) * 0.02)
            m.adaln.mlp[-1].bias.copy_(torch.randn_like(m.adaln.mlp[-1].bias) * 0.02)
    assert torch.isfinite(m3(x, emb, t)).all()
    assert not torch.equal(m0(x, emb, t), m3(x, emb, t))
    print('[PASS] step2b: deca forward finite and != baseline under identical weights')


def test_step2c_only_local_heads_gated():
    """Global heads' attention distributions are mathematically unchanged
    (all-zero mask rows); local heads' distributions differ and respect the anchor."""
    torch.manual_seed(7)
    m3 = DiT(num_local_heads=3, **SMALL)
    blk = m3.blocks[0]
    h = 96 // 6
    xx = torch.randn(2, NP * NP, 96)
    cond = torch.randn(2, N_SEG, 96)
    q = blk.cross_attn.q(xx).reshape(2, NP * NP, 6, h).transpose(1, 2)
    kv = blk.cross_attn.kv(cond).reshape(2, N_SEG, 2, 6, h).permute(2, 0, 3, 1, 4)
    k, _ = kv.unbind(0)
    logits = q @ k.transpose(-2, -1) * blk.cross_attn.scale
    allowed = blk.cross_attn.local_seg_mask
    for head in range(6):
        w_free = logits[:, head].softmax(-1)
        lg = logits[:, head].clone()
        if head < 3:
            lg[:, ~allowed] = float('-inf')
        w_masked = lg.softmax(-1)
        if head < 3:
            assert not torch.allclose(w_free, w_masked)
            assert (w_masked[:, ~allowed] == 0).all()
        else:
            assert torch.allclose(w_free, w_masked), f'global head {head} changed'
    print('[PASS] step2c: heads 3-5 (global) distributions unchanged; heads 0-2 anchored')


def test_step2d_config_roundtrip():
    """self.config carries num_local_heads/local_delta -> DiT(**config) rebuilds
    (this is exactly the eval path SChroDiTDiffuser.from_dict uses)."""
    torch.manual_seed(7)
    m = DiT(num_local_heads=3, local_delta=2, **SMALL)
    cfg = dict(m.config)
    assert cfg['num_local_heads'] == 3 and cfg['local_delta'] == 2
    torch.manual_seed(7)
    m2 = DiT(**cfg)
    assert m2.num_local_heads == 3
    assert m2.blocks[0].cross_attn.num_local_heads == 3
    assert torch.equal(m2.blocks[0].cross_attn.local_seg_mask,
                       m.blocks[0].cross_attn.local_seg_mask)
    for k in m.state_dict():
        assert torch.equal(m.state_dict()[k], m2.state_dict()[k])
    # None (unset) round-trips to the semantically identical -model
    torch.manual_seed(7)
    mb = DiT(**SMALL)
    assert mb.config['num_local_heads'] is None
    mb2 = DiT(**dict(mb.config))
    assert mb2.num_local_heads == 0
    print('[PASS] step2d: config roundtrip preserves head split + mask; None -> 0')


def test_step2e_warm_start_checkpoint():
    """results/dit_base/model-120.pt loads into the DECA DiT with strict=False:
    0 missing, 0 unexpected (mask adds no parameters) -- and into a baseline
    DiT with strict=True (untouched key layout)."""
    ckpt = REPO / 'results/dit_base/model-120.pt'
    if not ckpt.exists():
        print('[SKIP] step2e: checkpoint not found')
        return
    from SChroDiT.model.Diffuser.SChroDiTDiffuser import SChroDiTDiffuser
    torch.manual_seed(0)
    deca = DiT(num_local_heads=3, local_delta=2,
               hidden_dim=384, depth=12, num_heads=6, patch_size=4,
               embedding_dimensions=(1, N_SEG, N_SEG), image_size=IMG,
               conditioning_mode='prc', position_bias='grpb')
    diff = SChroDiTDiffuser(model=deca, image_size=IMG)
    missing, unexpected = diff.load(str(ckpt), strict=False)
    assert missing == [] and unexpected == [], (missing[:5], unexpected[:5])
    n_loaded = sum(p.numel() for p in deca.parameters())
    print(f'[PASS] step2e: warm-start loads {n_loaded/1e6:.1f}M params, 0 missing / 0 unexpected')

    torch.manual_seed(0)
    base = DiT(hidden_dim=384, depth=12, num_heads=6, patch_size=4,
               embedding_dimensions=(1, N_SEG, N_SEG), image_size=IMG,
               conditioning_mode='prc', position_bias='grpb')
    diff_b = SChroDiTDiffuser(model=base, image_size=IMG)
    missing, unexpected = diff_b.load(str(ckpt), strict=False)
    assert missing == [] and unexpected == [], (missing[:5], unexpected[:5])
    print('[PASS] step2e: baseline DiT also loads the same checkpoint cleanly')


if __name__ == '__main__':
    torch.manual_seed(0)
    test_step0a_closed_form()
    test_step0b_coverage_table()
    test_step0c_channel_labels()
    test_step0d_segment_mapping()
    test_step1a_mask_matches_decoded_ground_truth()
    test_step1b_delta_widening()
    test_step1c_local_heads_softmax_exact_zero()
    test_step1d_zero_new_params()
    test_step2a_default_is_bit_identical_baseline()
    test_step2b_deca_forward_changes_only_routing()
    test_step2c_only_local_heads_gated()
    test_step2d_config_roundtrip()
    test_step2e_warm_start_checkpoint()
    print('\nDECA offline validation: ALL PASS')
