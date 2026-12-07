"""
Test script for DiT interface compatibility with GaussianDiffusion.
Verifies shape, attributes, training forward, CFG, sampling, and integration.
"""
import tempfile
import os
import torch

from SChroDiT.model.Diffuser.DiT import DiT
from SChroDiT.model.Diffuser.GaussianDiffusion import GaussianDiffusion
from SChroDiT.model.Diffuser.SChroDiTDiffuser import SChroDiTDiffuser


def test_shape_compatibility():
    dit = DiT(patch_size=4, hidden_dim=384, depth=2, num_heads=6)
    x = torch.randn(4, 2, 32, 32)
    emb = torch.randn(4, 1, 256, 256)
    t = torch.randint(0, 1000, (4,))
    out = dit(x, emb, t)
    assert out.shape == (4, 2, 32, 32), f"Expected (4,2,32,32), got {out.shape}"
    print("[PASS] Shape compatibility")


def test_required_attributes():
    dit = DiT(patch_size=4, hidden_dim=384, depth=2)
    assert dit.channels == 2
    assert dit.out_dim == 2
    assert dit.cond_drop_prob == 0.5
    assert not dit.random_or_learned_sinusoidal_cond
    assert isinstance(dit.config, dict)
    print("[PASS] Required attributes")


def test_gaussian_diffusion_training():
    dit = DiT(patch_size=4, hidden_dim=384, depth=2, num_heads=6)
    diff = GaussianDiffusion(model=dit, image_size=32, timesteps=1000)

    x = torch.randn(4, 2, 32, 32)
    emb = torch.randn(4, 1, 256, 256)
    loss = diff(x, emb)
    assert loss.dim() == 0, f"Expected scalar loss, got shape {loss.shape}"
    print(f"[PASS] GaussianDiffusion training forward (loss={loss.item():.4f})")


def test_cfg():
    dit = DiT(patch_size=4, hidden_dim=384, depth=2, num_heads=6)
    x = torch.randn(2, 2, 32, 32)
    emb = torch.randn(2, 1, 256, 256)
    t = torch.randint(0, 1000, (2,))

    out_guided = dit.forward_with_cond_scale(x, emb, t, cond_scale=1.)
    assert out_guided.shape == (2, 2, 32, 32)

    out_null = dit.forward_with_cond_scale(x, emb, t, cond_scale=0.)
    assert out_null.shape == (2, 2, 32, 32)

    out_scaled = dit.forward_with_cond_scale(x, emb, t, cond_scale=6., rescaled_phi=0.7)
    assert out_scaled.shape == (2, 2, 32, 32)
    print("[PASS] CFG forward_with_cond_scale")


def test_sampling():
    dit = DiT(patch_size=4, hidden_dim=384, depth=2, num_heads=6)
    diff = GaussianDiffusion(model=dit, image_size=32, timesteps=50, sampling_timesteps=10)

    emb = torch.randn(2, 1, 256, 256)
    with torch.no_grad():
        samples = diff.sample(emb, cond_scale=6.)
    assert samples.shape == (2, 2, 32, 32), f"Expected (2,2,32,32), got {samples.shape}"
    print(f"[PASS] Sampling (shape={samples.shape})")


def test_param_count():
    dit = DiT(patch_size=4, hidden_dim=384, depth=12, num_heads=6)
    n_params = sum(p.numel() for p in dit.parameters())
    print(f"[INFO] Parameter count (depth=12): {n_params / 1e6:.1f}M")

    dit_small = DiT(patch_size=4, hidden_dim=384, depth=2, num_heads=6)
    n_params_small = sum(p.numel() for p in dit_small.parameters())
    print(f"[INFO] Parameter count (depth=2): {n_params_small / 1e6:.1f}M")


def test_schrodit_diffuser_integration():
    dit = DiT(patch_size=4, hidden_dim=256, depth=2, num_heads=4)
    diffuser = SChroDiTDiffuser(model=dit, image_size=32, timesteps=50)

    emb = torch.randn(2, 1, 256, 256)
    with torch.no_grad():
        samples = diffuser.sample(emb, cond_scale=6., coordinates=False)
    assert samples.shape == (2, 64, 64), f"Expected (2,64,64), got {samples.shape}"

    # Save/load round-trip
    with tempfile.NamedTemporaryFile(suffix='.pt', delete=False) as f:
        diffuser.save(f.name)
        loaded = SChroDiTDiffuser.from_file(f.name)
        assert isinstance(loaded.model, DiT)
        os.unlink(f.name)

    print("[PASS] SChroDiTDiffuser integration + save/load")


def test_training_loop():
    dit = DiT(patch_size=4, hidden_dim=256, depth=2, num_heads=4)
    diffusion = SChroDiTDiffuser(model=dit, image_size=32, timesteps=100)

    optimizer = torch.optim.Adam(dit.parameters(), lr=1e-4)
    dit.train()

    for step in range(3):
        x = torch.randn(4, 2, 32, 32)
        emb = torch.randn(4, 1, 256, 256)
        optimizer.zero_grad()
        loss = diffusion(x, emb)
        loss.backward()
        optimizer.step()

    print(f"[PASS] Training loop (3 steps, final loss={loss.item():.4f})")


if __name__ == '__main__':
    print("=" * 60)
    print("DiT Interface Compatibility Tests")
    print("=" * 60)

    test_shape_compatibility()
    test_required_attributes()
    test_cfg()
    test_gaussian_diffusion_training()
    test_sampling()
    test_schrodit_diffuser_integration()
    test_training_loop()
    test_param_count()

    print("=" * 60)
    print("All tests passed!")
    print("=" * 60)
