import warnings
warnings.filterwarnings('ignore')
import torch, time, os

OUT = "data/test_output"
os.makedirs(OUT, exist_ok=True)

print(f"PyTorch: {torch.__version__}, CUDA: {torch.cuda.is_available()}")
print(f"GPU: {torch.cuda.get_device_name(0)}")

from SChroDiT.model.ChromoGen import ChromoGen as CGModel

print("Loading model...")
t0 = time.time()
model = CGModel.from_file('data/chromogen.pt')
print(f"Loaded in {time.time()-t0:.1f}s")

print("Attaching data...")
model.attach_data(
    alignment_filepath='data/inputs/hg19.h5',
    bigWig_filepath='data/inputs/DNase-seq/GM12878.bigWig',
    region_length=1_280_000, resolution=1000,
)

print("Generating (chr6:6000)...")
model = model.cuda()
t0 = time.time()
result = model("chr6", 6000, samples_per_region=1, cond_scales=[5.0], rescaled_phis=[8.0], silent=True)
print(f"Generated in {time.time()-t0:.1f}s")

print(f"Result: {type(result).__name__}, shape={result.shape}")
print(f"  Rg: {result.compute_rg().item():.1f}")

# Save coordinates as .pt
result.save(f"{OUT}/chr6_6000_coords.pt")
print(f"Saved coordinates: {OUT}/chr6_6000_coords.pt")

# Save as DCD trajectory
result.save_dcd(f"{OUT}/chr6_6000.dcd")
print(f"Saved trajectory: {OUT}/chr6_6000.dcd")

# Plot distance map and save
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

dist = result.distances
dmap = dist._values[0,0].cpu().numpy()

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Distance map
im = axes[0].imshow(dmap, cmap='hot', interpolation='nearest')
axes[0].set_title('Distance Map (chr6:6000)')
axes[0].set_xlabel('Bead index')
axes[0].set_ylabel('Bead index')
plt.colorbar(im, ax=axes[0], label='Distance')

# HiC contact map (1/distance^2)
hic = 1.0 / (dmap ** 2 + 1e-6)
import numpy as np
hic = np.log10(hic + 1e-10)
im2 = axes[1].imshow(hic, cmap='fall', interpolation='nearest')
axes[1].set_title('Contact Map (log10, chr6:6000)')
axes[1].set_xlabel('Bead index')
axes[1].set_ylabel('Bead index')
plt.colorbar(im2, ax=axes[1], label='log10(contact)')

plt.tight_layout()
plt.savefig(f"{OUT}/chr6_6000_maps.png", dpi=150)
print(f"Saved plot: {OUT}/chr6_6000_maps.png")

# 3D structure plot
fig2 = plt.figure(figsize=(8, 8))
ax = fig2.add_subplot(111, projection='3d')
coords = result._values[0,0].cpu().numpy()
ax.plot(coords[:,0], coords[:,1], coords[:,2], '-o', markersize=3, linewidth=1)
ax.set_xlabel('X')
ax.set_ylabel('Y')
ax.set_zlabel('Z')
ax.set_title('3D Conformation (chr6:6000)')
plt.savefig(f"{OUT}/chr6_6000_3d.png", dpi=150)
print(f"Saved 3D plot: {OUT}/chr6_6000_3d.png")

print()
print("=== ALL DONE ===")
