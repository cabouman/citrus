"""The fossil phantom of neutron_recon.py from Geant4 + NCrystal data, reconstructed on 0.5 mm voxels.

The data come from the exact cylinders: the primary ray-traced at a 0.5 mm channel pitch with continuous-energy
NCrystal attenuation (geant4_scan.primary_ray_trace), the scatter from the Geant4 scan at 1 mm pixels (as a
fraction of the open beam, interpolated across channels and repeated over row pairs), Poisson counts at the same
fluence (I0 a quarter, with the pixel area). The truth is each voxel's area-averaged attenuation at the effective
energy (the phantom is uniform along z).

Usage: python validation/neutron_recon/neutron_recon_fine.py [out_dir]
"""

from __future__ import annotations

import os
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.ndimage import binary_erosion  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import geant4_scan as g  # noqa: E402
from citrus import CitrusConfig, citrus_recon  # noqa: E402
from citrus.citrus import mbir_recon  # noqa: E402
from citrus.scatter_solver import Grid, ParallelGeometry, ScatterSolver, SolverConfig, no_grid  # noqa: E402
from citrus.scatter_solver.neutron_library import maxwellian_spectrum, neutron_screen_response  # noqa: E402

here = os.path.dirname(os.path.abspath(__file__))
out_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, "results_geant4_fine")
os.makedirs(out_dir, exist_ok=True)
pitch, supersample = 0.05, 8
n = 2 * round((g.matrix_radius + 0.4) / pitch)
num_slices = 2 * g.num_slices
grid = Grid(shape=(n, n, num_slices), delta_voxel=pitch)
geometry = ParallelGeometry.from_grid(grid, axis_detector_dist=g.axis_detector_dist,
                                      num_det_channels=2 * g.num_det_channels, delta_det_channel=pitch)
angles = g.ANGLES
I0 = g.I0 * (pitch / g.delta_voxel) ** 2  # same fluence on a quarter of the pixel area
hardening_materials = ("quartz", "fluorapatite", "epoxy")

# ---- Data: exact primary at the fine pitch, Geant4 scatter interpolated across channels ----------------------------
path = os.path.join(here, "results", "fossil_neutron_geant4_fine.npz")
coarse = np.load(os.path.join(here, "results", "fossil_neutron_geant4.npz"))
if os.path.exists(path):
    Y, P, S = (np.load(path)[k] for k in ("Y", "P", "S"))
else:
    P = g.primary_ray_trace(geometry=geometry, angles=angles)
    u_coarse = (np.arange(g.num_det_channels) - (g.num_det_channels - 1) / 2) * g.delta_voxel
    u_fine = (np.arange(geometry.num_det_channels) - (geometry.num_det_channels - 1) / 2) * pitch
    S = np.apply_along_axis(lambda s: np.interp(u_fine, u_coarse, s), 2, coarse["S"].astype(np.float64))
    S = np.repeat(S, 2, axis=1)  # rows of 0.5 mm
    Y = np.random.default_rng(2027).poisson(I0 * (P + S)).astype(np.float32)
    np.savez(path, Y=Y, P=P.astype(np.float32), S=S.astype(np.float32))
print(f"scatter-to-primary ratio: median {np.median(S / P):.3f}, max {(S / P).max():.3f}")

# ---- Solver and truth (area-averaged labels; attenuation at the library's effective energy) ------------------------
config = SolverConfig(particle="neutron", num_groups=8, materials=g.MATERIALS, transport_cell_cm=0.5,
                      quadrature_point_spacing_cm=0.25)
solver = ScatterSolver(None, config, geometry, detector=neutron_screen_response(g.screen, g.screen_thickness_cm),
                       grid_response=no_grid(), device="cuda", spectrum=maxwellian_spectrum())
inverse_crime = np.load(os.path.join(here, "results", "fossil_neutron_180v_68px_I02e04.npz"))
mass_attenuation = dict(zip(solver.materials, inverse_crime["mass_attenuation"]))
sub = (np.arange(n * supersample) - (n * supersample - 1) / 2) * pitch / supersample
X, Yc = sub[None, :], sub[:, None]
r = np.hypot(X, Yc)
r_bone = np.hypot(X - g.bone_center[0], Yc - g.bone_center[1])
r_pore = np.hypot(X - g.pore_center[0], Yc - g.pore_center[1])
label = np.zeros(r.shape, dtype=int)
label[r < g.matrix_radius] = 1
label[(r_bone < g.bone_outer) & (r_bone >= g.bone_inner)] = 2
label[r_pore < g.pore_radius] = 3
mu = np.zeros(4)
for k, (_, material, *_) in enumerate(g.CYLINDERS, start=1):
    mu[k] = material.density * mass_attenuation[material.name]
truth2d = mu[label].reshape(n, supersample, n, supersample).mean((1, 3))
X_true = np.repeat(truth2d[:, :, None], num_slices, 2).astype(np.float32)
center_label = label[supersample // 2::supersample, supersample // 2::supersample]

# ---- Reconstructions ----------------------------------------------------------------------------------------------
recons = {}
t0 = time.time()
X_mbir, info = mbir_recon(Y, I0, angles, grid, geometry, CitrusConfig())
recons["FBP"], recons["MBIR"] = info["init_recon"].cpu().numpy(), X_mbir.cpu().numpy()
X_bh, _ = mbir_recon(Y, I0, angles, grid, geometry, CitrusConfig(beam_hardening_correction=True), solver=solver)
recons["MBIR + water hardening correction"] = X_bh.cpu().numpy()
print(f"MBIR runs {time.time() - t0:.0f} s")
t0 = time.time()
X_citrus, _ = citrus_recon(Y, I0, angles, grid, geometry, solver, CitrusConfig(
    beam_hardening_correction=True, hardening_materials=hardening_materials, verbose=True))
recons["CITRUS"] = X_citrus.cpu().numpy()
print(f"CITRUS {time.time() - t0:.0f} s")

# ---- Scores and figure --------------------------------------------------------------------------------------------
labels3 = np.repeat(center_label[:, :, None], num_slices, 2)
regions = {name: binary_erosion(labels3 == k, iterations=2) for k, name in
           ((1, "quartz"), (2, "fluorapatite"), (3, "epoxy"))}
lines = [f"{'':36s} rel RMSE " + " ".join(f"{m:>22s}" for m in regions)]
lines.append(f"{'truth':36s} {'':8s} " + " ".join(f"{X_true[mask].mean():22.4f}" for mask in regions.values()))
for name, volume in recons.items():
    rmse = np.linalg.norm(volume - X_true) / np.linalg.norm(X_true)
    lines.append(f"{name:36s} {rmse:8.4f} " + " ".join(
        f"{volume[mask].mean():12.4f} +- {volume[mask].std():7.4f}" for mask in regions.values()))
report = "\n".join(lines)
print(report)
with open(os.path.join(out_dir, "scores.txt"), "w") as f:
    f.write(report + "\n")
s = num_slices // 2
vmax = 1.3 * float(X_true[regions["fluorapatite"]].mean())
panels = [("Truth (area-averaged)", X_true)] + list(recons.items())
extent = [-n * pitch / 2, n * pitch / 2] * 2
fig, ax = plt.subplots(2, len(panels), figsize=(4 * len(panels), 8))
for j, (title, volume) in enumerate(panels):
    ax[0, j].imshow(volume[:, :, s], origin="lower", cmap="gray", vmin=0, vmax=vmax, extent=extent)
    ax[0, j].set_title(title)
    if j:
        ax[1, j].imshow(volume[:, :, s] - X_true[:, :, s], origin="lower", cmap="RdBu_r", vmin=-0.08, vmax=0.08,
                        extent=extent)
        ax[1, j].set_title(f"{title} - truth")
x = (np.arange(n) - (n - 1) / 2) * pitch
for title, volume in panels:
    ax[1, 0].plot(x, volume[n // 2, :, s], label=title, lw=1.5 if title.startswith("Truth") else 1)
ax[1, 0].set_ylim(0, vmax)
ax[1, 0].set_title("Central row (1/cm)")
ax[1, 0].legend(fontsize=7)
fig.suptitle("Fossil-like section from Geant4 + NCrystal data (exact cylinders), 0.5 mm voxels; error scale "
             "+-0.08 1/cm")
fig.tight_layout()
fig.savefig(os.path.join(out_dir, "fossil_neutron_recons_fine.png"), dpi=100)
print("figure:", os.path.join(out_dir, "fossil_neutron_recons_fine.png"))
