"""Neutron reconstruction test: a fossil-like section in a white thermal neutron beam, reconstructed four ways.

The phantom is a 6 cm cylinder of quartz sand (2.2 g/cm^3) holding a bone shaft (a fluorapatite wall at 2.6 g/cm^3
around a sand-filled cavity) and a pore filled with epoxy consolidant. The data are synthesized by the CITRUS forward
model itself (scatter from a converged solve per view, polychromatic primary, Poisson noise), as in the demos, or
by Geant4 + NCrystal (geant4_scan.py, --geant4), and reconstructed by FBP, plain MBIR, MBIR with the water hardening
correction, and CITRUS (scatter and hardening). Water is a reference material only: the hardening correction maps
line integrals through water. The truth is the voxelized phantom's attenuation at the effective energy either way.

With --reference quartz the hardening correction is referenced to quartz (CitrusConfig.reference_material) and the
library leaves out water.

With --no-scatter CITRUS subtracts no scatter (the loop's scatter-to-primary ratio is zeroed; the hardening
correction of its material maps stays), to separate its scatter and hardening corrections.

Usage: python validation/neutron_recon/neutron_recon.py [out_dir] [--geant4 data.npz] [--reference quartz] [--no-scatter]
"""

from __future__ import annotations

import os
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from citrus import CitrusConfig, citrus_recon  # noqa: E402
from citrus.citrus import mbir_recon  # noqa: E402
from citrus.scatter_solver import Grid, Material, ParallelGeometry, ScatterSolver, SolverConfig, no_grid  # noqa: E402
from citrus.scatter_solver.neutron_library import maxwellian_spectrum, neutron_screen_response  # noqa: E402
from citrus.utilities import load_dataset, save_dataset, synthesize_cone_beam_data, view_angles  # noqa: E402

# ---- Parameters ---------------------------------------------------------------------------------------------------
quartz = Material("quartz", 2.2, "SiO2")                   # sand matrix (porous quartz)
apatite = Material("fluorapatite", 2.6, "Ca5P3O12F")       # fossil bone mineral
epoxy = Material("epoxy", 1.2, "C18H20O3")                 # consolidant
materials = ("air", quartz, apatite, epoxy, "water")       # water: reference of the hardening correction
matrix_radius = 3.0                                        # sand cylinder radius in cm
bone_center, bone_outer, bone_inner = (0.6, 0.0), 1.6, 0.9  # bone shaft wall (x, y) center and radii in cm
pore_center, pore_radius = (-1.8, 0.8), 0.3                # epoxy-filled pore along z
delta_voxel = 0.1                                          # voxel pitch in cm, also the detector pitch
num_slices = 16                                            # slices (detector rows)
num_det_channels = 72                                      # channels of 0.1 cm: a 7.2 cm field
axis_detector_dist = 4.0                                   # rotation axis to scintillator in cm
num_views = 180                                            # views over 180 degrees
I0 = 2.0e4                                                 # open-beam counts per pixel
screen_thickness_cm = 0.005                                # 6LiF/ZnS screen, 50 um
hardening_materials = ("quartz", "fluorapatite", "epoxy")  # sources of hardening beyond water

arguments = sys.argv[1:]
geant4_data, reference = None, "water"
no_scatter = "--no-scatter" in arguments
if no_scatter:
    arguments.remove("--no-scatter")
    import citrus.citrus as citrus_module

    _outer_loop = citrus_module._outer_loop

    def _outer_loop_without_scatter(Y, I0, angles, grid, geometry, config, schedule, scatter_stage, *args, **kwargs):
        def stage(k, X, record):
            ratio = scatter_stage(k, X, record)
            return None if ratio is None else torch.zeros_like(ratio)
        return _outer_loop(Y, I0, angles, grid, geometry, config, schedule,
                           None if scatter_stage is None else stage, *args, **kwargs)

    citrus_module._outer_loop = _outer_loop_without_scatter
if "--reference" in arguments:
    k = arguments.index("--reference")
    reference = arguments[k + 1]
    del arguments[k:k + 2]
if "--geant4" in arguments:
    k = arguments.index("--geant4")
    geant4_data = arguments[k + 1]
    del arguments[k:k + 2]
out_dir = arguments[0] if arguments else os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(out_dir, exist_ok=True)
device = "cuda"

# ---- Scanner and solver -------------------------------------------------------------------------------------------
n = round(2 * (matrix_radius + 0.4) / delta_voxel)
grid = Grid(shape=(n, n, num_slices), delta_voxel=delta_voxel)
geometry = ParallelGeometry.from_grid(grid, axis_detector_dist=axis_detector_dist, num_det_channels=num_det_channels,
                                      delta_det_channel=delta_voxel)
angles = view_angles(num_views, geometry)
if reference != "water":
    materials = tuple(m for m in materials if m != "water")
    hardening_materials = tuple(m for m in hardening_materials if m != reference)
config = SolverConfig(particle="neutron", num_groups=8, materials=materials, transport_cell_cm=0.5,
                      quadrature_point_spacing_cm=0.25)
make_solver = lambda: ScatterSolver(None, config, geometry, detector=neutron_screen_response(  # noqa: E731
    "lithium_fluoride_zinc_sulfide", screen_thickness_cm), grid_response=no_grid(), device=device,
    spectrum=maxwellian_spectrum())
solver = make_solver()
names = list(solver.materials)
print("materials in library order:", names)

# ---- Phantom ------------------------------------------------------------------------------------------------------
x, y, _ = grid.axis_coordinates(dtype=torch.float64)
X, Y_ = x[None, :], y[:, None]  # [1, C], [R, 1]
r = torch.hypot(X, Y_)
r_bone = torch.hypot(X - bone_center[0], Y_ - bone_center[1])
r_pore = torch.hypot(X - pore_center[0], Y_ - pore_center[1])
label = torch.zeros(n, n, dtype=torch.long)  # 0 air, 1 quartz, 2 apatite, 3 epoxy
label[r < matrix_radius] = 1
label[(r_bone < bone_outer) & (r_bone >= bone_inner)] = 2
label[r_pore < pore_radius] = 3
rho = torch.zeros(len(names), n, n, num_slices, dtype=torch.float32)
for k, (name, density) in enumerate((("air", 0.0012), ("quartz", 2.2), ("fluorapatite", 2.6), ("epoxy", 1.2))):
    rho[names.index(name)][(label == k)[:, :, None].expand(n, n, num_slices)] = density
rho = rho.to(device)

# ---- Data (cached) ------------------------------------------------------------------------------------------------
path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results",
                    f"fossil_neutron_{num_views}v_{n}px_I0{I0:.0e}".replace("+", ""))
if os.path.exists(path + ".npz"):
    data = load_dataset(path)
else:
    t0 = time.time()
    data = synthesize_cone_beam_data(rho, grid, geometry, angles, make_solver(), I0=I0)
    save_dataset(data, path)
    print(f"synthesized in {time.time() - t0:.0f} s")
Y, X_true, spr = data["Y"], data["X_true"], data["SPR"]
if geant4_data is not None:  # Geant4 counts; the truth stays the voxelized phantom
    g4 = np.load(geant4_data)
    Y, spr = g4["Y"], g4["S"] / g4["P"]
print(f"scatter-to-primary ratio: median {np.median(spr):.3f}, max {spr.max():.3f}; "
      f"effective energy {1e6 * float(data['energy_kev']):.1f} meV")

# ---- Reconstructions ----------------------------------------------------------------------------------------------
recons = {}
t0 = time.time()
X_mbir, info = mbir_recon(Y, I0, angles, grid, geometry, CitrusConfig())
recons["FBP"] = info["init_recon"].cpu().numpy()
recons["MBIR"] = X_mbir.cpu().numpy()
print(f"MBIR {time.time() - t0:.0f} s")
t0 = time.time()
X_bh, _ = mbir_recon(Y, I0, angles, grid, geometry, CitrusConfig(beam_hardening_correction=True,
                                                                  reference_material=reference), solver=solver)
recons[f"MBIR + {reference} hardening correction"] = X_bh.cpu().numpy()
print(f"MBIR + hardening correction {time.time() - t0:.0f} s")
t0 = time.time()
X_citrus, info = citrus_recon(Y, I0, angles, grid, geometry, solver,
                              CitrusConfig(beam_hardening_correction=True, hardening_materials=hardening_materials,
                                           reference_material=reference, verbose=True))
recons["CITRUS, hardening only" if no_scatter else "CITRUS"] = X_citrus.cpu().numpy()
print(f"CITRUS {time.time() - t0:.0f} s")

# ---- Scores: relative RMSE, and mean / std per material in its interior (1 voxel eroded) --------------------------
from scipy.ndimage import binary_erosion  # noqa: E402

labels3 = label.numpy()[:, :, None].repeat(num_slices, 2)
regions = {name: binary_erosion(labels3 == k, iterations=1) for k, name in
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

# ---- Figure: central slice and central row ------------------------------------------------------------------------
s = num_slices // 2
vmax = 1.3 * float(X_true[regions["fluorapatite"]].mean())
panels = [("Truth", X_true)] + list(recons.items())
fig, ax = plt.subplots(2, len(panels), figsize=(4 * len(panels), 8))
extent = [float(x[0]) - delta_voxel / 2, float(x[-1]) + delta_voxel / 2] * 2
for j, (title, volume) in enumerate(panels):
    ax[0, j].imshow(volume[:, :, s], origin="lower", cmap="gray", vmin=0, vmax=vmax, extent=extent)
    ax[0, j].set_title(title)
    ax[0, j].set_xlabel("x (cm)")
    if j:
        error = volume[:, :, s] - X_true[:, :, s]
        ax[1, j].imshow(error, origin="lower", cmap="RdBu_r", vmin=-0.08, vmax=0.08, extent=extent)
        ax[1, j].set_title(f"{title} - truth")
row = n // 2
for title, volume in panels:
    ax[1, 0].plot(x.numpy(), volume[row, :, s], label=title, lw=1.5 if title == "Truth" else 1)
ax[1, 0].set_ylim(0, vmax)
ax[1, 0].set_title("Central row (1/cm)")
ax[1, 0].legend(fontsize=7)
source = "inverse crime" if geant4_data is None else "Geant4 + NCrystal data"
fig.suptitle(f"Neutron CT of a fossil-like section ({source}): quartz sand, fluorapatite bone, epoxy pore; "
             "293.6 K Maxwellian, 6LiF/ZnS screen; error scale +-0.08 1/cm")
fig.tight_layout()
fig.savefig(os.path.join(out_dir, "fossil_neutron_recons.png"), dpi=100)
print("figure:", os.path.join(out_dir, "fossil_neutron_recons.png"))
