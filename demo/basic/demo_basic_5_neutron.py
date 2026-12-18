"""Demo basic 5: neutron CT of a fossil in a white thermal beam.

Reconstruct a parallel-beam neutron CT of a fossil-like section: a 12 cm block of quartz sand holding a bone shaft
(a fluorapatite wall) and a pore filled with epoxy consolidant, in a room-temperature thermal beam on a 6LiF/ZnS
screen. ``SolverConfig(particle="neutron")`` builds the solver's library from NCrystal (``pip install ".[neutron]"``)
on first use and caches it. The data are synthetic, made once and cached in demo/input.

What to expect: the hydrogen of the epoxy scatters strongly, and the sand, the bone and the epoxy harden the beam
differently. In the initial volume the pore throws a dark streak across the slice and the materials read low. CITRUS
corrects the scatter and references the hardening correction to quartz, the bulk material, with the bone and the
epoxy as further hardening materials, which removes the streak and brings the materials to their values.

For your own beamline, replace the spectrum file by the beamline's spectrum, set the screen and the sample-to-screen
distance, and replace the synthetic data by your measured counts and open beam I0.
"""

import os

import matplotlib.pyplot as plt
import numpy as np

from citrus import CitrusConfig, citrus_recon
from citrus.scatter_solver import (Grid, Material, ParallelGeometry, ScatterSolver, SolverConfig, load_spectrum_txt,
                                   neutron_screen_response, no_grid)
from citrus.utilities import (fossil_phantom, load_dataset, plot_profiles, plot_slices, save_dataset,
                              synthesize_cone_beam_data, view_angles)

# ---- Parameters -----------------------------------------------------------------------------------------------
demo_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # demo/, with spectra/, materials/, input/
spectrum = load_spectrum_txt(os.path.join(demo_dir, "spectra", "spectrum_thermal_neutron.txt"))  # keV, neutrons/keV
# Materials outside the catalogue take their NCrystal data (crystal structure, hydrogen binding): NCrystal's own files,
# or an NCMAT file such as demo/materials/fluorapatite.ncmat.
quartz = Material("quartz", 2.2, "SiO2", neutron_data="stdlib::SiO2-alpha_sg154_AlphaQuartz.ncmat")  # sand matrix
apatite = Material("fluorapatite", 2.6, "Ca5P3O12F",                                               # bone mineral
                   neutron_data=os.path.join(demo_dir, "materials", "fluorapatite.ncmat"))
epoxy = Material("epoxy", 1.2, "C18H20O3", neutron_data="stdlib::Epoxy_Araldite506_C18H20O3.ncmat")  # consolidant
materials = ["air", quartz, apatite, epoxy]  # reference materials
matrix_radius = 6.0                          # radius of the sand cylinder in cm
bone_center, bone_outer, bone_inner = 1.2, 3.2, 1.8  # bone shaft along z at (x, 0): wall radii in cm
pore_center, pore_radius = -4.0, 0.3         # epoxy-filled pore along z at (x, 0) in cm
delta_voxel = 0.2                            # voxel pitch in cm of the 13.6 x 13.6 x 3.2 cm grid, also detector pitch
num_slices, num_det_channels = 16, 72        # detector rows (the grid's slices) and channels
axis_detector_dist = 8.0                     # rotation axis to screen in cm
screen = "lithium_fluoride_zinc_sulfide"     # converter screen, or "gadolinium_oxysulfide"
screen_thickness_cm = 0.005                  # 50 um
num_views = 180                              # number of views over 180 degrees
I0 = 2.0e4                                   # open-beam counts per pixel
num_groups = 8                               # energy groups, log-spaced over the spectrum

# ---- Scanner and solver: particle="neutron" builds the library from NCrystal --------------------------------------
n = round(2 * (matrix_radius + 0.4) / delta_voxel)
grid = Grid(shape=(n, n, num_slices), delta_voxel=delta_voxel)
geometry = ParallelGeometry.from_grid(grid, axis_detector_dist=axis_detector_dist, num_det_channels=num_det_channels,
                                      delta_det_channel=delta_voxel)  # detector row r sees slice r
angles = view_angles(num_views, geometry)
config = SolverConfig(particle="neutron", num_groups=num_groups, materials=tuple(materials))
make_solver = lambda: ScatterSolver(None, config, geometry, grid_response=no_grid(), device="cuda",  # noqa: E731
                                    detector=neutron_screen_response(screen, screen_thickness_cm), spectrum=spectrum)

# ---- Phantom: densities [materials, rows, cols, slices] in g/cm^3, rows in library order -------------------------
solver = make_solver()
# Sand, bone wall, the sand in the shaft's cavity and the pore, each region replacing the ones before it.
rho = fossil_phantom(grid, solver.materials, quartz, apatite, epoxy, matrix_radius=matrix_radius,
                     bone_center=bone_center, bone_outer_radius=bone_outer, bone_inner_radius=bone_inner,
                     pore_center=pore_center, pore_radius=pore_radius, device="cuda")

# ---- Data: loaded when a file of this name exists in demo/input, else synthesized once -----------------------------
name = (f"fossil{2 * matrix_radius:g}cm_pore{2 * pore_radius:g}cm_{num_views}v_{delta_voxel:g}cm_{num_det_channels}ch_"
        f"gap{axis_detector_dist:g}cm_I0{I0:.0e}_{screen}{screen_thickness_cm * 1e4:g}um_thermal"
        ).replace(".", "p").replace("+", "")
path = os.path.join(demo_dir, "input", name)
if os.path.exists(path + ".npz"):
    data = load_dataset(path)
else:
    data = synthesize_cone_beam_data(rho, grid, geometry, angles, make_solver(), I0=I0)
    save_dataset(data, path)
Y, X_true = data["Y"], data["X_true"]
print(f"Scatter-to-primary ratio: median {np.median(data['SPR']):.3f}, max {data['SPR'].max():.3f}")

# ---- CITRUS: scatter and hardening corrections, the hardening referenced to quartz ---------------------------------
X_citrus, info = citrus_recon(Y, I0, angles, grid, geometry, solver, CitrusConfig(
    beam_hardening_correction=True, reference_material="quartz", hardening_materials=("fluorapatite", "epoxy"),
    verbose=True))

# ---- Results ----------------------------------------------------------------------------------------------------
X_citrus, X_initial = X_citrus.cpu().numpy(), info["init_recon"].cpu().numpy()
relative_rmse = lambda X: np.linalg.norm(X - X_true) / np.linalg.norm(X_true)  # noqa: E731
print(f"Relative RMSE against the truth: initial volume {relative_rmse(X_initial):.4f}, CITRUS "
      f"{relative_rmse(X_citrus):.4f}")
volumes = [("Truth", X_true), ("Initial FBP volume", X_initial), ("CITRUS", X_citrus)]
plot_slices(volumes, grid, vmin=0.0, vmax=0.35, title="Central slice z = 0 (gray scale saturated in the epoxy)")
plot_profiles(volumes, grid, title="Central row y = 0 (pore -4.3..-3.7 cm, bone wall -2.0..-0.6 and 3.0..4.4 cm)")
plt.show()
