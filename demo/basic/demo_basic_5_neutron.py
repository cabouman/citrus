"""Demo basic 5: neutron CT of a fossil in a white thermal beam.

Reconstruct a parallel-beam neutron CT of a fossil-like section: a 6 cm cylinder of quartz sand holding a bone shaft
(a fluorapatite wall) and a pore filled with epoxy consolidant, in a room-temperature Maxwellian beam on a 6LiF/ZnS
screen. With neutrons the hydrogen of the epoxy scatters strongly, and the sand, the bone and the epoxy harden the
beam differently. CITRUS corrects the scatter and references the hardening correction to quartz, the bulk material,
with the bone and the epoxy as further hardening materials. The neutron library is built from NCrystal on first use
and cached; the data are synthetic, made once and cached in demo/input.

For your own beamline, replace the Maxwellian by its spectrum (wavelength_spectrum), set the screen and the
sample-to-detector distance, and replace the synthetic data by your measured counts and open beam I0.
"""

import os

import matplotlib.pyplot as plt
import numpy as np

from citrus import CitrusConfig, citrus_recon
from citrus.citrus import mbir_recon
from citrus.scatter_solver import Grid, Material, ParallelGeometry, ScatterSolver, SolverConfig, no_grid
from citrus.scatter_solver.neutron_library import maxwellian_spectrum, neutron_screen_response
from citrus.utilities import load_dataset, plot_profiles, plot_slices, save_dataset, synthesize_cone_beam_data, \
    view_angles

# ---- Parameters -----------------------------------------------------------------------------------------------
quartz = Material("quartz", 2.2, "SiO2")                   # sand matrix (porous quartz)
apatite = Material("fluorapatite", 2.6, "Ca5P3O12F")       # bone mineral
epoxy = Material("epoxy", 1.2, "C18H20O3")                 # consolidant
materials = ("air", quartz, apatite, epoxy)                # reference materials of the neutron library
matrix_radius = 3.0                                        # sand cylinder radius in cm
bone_center, bone_outer, bone_inner = (0.6, 0.0), 1.6, 0.9  # bone shaft wall: center (x, y) and radii in cm
pore_center, pore_radius = (-1.8, 0.8), 0.3                # epoxy-filled pore along z
delta_voxel = 0.1                                          # voxel pitch in cm, also the detector pitch
num_slices, num_det_channels = 16, 72                      # detector rows (the grid's slices) and channels
axis_detector_dist = 4.0                                   # rotation axis to screen in cm
num_views = 180                                            # views over 180 degrees
I0 = 2.0e4                                                 # open-beam counts per pixel
screen_thickness_cm = 0.005                                # 6LiF/ZnS screen, 50 um

# ---- Scanner and solver: particle="neutron" builds the library from NCrystal --------------------------------------
n = round(2 * (matrix_radius + 0.4) / delta_voxel)
grid = Grid(shape=(n, n, num_slices), delta_voxel=delta_voxel)
geometry = ParallelGeometry.from_grid(grid, axis_detector_dist=axis_detector_dist, num_det_channels=num_det_channels,
                                      delta_det_channel=delta_voxel)
angles = view_angles(num_views, geometry)
config = SolverConfig(particle="neutron", num_groups=8, materials=materials, transport_cell_cm=0.5,
                      quadrature_point_spacing_cm=0.25)
make_solver = lambda: ScatterSolver(None, config, geometry, grid_response=no_grid(), device="cuda",  # noqa: E731
                                    detector=neutron_screen_response("lithium_fluoride_zinc_sulfide",
                                                                     screen_thickness_cm),
                                    spectrum=maxwellian_spectrum())
solver = make_solver()

# ---- Phantom: densities [materials, rows, cols, slices] in g/cm^3, rows in library order -------------------------
x = (np.arange(n) - (n - 1) / 2) * delta_voxel
X, Y_ = x[None, :], x[:, None]
regions = [("air", 0.0012, np.ones((n, n), bool)),
           ("quartz", 2.2, np.hypot(X, Y_) < matrix_radius),
           ("fluorapatite", 2.6, (np.hypot(X - bone_center[0], Y_ - bone_center[1]) < bone_outer)
            & (np.hypot(X - bone_center[0], Y_ - bone_center[1]) >= bone_inner)),
           ("epoxy", 1.2, np.hypot(X - pore_center[0], Y_ - pore_center[1]) < pore_radius)]
label = np.zeros((n, n), int)
for k, (_, _, mask) in enumerate(regions):
    label[mask] = k  # each region replaces the regions before it
rho = np.zeros((len(solver.materials), n, n, num_slices), np.float32)
for k, (name, density, _) in enumerate(regions):
    rho[solver.materials.index(name)][label == k] = density

# ---- Data: loaded when a file of this name exists in demo/input, else synthesized once ----------------------------
path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "input",
                    f"fossil_neutron_{num_views}v_{n}px")
if os.path.exists(path + ".npz"):
    data = load_dataset(path)
else:
    data = synthesize_cone_beam_data(rho, grid, geometry, angles, make_solver(), I0=I0)
    save_dataset(data, path)
Y, X_true = data["Y"], data["X_true"]
print(f"Scatter-to-primary ratio: median {np.median(data['SPR']):.3f}, max {data['SPR'].max():.3f}")

# ---- MBIR without corrections, and CITRUS with scatter and hardening corrections -----------------------------------
X_mbir, _ = mbir_recon(Y, I0, angles, grid, geometry, CitrusConfig())
X_citrus, info = citrus_recon(Y, I0, angles, grid, geometry, solver, CitrusConfig(
    beam_hardening_correction=True, reference_material="quartz", hardening_materials=("fluorapatite", "epoxy"),
    verbose=True))

# ---- Results ----------------------------------------------------------------------------------------------------
volumes = [("Truth", X_true), ("MBIR", X_mbir.cpu().numpy()), ("CITRUS", X_citrus.cpu().numpy())]
for name, volume in volumes[1:]:
    print(f"{name}: relative RMSE {np.linalg.norm(volume - X_true) / np.linalg.norm(X_true):.4f}")
plot_slices(volumes, grid, vmin=0.0, vmax=0.35, title="Central slice z = 0")
plot_profiles(volumes, grid, title="Central row y = 0 (bone wall -1.0..-0.3 and 1.5..2.2 cm)")
plt.show()
