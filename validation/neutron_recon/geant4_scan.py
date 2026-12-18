"""Projection data of the fossil phantom of neutron_recon.py from Geant4 + NCrystal instead of the CITRUS model.

The Geant4 app (../neutron_mc/geant4/neutron_ct_g4.cc) transports neutrons through exact cylinders (no voxels), for
every view of the scan, and records the screen-weighted primary and scatter at the panel. The scatter of the data is
Geant4's, averaged over 5 neighboring views (+-2 degrees) to lower its Monte Carlo noise. The primary is its
expectation with NCrystal's continuous-energy cross sections (what Geant4 uses below 2 eV), either ray-traced through
the exact cylinders ("exact"; the Geant4 primary tallies check it) or projected through the voxelized phantom of
neutron_recon.py by the reconstruction's projector ("voxel"), which leaves out the mismatch between round edges and
1 mm voxels: a Geant4 primary as quiet as the data's Poisson noise would take ~1e10 histories. The data are Poisson
counts of I0 (P + S).

Usage:
    python geant4_scan.py export <scene_dir>
    python geant4_scan.py run <scene_dir> <histories_per_view> <processes>
    python geant4_scan.py assemble <scene_dir> <out.npz> [exact|voxel]
"""

from __future__ import annotations

import glob
import os
import subprocess
import sys
import time

import numpy as np

from citrus.scatter_solver import Grid, Material, ParallelGeometry
from citrus.scatter_solver.neutron_library import (SCREENS, _BOLTZMANN_EV_PER_K, ROOM_TEMPERATURE_K, _amorphous_ncmat,
                                                   fluorapatite_ncmat, material_definition, maxwellian_spectrum,
                                                   neutron_mass_attenuation, neutron_material_configuration)
from citrus.utilities import view_angles

HERE = os.path.dirname(os.path.abspath(__file__))
RUN_BAT = os.path.join(HERE, "..", "neutron_mc", "geant4", "run.bat")

# ---- The scan of neutron_recon.py ---------------------------------------------------------------------------------
quartz = Material("quartz", 2.2, "SiO2")
apatite = Material("fluorapatite", 2.6, "Ca5P3O12F")
epoxy = Material("epoxy", 1.2, "C18H20O3")
MATERIALS = ("air", quartz, apatite, epoxy, "water")
matrix_radius, bone_center, bone_outer, bone_inner = 3.0, (0.6, 0.0), 1.6, 0.9
pore_center, pore_radius = (-1.8, 0.8), 0.3
delta_voxel, num_slices, num_det_channels, axis_detector_dist, num_views = 0.1, 16, 72, 4.0, 180
screen, screen_thickness_cm, lithium6_enrichment = "lithium_fluoride_zinc_sulfide", 0.005, 0.95
I0 = 2.0e4
n = round(2 * (matrix_radius + 0.4) / delta_voxel)
GRID = Grid(shape=(n, n, num_slices), delta_voxel=delta_voxel)
GEOMETRY = ParallelGeometry.from_grid(GRID, axis_detector_dist=axis_detector_dist, num_det_channels=num_det_channels,
                                      delta_det_channel=delta_voxel)
ANGLES = view_angles(num_views, GEOMETRY)
HEIGHT = num_slices * delta_voxel
# (mother, material, x, y, inner radius, outer radius): the sand cylinder holds the bone wall and the pore
CYLINDERS = ((-1, quartz, 0.0, 0.0, 0.0, matrix_radius),
             (0, apatite, bone_center[0], bone_center[1], bone_inner, bone_outer),
             (0, epoxy, pore_center[0], pore_center[1], 0.0, pore_radius))
KT_EV = _BOLTZMANN_EV_PER_K * ROOM_TEMPERATURE_K
_energies = maxwellian_spectrum()[0]
RANGE_EV = (_energies[0] * 1e3, _energies[-1] * 1e3)


def screen_depth(energy_ev: np.ndarray) -> np.ndarray:
    """Absorption depth Sigma_a(E) t of the screen at normal incidence (as citrus' neutron_screen_response)."""
    import NCrystal

    components, density = SCREENS[screen]
    mass_absorption = np.zeros(energy_ev.size)
    for configuration, fraction in components:
        configuration = configuration.format(enrichment=f"{lithium6_enrichment:.6g}",
                                             rest=f"{1 - lithium6_enrichment:.6g}")
        material = NCrystal.load(configuration)
        barn_to_mass = float(material.info.numberdensity) / float(material.info.density)
        mass_absorption += fraction * barn_to_mass * np.asarray(material.absorption.xsect(ekin=energy_ev))
    return density * mass_absorption * screen_thickness_cm


def export(scene_dir: str) -> None:
    """Write scene.txt and the NCMAT files of the in-memory materials."""
    os.makedirs(scene_dir, exist_ok=True)
    lines = [f"height {HEIGHT:.10g}", f"envelope_radius {matrix_radius + 0.2:.10g}",
             f"panel {GEOMETRY.num_det_rows} {GEOMETRY.num_det_channels} {GEOMETRY.delta_det_row:.10g} "
             f"{GEOMETRY.delta_det_channel:.10g} {GEOMETRY.det_row_offset:.10g} {GEOMETRY.det_channel_offset:.10g}",
             f"energy_ev {RANGE_EV[0]:.12g} {RANGE_EV[1]:.12g} {KT_EV:.12g}"]
    for mother, material, x, y, rmin, rmax in CYLINDERS:
        configuration = neutron_material_configuration(material, MATERIALS)
        name = configuration.split(";")[0]
        if name.startswith("citrus_"):  # in-memory NCMAT: write it where NCRYSTAL_DATA_PATH points
            text = fluorapatite_ncmat() if name == "citrus_fluorapatite.ncmat" else _amorphous_ncmat(
                material_definition(material, MATERIALS))
            with open(os.path.join(scene_dir, name), "w") as f:
                f.write(text)
        lines.append(f"cylinder {mother} {configuration} {x:.10g} {y:.10g} {rmin:.10g} {rmax:.10g}")
    for angle in ANGLES:
        vectors = [GEOMETRY.beam_direction(angle), *GEOMETRY.panel_axes(angle), GEOMETRY.panel_center(angle)]
        lines.append("view " + " ".join(f"{c:.15g}" for vec in vectors for c in vec))
    energy = np.geomspace(1e-6, 10.0, 401)
    lines += [f"screen {e:.10g} {t:.10g}" for e, t in zip(energy, screen_depth(energy))]
    with open(os.path.join(scene_dir, "scene.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"wrote {scene_dir}/scene.txt: {len(CYLINDERS)} cylinders, {len(ANGLES)} views")


def run(scene_dir: str, histories_per_view: int, processes: int) -> None:
    """Run the app in parallel processes, each over every view with its share of the histories and its own seed."""
    out_dir = os.path.join(scene_dir, "runs")
    os.makedirs(out_dir, exist_ok=True)
    share = -(-int(histories_per_view) // int(processes))
    env = dict(os.environ, APP="neutron_ct_g4")
    jobs = []
    for p in range(int(processes)):
        prefix = os.path.join(out_dir, f"chunk{p + 1:02d}")
        log = open(prefix + ".log", "w")
        jobs.append((subprocess.Popen(["cmd", "/c", RUN_BAT, scene_dir, str(share), str(1000 + p), prefix],
                                      stdout=log, stderr=subprocess.STDOUT, env=env), log))
    t0 = time.time()
    for job, log in jobs:
        job.wait()
        log.close()
    codes = [job.returncode for job, _ in jobs]
    print(f"{processes} processes x {share} histories per view done in {(time.time() - t0) / 60:.1f} min, "
          f"exit codes {sorted(set(codes))}")


def primary_ray_trace(sub_rays: int = 16, num_energies: int = 3000, geometry: ParallelGeometry = GEOMETRY,
                      angles: np.ndarray = ANGLES) -> np.ndarray:
    """Expected primary signal over the open beam, [V, Rd, Cd], through the exact cylinders with continuous-energy
    NCrystal attenuation and the screen response at normal incidence, for the scan's or another panel."""
    GEOMETRY, ANGLES = geometry, angles  # noqa: N806
    energy_ev = np.geomspace(*RANGE_EV, num_energies)
    weight = energy_ev * np.exp(-energy_ev / KT_EV) * np.gradient(energy_ev)
    weight *= 1.0 - np.exp(-screen_depth(energy_ev))
    weight /= weight.sum()
    attenuation = {}  # 1/cm per cylinder material at every energy
    for _, material, *_ in CYLINDERS:
        attenuation[material.name] = material.density * neutron_mass_attenuation(material, energy_ev * 1e-3, MATERIALS)
    rows, cols = GEOMETRY.num_det_rows, GEOMETRY.num_det_channels
    u = (np.arange(cols) - (cols - 1) / 2) * GEOMETRY.delta_det_channel - GEOMETRY.det_channel_offset
    du = (np.arange(sub_rays) + 0.5) / sub_rays - 0.5
    us = (u[:, None] + du[None, :] * GEOMETRY.delta_det_channel).ravel()  # [Cd * sub]

    def chord(cx, cy, r, b, uvec, center):
        # rays p = center + s u, direction b (in the x-y plane); distance of (cx, cy) from each ray
        px = center[0] + us * uvec[0] - cx
        py = center[1] + us * uvec[1] - cy
        along = px * b[0] + py * b[1]
        d2 = px * px + py * py - along * along
        return 2.0 * np.sqrt(np.clip(r * r - d2, 0.0, None))

    out = np.empty((len(ANGLES), rows, cols))
    for k, angle in enumerate(ANGLES):
        b = GEOMETRY.beam_direction(angle)
        uvec = GEOMETRY.panel_axes(angle)[0]
        center = GEOMETRY.panel_center(angle)
        lengths = {}
        sand = chord(0.0, 0.0, matrix_radius, b, uvec, center)
        outer = chord(*bone_center, bone_outer, b, uvec, center)
        inner = chord(*bone_center, bone_inner, b, uvec, center)
        pore = chord(*pore_center, pore_radius, b, uvec, center)
        lengths["quartz"] = sand - (outer - inner) - pore
        lengths["fluorapatite"] = outer - inner
        lengths["epoxy"] = pore
        tau = sum(lengths[m][:, None] * attenuation[m][None, :] for m in lengths)  # [rays, E]
        transmission = (np.exp(-tau) @ weight).reshape(cols, sub_rays).mean(1)
        out[k] = transmission[None, :]
    return out


def primary_voxels(num_energies: int = 3000) -> np.ndarray:
    """Expected primary signal over the open beam, [V, Rd, Cd], through the voxelized phantom of neutron_recon.py:
    each material's path length from the reconstruction's projector, continuous-energy NCrystal attenuation."""
    import torch

    from citrus.recon.mbir_bridge import forward_project, make_model

    energy_ev = np.geomspace(*RANGE_EV, num_energies)
    weight = energy_ev * np.exp(-energy_ev / KT_EV) * np.gradient(energy_ev)
    weight *= 1.0 - np.exp(-screen_depth(energy_ev))
    weight /= weight.sum()
    nr, nc, ns = GRID.shape
    x = (np.arange(nc) - (nc - 1) / 2) * delta_voxel
    y = (np.arange(nr) - (nr - 1) / 2) * delta_voxel
    X, Y = x[None, :], y[:, None]
    r = np.hypot(X, Y)
    r_bone = np.hypot(X - bone_center[0], Y - bone_center[1])
    r_pore = np.hypot(X - pore_center[0], Y - pore_center[1])
    label = np.zeros((nr, nc), dtype=int)
    label[r < matrix_radius] = 1
    label[(r_bone < bone_outer) & (r_bone >= bone_inner)] = 2
    label[r_pore < pore_radius] = 3
    model = make_model(GRID, GEOMETRY, ANGLES, device="cuda")
    tau = 0.0
    for k, (_, material, *_) in enumerate(CYLINDERS, start=1):
        rho = torch.tensor(np.repeat((label == k)[:, :, None], ns, 2) * material.density, dtype=torch.float32,
                           device="cuda")
        length = forward_project(model, rho).double().cpu().numpy()  # g/cm^2
        attenuation = neutron_mass_attenuation(material, energy_ev * 1e-3, MATERIALS)  # cm^2/g
        tau = tau + length[..., None] * attenuation
    return np.exp(-tau) @ weight


def assemble(scene_dir: str, out_path: str, primary_model: str = "exact", window: int = 2) -> None:
    """Sum the runs, check the ray-traced primary against Geant4's, and write the data set."""
    rows, cols, V = GEOMETRY.num_det_rows, GEOMETRY.num_det_channels, len(ANGLES)
    prefixes = sorted(p[:-len("_open.bin")] for p in glob.glob(os.path.join(scene_dir, "runs", "chunk*_open.bin")))
    primary = sum(np.fromfile(p + "_primary.bin").reshape(V, rows, cols) for p in prefixes)
    scatter = sum(np.fromfile(p + "_scatter.bin").reshape(V, rows, cols) for p in prefixes)
    open_signal = sum(np.fromfile(p + "_open.bin") for p in prefixes)  # [V]
    P_g4 = primary / open_signal[:, None, None]
    S_g4 = scatter / open_signal[:, None, None]
    S = np.stack([S_g4[max(0, k - window):k + window + 1].mean(0) for k in range(V)])
    P = primary_ray_trace()
    ratio = P_g4.sum() / P.sum()
    per_channel = P_g4.mean((0, 1)) / P.mean((0, 1))
    print(f"{len(prefixes)} runs; Geant4 / ray-traced primary: {ratio:.4f} overall, channels "
          f"{per_channel.min():.3f}-{per_channel.max():.3f}")
    if primary_model == "voxel":
        P = primary_voxels()
    print(f"scatter-to-primary ratio: median {np.median(S / P):.3f}, max {(S / P).max():.3f}")
    rng = np.random.default_rng(2026)
    Y = rng.poisson(I0 * (P + S)).astype(np.float32)
    np.savez(out_path, Y=Y, P=P.astype(np.float32), S=S.astype(np.float32), S_raw=S_g4.astype(np.float32),
             P_geant4=P_g4.astype(np.float32), angles=ANGLES, I0=I0, runs=len(prefixes), primary_model=primary_model)
    print("wrote", out_path)


if __name__ == "__main__":
    command = sys.argv[1]
    if command == "export":
        export(sys.argv[2])
    elif command == "run":
        run(sys.argv[2], int(float(sys.argv[3])), int(sys.argv[4]))
    elif command == "assemble":
        assemble(sys.argv[2], sys.argv[3], *sys.argv[4:5])
    else:
        raise SystemExit(__doc__)
