"""Write the phantom, beam and panel of ../phantom.py as a plain-text scene for the Geant4 app (neutron_g4.cc), and
the NCMAT files NCrystal needs on disk.

Usage: python export_phantom.py <out_dir>
"""

from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from citrus.scatter_solver.neutron_library import (_BOLTZMANN_EV_PER_K, ROOM_TEMPERATURE_K, fluorapatite_ncmat,  # noqa: E402
                                                   neutron_material_configuration)
from phantom import ANGLE, GEOMETRY, GRID, MATERIALS, SPECTRUM_RANGE_EV, phantom_densities  # noqa: E402


def base_configuration(material) -> str:
    """NCrystal configuration without the density (set per voxel run), with files named as on disk."""
    configuration = neutron_material_configuration(material, MATERIALS).split(";density=")[0]
    return "fluorapatite.ncmat" if configuration == "citrus_fluorapatite.ncmat" else configuration


if __name__ == "__main__":
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "fluorapatite.ncmat"), "w") as f:
        f.write(fluorapatite_ncmat())
    rho = phantom_densities()
    M, nr, nc, ns = rho.shape
    dx, dy, dz = GRID.deltas
    lines = [f"grid {nr} {nc} {ns} {dx:.10g} {dy:.10g} {dz:.10g}"]
    lines.append("beam " + " ".join(f"{c:.12g}" for c in GEOMETRY.beam_direction(ANGLE)))
    for name, axis in zip(("u", "v", "n"), GEOMETRY.panel_axes(ANGLE)):
        lines.append(f"{name} " + " ".join(f"{c:.12g}" for c in axis))
    lines.append("panel_center " + " ".join(f"{c:.12g}" for c in GEOMETRY.panel_center(ANGLE)))
    lines.append(f"panel {GEOMETRY.num_det_rows} {GEOMETRY.num_det_channels} {GEOMETRY.delta_det_row:.10g} "
                 f"{GEOMETRY.delta_det_channel:.10g} {GEOMETRY.det_row_offset:.10g} {GEOMETRY.det_channel_offset:.10g}")
    lines.append(f"axis_detector_dist {GEOMETRY.axis_detector_dist:.10g}")
    kt = _BOLTZMANN_EV_PER_K * ROOM_TEMPERATURE_K
    lines.append(f"energy_ev {SPECTRUM_RANGE_EV[0]:.12g} {SPECTRUM_RANGE_EV[1]:.12g} {kt:.12g}")
    lines.append(f"materials {M}")
    lines += [f"material {m} {base_configuration(entry)}" for m, entry in enumerate(MATERIALS)]
    # runs along z of one material at one density per (row, col)
    runs = []
    for r in range(nr):
        for c in range(nc):
            column = rho[:, r, c, :]  # [M, S]
            present = column > 0
            if (present.sum(0) > 1).any():
                raise ValueError("the Geant4 scene needs one material per voxel")
            label = np.where(present.any(0), present.argmax(0), -1)
            density = column.max(0)
            s0 = 0
            for s in range(1, ns + 1):
                if s == ns or label[s] != label[s0] or density[s] != density[s0]:
                    if label[s0] >= 0:
                        runs.append(f"{r} {c} {s0} {s} {label[s0]} {density[s0]:.10g}")
                    s0 = s
    lines.append(f"runs {len(runs)}")
    lines += runs
    with open(os.path.join(out, "scene.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"wrote {len(runs)} voxel runs to {out}")
