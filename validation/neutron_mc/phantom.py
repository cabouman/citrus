"""Phantom, beam and panel shared by the neutron Monte Carlo reference and the CITRUS run: a 5 cm cylinder of
quartz sand with a 2 cm fluorapatite core, along the rotation axis, in a room-temperature Maxwellian beam."""

from __future__ import annotations

import numpy as np

from citrus.scatter_solver import Material
from citrus.scatter_solver.geometry import Grid, ParallelGeometry
from citrus.scatter_solver.neutron_library import ROOM_TEMPERATURE_K, maxwellian_spectrum

MATERIALS = ("air", Material("quartz", 2.65, "SiO2"), Material("fluorapatite", 3.2, "Ca5P3O12F"))
GRID = Grid((24, 24, 16), 0.25)  # 6 x 6 x 4 cm
GEOMETRY = ParallelGeometry(5.0, num_det_rows=16, num_det_channels=32, delta_det_row=0.25, delta_det_channel=0.25)
ANGLE = 0.3
SPECTRUM = maxwellian_spectrum(ROOM_TEMPERATURE_K)
SPECTRUM_RANGE_EV = (SPECTRUM[0][0] * 1e3, SPECTRUM[0][-1] * 1e3)


def phantom_densities() -> np.ndarray:
    """[3, R, C, S] densities in g/cm^3 of air, quartz and fluorapatite (the order of MATERIALS)."""
    nr, nc, ns = GRID.shape
    dx, dy, _ = GRID.deltas
    y = (np.arange(nr) - (nr - 1) / 2) * dy
    x = (np.arange(nc) - (nc - 1) / 2) * dx
    r = np.hypot(y[:, None], x[None, :])
    rho = np.zeros((3, nr, nc, ns))
    body, core = r < 2.5, r < 1.0
    rho[0][~body] = 0.0012
    rho[1][body & ~core] = 2.2
    rho[2][core] = 2.6
    return rho


def source_energies_ev(rng, n: int) -> np.ndarray:
    """Energies in eV from the Maxwellian ``E exp(-E/kT)`` inside the tabulated range of SPECTRUM."""
    kt = 8.617333262e-5 * ROOM_TEMPERATURE_K
    low, high = SPECTRUM_RANGE_EV
    out = np.empty(0)
    while out.size < n:
        e = rng.gamma(2.0, kt, 2 * n)
        out = np.concatenate([out, e[(e >= low) & (e <= high)]])
    return out[:n]
