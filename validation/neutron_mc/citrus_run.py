"""CITRUS scatter and primary of the Monte Carlo phantom (phantom.py), relative to the open field.

Usage: python validation/neutron_mc/citrus_run.py out.npz [device] [legendre_order] [num_groups] [dtype]
"""

from __future__ import annotations

import sys
import time

import numpy as np
import torch

from citrus.scatter_solver import SolverConfig
from citrus.scatter_solver.detector import ideal_counting_response, no_grid
from citrus.scatter_solver.ray_tracing import SiddonProjectors
from citrus.scatter_solver.scatter_solver import ScatterSolver, build_solver_library
from phantom import ANGLE, GEOMETRY, GRID, MATERIALS, SPECTRUM, phantom_densities

if __name__ == "__main__":
    out = sys.argv[1]
    device = sys.argv[2] if len(sys.argv) > 2 else "cpu"
    L = int(sys.argv[3]) if len(sys.argv) > 3 else 7
    G = int(sys.argv[4]) if len(sys.argv) > 4 else 8
    dtype = sys.argv[5] if len(sys.argv) > 5 else "float64"
    config = SolverConfig(particle="neutron", num_groups=G, legendre_order=L, num_polar=max(8, L + 1),
                          num_azimuthal=max(16, 2 * L + 1), transport_cell_cm=0.5, quadrature_point_spacing_cm=0.25,
                          max_source_iterations=30, source_iteration_tolerance=1e-4, materials=MATERIALS,
                          dtype=dtype)
    t0 = time.time()
    library = build_solver_library(config, SPECTRUM)
    names = [m if isinstance(m, str) else m.name for m in MATERIALS]
    rho = phantom_densities()[[names.index(n) for n in library.materials]]
    solver = ScatterSolver(library, config, GEOMETRY, SiddonProjectors(), ideal_counting_response(), no_grid(),
                           device=device, dtype=getattr(torch, dtype))
    result = solver.solve_view(torch.tensor(rho, dtype=getattr(torch, dtype)), GRID, ANGLE)
    open_field = solver.open_field_signal(ANGLE)
    scatter = (result.scatter["signal"] / open_field).double().cpu().numpy()
    primary = (result.primary["signal"] / open_field).double().cpu().numpy()
    np.savez(out, scatter=scatter, primary=primary)
    print(f"done in {time.time() - t0:.0f} s; scatter/open mean {scatter.mean():.4f}, primary/open mean "
          f"{primary.mean():.4f}")
