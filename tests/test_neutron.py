"""Neutron libraries (citrus/scatter_solver/neutron_library.py): the transfer moments and angular tables carry the
whole scattering cross section, thermal neutrons scatter up, the Bragg part follows the reflection list, the screens
count absorbed neutrons, and a neutron library runs through the solver."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

NCrystal = pytest.importorskip("NCrystal")

from citrus.scatter_solver import Material, SolverConfig  # noqa: E402
from citrus.scatter_solver.cross_sections import has_upscatter, synthetic_library  # noqa: E402
from citrus.scatter_solver.detector import ideal_counting_response, no_grid  # noqa: E402
from citrus.scatter_solver.geometry import Grid, ParallelGeometry  # noqa: E402
from citrus.scatter_solver.neutron_library import (  # noqa: E402
    compute_neutron_library, fluorapatite_ncmat, maxwellian_spectrum, neutron_group_edges, neutron_screen_response,
    wavelength_spectrum)
from citrus.scatter_solver.ray_tracing import SiddonProjectors  # noqa: E402
from citrus.scatter_solver.scatter_solver import ScatterSolver  # noqa: E402

MATERIALS = ("air", "water", Material("quartz", 2.65, "SiO2"))
CONFIG = SolverConfig(particle="neutron", num_groups=4, legendre_order=3, num_polar=4, num_azimuthal=8,
                      num_eta_table=401, cone_num_polar=6, cone_num_azimuthal=12, transport_cell_cm=1.0,
                      quadrature_point_spacing_cm=0.5, max_source_iterations=8, materials=MATERIALS, dtype="float64")


@pytest.fixture(scope="module")
def library():
    return compute_neutron_library(CONFIG, maxwellian_spectrum(), bins_per_group=8, samples_per_energy=2000,
                                   bragg_subdivisions=16)


def test_transfer_carries_the_scattering_cross_section(library):
    """Summed over outgoing groups, the l = 0 moments are mu_t - mu_a, and the angular table integrates to them."""
    mu_s = (library.mu_t - library.mu_pe).numpy()
    moments = library.mu_s_l.numpy()
    assert np.allclose(moments[..., 0].sum(2), mu_s, rtol=1e-6)
    eta = library.eta_grid.numpy()
    width = np.full(eta.size, eta[1] - eta[0])
    width[[0, -1]] /= 2
    table = 2 * math.pi * (library.mu_s_eta.numpy() * width).sum(-1)
    assert np.allclose(table, moments[..., 0], rtol=1e-6, atol=1e-12)


def test_thermal_neutrons_scatter_up(library):
    """Water at room temperature sends neutrons up in energy; photon libraries only scatter down."""
    w = library.materials.index("water")
    assert float(torch.tril(library.mu_s_l[w, :, :, 0], -1).sum()) > 0
    assert has_upscatter(library) and not has_upscatter(synthetic_library(3, 3, num_materials=7))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_fused_kernels_with_upscatter(library, monkeypatch):
    """The fused first-collision kernels, whose tables then hold the upscatter diagonals too, follow the PyTorch
    path."""
    from citrus.scatter_solver.kernels import uncollided_kernels

    table, _, _, _, upscatter = uncollided_kernels.prepared_table(library, torch.device("cuda"))
    assert upscatter > 0 and table.shape[2] > upscatter
    grid = Grid((12, 12, 8), 0.5)
    rho = torch.zeros(3, 12, 12, 8)
    x = (torch.arange(12) - 5.5) * 0.5
    inside = (x[:, None] ** 2 + x[None, :] ** 2) < 2.0 ** 2
    order = {name: k for k, name in enumerate(library.materials)}
    rho[order["air"]][~inside] = 0.0012
    rho[order["quartz"]][inside] = 2.2
    geometry = ParallelGeometry(5.0, num_det_rows=8, num_det_channels=16, delta_det_row=0.5, delta_det_channel=0.5)
    images = []
    for fused in (True, False):
        if not fused:
            monkeypatch.setattr(uncollided_kernels, "kernel_supports", lambda *args, **kwargs: False)
        solver = ScatterSolver(library, CONFIG, geometry, SiddonProjectors(), ideal_counting_response(), no_grid(),
                               device="cuda", dtype=torch.float32)
        images.append(solver.solve_view(rho.cuda(), grid, 0.4).scatter["signal"].double())
    assert torch.allclose(images[0], images[1], rtol=1e-4), float(((images[0] - images[1]) / images[1]).abs().max())


def test_bragg_part_of_quartz():
    """The coherent elastic cross section built from the reflection list matches NCrystal's."""
    quartz = NCrystal.load("stdlib::SiO2-alpha_sg154_AlphaQuartz.ncmat;comp=coh_elas")
    from citrus.scatter_solver.neutron_library import _NeutronMaterial

    data = _NeutronMaterial("stdlib::SiO2-alpha_sg154_AlphaQuartz.ncmat")
    wavelength = np.array([1.0, 1.8, 3.0, 6.0])
    sigma, cosine = data.bragg(wavelength)
    expected = np.asarray(quartz.scatter.xsect(wl=wavelength)) * data.barn_to_mass
    assert np.allclose(sigma.sum(1), expected, rtol=1e-6)
    assert bool((np.abs(cosine) <= 1).all())


def test_fluorapatite_structure():
    """Fluorapatite has 42 atoms in its cell and about 3.2 g/cm^3."""
    NCrystal.registerInMemoryFileData("test_fluorapatite.ncmat", fluorapatite_ncmat())
    info = NCrystal.createInfo("test_fluorapatite.ncmat")
    assert info.structure_info["n_atoms"] == 42
    assert abs(info.density - 3.20) < 0.02


def test_spectra_and_groups():
    """A wavelength spectrum keeps its neutron count in energy, and the groups span it and room-temperature
    upscatter."""
    lam = np.linspace(0.5, 10.0, 400)
    flux = np.exp(-0.5 * ((lam - 2.0) / 0.8) ** 2)
    energy, density = wavelength_spectrum(lam, flux)
    trapezoid = getattr(np, "trapezoid", None) or np.trapz
    assert np.isclose(trapezoid(density, energy), trapezoid(flux, lam), rtol=5e-3)
    edges = neutron_group_edges(CONFIG, (energy, density))
    assert edges.size == CONFIG.num_groups + 1 and bool((np.diff(edges) < 0).all())
    assert edges[0] >= 5 * 8.617e-5 * 293 * 1e-3 and edges[-1] <= energy[density > 1e-4 * density.max()][0]


def test_screen_response():
    """A converter screen absorbs fewer neutrons at higher energy and more at oblique incidence."""
    response = neutron_screen_response("lithium_fluoride_zinc_sulfide", 0.005)
    table = response.response.numpy()
    assert bool((np.diff(table[:, 0]) < 0).all()) and bool((np.diff(table[200]) > 0).all())
    assert 0 < table.min() and table.max() <= 1


def test_neutron_solve(library):
    """A neutron library runs through the solver on the PyTorch path: positive, finite scatter, below the open field
    (3 cm of water stops nearly every thermal neutron of the primary)."""
    grid = Grid((8, 8, 6), 0.5)
    rho = torch.zeros(3, 8, 8, 6, dtype=torch.float64)
    x = (torch.arange(8, dtype=torch.float64) - 3.5) * 0.5
    inside = (x[:, None] ** 2 + x[None, :] ** 2) < 1.5 ** 2
    order = {name: k for k, name in enumerate(library.materials)}
    rho[order["air"]][~inside] = 0.0012
    rho[order["water"]][inside] = 1.0
    geometry = ParallelGeometry(4.0, num_det_rows=6, num_det_channels=10, delta_det_row=0.5, delta_det_channel=0.5)
    solver = ScatterSolver(library, CONFIG, geometry, SiddonProjectors(), ideal_counting_response(), no_grid(),
                           device="cpu", dtype=torch.float64)
    result = solver.solve_view(rho, grid, 0.2)
    scatter, primary = result.scatter["signal"], result.primary["signal"]
    assert bool(torch.isfinite(scatter).all()) and float(scatter.min()) > 0
    open_field = solver.open_field_signal(0.2)
    assert float((scatter / open_field).max()) < 0.5 and float((primary / open_field).min()) < 0.01
