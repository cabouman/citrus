"""Tests of the neutron multigroup library builder (citrus/scatter_solver/neutron_library.py): the transfer moments
and angular tables carry the whole scattering cross section, thermal neutrons scatter up, the groups follow the
spectrum, the preview matches the built library, the cache round-trips, and a neutron library runs through the solver
and the hardening correction's tables.

Skipped when NCrystal is not installed (the ``neutron`` extra). The shared fixture is a coarse build (8 fine bins per
group, 2000 samples per bin) of the thermal spectrum of tests/data.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from conftest import SPECTRUM_THERMAL_NEUTRON

NCrystal = pytest.importorskip("NCrystal")

from citrus import CitrusConfig  # noqa: E402
from citrus.citrus import NEUTRON_MAX_REFERENCE_LINE_INTEGRAL, _linearization_tables  # noqa: E402
from citrus.scatter_solver import Grid, Material, ParallelGeometry, ScatterSolver, SolverConfig  # noqa: E402
from citrus.scatter_solver.cross_section_library import monoenergetic_spectrum  # noqa: E402
from citrus.scatter_solver.cross_sections import has_upscatter, synthetic_library  # noqa: E402
from citrus.scatter_solver.detector import ideal_counting_response, no_grid  # noqa: E402
from citrus.scatter_solver.neutron_library import (build_neutron_library, compute_neutron_library,  # noqa: E402
                                                   mass_attenuation_preview, neutron_group_edges)
from citrus.scatter_solver.ray_tracing import SiddonProjectors  # noqa: E402
from citrus.utilities import effective_energy, mass_attenuation_at  # noqa: E402

QUARTZ = Material("quartz", 2.65, "SiO2", neutron_data="stdlib::SiO2-alpha_sg154_AlphaQuartz.ncmat")
MATERIALS = ("air", "water", QUARTZ)
CONFIG = SolverConfig(particle="neutron", num_groups=4, legendre_order=3, num_polar=4, num_azimuthal=8,
                      num_eta_table=401, cone_num_polar=6, cone_num_azimuthal=12, transport_cell_cm=1.0,
                      quadrature_point_spacing_cm=0.5, max_source_iterations=8, materials=MATERIALS, dtype="float64")
COARSE = dict(bins_per_group=8, samples_per_energy=2000, bragg_subdivisions=16)


@pytest.fixture(scope="module")
def built():
    return compute_neutron_library(CONFIG, SPECTRUM_THERMAL_NEUTRON, **COARSE)


@pytest.fixture(scope="module")
def library(built):
    return built[0]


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
    assert library.particle == "neutron"


def test_build_info(built):
    """The diagnostics: the Bragg part is part of the scattering, and the materials are at room temperature."""
    library, info = built
    assert set(info.configurations) == set(library.materials) and abs(info.temperature_k - 293.6) < 1
    assert bool((info.sigma_bragg_group <= info.sigma_scatter_group * (1 + 1e-9)).all())
    assert float(info.sigma_bragg_group[library.materials.index("quartz")].max()) > 0


def test_groups():
    """The groups span a cold spectrum and upscatter at room temperature; explicit edges need num_groups + 1."""
    lam = np.linspace(0.5, 10.0, 400)  # a cold beam peaked at 2 Angstrom, from wavelength to energy
    flux = np.exp(-0.5 * ((lam - 2.0) / 0.8) ** 2)
    energy = 81.80420235e-6 / lam ** 2  # keV
    density = flux * lam / (2.0 * energy)
    edges = neutron_group_edges(CONFIG, (energy[::-1], density[::-1]), 293.6)
    assert edges.size == CONFIG.num_groups + 1 and bool((np.diff(edges) < 0).all())
    kt = 8.617333262e-8 * 293.6
    assert edges[0] >= 5 * kt and edges[-1] <= energy[density > 1e-4 * density.max()].min()
    with pytest.raises(ValueError, match="num_groups"):
        neutron_group_edges(SolverConfig(particle="neutron", num_groups=4, group_edges_kev=(1e-4, 1e-5)),
                            SPECTRUM_THERMAL_NEUTRON, 293.6)


def test_preview_matches_the_library(library):
    """The attenuation without a build equals the built library's at its effective energy, in library order."""
    energy, mass = mass_attenuation_preview(CONFIG, library.materials, SPECTRUM_THERMAL_NEUTRON, bins_per_group=8,
                                            bragg_subdivisions=16)
    assert energy == pytest.approx(effective_energy(library), rel=1e-12)
    assert np.allclose(mass, mass_attenuation_at(library, energy).numpy(), rtol=1e-12)
    attenuation = mass * library.nominal_density.numpy()
    assert bool((np.diff(attenuation) > 0).all())


def test_monoenergetic_line():
    """A one-node spectrum is a line: one group holds every source neutron, evaluated at the line's energy."""
    line = 2.5e-5
    library, _ = compute_neutron_library(CONFIG, monoenergetic_spectrum(line), **COARSE)
    assert float(library.spectrum_fraction.max()) == 1.0
    assert library.fine_energy.numel() == 1 and float(library.fine_energy[0]) == line


def test_cache_round_trip(tmp_path):
    """A cached library loads back equal, as a neutron library."""
    options = dict(COARSE, samples_per_energy=200)
    first = build_neutron_library(CONFIG, SPECTRUM_THERMAL_NEUTRON, str(tmp_path), **options)
    assert len(list(tmp_path.glob("neutron_mglib_*.pt"))) == 1
    second = build_neutron_library(CONFIG, SPECTRUM_THERMAL_NEUTRON, str(tmp_path), **options)
    assert second.particle == "neutron" and second.materials == first.materials
    assert torch.equal(second.mu_s_l, first.mu_s_l)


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


def test_linearization_tables_end_at_the_line_integral_cap(library):
    """The hardening correction's tables for neutrons end where the reference material's line integral reaches
    NEUTRON_MAX_REFERENCE_LINE_INTEGRAL, for water and for another reference material."""
    geometry = ParallelGeometry(4.0, num_det_rows=6, num_det_channels=10, delta_det_row=0.5, delta_det_channel=0.5)
    solver = ScatterSolver(library, CONFIG, geometry, SiddonProjectors(), ideal_counting_response(), no_grid(),
                           device="cpu", dtype=torch.float64)
    grid = Grid((300, 300, 6), 0.5)  # a diagonal past the cap of both materials
    energy = effective_energy(library)
    for material in ("water", "quartz"):
        tables = _linearization_tables(CitrusConfig(reference_material=material), solver, grid)
        index = library.materials.index(material)
        attenuation = float(mass_attenuation_at(library, energy)[index] * library.nominal_density[index])
        assert tables["material"] == material
        assert tables["max_thickness_cm"] == pytest.approx(NEUTRON_MAX_REFERENCE_LINE_INTEGRAL / attenuation)
