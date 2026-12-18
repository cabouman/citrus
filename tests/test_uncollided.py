"""Uncollided fluence and first-collision source (citrus/scatter_solver/uncollided.py): source collimation, Beer's
law, the first-collision source against a direct evaluation, linear-discontinuous restriction, the sampling correction
and the fused Triton kernel."""

import math
import os

import numpy as np
import pytest
import torch

from conftest import SPECTRUM_125KVP
from citrus.scatter_solver.geometry import ConeGeometry, Grid
from citrus.scatter_solver.ray_tracing import SiddonProjectors
from citrus.scatter_solver.source import SourceModel
from citrus.scatter_solver.uncollided import (first_collision_source_at_directions, primary_directions_to_voxels,
                                              restrict_to_linear_discontinuous_moments, uncollided_fluence)
from citrus.scatter_solver.cross_sections import synthetic_library

F64 = torch.float64
GRID = Grid(shape=(4, 6, 5), delta_voxel=1.0, voxel_slice_aspect=0.8)


def wide_geometry(**kw) -> ConeGeometry:
    base = dict(source_iso_dist=20.0, source_detector_dist=30.0, num_det_rows=10, num_det_channels=12,
                delta_det_row=2.0, delta_det_channel=2.0)
    base.update(kw)
    return ConeGeometry(**base)


# ---- source --------------------------------------------------------------------------------------

def test_source_angular_weight(device):
    geometry = wide_geometry(num_det_rows=4, num_det_channels=6, delta_det_row=1.0, delta_det_channel=1.0,
                             det_channel_offset=0.5)
    source = SourceModel()
    for angle in (0.0, 0.8):
        s = np.array(geometry.source_position(angle))
        u_hat, v_hat, n_hat = (np.array(a) for a in geometry.panel_axes(angle))
        pc = np.array(geometry.panel_center(angle))
        rng = np.random.default_rng(3)
        uv = rng.uniform(-5, 5, (200, 2))
        targets = pc[None] + uv[:, :1] * u_hat + uv[:, 1:] * v_hat
        dirs = targets - s
        dirs = np.concatenate([dirs, -dirs[:5], (u_hat + 0 * dirs[:1])])  # away from the panel / parallel
        w = source.angular_weight(torch.tensor(dirs, dtype=F64, device=device), geometry, angle).cpu().numpy()
        hu, hv = geometry.panel_half_extent()
        reference = np.concatenate([((np.abs(uv[:, 0] + 0.5) <= hu) & (np.abs(uv[:, 1]) <= hv)).astype(float),
                                    np.zeros(6)])
        np.testing.assert_array_equal(w, reference)
        assert 0 < reference.sum() < 200
    library = synthetic_library(3)
    assert torch.equal(SourceModel().per_group_strength(library), library.spectrum_fraction)


# ---- uncollided fluence ---------------------------------------------------------------------------

def test_primary_directions_to_voxels(device):
    geometry = wide_geometry()
    directions = primary_directions_to_voxels(GRID, geometry, 0.3, device, F64)
    assert directions.shape == (*GRID.shape, 3) and directions.device.type == device.type
    r = GRID.center_coordinates(device, F64)
    r0 = torch.tensor(geometry.source_position(0.3), dtype=F64, device=device)
    torch.testing.assert_close(torch.linalg.norm(directions, dim=-1), torch.ones(GRID.shape, dtype=F64, device=device))
    torch.testing.assert_close(torch.cross(directions, r - r0, dim=-1), torch.zeros_like(directions), atol=1e-12,
                               rtol=0)


def test_uncollided_fluence_vacuum_and_uniform(device):
    library = synthetic_library(4)
    geometry = wide_geometry()
    P = SiddonProjectors()
    source = SourceModel()
    r = GRID.center_coordinates(dtype=F64).numpy()
    s = np.array(geometry.source_position(0.0))
    dist = np.linalg.norm(r - s, axis=-1)
    f = library.spectrum_fraction.numpy()

    rho0 = torch.zeros(2, *GRID.shape, dtype=F64, device=device)
    phi0 = uncollided_fluence(library, rho0, GRID, geometry, 0.0, source, P)
    assert phi0.shape == (4, *GRID.shape) and phi0.dtype == F64
    np.testing.assert_allclose(phi0.cpu().numpy(), f[:, None, None, None] / dist[None] ** 2, rtol=1e-13)

    rho = torch.zeros(2, *GRID.shape, dtype=F64, device=device)
    rho[0] = 1.0
    phi = uncollided_fluence(library, rho, GRID, geometry, 0.0, source, P).cpu().numpy()
    Y2 = GRID.extent[1] / 2
    path = dist * (Y2 - r[..., 1]) / (geometry.source_iso_dist - r[..., 1])  # in-box path, entering via y = +Y/2
    mu = library.mu_t[0].numpy()
    reference = f[:, None, None, None] / dist[None] ** 2 * np.exp(-mu[:, None, None, None] * path[None])
    np.testing.assert_allclose(phi, reference, rtol=1e-12)


def _uniform_water_path(geometry: ConeGeometry, rho_w: float = 1.0):
    """(dist [R, C, S], in-box water path in g/cm^2 [R, C, S]) for a uniform water box at angle 0."""
    r = GRID.center_coordinates(dtype=F64).numpy()
    s = np.array(geometry.source_position(0.0))
    dist = np.linalg.norm(r - s, axis=-1)
    Y2 = GRID.extent[1] / 2
    return dist, rho_w * dist * (Y2 - r[..., 1]) / (geometry.source_iso_dist - r[..., 1])


def test_uncollided_fluence_polychromatic_beer_law(device):
    """(a) Within-group hardening: phi_uncollided[g] = sum_{E in g} w_E exp(-m(E) L) / r^2 exactly (float64), which
    exceeds the group-wise f_g exp(-mu_t,g L) / r^2 (Jensen: the group mean of exp(-m L) >= exp(-<m> L)); equal without
    spread."""
    geometry = wide_geometry()
    P = SiddonProjectors()
    rho = torch.zeros(2, *GRID.shape, dtype=F64, device=device)
    rho[0] = 1.3
    dist, path = _uniform_water_path(geometry, 1.3)
    for G, n, spread in ((4, 6, 0.6), (1, 24, 0.8), (3, 5, 0.0)):
        library = synthetic_library(G, num_fine_per_group=n, fine_spread=spread)
        phi = uncollided_fluence(library, rho, GRID, geometry, 0.0, SourceModel(), P)
        assert phi.shape == (G, *GRID.shape) and phi.dtype == F64
        phi = phi.cpu().numpy()
        w, m, fg = library.fine_weight.numpy(), library.fine_mu_t[0].numpy(), library.fine_group.numpy()
        # analytic polychromatic Beer's law, one voxel at a time
        for index in ((0, 0, 0), (2, 3, 1), (3, 5, 4)):
            for g in range(G):
                sel = fg == g
                reference = float(np.sum(w[sel] * np.exp(-m[sel] * path[index]))) / dist[index] ** 2
                assert phi[(g,) + index] == pytest.approx(reference, rel=1e-12), (G, spread, index, g)
        # vs the group-wise attenuation (the path this replaces)
        old = library.spectrum_fraction.numpy()[:, None, None, None] / dist[None] ** 2 * np.exp(
            -library.mu_t[0].numpy()[:, None, None, None] * path[None])
        if spread == 0.0:
            np.testing.assert_allclose(phi, old, rtol=1e-12)
        else:
            assert np.all(phi >= old * (1 - 1e-12)) and np.all(phi.sum(0) > old.sum(0) * (1 + 1e-4))
    # one group spanning the whole spectrum: phi_uncollided is the full fine-energy integral of the spectrum
    library1 = synthetic_library(1, num_fine_per_group=24, fine_spread=0.8)
    phi_uncollided1 = uncollided_fluence(library1, rho, GRID, geometry, 0.0, SourceModel(), P)[0].cpu().numpy()
    reference1 = np.einsum("e,e...->...", library1.fine_weight.numpy(),
                           np.exp(-library1.fine_mu_t[0].numpy()[:, None, None, None] * path[None])) / dist ** 2
    np.testing.assert_allclose(phi_uncollided1, reference1, rtol=1e-12)


def test_uncollided_fluence_two_materials_and_blocks(device):
    """Water + bone line integrals combine linearly per fine energy; the result is independent of the evaluation
    block size of cross_sections.group_transmission; float32 agrees with float64."""
    from citrus.scatter_solver.cross_sections import group_transmission

    geometry = wide_geometry()
    P = SiddonProjectors()
    library = synthetic_library(3, num_fine_per_group=5, fine_spread=0.5)
    g = torch.Generator().manual_seed(4)
    rho = torch.rand(2, *GRID.shape, generator=g, dtype=F64).to(device)
    phi = uncollided_fluence(library, rho, GRID, geometry, 0.2, SourceModel(), P)
    path = P.upstream_cumulative(rho, GRID, geometry, 0.2)  # [2, R, C, S] g/cm^2
    tau = torch.einsum("me,m...->e...", library.fine_mu_t.to(device), path)
    reference = torch.zeros_like(phi)
    for e in range(library.num_fine_energies):
        reference[int(library.fine_group[e])] += float(library.fine_weight[e]) * torch.exp(-tau[e])
    rel = GRID.center_coordinates(device, F64) - torch.tensor(geometry.source_position(0.2), dtype=F64, device=device)
    reference *= (SourceModel().angular_weight(rel, geometry, 0.2) / (rel * rel).sum(-1))[None]
    torch.testing.assert_close(phi, reference, rtol=1e-12, atol=0)
    for block in (1, 7, 1000):
        torch.testing.assert_close(group_transmission(library, path, block=block), group_transmission(library, path),
                                   rtol=1e-13, atol=0)
    phi32 = uncollided_fluence(library, rho.float(), GRID, geometry, 0.2, SourceModel(), P)
    assert phi32.dtype == torch.float32
    torch.testing.assert_close(phi32.double(), phi, rtol=2e-5, atol=1e-7 * float(phi.max()))


def test_uncollided_fluence_collimation(device):
    library = synthetic_library(2)
    geometry = wide_geometry(num_det_rows=2, num_det_channels=3, delta_det_row=1.5, delta_det_channel=1.5)
    P = SiddonProjectors()
    rho0 = torch.zeros(2, *GRID.shape, dtype=F64, device=device)
    phi = uncollided_fluence(library, rho0, GRID, geometry, 0.4, SourceModel(), P)
    rel = GRID.center_coordinates(device, F64) - torch.tensor(geometry.source_position(0.4), dtype=F64, device=device)
    phi_open = library.spectrum_fraction.to(device)[:, None, None, None] / (rel * rel).sum(-1)[None]  # vacuum, 1/r^2
    b = SourceModel().angular_weight(rel, geometry, 0.4)
    torch.testing.assert_close(phi, phi_open * b)
    assert 0 < b.sum() < b.numel()


# ---- first-collision source -----------------------------------------------------------------------

def test_fc_source_hand_evaluation(device):
    library = synthetic_library(4)
    geometry = wide_geometry()
    angle = 0.5
    g = torch.Generator().manual_seed(0)
    rho = torch.rand(2, *GRID.shape, dtype=F64, generator=g).to(device) + 0.1
    phi = torch.rand(4, *GRID.shape, dtype=F64, generator=g).to(device)
    directions = torch.nn.functional.normalize(torch.randn(5, 3, dtype=F64, generator=g), dim=-1).to(device)
    first_collision = first_collision_source_at_directions(library, rho, phi, GRID, geometry, angle, directions,
                                                           chunk=2)
    assert first_collision.shape == (5, 4, *GRID.shape)
    first_collision1 = first_collision_source_at_directions(library, rho, phi, GRID, geometry, angle, directions,
                                                            chunk=5)
    torch.testing.assert_close(first_collision, first_collision1)

    i, j, k = 1, 4, 3
    r = GRID.center_coordinates(dtype=F64)[i, j, k].numpy()
    s = np.array(geometry.source_position(angle))
    omega_uncollided = (r - s) / np.linalg.norm(r - s)
    eg = library.eta_grid.numpy()
    table = library.mu_s_eta.numpy()
    rv = rho[:, i, j, k].cpu().numpy()
    pv = phi[:, i, j, k].cpu().numpy()
    for kk in range(5):
        eta = float(omega_uncollided @ directions[kk].cpu().numpy())
        for go in range(4):
            tot = 0.0
            for gi in range(go + 1):
                for m in range(2):
                    tot += rv[m] * np.interp(eta, eg, table[m, gi, go]) * pv[gi]
            assert abs(first_collision[kk, go, i, j, k].item() - tot) < 1e-13 * max(1.0, abs(tot))


# ---- F -> C restriction ---------------------------------------------------------------------------

@pytest.mark.parametrize("shape,factor", [((4, 6, 8), 2), ((6, 6, 3), 3), ((4, 4, 4), 4)])
def test_restrict_reproduces_linear_fields(device, shape, factor):
    grid = Grid(shape=shape, delta_voxel=0.5, voxel_row_aspect=1.3)
    coarse = grid.coarsen(factor)
    g = torch.Generator().manual_seed(1)
    K, G = 2, 3
    coef = torch.randn(K, G, 4, *coarse.shape, dtype=F64, generator=g).to(device)  # [c, s_x, s_y, s_z]
    u = grid.local_coordinates_of_fine_in_coarse(factor, device, F64)
    R, C, S = grid.shape
    uy = u.repeat(R // factor)[:, None, None]
    ux = u.repeat(C // factor)[None, :, None]
    uz = u.repeat(S // factor)[None, None, :]

    def up(t):  # coarse [..., Rc, Cc, Sc] -> fine
        return t.repeat_interleave(factor, -3).repeat_interleave(factor, -2).repeat_interleave(factor, -1)

    field = up(coef[:, :, 0]) + up(coef[:, :, 1]) * ux + up(coef[:, :, 2]) * uy + up(coef[:, :, 3]) * uz
    mom = restrict_to_linear_discontinuous_moments(field, grid, factor)
    assert mom.shape == (K, G, 4, *coarse.shape)
    torch.testing.assert_close(mom, coef, rtol=0, atol=1e-12)

    # mean moment conserves the fine-grid integral
    torch.testing.assert_close(mom[:, :, 0].sum((-3, -2, -1)) * factor ** 3, field.sum((-3, -2, -1)))


def test_restrict_factor_one(device):
    f = torch.rand(2, *GRID.shape, dtype=F64, device=device)
    m = restrict_to_linear_discontinuous_moments(f, GRID, 1)
    assert m.shape == (2, 4, *GRID.shape)
    torch.testing.assert_close(m[:, 0], f)
    assert (m[:, 1:] == 0).all()
    with pytest.raises(ValueError):
        restrict_to_linear_discontinuous_moments(f, GRID, 4)


def test_uncollided_chain_float32_matches_float64(device):
    library = synthetic_library(3)
    geometry = wide_geometry()
    rho = torch.rand(2, *GRID.shape, dtype=F64, device=device)
    directions = torch.nn.functional.normalize(torch.tensor([[0.0, -1.0, 0.1], [0.4, -0.8, 0.0]], dtype=F64,
                                                            device=device),
                                               dim=-1)
    P = SiddonProjectors()
    out = {}
    for dtype in (torch.float32, F64):
        phi = uncollided_fluence(library, rho.to(dtype), GRID, geometry, 0.2, SourceModel(), P)
        first_collision = first_collision_source_at_directions(library, rho.to(dtype), phi, GRID, geometry, 0.2,
                                                               directions.to(dtype))
        out[dtype] = first_collision
        assert phi.dtype == dtype and first_collision.dtype == dtype and first_collision.device.type == device.type
    torch.testing.assert_close(out[torch.float32].double(), out[F64], rtol=1e-4, atol=1e-9)


# ---- fused Triton first-collision source (kernels/uncollided_kernels.py)
# -------------------------------------------------------------

def _first_collision_kernel_or_skip() -> torch.device:
    from citrus.scatter_solver.kernels import uncollided_kernels

    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    device = torch.device("cuda")
    ok, why = uncollided_kernels.kernel_usable(device)
    if not ok:
        pytest.skip(f"first-collision-source kernel unusable: {why}")
    return device


def _assert_rel(a: torch.Tensor, b: torch.Tensor, rel: float) -> float:
    """max |a - b| <= rel * max |b| (the relative-to-field-maximum metric of the kernel docs); returns the ratio."""
    scale = float(b.abs().max())
    err = float((a.double() - b.double()).abs().max()) / max(scale, 1e-30)
    assert err <= rel, f"max rel deviation {err:.2e} > {rel:.0e}"
    return err


@pytest.mark.parametrize("G", [4, 6])
@pytest.mark.parametrize("K", [1, 8, 13])
def test_fc_source_triton_matches_torch(G, K):
    """Triton path == PyTorch path to 1e-5 (relative to the field maximum, and elementwise rtol 1e-5) on random
    inputs: rho = 0 voxels (one material and both), directions exactly parallel / antiparallel to Omega_UC
    (eta = +-1, the table ends), an anisotropic grid with a slice offset, and an oblique view angle."""
    device = _first_collision_kernel_or_skip()
    library = synthetic_library(G, legendre_order=1, num_eta=401)
    grid = Grid(shape=(6, 9, 7), delta_voxel=0.7, voxel_row_aspect=1.2, voxel_slice_aspect=0.9,
                recon_slice_offset=0.4)
    geometry = wide_geometry()
    angle = 0.7
    g = torch.Generator().manual_seed(G * 100 + K)
    rho = torch.rand(2, *grid.shape, generator=g) * 2.0
    rho[0, :2] = 0.0  # water absent
    rho[:, :, 3] = 0.0  # vacuum column
    rho[1, 4, 5, :] = 0.0
    phi = torch.rand(G, *grid.shape, generator=g) + 0.01
    omega_uncollided = primary_directions_to_voxels(grid, geometry, angle, "cpu", torch.float32)
    directions = torch.nn.functional.normalize(torch.randn(K, 3, generator=g), dim=-1)
    if K >= 2:
        directions[0], directions[1] = omega_uncollided[1, 2, 3], -omega_uncollided[4, 6, 2]
    else:
        directions[0] = omega_uncollided[2, 2, 2]
    rho, phi, directions = rho.to(device), phi.to(device), directions.to(device)
    reference = first_collision_source_at_directions(library, rho, phi, grid, geometry, angle, directions, chunk=3,
                                                     backend="torch")
    out = first_collision_source_at_directions(library, rho, phi, grid, geometry, angle, directions, backend="triton")
    assert out.shape == reference.shape == (K, G, *grid.shape) and out.dtype == torch.float32
    _assert_rel(out, reference, 1e-5)
    torch.testing.assert_close(out, reference, rtol=1e-5, atol=1e-6 * float(reference.abs().max()))
    assert bool((out[:, :, :, 3] == 0).all())  # rho = 0 -> exactly 0
    out_auto = first_collision_source_at_directions(library, rho, phi, grid, geometry, angle, directions)
    assert torch.equal(out_auto, out)  # "auto" picks the kernel on CUDA float32


def test_fc_source_triton_hand_evaluation():
    """The kernel against the float64 reference of test_fc_source_hand_evaluation (float32 tolerance)."""
    device = _first_collision_kernel_or_skip()
    library = synthetic_library(4)
    geometry = wide_geometry()
    angle = 0.5
    g = torch.Generator().manual_seed(0)
    rho = torch.rand(2, *GRID.shape, dtype=F64, generator=g) + 0.1
    phi = torch.rand(4, *GRID.shape, dtype=F64, generator=g)
    directions = torch.nn.functional.normalize(torch.randn(5, 3, dtype=F64, generator=g), dim=-1)
    # float64 CPU reference
    reference = first_collision_source_at_directions(library, rho, phi, GRID, geometry, angle, directions)
    out = first_collision_source_at_directions(library, rho.float().to(device), phi.float().to(device), GRID, geometry,
                                               angle,
                                               directions.float().to(device), backend="triton")
    _assert_rel(out.cpu(), reference, 1e-6)


def test_fc_source_backend_dispatch(device):
    """float64 and CPU inputs use the PyTorch path under every backend; "torch" is the PyTorch path bit for bit;
    an unknown backend raises."""
    from citrus.scatter_solver.uncollided import _first_collision_source_torch

    library = synthetic_library(3)
    geometry = wide_geometry()
    rho = torch.rand(2, *GRID.shape, dtype=F64, device=device)
    phi = torch.rand(3, *GRID.shape, dtype=F64, device=device)
    directions = torch.nn.functional.normalize(torch.randn(4, 3, dtype=F64, device=device), dim=-1)
    reference = _first_collision_source_torch(library, rho, phi, GRID, geometry, 0.3, directions, chunk=2)
    for be in ("auto", "torch", "triton"):
        assert torch.equal(first_collision_source_at_directions(library, rho, phi, GRID, geometry, 0.3, directions,
                                                                chunk=2,
                                                                backend=be), reference)
    r32, p32, o32 = rho.float(), phi.float(), directions.float()
    assert torch.equal(first_collision_source_at_directions(library, r32, p32, GRID, geometry, 0.3, o32, chunk=2,
                                                            backend="torch"),
                       _first_collision_source_torch(library, r32, p32, GRID, geometry, 0.3, o32, chunk=2))
    with pytest.raises(ValueError):
        first_collision_source_at_directions(library, rho, phi, GRID, geometry, 0.3, directions, backend="cuda")


def test_fc_source_triton_kill_switch(monkeypatch):
    """CITRUS_DISABLE_TRITON=1 (read by the shared probe) sends "auto" to the PyTorch path and makes "triton" raise."""
    from citrus.scatter_solver.kernels import uncollided_kernels
    from citrus.scatter_solver.kernels import triton_utilities

    monkeypatch.setenv(triton_utilities.DISABLE_ENV_VAR, "1")
    monkeypatch.setattr(triton_utilities, "_PROBE", None)
    monkeypatch.setattr(uncollided_kernels, "_SELF_CHECK", {})
    ok, why = uncollided_kernels.kernel_usable(torch.device("cuda"))
    assert not ok and triton_utilities.DISABLE_ENV_VAR in why
    if torch.cuda.is_available():
        x = torch.rand(3, *GRID.shape, device="cuda")
        assert not uncollided_kernels.use_kernel(x, "auto")
        with pytest.raises(RuntimeError):
            uncollided_kernels.use_kernel(x, "triton")
    # monkeypatch restores triton_utilities._PROBE to its previous value (the real probe result) afterwards


def _first_collision_moment_sources(library, monkeypatch) -> tuple[torch.Tensor, torch.Tensor]:
    """solver.first_collision_moment_source (all sweep directions, linear-discontinuous moments, with the conservative
    sampling correction) of the 2 cm WLAB problem of test_scatter_solver.py, once with the fused Triton kernels (moments
    and quadrature sums) and once with the PyTorch path (forced by switching the fused kernels off and patching the
    source that uncollided.py resolves at call time)."""
    import functools

    from citrus.scatter_solver import uncollided as uncollided_module
    from citrus.scatter_solver.kernels import uncollided_kernels
    from citrus.scatter_solver.config import SolverConfig
    from citrus.scatter_solver.detector import csi_response, no_grid
    from citrus.utilities import wlab_geometry
    from citrus.utilities import wlab_phantom
    from citrus.scatter_solver.scatter_solver import ScatterSolver

    device = torch.device("cuda")
    grid = Grid((10, 16, 20), 2.0)
    config = SolverConfig(num_groups=library.num_groups, legendre_order=3, num_polar=4, num_azimuthal=8,
                          cone_num_polar=8,
                          cone_num_azimuthal=16, transport_cell_cm=4.0, direction_chunk=8)
    solver = ScatterSolver(library, config, wlab_geometry(), SiddonProjectors(),
                           csi_response(), no_grid(), device=device, dtype=torch.float32)
    rho = wlab_phantom(grid, device=device, dtype=torch.float32)
    f = solver.material_fields(rho, grid)
    phi_uncollided = solver.uncollided_fluence(f, 0.0)
    context = solver.sweep_context(f.grid_coarse)
    index = torch.arange(context.num_directions, device=device)
    original = uncollided_module.first_collision_source_at_directions
    out = {}
    for be in ("triton", "torch"):
        with monkeypatch.context() as mp:
            fn = functools.partial(original, backend=be)
            mp.setattr(uncollided_module, "first_collision_source_at_directions", fn)
            if be == "torch":
                mp.setattr(uncollided_kernels, "fused_kernels_usable", lambda *args, **kwargs: False)
            out[be] = solver.first_collision_moment_source(f, 0.0, phi_uncollided, context)(index)
    return out["triton"], out["torch"]


def test_fc_moment_source_triton_synthetic(monkeypatch):
    """End to end through solver.first_collision_moment_source (restricted linear-discontinuous moments; the sampling
    correction is computed from
    the same backend): Triton == PyTorch to 1e-5 on the 2 cm WLAB problem, synthetic library."""
    _first_collision_kernel_or_skip()
    tri, reference = _first_collision_moment_sources(synthetic_library(4, 5, num_materials=7), monkeypatch)
    assert tri.shape == reference.shape
    _assert_rel(tri, reference, 1e-5)


@pytest.mark.skipif(os.environ.get("CITRUS_SLOW_TESTS") != "1", reason="set CITRUS_SLOW_TESTS=1 (builds the "
                    "library, cached in the library cache)")
def test_fc_moment_source_triton_real_library(monkeypatch):
    """As the synthetic test, with the real G = 6 library (2001-point eta table, Rayleigh forward peak)."""
    from citrus.scatter_solver.config import SolverConfig
    from citrus.scatter_solver.scatter_solver import build_solver_library

    _first_collision_kernel_or_skip()
    library = build_solver_library(SolverConfig(num_groups=6, legendre_order=10), SPECTRUM_125KVP)
    tri, reference = _first_collision_moment_sources(library, monkeypatch)
    _assert_rel(tri, reference, 1e-5)


# ---- fused uses of the source: sweep moments, quadrature sums and the sampling correction
# -------------------------------------------------------------

def _pytorch_first_collision(monkeypatch):
    """Switch off the fused first-collision kernels and send the source to its PyTorch path (inside a monkeypatch
    context)."""
    import functools

    from citrus.scatter_solver import uncollided as uncollided_module
    from citrus.scatter_solver.kernels import uncollided_kernels

    monkeypatch.setattr(uncollided_kernels, "fused_kernels_usable", lambda *args, **kwargs: False)
    monkeypatch.setattr(uncollided_module, "first_collision_source_at_directions",
                        functools.partial(first_collision_source_at_directions, backend="torch"))


def _fused_case(pair: bool, factor: int, parallel: bool, seed: int):
    """A random float32 CUDA first-collision problem: seven materials with at most two per point (pair mode) or up to
    seven (dense mode), vacuum points, an anisotropic quadrature grid of 4 x 3 x 2 cells with ``factor`` points per axis
    and a slice offset, an adaptive transfer table, and a cone or parallel beam."""
    from citrus.scatter_solver.cross_sections import material_pairs
    from citrus.scatter_solver.geometry import ParallelGeometry

    device = torch.device("cuda")
    g = torch.Generator().manual_seed(seed)
    library = synthetic_library(6, legendre_order=1, num_eta=301, num_materials=7, angular_table_grid="adaptive")
    grid = Grid(shape=(4 * factor, 3 * factor, 2 * factor), delta_voxel=1.2 / factor, voxel_row_aspect=1.3,
                voxel_slice_aspect=0.8, recon_slice_offset=0.3)
    if parallel:
        geometry = ParallelGeometry(axis_detector_dist=10.0, num_det_rows=8, num_det_channels=8, delta_det_row=1.0,
                                    delta_det_channel=1.0)
    else:
        geometry = wide_geometry()
    if pair:
        rho = torch.zeros(7, *grid.shape)
        slots = torch.randint(0, 7, (2,) + tuple(grid.shape), generator=g)
        rho.scatter_(0, slots, torch.rand((2,) + tuple(grid.shape), generator=g) + 0.1)
    else:
        rho = torch.rand(7, *grid.shape, generator=g) * (torch.rand(7, *grid.shape, generator=g) > 0.4)
    rho[:, 0, 0] = 0.0  # vacuum points
    rho = rho.to(device)
    phi = (torch.rand(6, *grid.shape, generator=g) + 0.01).to(device)
    return library, rho, material_pairs(rho) if pair else None, phi, grid, geometry


@pytest.mark.parametrize("parallel", [False, True])
@pytest.mark.parametrize("factor", [1, 2, 3])
@pytest.mark.parametrize("pair", [True, False])
def test_fused_first_collision_moments_match_torch(pair, factor, parallel, monkeypatch):
    """first_collision_moments_at_directions: the fused kernel (source, sampling correction and linear-discontinuous
    restriction in one pass, no [K, G, rows, cols, slices] source) == the PyTorch composition to 1e-5, into a given
    ``out`` as well."""
    from citrus.scatter_solver.uncollided import (FirstCollisionSamplingCorrection,
                                                  first_collision_moments_at_directions)

    device = _first_collision_kernel_or_skip()
    library, rho, pairs, phi, grid, geometry = _fused_case(pair, factor, parallel, seed=10 * factor + parallel)
    angle = 0.7
    g = torch.Generator().manual_seed(factor)
    omega_uncollided = primary_directions_to_voxels(grid, geometry, angle, device, torch.float32)
    directions = torch.nn.functional.normalize(torch.randn(9, 3, generator=g), dim=-1).to(device)
    directions[0] = omega_uncollided[1, 2, 1]  # eta = 1 at one point: the table end
    scale = (torch.rand(6, *grid.shape, generator=g) + 0.5).to(device)
    beta = (2 * torch.rand(6, *grid.shape, generator=g) - 1).to(device)
    correction = FirstCollisionSamplingCorrection(scale, beta, omega_uncollided)

    def moments(out=None):
        return first_collision_moments_at_directions(library, rho, phi, grid, geometry, angle, directions, correction,
                                                     factor, pairs=pairs, out=out)

    fused = moments()
    out = torch.full_like(fused, float("nan"))
    assert moments(out) is out and torch.equal(out, fused)
    with monkeypatch.context() as mp:
        _pytorch_first_collision(mp)
        reference = moments()
        out = torch.full_like(fused, float("nan"))
        assert moments(out) is out and torch.equal(out, reference)
    assert fused.shape == reference.shape == (9, 6, 4, *grid.coarsen(factor).shape)
    _assert_rel(fused, reference, 1e-5)
    if factor > 1:
        _assert_rel(fused[:, :, 1:], reference[:, :, 1:], 1e-5)  # the slopes, relative to their own scale


@pytest.mark.parametrize("parallel", [False, True])
@pytest.mark.parametrize("pair", [True, False])
def test_fused_quadrature_sums_and_correction_match_torch(pair, parallel, monkeypatch):
    """The fused sums kernel accumulates I0, I1, I2 over 160 directions in float32 and the exact moments E0, E1; each
    equals its PyTorch counterpart (float64 accumulation) to 1e-5, and so do the sampling correction factors built on
    them (scale relative per point; beta absolute, i.e. relative to the unit factor 1 + beta mu, as in
    test_scatter_solver.test_fc_sampling_float32_accumulation)."""
    from citrus.scatter_solver.kernels import uncollided_kernels
    from citrus.scatter_solver.uncollided import (first_collision_exact_moments, first_collision_quadrature_sums,
                                                  first_collision_sampling_correction)

    device = _first_collision_kernel_or_skip()
    library, rho, pairs, phi, grid, geometry = _fused_case(pair, 2, parallel, seed=3 + parallel)
    angle = 0.4
    g = torch.Generator().manual_seed(7)
    directions = torch.nn.functional.normalize(torch.randn(160, 3, generator=g), dim=-1).to(device)
    weights = (torch.rand(160, generator=g) * 4 * math.pi / 80).to(device)
    args = (library, rho, phi, grid, geometry, angle, directions, weights)
    sums = first_collision_quadrature_sums(*args, pairs=pairs)
    sums_and_moments = uncollided_kernels.first_collision_sums(*args, pairs=pairs, exact_moments=True)
    correction = first_collision_sampling_correction(*args, pairs=pairs)
    with monkeypatch.context() as mp:
        _pytorch_first_collision(mp)
        reference_sums = first_collision_quadrature_sums(*args, pairs=pairs)
        reference_correction = first_collision_sampling_correction(*args, pairs=pairs)
    exact = first_collision_exact_moments(library, rho, phi.double(), l_max=1)
    assert sums.dtype == reference_sums.dtype == torch.float64
    assert sums.shape == reference_sums.shape == (3, 6, *grid.shape) and sums_and_moments.shape == (5, 6, *grid.shape)
    assert torch.equal(sums, sums_and_moments[:3].double())
    for n in range(3):
        _assert_rel(sums[n], reference_sums[n], 1e-5)
    for l in range(2):
        _assert_rel(sums_and_moments[3 + l], exact[l], 1e-5)
    assert float(((correction.scale - reference_correction.scale).abs() / reference_correction.scale.abs()).max()) < 1e-5
    assert float((correction.beta - reference_correction.beta).abs().max()) < 1e-5
    assert float(reference_correction.beta.abs().max()) > 1e-2  # the correction is not trivial
    assert torch.equal(correction.omega_uncollided, reference_correction.omega_uncollided)


def _narrow_band(library, diagonals: int):
    """The library without the transfer to ``diagonals`` or more groups below the incoming one, so the kernels' table
    holds ``diagonals`` diagonals instead of G."""
    import dataclasses

    G = library.num_groups
    below = torch.arange(G)[None, :] - torch.arange(G)[:, None]  # g_out - g_in
    keep = (below < diagonals).to(library.mu_s_eta.dtype)
    return dataclasses.replace(library, mu_s_eta=library.mu_s_eta * keep[None, :, :, None])


@pytest.mark.parametrize("one_material", ["half", "all"])
def test_fused_kernels_narrow_band_and_one_material_blocks(one_material, monkeypatch):
    """A transfer table that ends three groups below the incoming one (three diagonals stored instead of six) and a
    pair volume with one material per point in its first half of rows or everywhere (point blocks without a second
    material skip its table): the source, the sweep moments and the quadrature sums of the kernels == the PyTorch
    path to 1e-5."""
    from citrus.scatter_solver.cross_sections import material_pairs
    from citrus.scatter_solver.kernels import uncollided_kernels
    from citrus.scatter_solver.uncollided import (FirstCollisionSamplingCorrection,
                                                  first_collision_moments_at_directions,
                                                  first_collision_quadrature_sums)

    device = _first_collision_kernel_or_skip()
    library, rho, _, phi, grid, geometry = _fused_case(True, 2, False, seed=11)
    library = _narrow_band(library, 3)
    assert uncollided_kernels.prepared_table(library, device)[0].shape[2] == 3
    rows = grid.shape[0] // 2 if one_material == "half" else grid.shape[0]
    top = rho[:, :rows].max(dim=0, keepdim=True)  # the larger of the two materials of each point
    rho[:, :rows] = torch.zeros_like(rho[:, :rows]).scatter_(0, top.indices, top.values)
    pairs = material_pairs(rho)
    assert bool((pairs.density[1, :rows] == 0).all())
    assert bool((pairs.density[1] > 0).any()) == (one_material == "half")
    angle = 0.7
    g = torch.Generator().manual_seed(4)
    directions = torch.nn.functional.normalize(torch.randn(9, 3, generator=g), dim=-1).to(device)
    weights = (torch.rand(9, generator=g) * 4 * math.pi / 9).to(device)
    omega_uncollided = primary_directions_to_voxels(grid, geometry, angle, device, torch.float32)
    scale = (torch.rand(6, *grid.shape, generator=g) + 0.5).to(device)
    beta = (2 * torch.rand(6, *grid.shape, generator=g) - 1).to(device)
    correction = FirstCollisionSamplingCorrection(scale, beta, omega_uncollided)

    def sweep_parts():
        return (first_collision_moments_at_directions(library, rho, phi, grid, geometry, angle, directions,
                                                      correction, 2, pairs=pairs),
                first_collision_quadrature_sums(library, rho, phi, grid, geometry, angle, directions, weights,
                                                pairs=pairs))

    fused = sweep_parts()
    with monkeypatch.context() as mp:
        _pytorch_first_collision(mp)
        reference = sweep_parts()
    for a, b in zip(fused, reference):
        _assert_rel(a, b, 1e-5)
    source = first_collision_source_at_directions(library, rho, phi, grid, geometry, angle, directions, pairs=pairs,
                                                  backend="triton")
    _assert_rel(source, first_collision_source_at_directions(library, rho, phi, grid, geometry, angle, directions,
                                                             pairs=pairs, backend="torch"), 1e-5)


def _with_upscatter(library, fraction: float = 0.3):
    """The library with a share of each within-group transfer moved one group up in energy (``g_out = g_in - 1``), as
    thermal neutrons scatter, in both the moments and the angular table."""
    import dataclasses

    def shifted(x):
        out = x.clone()
        for g in range(1, library.num_groups):
            out[:, g, g - 1] += fraction * x[:, g, g]
        return out

    return dataclasses.replace(library, mu_s_l=shifted(library.mu_s_l), mu_s_eta=shifted(library.mu_s_eta))


def test_fused_kernels_with_upscatter(monkeypatch):
    """A transfer with upscatter (the kernels' table then holds diagonals above the incoming group too): the source,
    the sweep moments and the quadrature sums of the kernels == the PyTorch path to 1e-5."""
    from citrus.scatter_solver.cross_sections import has_upscatter
    from citrus.scatter_solver.kernels import uncollided_kernels
    from citrus.scatter_solver.uncollided import (FirstCollisionSamplingCorrection,
                                                  first_collision_moments_at_directions,
                                                  first_collision_quadrature_sums)

    device = _first_collision_kernel_or_skip()
    library, rho, pairs, phi, grid, geometry = _fused_case(True, 2, False, seed=13)
    library = _with_upscatter(library)
    table, _, _, _, upscatter = uncollided_kernels.prepared_table(library, device)
    assert has_upscatter(library) and upscatter == 1 and table.shape[2] > upscatter
    angle = 0.7
    g = torch.Generator().manual_seed(5)
    directions = torch.nn.functional.normalize(torch.randn(9, 3, generator=g), dim=-1).to(device)
    weights = (torch.rand(9, generator=g) * 4 * math.pi / 9).to(device)
    omega_uncollided = primary_directions_to_voxels(grid, geometry, angle, device, torch.float32)
    scale = (torch.rand(6, *grid.shape, generator=g) + 0.5).to(device)
    beta = (2 * torch.rand(6, *grid.shape, generator=g) - 1).to(device)
    correction = FirstCollisionSamplingCorrection(scale, beta, omega_uncollided)

    def sweep_parts():
        return (first_collision_moments_at_directions(library, rho, phi, grid, geometry, angle, directions,
                                                      correction, 2, pairs=pairs),
                first_collision_quadrature_sums(library, rho, phi, grid, geometry, angle, directions, weights,
                                                pairs=pairs))

    fused = sweep_parts()
    with monkeypatch.context() as mp:
        _pytorch_first_collision(mp)
        reference = sweep_parts()
    for a, b in zip(fused, reference):
        _assert_rel(a, b, 1e-5)
    source = first_collision_source_at_directions(library, rho, phi, grid, geometry, angle, directions, pairs=pairs,
                                                  backend="triton")
    _assert_rel(source, first_collision_source_at_directions(library, rho, phi, grid, geometry, angle, directions,
                                                             pairs=pairs, backend="torch"), 1e-5)
