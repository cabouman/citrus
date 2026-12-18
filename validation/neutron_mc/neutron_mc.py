"""Monte Carlo reference for the neutron scatter solver: a parallel neutron beam through a voxel phantom.

Delta tracking with the exact per-energy majorant, implicit capture and Russian roulette; collisions sample the
outgoing energy and angle from NCrystal (Bragg, incoherent and inelastic scattering together), so the reference
shares only the cross-section data with CITRUS, not the multigroup or angular discretization. Vacuum outside the
grid, an ideal counting panel.

Usage: python validation/neutron_mc/neutron_mc.py out.npz [histories]
"""

from __future__ import annotations

import sys
import time

import numpy as np

from citrus.scatter_solver.neutron_library import _NeutronMaterial, neutron_material_configuration
from phantom import ANGLE, GEOMETRY, GRID, MATERIALS, phantom_densities, source_energies_ev


def _exit_distance(p: np.ndarray, d: np.ndarray, half: np.ndarray) -> np.ndarray:
    """Distance along d from p (inside the box |x| <= half) to the box surface."""
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(d > 0, (half - p) / d, np.where(d < 0, (-half - p) / d, np.inf))
    return t.min(1)


def run(histories: int, batch: int = 200_000, seed: int = 1):
    import NCrystal

    rng = np.random.default_rng(seed)
    configurations = [neutron_material_configuration(m, MATERIALS) for m in MATERIALS]
    data = [_NeutronMaterial(c) for c in configurations]
    samplers = [NCrystal.createScatterIndependentRNG(c, seed + 7 * k) for k, c in enumerate(configurations)]
    rho = phantom_densities()  # [M, R, C, S] in material order of MATERIALS
    M = rho.shape[0]
    rho_max = rho.reshape(M, -1).max(1)
    dx, dy, dz = GRID.deltas
    nr, nc, ns = GRID.shape
    half = np.array([nc * dx, nr * dy, ns * dz]) / 2
    beam = np.array(GEOMETRY.beam_direction(ANGLE))
    u_hat, v_hat, n_hat = (np.array(a) for a in GEOMETRY.panel_axes(ANGLE))
    panel_center = np.array(GEOMETRY.panel_center(ANGLE))
    hu, hv = GEOMETRY.panel_half_extent()
    Rd, Cd = GEOMETRY.num_det_rows, GEOMETRY.num_det_channels
    scatter = np.zeros((Rd, Cd))
    primary = np.zeros((Rd, Cd))
    collisions = 0

    def score(image, p, d, w):
        t = ((panel_center - p) @ n_hat) / (d @ n_hat)
        ok = t > 0
        hit = p[ok] + t[ok, None] * d[ok]
        u = (hit - panel_center) @ u_hat + GEOMETRY.det_channel_offset
        v = (hit - panel_center) @ v_hat + GEOMETRY.det_row_offset
        col = np.floor((u + hu) / GEOMETRY.delta_det_channel).astype(np.int64)
        row = np.floor((v + hv) / GEOMETRY.delta_det_row).astype(np.int64)
        inside = (col >= 0) & (col < Cd) & (row >= 0) & (row < Rd)
        np.add.at(image, (row[inside], col[inside]), w[ok][inside])

    def sigmas(E_ev):  # [M, n] scattering and absorption in cm^2/g
        s = np.empty((M, E_ev.size))
        a = np.empty((M, E_ev.size))
        for m in range(M):
            s[m], a[m] = data[m].sigma(E_ev * 1e-3)
        return s, a

    done = 0
    while done < histories:
        n = min(batch, histories - done)
        done += n
        u0 = rng.uniform(-hu, hu, n) - GEOMETRY.det_channel_offset
        v0 = rng.uniform(-hv, hv, n) - GEOMETRY.det_row_offset
        upstream = GEOMETRY.axis_detector_dist + 2 * half.max()
        p = panel_center + u0[:, None] * u_hat + v0[:, None] * v_hat - upstream * beam
        # move to the grid box (or straight to the panel when the ray misses it)
        with np.errstate(divide="ignore", invalid="ignore"):
            t_in = np.where(beam != 0, np.minimum((-half - p) / beam, (half - p) / beam), -np.inf).max(1)
            t_out = np.where(beam != 0, np.maximum((-half - p) / beam, (half - p) / beam), np.inf).min(1)
        hits = t_in < t_out
        score(primary, p[~hits], np.broadcast_to(beam, (int((~hits).sum()), 3)), np.ones(int((~hits).sum())))
        p = p[hits] + (t_in[hits, None] + 1e-9) * beam
        d = np.broadcast_to(beam, p.shape).copy()
        E = source_energies_ev(rng, p.shape[0])
        w = np.ones(p.shape[0])
        scattered = np.zeros(p.shape[0], dtype=bool)
        while p.shape[0]:
            s, a = sigmas(E)
            majorant = rho_max @ (s + a)  # [n] 1/cm
            step = -np.log(rng.random(p.shape[0])) / majorant
            exit_t = _exit_distance(p, d, half)
            leaving = step >= exit_t
            if leaving.any():
                q = p[leaving] + exit_t[leaving, None] * d[leaving]
                sc = scattered[leaving]
                score(scatter, q[sc], d[leaving][sc], w[leaving][sc])
                score(primary, q[~sc], d[leaving][~sc], w[leaving][~sc])
            keep = ~leaving
            p, d, E, w, scattered, step = (x[keep] for x in (p, d, E, w, scattered, step))
            s, a = s[:, keep], a[:, keep]
            p = p + step[:, None] * d
            col = np.clip(np.floor(p[:, 0] / dx + nc / 2).astype(np.int64), 0, nc - 1)
            row = np.clip(np.floor(p[:, 1] / dy + nr / 2).astype(np.int64), 0, nr - 1)
            sl = np.clip(np.floor(p[:, 2] / dz + ns / 2).astype(np.int64), 0, ns - 1)
            local = rho[:, row, col, sl]  # [M, n]
            total = local * (s + a)  # [M, n]
            real = rng.random(p.shape[0]) * (rho_max[:, None] * (s + a)).sum(0) < total.sum(0)
            if not real.any():
                continue
            idx = np.flatnonzero(real)
            cumulative = np.cumsum(total[:, idx], 0)
            m = (rng.random(idx.size) * cumulative[-1] > cumulative).sum(0)  # collided material
            w[idx] *= s[m, idx] / (s[m, idx] + a[m, idx])  # implicit capture
            collisions += idx.size
            for k in range(M):
                sel = idx[m == k]
                if sel.size == 0:
                    continue
                e_out, mu = samplers[k].sampleScatterIsotropic(ekin=E[sel])
                E[sel] = np.asarray(e_out, dtype=np.float64)
                d[sel] = _rotate(d[sel], np.asarray(mu, dtype=np.float64), rng)
            scattered[idx] = True
            low = w < 0.05
            survive = rng.random(p.shape[0]) < 0.2
            w = np.where(low, np.where(survive, w / 0.2, 0.0), w)
            alive = w > 0
            p, d, E, w, scattered = (x[alive] for x in (p, d, E, w, scattered))
        print(f"{done}/{histories} histories, {collisions} collisions", flush=True)
    open_per_pixel = histories * GEOMETRY.delta_det_row * GEOMETRY.delta_det_channel / (4 * hu * hv)
    return scatter / open_per_pixel, primary / open_per_pixel


def _rotate(d: np.ndarray, mu: np.ndarray, rng) -> np.ndarray:
    """Directions at polar cosine mu (random azimuth) about d."""
    phi = rng.uniform(0, 2 * np.pi, mu.size)
    sin_t = np.sqrt(np.clip(1 - mu ** 2, 0, None))
    helper = np.where(np.abs(d[:, 2:3]) < 0.9, np.array([[0.0, 0.0, 1.0]]), np.array([[1.0, 0.0, 0.0]]))
    a = np.cross(d, helper)
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    b = np.cross(d, a)
    out = mu[:, None] * d + sin_t[:, None] * (np.cos(phi)[:, None] * a + np.sin(phi)[:, None] * b)
    return out / np.linalg.norm(out, axis=1, keepdims=True)


if __name__ == "__main__":
    out = sys.argv[1]
    histories = int(float(sys.argv[2])) if len(sys.argv) > 2 else 2_000_000
    t0 = time.time()
    scatter, primary = run(histories)
    np.savez(out, scatter=scatter, primary=primary, histories=histories)
    print(f"done in {time.time() - t0:.0f} s; scatter/open mean {scatter.mean():.4f}, primary/open mean "
          f"{primary.mean():.4f}")
