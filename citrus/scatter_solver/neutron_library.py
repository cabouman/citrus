"""Build the multigroup cross-section library of the scatter solver for thermal and cold neutrons.

:func:`build_neutron_library` fills the same :class:`~citrus.scatter_solver.cross_sections.MultigroupLibrary` as the
photon builder (``cross_section_library``), so the transport, the uncollided rays, the scatter image and the CITRUS
loop run unchanged; ``SolverConfig(particle="neutron")`` selects it. The data come from NCrystal through
``neutron_data``. Neutrons scatter up as well as down in energy, so the transfer has entries above and below the
diagonal. Energies are in keV, as in the photon libraries (25 meV is 2.5e-5 keV); docs/source/design_notes.rst,
"Neutron library", describes the build.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import warnings
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import torch

from .config import SolverConfig
from .cross_section_library import (_TWO_PI, _Spectrum, check_material_order, default_cache_dir, group_of_energy,
                                    legendre_table, spectrum_arrays)
from .cross_sections import Material, MultigroupLibrary, check_material_names, material_definition
from .neutron_data import NCrystalMaterial, neutron_material_configuration

__all__ = [
    "NeutronBuildInfo",
    "UPSCATTER_HEADROOM_KT",
    "SPECTRUM_TAIL",
    "neutron_group_edges",
    "sort_neutron_materials",
    "mass_attenuation_preview",
    "compute_neutron_library",
    "build_neutron_library",
]

# 1 (citrus 0.30.0): first neutron library. 2: materials sorted at the effective energy, the Maxwellian of the
# materials' temperature in groups the source does not reach, the library's particle field
_BUILD_VERSION = "citrus-neutron-2"
_BOLTZMANN_KEV_PER_K = 8.617333262e-8
UPSCATTER_HEADROOM_KT = 5.0  # the top group edge reaches at least this many kT of the materials' temperature
SPECTRUM_TAIL = 1e-4  # the groups span the spectrum where its density exceeds this fraction of its largest value


# =============================================================================================
# Materials
# =============================================================================================

def _is_catalogue(name, density, composition) -> bool:
    """Return whether (name, density, composition) is a catalogue entry.

    Args:
        name (str): material name.
        density (float): nominal density in g/cm^3.
        composition (str): composition formula.

    Returns:
        bool: True for a copy of a ``MATERIAL_CATALOGUE`` entry.
    """
    try:
        return Material(name, density, composition).is_catalogue_entry()
    except ValueError:
        return False


def _reference_entries(config: SolverConfig, materials) -> tuple:
    """Return the reference materials as catalogue names or ``Material`` entries.

    Args:
        config (SolverConfig): uses materials.
        materials (Sequence or None): catalogue names, ``Material`` entries or (name, density, composition) triples
            (a triple of a ``Material`` of ``config.materials`` keeps its neutron data); None for ``config.materials``.

    Returns:
        tuple: the entries, in the given order.
    """
    if materials is None:
        return check_material_names(config.materials)
    out = []
    for m in materials:
        if isinstance(m, (tuple, list)):
            name, density, composition = m[:3]
            known = [e for e in config.materials if isinstance(e, Material) and e.name == name]
            m = known[0] if known else (name if isinstance(name, str) and _is_catalogue(name, density, composition)
                                        else Material(name, density, composition))
        out.append(m)
    return check_material_names(out, minimum=1)


def _materials_data(config: SolverConfig, entries: Sequence, seed: int = 12345) -> list[NCrystalMaterial]:
    """Return the NCrystal data of reference materials, material m sampled with ``seed + m``.

    Args:
        config (SolverConfig): uses materials (definitions of the names).
        entries (Sequence): catalogue names or ``Material`` entries.
        seed (int, optional): seed of the first material's sampling. Defaults to 12345.

    Returns:
        list[NCrystalMaterial]: the data, in the order of ``entries``.
    """
    return [NCrystalMaterial(neutron_material_configuration(e, config.materials), seed=int(seed) + m)
            for m, e in enumerate(entries)]


def _temperature(data: Sequence[NCrystalMaterial]) -> float:
    """Return the temperature of the materials in K: the highest of their NCrystal temperatures.

    Args:
        data (Sequence[NCrystalMaterial]): the materials' data.

    Returns:
        float: temperature in K.
    """
    return max(d.temperature_k for d in data)


# =============================================================================================
# Spectrum and groups
# =============================================================================================

def _spectrum_support(density: _Spectrum) -> tuple[float, float]:
    """Return the energies between which the spectrum density exceeds ``SPECTRUM_TAIL`` of its largest value.

    Args:
        density (_Spectrum): the spectrum.

    Returns:
        (float, float): low and high energies in keV (both the line's energy for a line).
    """
    if density.monoenergetic:
        return float(density.energies[0]), float(density.energies[0])
    above = np.flatnonzero(density.weights > SPECTRUM_TAIL * density.weights.max())
    return float(density.energies[above[0]]), float(density.energies[above[-1]])


def neutron_group_edges(config: SolverConfig, spectrum: tuple[np.ndarray, np.ndarray],
                        temperature_k: float) -> np.ndarray:
    """Return the group edges in keV, descending: ``config.group_edges_kev``, or the "log" rule over the spectrum.

    Without explicit edges, ``config.num_groups`` geometrically spaced groups run from the low end of the spectrum to
    the higher of its high end and ``UPSCATTER_HEADROOM_KT`` kT of the materials, where scattering in the object sends
    neutrons up to. The photon rules of ``group_edges_method`` and ``energy_min_kev`` do not apply.

    Args:
        config (SolverConfig): uses num_groups and group_edges_kev.
        spectrum (tuple[np.ndarray, np.ndarray]): (energies [K] in keV, neutron density per keV [K]); one node is a
            monoenergetic line.
        temperature_k (float): temperature of the materials in K.

    Returns:
        np.ndarray: [G+1] edges in keV, descending.
    """
    G = int(config.num_groups)
    if config.group_edges_kev is not None:
        edges = np.asarray(config.group_edges_kev, dtype=np.float64)
        if edges.size != G + 1 or np.any(np.diff(edges) >= 0) or not edges[-1] > 0:
            raise ValueError("group_edges_kev must be strictly descending and positive with num_groups+1 entries")
        return edges
    low, high = _spectrum_support(_Spectrum(*spectrum_arrays(spectrum)))
    high = max(high, UPSCATTER_HEADROOM_KT * _BOLTZMANN_KEV_PER_K * float(temperature_k))
    low = min(low, high / 1.5)
    return np.geomspace(high * 1.0001, low * 0.9999, G + 1)


def _log_fine_grid(edges: np.ndarray, bins_per_group: int
                   ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Cut every group into geometrically spaced fine bins; no bin straddles a group edge.

    Neutron groups span decades of energy, so the bins are equal in log E rather than in E as in the photon
    ``cross_section_library.fine_energy_grid``.

    Args:
        edges (np.ndarray): [G+1] group edges in keV, descending.
        bins_per_group (int): fine bins per group.

    Returns:
        (np.ndarray, np.ndarray, np.ndarray, np.ndarray): bin centers (geometric) [K] in keV, group index [K] int64,
        lower edges [K] and upper edges [K] in keV, ordered by group and then by ascending energy.
    """
    centers, groups, lows, highs = [], [], [], []
    for g in range(edges.size - 1):
        b = np.geomspace(edges[g + 1], edges[g], int(bins_per_group) + 1)
        centers.append(np.sqrt(b[:-1] * b[1:]))
        lows.append(b[:-1])
        highs.append(b[1:])
        groups.append(np.full(int(bins_per_group), g, dtype=np.int64))
    return np.concatenate(centers), np.concatenate(groups), np.concatenate(lows), np.concatenate(highs)


def _maxwellian_bin_integrals(low_kev: np.ndarray, high_kev: np.ndarray, temperature_k: float) -> np.ndarray:
    """Return the integrals of the normalized Maxwellian flux spectrum ``E exp(-E / kT) / (kT)^2`` over energy bins.

    Args:
        low_kev (np.ndarray): lower bin edges in keV.
        high_kev (np.ndarray): upper bin edges in keV.
        temperature_k (float): temperature in K.

    Returns:
        np.ndarray: the integrals, same shape as the edges.
    """
    kt = _BOLTZMANN_KEV_PER_K * float(temperature_k)
    cumulative = lambda e: 1.0 - (1.0 + e / kt) * np.exp(-e / kt)  # noqa: E731
    return cumulative(high_kev) - cumulative(low_kev)


def _fine_bins(config: SolverConfig, spectrum: tuple[np.ndarray, np.ndarray], temperature_k: float,
               bins_per_group: int) -> tuple:
    """Return the group edges, the fine bins and the source neutrons per bin of a build.

    Args:
        config (SolverConfig): uses num_groups and group_edges_kev.
        spectrum (tuple[np.ndarray, np.ndarray]): (energies [K] in keV, neutron density per keV [K]).
        temperature_k (float): temperature of the materials in K.
        bins_per_group (int): fine bins per group.

    Returns:
        tuple: edges [G+1], energies [K] (a monoenergetic line's bin at the line), group index [K], lower and upper
        bin edges [K] in keV, and the source neutrons per bin [K].
    """
    density = _Spectrum(*spectrum)
    edges = neutron_group_edges(config, spectrum, temperature_k)
    E, groups, low, high = _log_fine_grid(edges, bins_per_group)
    E = density.place_line(E, low, high)
    per_bin = density.cumulative_integral(high) - density.cumulative_integral(low)
    if not per_bin.sum() > 0:
        raise ValueError("the spectrum has no neutrons inside the group structure")
    return edges, E, groups, low, high, per_bin


def _effective_energy(E: np.ndarray, per_bin: np.ndarray) -> float:
    """Return the spectrum-mean energy ``sum_e w_e E_e / sum_e w_e`` of the fine bins (``effective_energy`` of the
    built library).

    Args:
        E (np.ndarray): [K] fine bin energies in keV.
        per_bin (np.ndarray): [K] source neutrons per bin.

    Returns:
        float: energy in keV.
    """
    return float((per_bin * E).sum() / per_bin.sum())


def _sub_energies(E: np.ndarray, low: np.ndarray, high: np.ndarray, subdivisions: int) -> np.ndarray:
    """Return the energies inside each fine bin over which its cross sections are averaged (a line's bin: the line).

    Args:
        E (np.ndarray): [K] fine bin energies in keV (a monoenergetic line's bin at the line).
        low (np.ndarray): [K] lower bin edges in keV.
        high (np.ndarray): [K] upper bin edges in keV.
        subdivisions (int): energies per bin.

    Returns:
        np.ndarray: [K, subdivisions] energies in keV, the geometric centers of equal log steps.
    """
    sub_edges = np.geomspace(low, high, int(subdivisions) + 1, axis=1)
    sub_energy = np.sqrt(sub_edges[:, :-1] * sub_edges[:, 1:])
    on_line = E != np.sqrt(low * high)
    sub_energy[on_line] = E[on_line, None]
    return sub_energy


def _attenuation_at(data: Sequence[NCrystalMaterial], energy: float, E: np.ndarray, sub_energy: np.ndarray,
                    per_bin: np.ndarray) -> np.ndarray:
    """Return the materials' total mass attenuation at one energy as ``utilities.mass_attenuation_at`` reads it from
    the built library: the bin averages of the fine bins with source neutrons, interpolated in (log E, log mu).

    Args:
        data (Sequence[NCrystalMaterial]): the materials' data.
        energy (float): energy in keV, inside the fine bins with source neutrons.
        E (np.ndarray): [K] fine bin energies in keV.
        sub_energy (np.ndarray): [K, S] energies of the bin averages in keV.
        per_bin (np.ndarray): [K] source neutrons per bin.

    Returns:
        np.ndarray: [M] mass attenuation in cm^2/g.
    """
    keep = np.flatnonzero(per_bin > 0)
    keep = keep[np.argsort(E[keep])]
    energies = E[keep]
    i = min(max(int(np.searchsorted(energies, energy, side="right")) - 1, 0), max(energies.size - 2, 0))
    columns = keep[i:i + 2]
    out = []
    for d in data:
        total = sum(d.sigma(sub_energy[columns].reshape(-1))).reshape(columns.size, -1).mean(1)
        if energies[i] == energy or columns.size == 1:
            out.append(float(total[0]))
            continue
        t = (math.log(energy) - math.log(energies[i])) / (math.log(energies[i + 1]) - math.log(energies[i]))
        out.append(math.exp(math.log(total[0]) + t * (math.log(total[1]) - math.log(total[0]))))
    return np.array(out)


def sort_neutron_materials(config: SolverConfig, materials, spectrum: tuple[np.ndarray, np.ndarray], *,
                           bins_per_group: int = 16, bragg_subdivisions: int = 32) -> tuple:
    """Sort reference materials by nominal attenuation at the effective energy of the build (the library order).

    The attenuation is ``rho_nom * mu/rho(E_eff)`` with the library's bin-averaged total cross section (``fine_mu_t``
    interpolated at E_eff); the sort is stable.

    Args:
        config (SolverConfig): uses materials, num_groups and group_edges_kev.
        materials (Sequence or None): reference materials as for ``compute_neutron_library``; None for
            ``config.materials``.
        spectrum (tuple[np.ndarray, np.ndarray]): (energies [K] in keV, neutron density per keV [K]).
        bins_per_group (int, optional): fine energy bins per group. Defaults to 16.
        bragg_subdivisions (int, optional): energies per fine bin of the cross-section averages. Defaults to 32.

    Returns:
        tuple: (entries in order of increasing nominal attenuation, their attenuations [M] in 1/cm at E_eff, E_eff in
        keV).
    """
    entries = _reference_entries(config, materials)
    data = _materials_data(config, entries)
    _, E, _, low, high, per_bin = _fine_bins(config, spectrum_arrays(spectrum), _temperature(data), bins_per_group)
    energy = _effective_energy(E, per_bin)
    mass = _attenuation_at(data, energy, E, _sub_energies(E, low, high, bragg_subdivisions), per_bin)
    attenuation = np.array([material_definition(e, config.materials).density for e in entries]) * mass
    order = np.argsort(attenuation, kind="stable")
    return tuple(entries[i] for i in order), attenuation[order], energy


def mass_attenuation_preview(config: SolverConfig, names: Sequence,
                             spectrum: tuple[np.ndarray, np.ndarray] | None = None, *,
                             energy_kev: float | None = None, bins_per_group: int = 16,
                             bragg_subdivisions: int = 32) -> tuple[float, np.ndarray]:
    """Return the total mass attenuation of reference materials at the effective energy without building the library.

    The neutron counterpart of ``cross_section_library.mass_attenuation_preview``: the effective energy is
    ``energy_kev`` or the spectrum-mean energy of the build of ``config``. With a spectrum the attenuation is the
    library's (bin averages interpolated, as ``utilities.mass_attenuation_at`` reads them); with ``energy_kev`` alone
    it is NCrystal's at that energy.

    Args:
        config (SolverConfig): uses materials (definitions of the names), num_groups and group_edges_kev.
        names (Sequence[str or Material]): catalogue names, names of the ``Material`` entries of ``config.materials``
            or materials.
        spectrum (tuple[np.ndarray, np.ndarray] or None, optional): (energies [K] in keV, neutron density per keV
            [K]); required unless ``energy_kev`` is given. Defaults to None.
        energy_kev (float or None, optional): effective energy in keV. Defaults to None, the spectrum-mean energy.
        bins_per_group (int, optional): fine energy bins per group. Defaults to 16.
        bragg_subdivisions (int, optional): energies per fine bin of the cross-section averages. Defaults to 32.

    Returns:
        (float, np.ndarray): the effective energy in keV and the total mass attenuation [len(names)] in cm^2/g there.
    """
    data = _materials_data(config, names)
    if spectrum is None:
        if energy_kev is None:
            raise ValueError("mass_attenuation_preview needs a spectrum or energy_kev")
        energy = np.array([float(energy_kev)])
        return float(energy_kev), np.array([float(np.sum(d.sigma(energy))) for d in data])
    _, E, _, low, high, per_bin = _fine_bins(config, spectrum_arrays(spectrum), _temperature(data), bins_per_group)
    energy = _effective_energy(E, per_bin) if energy_kev is None else float(energy_kev)
    return energy, _attenuation_at(data, energy, E, _sub_energies(E, low, high, bragg_subdivisions), per_bin)


# =============================================================================================
# Build
# =============================================================================================

@dataclass
class NeutronBuildInfo:
    """Diagnostics of a neutron library build, returned by ``compute_neutron_library`` and not cached.

    Shapes: M materials, G groups, K fine energies of the build.

    Attributes:
        configurations (dict[str, str]): NCrystal configuration of each material.
        temperature_k (float): temperature of the materials in K (upscatter headroom, Maxwellian groups).
        effective_energy_kev (float): spectrum-mean energy of the build in keV, at which the materials are sorted.
        sigma_scatter_group (np.ndarray): [M, G] group-weighted scattering mass cross section in cm^2/g.
        sigma_absorption_group (np.ndarray): [M, G] group-weighted absorption mass cross section in cm^2/g.
        sigma_bragg_group (np.ndarray): [M, G] group-weighted Bragg (coherent elastic) part of the scattering.
        fine_energy (np.ndarray): [K] fine bin energies in keV.
        fine_group (np.ndarray): [K] group index of each fine bin.
        fine_weight (np.ndarray): [K] within-group weights that sum to 1 in each group.
        maxwellian_groups (list[int]): groups the source does not reach, weighted with the Maxwellian of the
            materials' temperature (only scattered neutrons fill them). Defaults to [].
    """

    configurations: dict[str, str]
    temperature_k: float
    effective_energy_kev: float
    sigma_scatter_group: np.ndarray
    sigma_absorption_group: np.ndarray
    sigma_bragg_group: np.ndarray
    fine_energy: np.ndarray
    fine_group: np.ndarray
    fine_weight: np.ndarray
    maxwellian_groups: list[int] = field(default_factory=list)


def _deposit(table: np.ndarray, eta_grid: np.ndarray, eta: np.ndarray, weight: np.ndarray) -> None:
    """Add weights at cosines to a table on uniform nodes with linear hat weights.

    Args:
        table (np.ndarray): [N] table, changed in place.
        eta_grid (np.ndarray): [N] uniform nodes from -1 to 1.
        eta (np.ndarray): cosines.
        weight (np.ndarray): weights, same shape as ``eta``.
    """
    n = eta_grid.size
    u = (np.clip(eta, -1.0, 1.0) + 1.0) / 2.0 * (n - 1)
    j = np.clip(np.floor(u).astype(np.int64), 0, n - 2)
    t = u - j
    np.add.at(table, j, weight * (1.0 - t))
    np.add.at(table, j + 1, weight * t)


def _gaussian_smooth(x: np.ndarray, sigma_nodes: float) -> np.ndarray:
    """Return x smoothed along the last axis with a Gaussian (reflecting ends), each row's sum preserved.

    Args:
        x (np.ndarray): [..., N] tables.
        sigma_nodes (float): standard deviation in nodes; 0 returns x.

    Returns:
        np.ndarray: [..., N] smoothed tables.
    """
    if sigma_nodes <= 0:
        return x
    half = int(math.ceil(4 * sigma_nodes))
    k = np.exp(-0.5 * (np.arange(-half, half + 1) / sigma_nodes) ** 2)
    k /= k.sum()
    padded = np.concatenate([x[..., :half][..., ::-1], x, x[..., -half:][..., ::-1]], axis=-1)
    flat = padded.reshape(-1, padded.shape[-1])
    return np.stack([np.convolve(row, k, mode="valid") for row in flat]).reshape(x.shape)


def compute_neutron_library(
    config: SolverConfig,
    spectrum: tuple[np.ndarray, np.ndarray],
    *,
    materials=None,
    bins_per_group: int = 16,
    samples_per_energy: int = 20000,
    bragg_subdivisions: int = 32,
    smoothing_cosine: float = 0.01,
    seed: int = 12345,
) -> tuple[MultigroupLibrary, NeutronBuildInfo]:
    """Build the neutron multigroup library without caching and return the build diagnostics with it.

    Each group's fine bins are weighted with the source spectrum, or with the Maxwellian of the materials' temperature
    in groups the source does not reach. The Bragg part of the transfer places each reflection's cone exactly; the
    incoherent and inelastic parts are sampled, binned by outgoing group and smoothed in angle.

    Args:
        config (SolverConfig): uses num_groups, group_edges_kev, legendre_order, num_eta_table and materials.
        spectrum (tuple[np.ndarray, np.ndarray]): (energies [K] in keV, neutron density per keV [K]); one node is a
            monoenergetic line.
        materials (Sequence or None, optional): catalogue names, ``Material`` entries or (name, density, composition)
            triples, in any order (sorted by ``sort_neutron_materials``). Defaults to None, ``config.materials``.
        bins_per_group (int, optional): fine energy bins per group. Defaults to 16.
        samples_per_energy (int, optional): sampled scatterings per fine bin and material. Defaults to 20000.
        bragg_subdivisions (int, optional): energies per fine bin over which the cross sections are averaged and the
            Bragg cones swept. Defaults to 32.
        smoothing_cosine (float, optional): Gaussian width in cosine of the sampled angular tables. Defaults to 0.01.
        seed (int, optional): seed of the sampling (material m uses seed + m, in library order). Defaults to 12345.

    Returns:
        (MultigroupLibrary, NeutronBuildInfo): the library with float64 CPU tensors and the build diagnostics.
    """
    import NCrystal

    spectrum_pair = spectrum_arrays(spectrum)
    entries, attenuation, effective = sort_neutron_materials(config, materials, spectrum_pair,
                                                             bins_per_group=bins_per_group,
                                                             bragg_subdivisions=bragg_subdivisions)
    definitions = [material_definition(e, config.materials) for e in entries]
    names = tuple(d.name for d in definitions)
    if len(names) > 1:  # the density model brackets at the effective energy: the materials must be distinct there
        check_material_order(attenuation, names)
    data = _materials_data(config, entries, seed)
    temperature = _temperature(data)
    edges, E, fine_groups, low, high, per_bin = _fine_bins(config, spectrum_pair, temperature, bins_per_group)
    G, K, M = edges.size - 1, E.size, len(entries)
    L, N = int(config.legendre_order), int(config.num_eta_table)

    # within-group weights: the source, or the Maxwellian of the materials where the source has no neutrons
    thermal = _maxwellian_bin_integrals(low, high, temperature)
    within = np.zeros(K)
    maxwellian_groups = []
    for g in range(G):
        sel = fine_groups == g
        shape = per_bin[sel]
        if not shape.sum() > 0:
            shape = thermal[sel]
            maxwellian_groups.append(g)
        within[sel] = shape / shape.sum() if shape.sum() > 0 else 1.0 / sel.sum()
    group_energy = np.array([np.sum(within[fine_groups == g] * E[fine_groups == g]) for g in range(G)])
    spectrum_fraction = np.array([per_bin[fine_groups == g].sum() for g in range(G)]) / per_bin.sum()

    sub_energy = _sub_energies(E, low, high, bragg_subdivisions)  # [K, S]
    sub_wavelength = np.asarray(NCrystal.ekin2wl(sub_energy.reshape(-1) * 1e3), dtype=np.float64).reshape(K, -1)
    eta_grid = np.linspace(-1.0, 1.0, N)
    node_width = np.full(N, 2.0 / (N - 1))
    node_width[[0, -1]] /= 2.0

    fine_scatter, fine_absorption, fine_bragg = np.zeros((M, K)), np.zeros((M, K)), np.zeros((M, K))
    mu_s_l = np.zeros((M, G, G, L + 1))
    sampled_eta = np.zeros((M, G, G, N))
    bragg_eta = np.zeros((M, G, G, N))
    for m, material in enumerate(data):
        scatter_sub, absorption_sub = material.sigma(sub_energy.reshape(-1))
        fine_scatter[m] = scatter_sub.reshape(K, -1).mean(1)
        fine_absorption[m] = absorption_sub.reshape(K, -1).mean(1)
        rest_sigma = material.rest_sigma(sub_energy.reshape(-1)).reshape(K, -1).mean(1)
        for k in range(K):
            g, w = int(fine_groups[k]), float(within[k])
            if w <= 0:
                continue
            # incoherent elastic and inelastic: sampled outgoing energy and angle; neutrons leaving the group
            # structure stay in the top or bottom group
            if rest_sigma[k] > 0 and samples_per_energy > 0:
                e_out, mu = material.sample_rest(E[k], samples_per_energy)
                g_out = group_of_energy(e_out, edges)
                g_out = np.where(g_out < 0, G - 1, g_out)
                weight = np.full(mu.size, w * rest_sigma[k] / mu.size)
                P = legendre_table(mu, L)  # [L+1, S]
                for go in np.unique(g_out):
                    sel = g_out == go
                    mu_s_l[m, g, go] += P[:, sel] @ weight[sel]
                    _deposit(sampled_eta[m, g, go], eta_grid, mu[sel], weight[sel])
            # coherent elastic (Bragg): each reflection's cone, swept across the bin's wavelengths
            if material.crystalline:
                sigma, cosine = material.bragg(sub_wavelength[k])  # [S, H]
                fine_bragg[m, k] = float(sigma.sum()) / sub_wavelength.shape[1]
                weight = w * sigma / sub_wavelength.shape[1]
                keep = weight > 0
                if keep.any():
                    mu_s_l[m, g, g] += legendre_table(cosine[keep], L) @ weight[keep]
                    _deposit(bragg_eta[m, g, g], eta_grid, cosine[keep], weight[keep])
    smoothing_nodes = float(smoothing_cosine) / (2.0 / (N - 1))
    mu_s_eta = (_gaussian_smooth(sampled_eta, smoothing_nodes) + bragg_eta) / (_TWO_PI * node_width)

    def group_average(x: np.ndarray) -> np.ndarray:  # x [M, K] -> [M, G]
        out = np.zeros((x.shape[0], G))
        np.add.at(out.T, fine_groups, (x * within).T)
        return out

    fine_total = fine_scatter + fine_absorption
    info = NeutronBuildInfo(
        configurations={n: d.configuration for n, d in zip(names, data)},
        temperature_k=temperature,
        effective_energy_kev=effective,
        sigma_scatter_group=group_average(fine_scatter),
        sigma_absorption_group=group_average(fine_absorption),
        sigma_bragg_group=group_average(fine_bragg),
        fine_energy=E,
        fine_group=fine_groups,
        fine_weight=within,
        maxwellian_groups=maxwellian_groups,
    )
    fine_weight = per_bin / per_bin.sum()
    keep = fine_weight > 0
    to_tensor = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float64)  # noqa: E731
    library = MultigroupLibrary(
        group_edges=to_tensor(edges),
        group_energy=to_tensor(group_energy),
        spectrum_fraction=to_tensor(spectrum_fraction),
        mu_t=to_tensor(group_average(fine_total)),
        mu_pe=to_tensor(info.sigma_absorption_group),
        mu_s_l=to_tensor(mu_s_l),
        eta_grid=to_tensor(eta_grid),
        mu_s_eta=to_tensor(mu_s_eta),
        fine_energy=to_tensor(E[keep]),
        fine_mu_t=to_tensor(fine_total[:, keep]),
        fine_weight=to_tensor(fine_weight[keep]),
        fine_group=torch.as_tensor(np.ascontiguousarray(fine_groups[keep]), dtype=torch.int64),
        materials=names,
        nominal_density=to_tensor(np.array([d.density for d in definitions])),
        eta_map=None,
        particle="neutron",
    )
    return library, info


def _cache_key(config: SolverConfig, spectrum: tuple[np.ndarray, np.ndarray], entries: Sequence,
               options: dict) -> str:
    """Return the cache key of a neutron library: a hash of the build version, configuration, spectrum and materials.

    Args:
        config (SolverConfig): solver configuration.
        spectrum (tuple[np.ndarray, np.ndarray]): (energies [K] in keV, neutron density per keV [K]).
        entries (Sequence): the sorted reference materials.
        options (dict): the numerical build parameters.

    Returns:
        str: the first 20 hexadecimal digits of the SHA-256 hash.
    """
    import NCrystal

    fields = {
        "version": _BUILD_VERSION,
        "ncrystal": NCrystal.__version__,
        "num_groups": int(config.num_groups),
        "group_edges_kev": None if config.group_edges_kev is None else [float(x) for x in config.group_edges_kev],
        "legendre_order": int(config.legendre_order),
        "num_eta_table": int(config.num_eta_table),
        "materials": [[d.name, d.density, d.composition, neutron_material_configuration(e, config.materials)]
                      for e, d in ((e, material_definition(e, config.materials)) for e in entries)],
        "options": options,
    }
    h = hashlib.sha256(json.dumps(fields, sort_keys=True).encode())
    h.update(np.ascontiguousarray(spectrum[0], dtype=np.float64).tobytes())
    h.update(np.ascontiguousarray(spectrum[1], dtype=np.float64).tobytes())
    return h.hexdigest()[:20]


def build_neutron_library(
    config: SolverConfig,
    spectrum: tuple[np.ndarray, np.ndarray],
    cache_dir: str | None = "default",
    *,
    materials=None,
    bins_per_group: int = 16,
    samples_per_energy: int = 20000,
    bragg_subdivisions: int = 32,
    smoothing_cosine: float = 0.01,
    seed: int = 12345,
) -> MultigroupLibrary:
    """Build the neutron multigroup library for ``config``, or load it from the cache.

    The cache file ``<cache_dir>/neutron_mglib_<hash>.pt`` is keyed by the build version, the NCrystal version, the
    configuration, the spectrum, the sorted materials with their NCrystal configurations and the numerical
    parameters; a cache file that does not load as a neutron library of the same materials is rebuilt and overwritten.

    Args:
        config (SolverConfig): solver configuration, as for ``compute_neutron_library``.
        spectrum (tuple[np.ndarray, np.ndarray]): (energies [K] in keV, neutron density per keV [K]); one node is a
            monoenergetic line.
        cache_dir (str or None, optional): cache folder; "default" for ``default_cache_dir()``, None for no cache.
            Defaults to "default".
        materials (Sequence or None, optional): reference materials, as for ``compute_neutron_library``. Defaults to
            None, ``config.materials``.
        bins_per_group (int, optional): fine energy bins per group. Defaults to 16.
        samples_per_energy (int, optional): sampled scatterings per fine bin and material. Defaults to 20000.
        bragg_subdivisions (int, optional): energies per fine bin of the cross-section averages and Bragg cones.
            Defaults to 32.
        smoothing_cosine (float, optional): Gaussian width in cosine of the sampled angular tables. Defaults to 0.01.
        seed (int, optional): seed of the sampling. Defaults to 12345.

    Returns:
        MultigroupLibrary: the library with float64 CPU tensors in cm^2/g and cm^2/g/sr, per unit density.
    """
    if cache_dir == "default":
        cache_dir = default_cache_dir()
    spectrum_pair = spectrum_arrays(spectrum)
    options = dict(bins_per_group=int(bins_per_group), samples_per_energy=int(samples_per_energy),
                   bragg_subdivisions=int(bragg_subdivisions), smoothing_cosine=float(smoothing_cosine), seed=int(seed))
    path = None
    if cache_dir is not None:
        entries, _, _ = sort_neutron_materials(config, materials, spectrum_pair, bins_per_group=bins_per_group,
                                               bragg_subdivisions=bragg_subdivisions)
        names = tuple(material_definition(e, config.materials).name for e in entries)
        path = os.path.join(cache_dir, f"neutron_mglib_{_cache_key(config, spectrum_pair, entries, options)}.pt")
        if os.path.isfile(path):
            try:
                library = MultigroupLibrary.load(path)
                if tuple(library.materials) != names or library.particle != "neutron":
                    raise KeyError(f"cached materials {tuple(library.materials)} != {names}")
                return library
            except (KeyError, TypeError, ValueError) as exc:
                warnings.warn(f"rebuilding the library cache {path}: {exc}", RuntimeWarning)
    library, _ = compute_neutron_library(config, spectrum_pair, materials=materials, **options)
    if path is not None:
        os.makedirs(cache_dir, exist_ok=True)  # type: ignore[arg-type]
        tmp = path + ".tmp"
        library.save(tmp)
        os.replace(tmp, path)
    return library
