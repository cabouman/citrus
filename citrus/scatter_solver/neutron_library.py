"""Build the multigroup cross-section library of the scatter solver for thermal and cold neutrons from NCrystal.

:func:`build_neutron_library` fills the same :class:`~citrus.scatter_solver.cross_sections.MultigroupLibrary` as the
photon builder, so the transport, the uncollided rays, the scatter image and the CITRUS loop run unchanged. Energies
stay in keV inside the library (25 meV is 2.5e-5 keV); the helpers here take eV and Angstrom.

The physics comes from NCrystal: total, absorption and scattering cross sections, coherent elastic (Bragg)
scattering of polycrystals from their reflection lists, and the incoherent elastic and inelastic scattering (bound
hydrogen, phonons) by sampling. Neutrons scatter up as well as down in energy, so the transfer has entries above and
below the diagonal. A material is given by its NCrystal configuration (``Material.neutron_data``), a known name
(``NEUTRON_DATA``) or, failing both, an amorphous Debye solid of its composition.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import warnings
from typing import Optional, Sequence

import numpy as np
import torch

from .config import SolverConfig
from .cross_section_library import _Spectrum, default_cache_dir, group_of_energy, legendre_table, spectrum_arrays
from .cross_sections import (Material, MultigroupLibrary, _SYMBOL_TO_Z, _xraylib_atomic_mass, check_material_names,
                             material_definition, parse_formula)

__all__ = [
    "NEUTRON_DATA",
    "ROOM_TEMPERATURE_K",
    "fluorapatite_ncmat",
    "neutron_material_configuration",
    "neutron_mass_attenuation",
    "wavelength_spectrum",
    "maxwellian_spectrum",
    "neutron_group_edges",
    "compute_neutron_library",
    "build_neutron_library",
    "neutron_material_order",
    "SCREENS",
    "neutron_screen_response",
]

_BUILD_VERSION = "citrus-neutron-1"
ROOM_TEMPERATURE_K = 293.6
_BOLTZMANN_EV_PER_K = 8.617333262e-5
_TWO_PI = 2.0 * math.pi
_Z_TO_SYMBOL = {Z: s for s, Z in _SYMBOL_TO_Z.items()}


# =============================================================================================
# Materials
# =============================================================================================

def fluorapatite_ncmat(debye_temperature_k: float = 400.0) -> str:
    """NCMAT text of fluorapatite Ca5(PO4)3F (hexagonal, P6_3/m, a = 9.367 A, c = 6.884 A), the mineral of fossil bone.

    The atom positions are the seven sites of the published structure expanded by the twelve operations of the space
    group; one Debye temperature serves every element.

    Args:
        debye_temperature_k (float, optional): Debye temperature in K. Defaults to 400.0.

    Returns:
        str: the NCMAT v7 text.
    """
    sites = (("Ca", 1 / 3, 2 / 3, 0.0010), ("Ca", 0.2415, 0.9931, 0.25), ("P", 0.3982, 0.3689, 0.25),
             ("O", 0.3268, 0.4850, 0.25), ("O", 0.5876, 0.4666, 0.25), ("O", 0.3433, 0.2569, 0.0705),
             ("F", 0.0, 0.0, 0.25))
    operations = (lambda x, y, z: (x, y, z), lambda x, y, z: (-y, x - y, z), lambda x, y, z: (-x + y, -x, z),
                  lambda x, y, z: (-x, -y, z + 0.5), lambda x, y, z: (y, -x + y, z + 0.5),
                  lambda x, y, z: (x - y, x, z + 0.5), lambda x, y, z: (-x, -y, -z),
                  lambda x, y, z: (y, -x + y, -z), lambda x, y, z: (x - y, x, -z),
                  lambda x, y, z: (x, y, -z + 0.5), lambda x, y, z: (-y, x - y, -z + 0.5),
                  lambda x, y, z: (-x + y, -x, -z + 0.5))
    atoms: list[tuple[str, tuple[float, float, float]]] = []
    for element, x, y, z in sites:
        for op in operations:
            p = tuple(round(c % 1.0, 6) % 1.0 for c in op(x, y, z))
            if not any(e == element and max(min(abs(a - b), 1 - abs(a - b)) for a, b in zip(p, q)) < 1e-4
                       for e, q in atoms):
                atoms.append((element, p))
    lines = ["NCMAT v7", "@CELL", "  lengths 9.367 9.367 6.884", "  angles 90 90 120", "@ATOMPOSITIONS"]
    lines += [f"  {e} {p[0]:.6f} {p[1]:.6f} {p[2]:.6f}" for e, p in atoms]
    lines += ["@DEBYETEMPERATURE"] + [f"  {e} {float(debye_temperature_k):g}" for e in ("Ca", "P", "O", "F")]
    return "\n".join(lines) + "\n"


def _register_in_memory(name: str, text: str) -> str:
    """Register NCMAT text with NCrystal under a name (once per text) and return the name."""
    import NCrystal

    NCrystal.registerInMemoryFileData(name, text)
    return name


# NCrystal configurations of known material names; the catalogue's photon composition stays in Material.composition
NEUTRON_DATA = {
    "water": "stdlib::LiquidWaterH2O_T293.6K.ncmat",
    "air": "gasmix::air",
    "air_sea_level": "gasmix::air",
    "polyethylene": "stdlib::Polyethylene_CH2.ncmat",
    "aluminum": "stdlib::Al_sg225.ncmat",
    "iron": "stdlib::Fe_sg229_Iron-alpha.ncmat",
    "quartz": "stdlib::SiO2-alpha_sg154_AlphaQuartz.ncmat",
    "corundum": "stdlib::Al2O3_sg167_Corundum.ncmat",
    "epoxy": "stdlib::Epoxy_Araldite506_C18H20O3.ncmat",
    "fluorapatite": "fluorapatite",  # registered from fluorapatite_ncmat() on first use
}


def _amorphous_ncmat(definition: Material, debye_temperature_k: float = 300.0) -> str:
    """NCMAT text of an amorphous Debye solid with the material's element atom fractions and density."""
    mass_fractions = parse_formula(definition.composition)
    moles = {Z: w / _xraylib_atomic_mass(Z) for Z, w in mass_fractions.items()}
    total = sum(moles.values())
    lines = ["NCMAT v7", "@STATEOFMATTER", "  solid", "@DENSITY", f"  {definition.density:.8g} g_per_cm3"]
    for Z, n in sorted(moles.items()):
        lines += ["@DYNINFO", f"  element {_Z_TO_SYMBOL[Z]}", f"  fraction {n / total:.10g}", "  type vdosdebye",
                  f"  debye_temp {float(debye_temperature_k):g}"]
    return "\n".join(lines) + "\n"


def neutron_material_configuration(material, materials: Sequence = ()) -> str:
    """NCrystal configuration string of a reference material for the neutron library.

    ``Material.neutron_data`` wins, then ``NEUTRON_DATA`` by name, then an amorphous Debye solid of the composition
    (with a warning: crystal structure and chemical binding, for example of hydrogen, are then approximate).

    Args:
        material (str or Material): catalogue name or user-defined material.
        materials (Sequence, optional): reference materials that may define the name. Defaults to ().

    Returns:
        str: the configuration string, loadable by ``NCrystal.load``.
    """
    definition = material_definition(material, materials)
    if definition.neutron_data is not None:
        configuration = definition.neutron_data
    elif definition.name in NEUTRON_DATA:
        configuration = NEUTRON_DATA[definition.name]
        if configuration == "fluorapatite":
            configuration = _register_in_memory("citrus_fluorapatite.ncmat", fluorapatite_ncmat())
    else:
        warnings.warn(f"material {definition.name!r} has no neutron data: using an amorphous Debye solid of its "
                      f"composition (no crystal structure or chemical binding)", RuntimeWarning, stacklevel=3)
        key = hashlib.sha256(f"{definition.composition}|{definition.density}".encode()).hexdigest()[:12]
        configuration = _register_in_memory(f"citrus_amorphous_{key}.ncmat", _amorphous_ncmat(definition))
    return f"{configuration};density={definition.density:.10g}gcm3"


def neutron_mass_attenuation(material, energy_kev, materials: Sequence = ()) -> np.ndarray:
    """Total mass attenuation (scattering plus absorption) of a material for neutrons, in cm^2/g.

    Args:
        material (str or Material): catalogue name or user-defined material.
        energy_kev (float or array): energies in keV.
        materials (Sequence, optional): reference materials that may define the name. Defaults to ().

    Returns:
        np.ndarray: attenuation in cm^2/g at each energy.
    """
    scatter, absorption = _NeutronMaterial(neutron_material_configuration(material, materials)).sigma(
        np.atleast_1d(np.asarray(energy_kev, dtype=np.float64)))
    return scatter + absorption


# =============================================================================================
# Spectra and groups
# =============================================================================================

def wavelength_spectrum(wavelength_angstrom, flux_per_angstrom) -> tuple[np.ndarray, np.ndarray]:
    """Convert a neutron spectrum in wavelength to the library's (energies in keV, neutrons per keV).

    Args:
        wavelength_angstrom (array): [K] wavelengths in Angstrom.
        flux_per_angstrom (array): [K] neutrons per Angstrom at those wavelengths (any scale).

    Returns:
        (np.ndarray, np.ndarray): energies [K] in keV, ascending, and neutron density per keV.
    """
    import NCrystal

    lam = np.asarray(wavelength_angstrom, dtype=np.float64)
    flux = np.asarray(flux_per_angstrom, dtype=np.float64)
    energy_ev = np.asarray(NCrystal.wl2ekin(lam), dtype=np.float64)
    per_ev = flux * lam / (2.0 * energy_ev)  # |d lambda / dE| = lambda / (2 E)
    order = np.argsort(energy_ev)
    return energy_ev[order] * 1e-3, per_ev[order] * 1e3


def maxwellian_spectrum(temperature_k: float = ROOM_TEMPERATURE_K, num: int = 400, max_kt: float = 12.0
                        ) -> tuple[np.ndarray, np.ndarray]:
    """Maxwellian neutron flux spectrum of a moderator at a temperature, ``phi(E) ~ E exp(-E / kT)``.

    Args:
        temperature_k (float, optional): moderator temperature in K. Defaults to ``ROOM_TEMPERATURE_K``.
        num (int, optional): number of nodes. Defaults to 400.
        max_kt (float, optional): highest energy in units of kT. Defaults to 12.0.

    Returns:
        (np.ndarray, np.ndarray): energies [num] in keV and neutron density per keV (sums to about 1).
    """
    kt = _BOLTZMANN_EV_PER_K * float(temperature_k)
    energy = np.geomspace(1e-3 * kt, max_kt * kt, int(num))
    density = energy / kt ** 2 * np.exp(-energy / kt)
    return energy * 1e-3, density * 1e3


def _spectrum_support(spectrum: tuple[np.ndarray, np.ndarray], tail: float = 1e-4) -> tuple[float, float]:
    """Energies in keV between which the spectrum density exceeds ``tail`` of its largest value."""
    energies, weights = spectrum
    if energies.size == 1:
        return float(energies[0]), float(energies[0])
    above = np.flatnonzero(weights > tail * weights.max())
    return float(energies[above[0]]), float(energies[above[-1]])


def neutron_group_edges(config: SolverConfig, spectrum: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    """Descending group edges in keV for a neutron spectrum.

    ``config.group_edges_kev`` if given; otherwise ``config.num_groups`` logarithmically spaced groups from the low
    end of the spectrum to the higher of its high end and the energies room-temperature samples scatter neutrons up
    to (about 5 kT). The photon rules of ``group_edges_method`` do not apply to neutrons.

    Args:
        config (SolverConfig): uses num_groups and group_edges_kev.
        spectrum (tuple): (energies in keV, neutrons per keV).

    Returns:
        np.ndarray: [G+1] edges in keV, descending.
    """
    if config.group_edges_kev is not None:
        edges = np.asarray(config.group_edges_kev, dtype=np.float64)
        if not (np.all(np.diff(edges) < 0) and edges[-1] > 0):
            raise ValueError("group_edges_kev must decrease strictly and stay positive")
        return edges
    low, high = _spectrum_support(spectrum_arrays(spectrum))
    high = max(high, 5.0 * _BOLTZMANN_EV_PER_K * ROOM_TEMPERATURE_K * 1e-3)
    low = min(low, high / 1.5)
    return np.geomspace(high * 1.0001, low * 0.9999, int(config.num_groups) + 1)


def _fine_grid(edges: np.ndarray, bins_per_group: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Log-spaced fine bins inside each group: midpoints, group index, low and high bin edges (keV), group by group
    from the highest group, ascending energy within a group."""
    E, groups, low, high = [], [], [], []
    for g in range(edges.size - 1):
        b = np.geomspace(edges[g + 1], edges[g], int(bins_per_group) + 1)
        E.append(np.sqrt(b[:-1] * b[1:]))
        low.append(b[:-1])
        high.append(b[1:])
        groups.append(np.full(bins_per_group, g))
    return np.concatenate(E), np.concatenate(groups), np.concatenate(low), np.concatenate(high)


def _maxwellian_bin_integrals(low_kev: np.ndarray, high_kev: np.ndarray, temperature_k: float) -> np.ndarray:
    """Integrals of the normalized Maxwellian flux spectrum over energy bins."""
    kt = _BOLTZMANN_EV_PER_K * temperature_k * 1e-3
    cumulative = lambda e: 1.0 - (1.0 + e / kt) * np.exp(-e / kt)  # noqa: E731
    return cumulative(high_kev) - cumulative(low_kev)


# =============================================================================================
# Detector screens
# =============================================================================================

# converter screens: (NCrystal configuration of each component with {enrichment}, mass fraction), density in g/cm^3
SCREENS = {
    # 6LiF:ZnS(Ag), 1:2 by mass; the 6Li enrichment is a parameter
    "lithium_fluoride_zinc_sulfide": ((("solid::LiF/2.64gcm3;atomdb=Li:is:{enrichment}:Li6:{rest}:Li7", 1 / 3),
                                       ("solid::ZnS/4.09gcm3", 2 / 3)), 2.6),
    # Gd2O2S(Tb); NCrystal's absorption is 1/v, without the gadolinium resonances near 30 meV
    "gadolinium_oxysulfide": ((("solid::Gd2O2S/7.32gcm3", 1.0),), 4.5),
}


def neutron_screen_response(screen: str = "lithium_fluoride_zinc_sulfide", thickness_cm: float = 0.005, *,
                            lithium6_enrichment: float = 0.95, density: Optional[float] = None,
                            energies: Optional[np.ndarray] = None, thetas: Optional[np.ndarray] = None):
    """Counting response of a neutron converter screen: the probability that a neutron is absorbed in the screen.

    A neutron at angle theta to the normal is absorbed with probability ``1 - exp(-Sigma_a(E) t / cos(theta))``, and
    every capture gives the same light (4.8 MeV for 6Li, conversion electrons for Gd), so the response counts
    neutrons. Scattering inside the screen is neglected.

    Args:
        screen (str, optional): a ``SCREENS`` name. Defaults to "lithium_fluoride_zinc_sulfide".
        thickness_cm (float, optional): screen thickness t in cm. Defaults to 0.005.
        lithium6_enrichment (float, optional): 6Li atom fraction of the lithium. Defaults to 0.95.
        density (float, optional): screen density in g/cm^3. Defaults to None (the ``SCREENS`` density).
        energies (np.ndarray, optional): table energies in keV. Defaults to None (0.1 meV to 1 eV, log-spaced).
        thetas (np.ndarray, optional): table angles in rad. Defaults to None (0 to 89.5 degrees).

    Returns:
        DetectorResponse: counts per incident neutron, float64 tables on the CPU.
    """
    import NCrystal

    from .detector import tabulated_detector_response

    if screen not in SCREENS:
        raise ValueError(f"screen must be one of {tuple(SCREENS)}, got {screen!r}")
    if not 0.0 <= lithium6_enrichment <= 1.0:
        raise ValueError("lithium6_enrichment must be in [0, 1]")
    components, nominal_density = SCREENS[screen]
    rho = float(nominal_density if density is None else density)
    energy = np.geomspace(1e-7, 1e-3, 401) if energies is None else np.asarray(energies, dtype=np.float64)
    theta = np.radians(np.linspace(0.0, 89.5, 181)) if thetas is None else np.asarray(thetas, dtype=np.float64)
    mass_absorption = np.zeros(energy.size)  # cm^2/g
    for configuration, mass_fraction in components:
        configuration = configuration.format(enrichment=f"{lithium6_enrichment:.6g}",
                                             rest=f"{1.0 - lithium6_enrichment:.6g}")
        material = NCrystal.load(configuration)
        barn_to_mass = float(material.info.numberdensity) / float(material.info.density)
        mass_absorption += mass_fraction * barn_to_mass * np.asarray(material.absorption.xsect(ekin=energy * 1e3))
    path = thickness_cm / np.cos(np.clip(theta, 0.0, math.pi / 2 - 1e-9))
    response = 1.0 - np.exp(-rho * mass_absorption[:, None] * path[None, :])
    return tabulated_detector_response(energy, response, theta, name=f"{screen} {thickness_cm * 1e4:g} um")


# =============================================================================================
# Library
# =============================================================================================

def _reference_entries(config: SolverConfig, materials) -> tuple:
    """The reference materials: ``materials`` (catalogue names, Materials or (name, density, composition) triples) or
    ``config.materials``."""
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


def _is_catalogue(name, density, composition) -> bool:
    try:
        return Material(name, density, composition).is_catalogue_entry()
    except ValueError:
        return False


class _NeutronMaterial:
    """NCrystal data of one reference material: the full material and its Bragg part, in cm^2/g per barn."""

    def __init__(self, configuration: str, seed: int = 12345) -> None:
        import NCrystal

        self.configuration = configuration
        self.full = NCrystal.load(configuration)
        info = self.full.info
        self.barn_to_mass = float(info.numberdensity) / float(info.density)  # cm^2/g per barn per atom
        self.crystalline = bool(info.isCrystalline()) and info.hasHKLInfo()
        # the incoherent elastic and inelastic scattering (everything for a non-crystalline material), with its own
        # seeded random generator
        self.rest = NCrystal.createScatterIndependentRNG(
            configuration + (";comp=incoh_elas,inelas" if self.crystalline else ""), int(seed))
        if self.crystalline:
            structure = info.structure_info
            self.bragg_scale = 1.0 / (2.0 * float(structure["volume"]) * float(structure["n_atoms"]))
            hkl = np.array([(h[3], h[4], h[5]) for h in info.hklList()], dtype=np.float64)  # mult, d, |F|^2
            self.bragg_weight = hkl[:, 0] * hkl[:, 1] * hkl[:, 2]
            self.bragg_d = hkl[:, 1]

    def sigma(self, energy_kev: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Scattering and absorption cross sections in cm^2/g at energies in keV."""
        e = np.asarray(energy_kev, dtype=np.float64) * 1e3
        scatter = np.asarray(self.full.scatter.xsect(ekin=e), dtype=np.float64)
        absorption = np.asarray(self.full.absorption.xsect(ekin=e), dtype=np.float64)
        return scatter * self.barn_to_mass, absorption * self.barn_to_mass

    def bragg(self, wavelength: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Bragg cross sections in cm^2/g [S, H] of every reflection at wavelengths [S] in Angstrom, and the cosines of
        their scattering angles [S, H] (zero cross section for reflections past their cutoff 2 d)."""
        lam = np.asarray(wavelength, dtype=np.float64)[:, None]
        allowed = 2.0 * self.bragg_d[None, :] > lam
        sigma = np.where(allowed, self.bragg_scale * lam ** 2 * self.bragg_weight[None, :], 0.0) * self.barn_to_mass
        cosine = np.clip(1.0 - lam ** 2 / (2.0 * self.bragg_d[None, :] ** 2), -1.0, 1.0)
        return sigma, cosine


def _deposit(table: np.ndarray, eta_grid: np.ndarray, eta: np.ndarray, weight: np.ndarray) -> None:
    """Add ``weight`` at cosines ``eta`` to a [N] (or [..., N] broadcast by a leading index already selected) table
    with linear hat weights on the uniform nodes ``eta_grid``."""
    n = eta_grid.size
    u = (np.clip(eta, -1.0, 1.0) + 1.0) / 2.0 * (n - 1)
    j = np.clip(np.floor(u).astype(np.int64), 0, n - 2)
    t = u - j
    np.add.at(table, j, weight * (1.0 - t))
    np.add.at(table, j + 1, weight * t)


def _smooth_rows(x: np.ndarray, sigma_nodes: float) -> np.ndarray:
    """Gaussian smoothing along the last axis (reflecting ends), preserving each row's sum."""
    if sigma_nodes <= 0:
        return x
    half = int(math.ceil(4 * sigma_nodes))
    k = np.exp(-0.5 * (np.arange(-half, half + 1) / sigma_nodes) ** 2)
    k /= k.sum()
    padded = np.concatenate([x[..., :half][..., ::-1], x, x[..., -half:][..., ::-1]], axis=-1)
    flat = padded.reshape(-1, padded.shape[-1])
    out = np.stack([np.convolve(row, k, mode="valid") for row in flat])
    return out.reshape(x.shape)


def neutron_material_order(config: SolverConfig, spectrum, materials=None) -> tuple:
    """Reference materials sorted by nominal attenuation over the spectrum (the library order).

    Args:
        config (SolverConfig): the configuration (materials, groups).
        spectrum (tuple): (energies in keV, neutrons per keV).
        materials (Sequence, optional): reference materials instead of ``config.materials``. Defaults to None.

    Returns:
        tuple: (sorted entries, their nominal attenuations in 1/cm averaged over the spectrum).
    """
    entries = _reference_entries(config, materials)
    energies, weights = spectrum_arrays(spectrum)
    w = weights / weights.sum() if energies.size > 1 else np.ones(1)
    attenuation = []
    for entry in entries:
        definition = material_definition(entry, config.materials)
        scatter, absorption = _NeutronMaterial(neutron_material_configuration(entry, config.materials)).sigma(energies)
        attenuation.append(definition.density * float(np.sum(w * (scatter + absorption))))
    order = np.argsort(np.array(attenuation), kind="stable")
    return tuple(entries[i] for i in order), np.array(attenuation)[order]


def compute_neutron_library(config: SolverConfig, spectrum, materials=None, *, bins_per_group: int = 16,
                            samples_per_energy: int = 20000, bragg_subdivisions: int = 32,
                            smoothing_cosine: float = 0.01, seed: int = 12345) -> MultigroupLibrary:
    """Build the neutron multigroup library without caching.

    Every fine energy bin of a group contributes with the source spectrum's weight (or a room-temperature
    Maxwellian's for groups the source does not reach, which only scattered neutrons fill). The Bragg part of the
    transfer is exact (each reflection's cone, swept across the bin); the incoherent and inelastic parts are sampled
    from NCrystal, binned by outgoing group and smoothed in angle by ``smoothing_cosine``. Neutrons scattered above
    the top edge or below the bottom edge are kept in the top or bottom group.

    Args:
        config (SolverConfig): uses num_groups, group_edges_kev, legendre_order, num_eta_table and materials.
        spectrum (tuple): (energies in keV, neutrons per keV); see ``wavelength_spectrum``.
        materials (Sequence, optional): reference materials instead of ``config.materials``. Defaults to None.
        bins_per_group (int, optional): fine energy bins per group. Defaults to 16.
        samples_per_energy (int, optional): NCrystal scattering samples per fine bin and material. Defaults to 20000.
        bragg_subdivisions (int, optional): energies per fine bin over which the cross sections are averaged and at
            which the Bragg cones are placed. Defaults to 32.
        smoothing_cosine (float, optional): Gaussian smoothing width in the cosine of the sampled angular tables.
            Defaults to 0.01.
        seed (int, optional): seed of the sampling (material m uses seed + m). Defaults to 12345.

    Returns:
        MultigroupLibrary: float64 CPU library in cm^2/g and cm^2/g/sr, materials sorted by nominal attenuation.
    """
    import NCrystal

    spectrum_pair = spectrum_arrays(spectrum)
    density_of = _Spectrum(*spectrum_pair)
    edges = neutron_group_edges(config, spectrum_pair)
    G = edges.size - 1
    L = int(config.legendre_order)
    N = int(config.num_eta_table)
    entries, _ = neutron_material_order(config, spectrum_pair, materials)
    names = tuple(material_definition(e, config.materials).name for e in entries)
    nominal = np.array([material_definition(e, config.materials).density for e in entries])
    M = len(entries)

    E, fine_groups, low, high = _fine_grid(edges, bins_per_group)
    K = E.size
    per_bin = density_of.cumulative_integral(high) - density_of.cumulative_integral(low)
    if per_bin.sum() <= 0:
        raise ValueError("the spectrum has no neutrons inside the group structure")
    thermal = _maxwellian_bin_integrals(low, high, ROOM_TEMPERATURE_K)
    within = np.zeros(K)
    for g in range(G):
        sel = fine_groups == g
        source = per_bin[sel]
        shape = source if source.sum() > 0 else thermal[sel]
        within[sel] = shape / shape.sum() if shape.sum() > 0 else 1.0 / sel.sum()
    group_energy = np.array([np.sum(within[fine_groups == g] * E[fine_groups == g]) for g in range(G)])
    spectrum_fraction = np.array([per_bin[fine_groups == g].sum() for g in range(G)]) / per_bin.sum()

    # sub-energies of each fine bin: the cross sections are bin averages over them
    sub_edges = np.geomspace(low, high, int(bragg_subdivisions) + 1, axis=1)  # [K, S+1]
    sub_energy = np.sqrt(sub_edges[:, :-1] * sub_edges[:, 1:])  # [K, S]
    sub_wavelength = np.asarray(NCrystal.ekin2wl(sub_energy.reshape(-1) * 1e3), dtype=np.float64).reshape(K, -1)
    eta_grid = np.linspace(-1.0, 1.0, N)
    node_width = np.full(N, 2.0 / (N - 1))
    node_width[[0, -1]] /= 2.0
    smoothing_nodes = float(smoothing_cosine) / (2.0 / (N - 1))

    fine_scatter = np.zeros((M, K))
    fine_absorption = np.zeros((M, K))
    mu_s_l = np.zeros((M, G, G, L + 1))
    sampled_eta = np.zeros((M, G, G, N))
    bragg_eta = np.zeros((M, G, G, N))
    for m, entry in enumerate(entries):
        data = _NeutronMaterial(neutron_material_configuration(entry, config.materials), seed=int(seed) + m)
        # bin averages over the sub-energies, so that the totals match the Bragg cones swept across each bin
        scatter_sub, absorption_sub = data.sigma(sub_energy.reshape(-1))
        fine_scatter[m] = scatter_sub.reshape(K, -1).mean(1)
        fine_absorption[m] = absorption_sub.reshape(K, -1).mean(1)
        rest_sigma = (np.asarray(data.rest.xsect(ekin=sub_energy.reshape(-1) * 1e3), dtype=np.float64)
                      .reshape(K, -1).mean(1) * data.barn_to_mass)
        for k in range(K):
            g, w = int(fine_groups[k]), float(within[k])
            if w <= 0:
                continue
            # incoherent elastic and inelastic: sampled outgoing energy and angle
            if rest_sigma[k] > 0 and samples_per_energy > 0:
                e_out, mu = data.rest.sampleScatterIsotropic(ekin=float(E[k] * 1e3),
                                                                     repeat=int(samples_per_energy))
                g_out = group_of_energy(np.asarray(e_out, dtype=np.float64) * 1e-3, edges)
                g_out = np.where(g_out < 0, G - 1, g_out)
                mu = np.asarray(mu, dtype=np.float64)
                weight = np.full(mu.size, w * rest_sigma[k] / mu.size)
                P = legendre_table(mu, L)  # [L+1, S]
                for go in np.unique(g_out):
                    sel = g_out == go
                    mu_s_l[m, g, go] += P[:, sel] @ weight[sel]
                    _deposit(sampled_eta[m, g, go], eta_grid, mu[sel], weight[sel])
            # coherent elastic (Bragg): each reflection's cone, swept across the bin's wavelengths
            if data.crystalline:
                sigma, cosine = data.bragg(sub_wavelength[k])  # [S, H]
                weight = w * sigma / sub_wavelength.shape[1]
                keep = weight > 0
                if keep.any():
                    mu_s_l[m, g, g] += legendre_table(cosine[keep], L) @ weight[keep]
                    _deposit(bragg_eta[m, g, g], eta_grid, cosine[keep], weight[keep])
    mu_s_eta = (_smooth_rows(sampled_eta, smoothing_nodes) + bragg_eta) / (_TWO_PI * node_width)

    def group_average(x: np.ndarray) -> np.ndarray:  # [M, K] -> [M, G]
        out = np.zeros((x.shape[0], G))
        np.add.at(out.T, fine_groups, (x * within).T)
        return out

    fine_total = fine_scatter + fine_absorption
    mu_t = group_average(fine_total)
    mu_a = group_average(fine_absorption)
    fine_weight = per_bin / per_bin.sum()
    keep = fine_weight > 0
    to_tensor = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float64)  # noqa: E731
    return MultigroupLibrary(
        group_edges=to_tensor(edges),
        group_energy=to_tensor(group_energy),
        spectrum_fraction=to_tensor(spectrum_fraction),
        mu_t=to_tensor(mu_t),
        mu_pe=to_tensor(mu_a),
        mu_s_l=to_tensor(mu_s_l),
        eta_grid=to_tensor(eta_grid),
        mu_s_eta=to_tensor(mu_s_eta),
        fine_energy=to_tensor(E[keep]),
        fine_mu_t=to_tensor(fine_total[:, keep]),
        fine_weight=to_tensor(fine_weight[keep]),
        fine_group=torch.as_tensor(np.ascontiguousarray(fine_groups[keep]), dtype=torch.int64),
        materials=names,
        nominal_density=to_tensor(nominal),
        eta_map=None,
    )


def _cache_key(config: SolverConfig, spectrum, entries, options: dict) -> str:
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


def build_neutron_library(config: SolverConfig, spectrum, cache_dir: Optional[str] = "default", materials=None,
                          **options) -> MultigroupLibrary:
    """Build the neutron library for ``config`` (``compute_neutron_library``), or load it from the cache.

    Args:
        config (SolverConfig): the solver configuration.
        spectrum (tuple): (energies in keV, neutrons per keV).
        cache_dir (str or None, optional): cache folder; "default" for ``default_cache_dir()``, None for no cache.
            Defaults to "default".
        materials (Sequence, optional): reference materials instead of ``config.materials``. Defaults to None.
        **options: keyword options of ``compute_neutron_library``.

    Returns:
        MultigroupLibrary: the library.
    """
    if cache_dir == "default":
        cache_dir = default_cache_dir()
    spectrum_pair = spectrum_arrays(spectrum)
    path = None
    if cache_dir is not None:
        entries = _reference_entries(config, materials)
        key = _cache_key(config, spectrum_pair, entries, {k: options[k] for k in sorted(options)})
        path = os.path.join(cache_dir, f"neutron_mglib_{key}.pt")
        if os.path.isfile(path):
            try:
                return MultigroupLibrary.load(path)
            except (KeyError, TypeError, ValueError) as exc:
                warnings.warn(f"rebuilding the library cache {path}: {exc}", RuntimeWarning)
    library = compute_neutron_library(config, spectrum_pair, materials, **options)
    if path is not None:
        os.makedirs(cache_dir, exist_ok=True)
        library.save(path + ".tmp")
        os.replace(path + ".tmp", path)
    return library
