"""Detector and anti-scatter-grid responses as lookup tables, and the angles at which they are evaluated.

:class:`DetectorResponse` tabulates D(E, theta0), the energy deposited per incident photon, and :class:`GridResponse`
tabulates G(E, theta1, theta2), the transmitted fraction of one set of anti-scatter-grid septa (a crossed grid holds a
second set, ``GridResponse.crossed``); tables from a Monte Carlo simulation can replace the analytic builders.
:func:`detector_response` and :func:`anti_scatter_grid` build them for any material of the catalogue from the photon
data (the analytic grid of ``grid_model`` by default), :func:`csi_response` and :func:`focused_1d_grid` from coarse
built-in tables, :func:`tabulated_detector_response` from a user table, and :func:`neutron_screen_response` the counting
response of a neutron converter screen. :func:`group_averaged_responses` averages a pair of responses over each energy
group of a library. :func:`detector_angle` and :func:`grid_angles` give the angles of the photons arriving at the panel.
"""

from __future__ import annotations

import math
import weakref
from dataclasses import dataclass, replace
from typing import Callable, Optional, Sequence, Union

import numpy as np
import torch
from torch import Tensor

from .geometry import ConeGeometry, device_tensor

__all__ = [
    "DetectorResponse",
    "GridResponse",
    "csi_mass_attenuation",
    "lead_mass_attenuation",
    "csi_response",
    "ideal_counting_response",
    "energy_weighted_response",
    "material_cross_sections",
    "detector_response",
    "tabulated_detector_response",
    "NEUTRON_SCREENS",
    "neutron_screen_response",
    "no_grid",
    "focused_1d_grid",
    "anti_scatter_grid",
    "group_averaged_responses",
    "grid_angles",
    "detector_angle",
]

SEPTA_DIRECTIONS = ("channels", "rows")
DEPOSITION_MODELS = ("full", "local", "fluorescence_escape")
GRID_MODELS = ("analytic", "septum_shadow")

ArrayLike = Union[Tensor, np.ndarray, Sequence[float]]
MassAttenuation = Callable[[np.ndarray], np.ndarray]

RHO_CSI = 4.51  # g/cm^3
RHO_LEAD = 11.35  # g/cm^3
_EDGE_SPACING_KEV = 1e-3  # keV; the two points of a K/L-edge pair are this far apart

# ---- coarse NIST XCOM tables (total attenuation with coherent scattering, cm^2/g) ----------------
# CsI (Cs 51.15 %, I 48.85 % by weight). Edge pairs: I K-edge 33.17 keV, Cs K-edge 35.98 keV.
_CSI_TABLE = np.array([
    (10.0, 168.0),
    (15.0, 57.5),
    (20.0, 26.6),
    (25.0, 14.6),
    (30.0, 8.9),
    (33.17, 6.6),
    (33.17 + _EDGE_SPACING_KEV, 21.6),
    (35.98, 17.5),
    (35.98 + _EDGE_SPACING_KEV, 31.3),
    (40.0, 23.5),
    (50.0, 12.9),
    (60.0, 7.95),
    (80.0, 3.75),
    (100.0, 2.07),
    (150.0, 0.72),
])
# Pb. Edge pairs: L3 13.04 keV, K 88.00 keV (L2/L1 omitted: lead is opaque there anyway).
_LEAD_TABLE = np.array([
    (10.0, 130.6),
    (13.04, 67.0),
    (13.04 + _EDGE_SPACING_KEV, 157.0),
    (15.0, 111.6),
    (20.0, 86.4),
    (30.0, 30.3),
    (40.0, 14.4),
    (50.0, 8.04),
    (60.0, 5.02),
    (80.0, 2.42),
    (88.0, 1.91),
    (88.0 + _EDGE_SPACING_KEV, 7.68),
    (100.0, 5.55),
    (150.0, 2.01),
])


def _log_log_interpolation(table: np.ndarray, energy_kev: ArrayLike) -> np.ndarray:
    """Interpolate an (E, mu) table linearly in log-log, extrapolating linearly in log-log outside it.

    Args:
        table (np.ndarray): [N, 2] energies in keV (ascending) and mass attenuation coefficients in cm^2/g.
        energy_kev (ArrayLike): photon energies in keV, positive.

    Returns:
        np.ndarray: mass attenuation coefficients in cm^2/g, the shape of ``energy_kev``.
    """
    e = np.asarray(torch.as_tensor(energy_kev).detach().cpu().numpy() if isinstance(energy_kev, Tensor)
                   else energy_kev, dtype=np.float64)
    if np.any(e <= 0):
        raise ValueError("energies must be positive")
    log_energy, log_mu = np.log(table[:, 0]), np.log(table[:, 1])
    x = np.log(e)
    y = np.interp(x, log_energy, log_mu)
    lo, hi = x < log_energy[0], x > log_energy[-1]
    if np.any(lo):
        s = (log_mu[1] - log_mu[0]) / (log_energy[1] - log_energy[0])
        y = np.where(lo, log_mu[0] + s * (x - log_energy[0]), y)
    if np.any(hi):
        s = (log_mu[-1] - log_mu[-2]) / (log_energy[-1] - log_energy[-2])
        y = np.where(hi, log_mu[-1] + s * (x - log_energy[-1]), y)
    return np.exp(y)


def csi_mass_attenuation(energy_kev: ArrayLike) -> np.ndarray:
    """Return the total mass attenuation of CsI from a coarse XCOM table, interpolated in log-log.

    Args:
        energy_kev (ArrayLike): photon energies in keV.

    Returns:
        np.ndarray: total mass attenuation (coherent scattering included) in cm^2/g, the shape of ``energy_kev``.
    """
    return _log_log_interpolation(_CSI_TABLE, energy_kev)


def lead_mass_attenuation(energy_kev: ArrayLike) -> np.ndarray:
    """Return the total mass attenuation of lead from a coarse XCOM table, interpolated in log-log.

    Args:
        energy_kev (ArrayLike): photon energies in keV.

    Returns:
        np.ndarray: total mass attenuation (coherent scattering included) in cm^2/g, the shape of ``energy_kev``.
    """
    return _log_log_interpolation(_LEAD_TABLE, energy_kev)


# ---- interpolation helper -------------------------------------------------------------------------

def _bracket(nodes: Tensor, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Find the two bracketing nodes and the interpolation weight of each query, clamped to the end nodes.

    Args:
        nodes (Tensor): [N] ascending node values.
        x (Tensor): [...] query values.

    Returns:
        (Tensor, Tensor, Tensor): i0 and i1 [...] indices of the lower and upper nodes, w1 [...] weight of the upper
        node.
    """
    n = nodes.numel()
    if n == 1:
        z = torch.zeros_like(x, dtype=torch.long)
        return z, z, torch.zeros_like(x)
    xc = x.clamp(nodes[0], nodes[-1])
    i1 = torch.searchsorted(nodes, xc.contiguous(), right=True).clamp(1, n - 1)
    i0 = i1 - 1
    x0, x1 = nodes[i0], nodes[i1]
    w1 = ((xc - x0) / (x1 - x0)).clamp(0.0, 1.0)
    return i0, i1, w1


# ---- detector -------------------------------------------------------------------------------------

# device copies of the response tables: response -> {(names, device, dtype): tensors}, dropped with the response
_DEVICE_TABLES: "weakref.WeakKeyDictionary[object, dict]" = weakref.WeakKeyDictionary()


def _tables_on(owner, names: tuple[str, ...], device, dtype: torch.dtype) -> tuple[Tensor, ...]:
    """The tensors ``owner.<name>`` on ``device`` in ``dtype``, copied once per owner, device and dtype.

    Args:
        owner: a frozen response object.
        names (tuple[str, ...]): attribute names of its tensors.
        device (torch.device | str): the device.
        dtype (torch.dtype): the dtype.

    Returns:
        tuple[Tensor, ...]: the tensors, in the order of ``names``.
    """
    per_owner = _DEVICE_TABLES.setdefault(owner, {})
    key = (names, str(torch.device(device)), dtype)
    tables = per_owner.get(key)
    if tables is None:
        tables = tuple(getattr(owner, name).to(device, dtype) for name in names)
        per_owner[key] = tables
    return tables

@dataclass(frozen=True, eq=False)
class DetectorResponse:
    """Detector response lookup table D(E, theta0), in keV deposited per incident photon.

    Queries are interpolated bilinearly and clamped to the end nodes; the absolute value of the query angle is used.

    Attributes:
        energy_kev (Tensor): [E] ascending node energies in keV.
        theta_rad (Tensor): [T] ascending node angles in rad, in [0, pi/2], between the photon direction and the panel
            normal.
        response (Tensor): [E, T] keV deposited per incident photon (1 per photon for a counting detector).
        name (str): label of the response. Defaults to "detector".
    """

    energy_kev: Tensor
    theta_rad: Tensor
    response: Tensor
    name: str = "detector"

    def __post_init__(self) -> None:
        """Check that ``response`` is [E, T]."""
        if self.response.shape != (self.energy_kev.numel(), self.theta_rad.numel()):
            raise ValueError(f"response must be [E, T] = [{self.energy_kev.numel()}, {self.theta_rad.numel()}], "
                             f"got {tuple(self.response.shape)}")

    def at(self, group_energy: Tensor, theta: Tensor) -> Tensor:
        """Interpolate the table bilinearly at group energies and angles.

        Args:
            group_energy (Tensor): [G] energies in keV.
            theta (Tensor): [...] angles to the panel normal in rad.

        Returns:
            Tensor: [G, ...] response, on the device and in the dtype of ``theta``.
        """
        device, dtype = theta.device, theta.dtype
        energy_nodes, theta_nodes, table = _tables_on(self, ("energy_kev", "theta_rad", "response"), device, dtype)
        e = group_energy.to(device, dtype).reshape(-1)
        ie0, ie1, we = _bracket(energy_nodes, e)  # [G]
        it0, it1, wt = _bracket(theta_nodes, theta.abs())  # [...]
        r0 = table[ie0]  # [G, T]
        r1 = table[ie1]
        table_at_energy = r0 + (r1 - r0) * we[:, None]  # [G, T]
        a = table_at_energy[:, it0]  # [G, ...]
        b = table_at_energy[:, it1]
        return a + (b - a) * wt


def _theta_nodes_detector(n: int = 181, max_deg: float = 89.5) -> np.ndarray:
    """Return angle nodes uniform from 0 to ``max_deg`` degrees.

    Args:
        n (int, optional): number of nodes. Defaults to 181.
        max_deg (float, optional): largest angle in degrees. Defaults to 89.5.

    Returns:
        np.ndarray: [n] angles in rad.
    """
    # uniform in angle; D varies smoothly in theta (the 1/cos path scaling saturates at large theta)
    return np.radians(np.linspace(0.0, max_deg, n))


def csi_response(thickness_cm: float = 0.06, density: float = RHO_CSI,
                 energies: Optional[ArrayLike] = None,
                 mass_attenuation: Optional[MassAttenuation] = None,
                 thetas: Optional[ArrayLike] = None) -> DetectorResponse:
    """Build the response of an energy-integrating CsI scintillator with the oblique path length ``t / cos(theta)``.

    Every interacting photon deposits its full energy, ``D(E, theta) = E * (1 - exp(-mu(E) * rho * t / cos(theta)))``
    in keV per incident photon.

    Args:
        thickness_cm (float, optional): scintillator thickness t in cm. Defaults to 0.06.
        density (float, optional): density rho in g/cm^3. Defaults to ``RHO_CSI`` (4.51).
        energies (ArrayLike, optional): table energies in keV; None uses 10 to 150 keV every 0.5 keV (pass the group
            energies to make the table exact at the groups). Defaults to None.
        mass_attenuation (Callable, optional): mass attenuation mu in cm^2/g as a function of keV (numpy in and out);
            None uses :func:`csi_mass_attenuation`. Defaults to None.
        thetas (ArrayLike, optional): table angles in rad; None uses 181 nodes from 0 to 89.5 degrees. Defaults to None.

    Returns:
        DetectorResponse: the response, float64 tables on the CPU.
    """
    if thickness_cm < 0:
        raise ValueError("thickness must be non-negative")
    energy_nodes = np.sort(np.asarray(np.linspace(10.0, 150.0, 281) if energies is None else
                                      (energies.detach().cpu().numpy() if isinstance(energies, Tensor) else energies),
                                      dtype=np.float64).reshape(-1))
    thetas_rad = np.sort(np.asarray(_theta_nodes_detector() if thetas is None else
                                    (thetas.detach().cpu().numpy() if isinstance(thetas, Tensor) else thetas),
                                    dtype=np.float64).reshape(-1))
    mu = (csi_mass_attenuation if mass_attenuation is None else mass_attenuation)(energy_nodes)
    path = thickness_cm / np.cos(np.clip(thetas_rad, 0.0, math.pi / 2 - 1e-9))  # [T]
    response = energy_nodes[:, None] * (-np.expm1(-np.asarray(mu)[:, None] * density * path[None, :]))
    return DetectorResponse(torch.as_tensor(energy_nodes), torch.as_tensor(thetas_rad), torch.as_tensor(response),
                            name=f"CsI {thickness_cm * 10:.2f} mm (1/cos model)")


def ideal_counting_response() -> DetectorResponse:
    """Build the response D = 1 per photon, so that the signal is the photon fluence.

    Returns:
        DetectorResponse: the constant table.
    """
    e = torch.tensor([1.0, 1000.0], dtype=torch.float64)
    th = torch.tensor([0.0, math.pi / 2], dtype=torch.float64)
    return DetectorResponse(e, th, torch.ones(2, 2, dtype=torch.float64), name="ideal counting")


def energy_weighted_response() -> DetectorResponse:
    """Build the response D = E per photon in keV of an ideal, angle-independent energy-integrating detector.

    The table is linear in E, so the bilinear interpolation reproduces E exactly between its end nodes, 1 and 1000 keV.

    Returns:
        DetectorResponse: the table.
    """
    e = torch.tensor([1.0, 1000.0], dtype=torch.float64)
    th = torch.tensor([0.0, math.pi / 2], dtype=torch.float64)
    return DetectorResponse(e, th, e[:, None].expand(2, 2).clone(), name="ideal energy weighted")


def _default_energy_nodes() -> np.ndarray:
    """Return table energies every 0.5 keV from 10 to 150 keV, then logarithmically spaced up to 20 MeV.

    Returns:
        np.ndarray: [N] ascending energies in keV.
    """
    return np.unique(np.concatenate([np.linspace(10.0, 150.0, 281), np.geomspace(150.0, 20000.0, 161)]))


def _float64_array(values: ArrayLike) -> np.ndarray:
    """Return a tensor, array or sequence as a float64 numpy array.

    Args:
        values (ArrayLike): the values.

    Returns:
        np.ndarray: the values, float64.
    """
    return np.asarray(values.detach().cpu().numpy() if isinstance(values, Tensor) else values, dtype=np.float64)


def _nodes(values: Optional[ArrayLike], default: np.ndarray) -> np.ndarray:
    """Return table nodes as a sorted float64 array, or the default nodes for None.

    Args:
        values (ArrayLike, optional): the nodes.
        default (np.ndarray): nodes used for None.

    Returns:
        np.ndarray: [N] ascending nodes.
    """
    return default if values is None else np.sort(_float64_array(values).reshape(-1))


def material_cross_sections(material: str, energy_kev: ArrayLike, backend=None) -> dict[str, np.ndarray]:
    """Return the mass cross sections of a catalogue material per process from the photon data (XCOM).

    Args:
        material (str): catalogue material name (``cross_sections.MATERIAL_CATALOGUE``), e.g. "cesium_iodide".
        energy_kev (ArrayLike): [K] photon energies in keV.
        backend (photon_data.XcomXraylibBackend, optional): photon data. Defaults to None (loaded on first use).

    Returns:
        dict[str, np.ndarray]: [K] mass cross sections in cm^2/g for "photoelectric", "compton", "rayleigh",
        "pair" and "total".
    """
    from .cross_section_library import parse_formula
    from .cross_sections import material_table
    from .photon_data import resolve_backend

    backend = resolve_backend() if backend is None else backend
    (_, _, formula), = material_table((material,))
    composition = parse_formula(formula, backend.atomic_mass)
    energies = _float64_array(energy_kev).reshape(-1)
    kinds = ("photoelectric", "compton", "rayleigh", "pair", "total")
    return {kind: sum(w * backend.sigma(kind, Z, energies) for Z, w in composition.items()) for kind in kinds}


def material_entry(material, density: Optional[float] = None, backend=None) -> tuple[str, float, dict[int, float]]:
    """Return the name, density and element mass fractions of a catalogue material or a ``Material`` definition.

    Args:
        material (str or cross_sections.Material): catalogue material name or user-defined material.
        density (float, optional): density in g/cm^3. Defaults to None (the nominal density).
        backend (photon_data.XcomXraylibBackend, optional): photon data (atomic weights). Defaults to None (loaded on
            first use).

    Returns:
        (str, float, dict[int, float]): name, density in g/cm^3 and mass fraction per atomic number Z.
    """
    from .cross_section_library import parse_formula
    from .cross_sections import material_table
    from .photon_data import resolve_backend

    backend = resolve_backend() if backend is None else backend
    (name, nominal, formula), = material_table((material,))
    return name, float(nominal if density is None else density), parse_formula(formula, backend.atomic_mass)


# K x-ray lines of xraylib whose escape a detector layer loses (the K-L and K-M lines; the rest are rarer)
K_LINES = ("KA1_LINE", "KA2_LINE", "KA3_LINE", "KB1_LINE", "KB2_LINE", "KB3_LINE", "KB4_LINE", "KB5_LINE")


def k_shell_edge(Z: int, backend) -> Optional[float]:
    """Return the K edge of an element in keV from the photon data, or None when XCOM lists no K edge above 1 keV.

    Args:
        Z (int): atomic number.
        backend (photon_data.XcomXraylibBackend): photon data.

    Returns:
        float or None: the K edge in keV.
    """
    element = backend.element(int(Z))
    labels = tuple(element.edge_labels)
    return float(element.edge_energy_ev[labels.index("K")]) * 1.0e-3 if "K" in labels else None


def k_fluorescence_lines(Z: int) -> list[tuple[float, float]]:
    """Return the K x-ray lines of an element with the number of each line emitted per K-shell vacancy (xraylib).

    Args:
        Z (int): atomic number.

    Returns:
        list[tuple[float, float]]: (line energy in keV, fluorescence yield times radiative rate) per line; empty for
        elements without K lines above 1 keV.
    """
    import xraylib

    try:
        fluorescence_yield = xraylib.FluorYield(int(Z), xraylib.K_SHELL)
    except ValueError:
        return []
    lines = []
    for name in K_LINES:
        try:
            line = getattr(xraylib, name)
            energy, rate = xraylib.LineEnergy(int(Z), line), xraylib.RadRate(int(Z), line)
        except (AttributeError, ValueError):
            continue
        if energy > 1.0 and rate > 0:
            lines.append((float(energy), float(fluorescence_yield * rate)))
    return lines


def k_shell_share(Z: int, energy_kev: np.ndarray, backend) -> np.ndarray:
    """Return the fraction of an element's photoabsorptions that ionize its K shell (xraylib's subshell cross
    sections), zero below the K edge of the photon data.

    Args:
        Z (int): atomic number.
        energy_kev (np.ndarray): [K] photon energies in keV.
        backend (photon_data.XcomXraylibBackend): photon data (the K edge).

    Returns:
        np.ndarray: [K] K-shell share in [0, 1].
    """
    import xraylib

    energies = np.asarray(energy_kev, dtype=np.float64).reshape(-1)
    edge = k_shell_edge(Z, backend)
    share = np.zeros_like(energies)
    if edge is None:
        return share
    try:
        xraylib_edge = xraylib.EdgeEnergy(int(Z), xraylib.K_SHELL)
    except ValueError:
        return share
    for i, energy in enumerate(energies):
        if energy < edge:
            continue
        e = max(float(energy), xraylib_edge * (1.0 + 1e-9))  # the two data sets place the edge a few eV apart
        try:
            share[i] = xraylib.CS_Photo_Partial(int(Z), xraylib.K_SHELL, e) / xraylib.CS_Photo(int(Z), e)
        except ValueError:
            share[i] = 0.0
    return np.clip(share, 0.0, 1.0)


def _fluorescence_escape_deposit(sigma: dict[str, np.ndarray], composition: dict[int, float], density: float,
                                 thickness_cm: float, energy_nodes: np.ndarray, thetas_rad: np.ndarray,
                                 backend) -> np.ndarray:
    """Return the energy a slab deposits per incident photon when its K x-rays escape (method.rst, "Detector models").

    Args:
        sigma (dict[str, np.ndarray]): [E] mass cross sections of the slab material at ``energy_nodes``
            (:func:`material_cross_sections`).
        composition (dict[int, float]): mass fraction per atomic number Z.
        density (float): density in g/cm^3.
        thickness_cm (float): slab thickness t in cm.
        energy_nodes (np.ndarray): [E] photon energies in keV.
        thetas_rad (np.ndarray): [T] incidence angles to the normal in rad.
        backend (photon_data.XcomXraylibBackend): photon data.

    Returns:
        np.ndarray: [E, T] keV deposited per incident photon.
    """
    from scipy.special import expn

    from .cross_sections import ELECTRON_REST_KEV

    t = float(thickness_cm)
    E = energy_nodes
    mu = sigma["total"] * density  # [E] 1/cm
    cosine = np.cos(np.clip(thetas_rad, 0.0, math.pi / 2 - 1e-9))  # [T]
    interacting = -np.expm1(-mu[:, None] * t / cosine[None, :])  # [E, T]
    pair_kept = np.clip(E - 2.0 * ELECTRON_REST_KEV, 0.0, None)
    kept = (sigma["photoelectric"] * E + sigma["compton"] * E * _compton_energy_transfer_fraction(E)
            + sigma["pair"] * pair_kept) / sigma["total"]  # [E] keV per interaction without the K x-ray escape
    if t <= 0:
        return kept[:, None] * interacting
    # depth of the interaction: x(u) inverts the interaction probability, u uniform in [0, 1]
    nodes, weights = np.polynomial.legendre.leggauss(64)
    u, wu = 0.5 * (nodes + 1.0), 0.5 * weights
    with np.errstate(divide="ignore", invalid="ignore"):
        depth = -(cosine[None, :, None] / mu[:, None, None]) * np.log1p(-u[None, None, :] * interacting[:, :, None])
    depth = np.clip(np.nan_to_num(depth, nan=0.5 * t), 0.0, t)  # [E, T, U] (mu = 0: anywhere)
    # depth nodes clustered at both faces, where the escape probability has a logarithmic slope
    x = 0.5 * t * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, 4001)))
    lost = np.zeros((E.size, cosine.size))
    sigma_pe = np.where(sigma["photoelectric"] > 0, sigma["photoelectric"], 1.0)
    for Z, w in composition.items():
        lines = k_fluorescence_lines(Z)
        if not lines:
            continue
        vacancies = w * backend.sigma("photoelectric", Z, E) * k_shell_share(Z, E, backend) / sigma_pe  # [E]
        if not np.any(vacancies > 0):
            continue
        line_energy = np.array([e for e, _ in lines])
        line_mu = sum(wz * backend.sigma("total", Zz, line_energy) for Zz, wz in composition.items()) * density
        escaping = sum(y * e * 0.5 * (expn(2, m * x) + expn(2, m * (t - x)))
                       for (e, y), m in zip(lines, line_mu))  # [X] keV escaping per K vacancy at depth x
        lost += vacancies[:, None] * (np.interp(depth, x, escaping) @ wu)
    per_interaction = kept[:, None] - (sigma["photoelectric"] / sigma["total"])[:, None] * lost
    return per_interaction * interacting


def _compton_energy_transfer_fraction(energy_kev: np.ndarray) -> np.ndarray:
    """Return the mean fraction of the photon energy given to the electron in Klein-Nishina Compton scattering.

    Args:
        energy_kev (np.ndarray): [K] photon energies in keV.

    Returns:
        np.ndarray: [K] mean energy-transfer fractions in [0, 1).
    """
    from .cross_sections import ELECTRON_REST_KEV

    cosines, weights = np.polynomial.legendre.leggauss(256)
    k = np.asarray(energy_kev, dtype=np.float64)[:, None] / ELECTRON_REST_KEV
    ratio = 1.0 / (1.0 + k * (1.0 - cosines[None, :]))  # scattered / incident photon energy
    cross_section = ratio ** 2 * (ratio + 1.0 / ratio - (1.0 - cosines[None, :] ** 2))
    return (cross_section * (1.0 - ratio)) @ weights / (cross_section @ weights)


def detector_response(material: str = "cesium_iodide", thickness_cm: float = 0.06, *,
                      density: Optional[float] = None, mode: str = "energy_integrating", deposition: str = "full",
                      energies: Optional[ArrayLike] = None, thetas: Optional[ArrayLike] = None,
                      backend=None) -> DetectorResponse:
    """Build the response of a detector layer of any catalogue material from the photon data, at oblique incidence.

    A photon at angle theta to the normal interacts with probability ``1 - exp(-mu(E) rho t / cos(theta))``; an
    energy-integrating detector records the deposited energy and a photon-counting detector the interacting photons
    (docs/source/method.rst, "Detector and grid responses").

    Args:
        material (str, optional): catalogue material name. Defaults to "cesium_iodide".
        thickness_cm (float, optional): layer thickness t in cm. Defaults to 0.06.
        density (float, optional): density rho in g/cm^3. Defaults to None (the catalogue density).
        mode (str, optional): "energy_integrating" (keV deposited per incident photon) or "photon_counting"
            (counts per incident photon). Defaults to "energy_integrating".
        deposition (str, optional): "full" (every interacting photon deposits its whole energy and is counted),
            "local" (only the energy of the first interaction stays: scattered and annihilation photons escape, and
            Rayleigh scattering is not counted) or "fluorescence_escape" (as "local", but a photoabsorption deposits
            the photon energy minus the K x-rays that escape the layer; a photon-counting detector counts as with
            "local"). Defaults to "full".
        energies (ArrayLike, optional): table energies in keV; None uses 10 to 150 keV every 0.5 keV, then 160 nodes
            logarithmically spaced up to 20 MeV (pass the group energies to make the table exact at the groups).
            Defaults to None.
        thetas (ArrayLike, optional): table angles in rad; None uses 181 nodes from 0 to 89.5 degrees. Defaults to None.
        backend (photon_data.XcomXraylibBackend, optional): photon data. Defaults to None (loaded on first use).

    Returns:
        DetectorResponse: the response, float64 tables on the CPU.
    """
    from .cross_sections import ELECTRON_REST_KEV

    if thickness_cm < 0:
        raise ValueError("thickness must be non-negative")
    if mode not in ("energy_integrating", "photon_counting"):
        raise ValueError(f"mode must be 'energy_integrating' or 'photon_counting', got {mode!r}")
    if deposition not in DEPOSITION_MODELS:
        raise ValueError(f"deposition must be one of {DEPOSITION_MODELS}, got {deposition!r}")
    from .photon_data import resolve_backend

    backend = resolve_backend() if backend is None else backend
    energy_nodes = _nodes(energies, _default_energy_nodes())
    thetas_rad = _nodes(thetas, _theta_nodes_detector())
    sigma = material_cross_sections(material, energy_nodes, backend)
    name, rho, composition = material_entry(material, density, backend)
    path = thickness_cm / np.cos(np.clip(thetas_rad, 0.0, math.pi / 2 - 1e-9))  # [T]
    interacting = -np.expm1(-sigma["total"][:, None] * rho * path[None, :])  # [E, T]
    label = "energy integrating" if mode == "energy_integrating" else "photon counting"
    if deposition == "fluorescence_escape" and mode == "energy_integrating":
        response = _fluorescence_escape_deposit(sigma, composition, rho, thickness_cm, energy_nodes, thetas_rad,
                                                backend)
        return DetectorResponse(torch.as_tensor(energy_nodes), torch.as_tensor(thetas_rad), torch.as_tensor(response),
                                name=f"{name} {thickness_cm * 10:.2f} mm, {label}, {deposition} deposition")
    if deposition == "full":
        per_interaction = np.ones_like(energy_nodes)
    elif mode == "energy_integrating":
        pair_kept = np.clip(1.0 - 2.0 * ELECTRON_REST_KEV / energy_nodes, 0.0, None)
        per_interaction = (sigma["photoelectric"] + sigma["compton"] * _compton_energy_transfer_fraction(energy_nodes)
                           + sigma["pair"] * pair_kept) / sigma["total"]
    else:
        per_interaction = (sigma["total"] - sigma["rayleigh"]) / sigma["total"]
    scale = energy_nodes if mode == "energy_integrating" else np.ones_like(energy_nodes)
    response = (scale * per_interaction)[:, None] * interacting
    return DetectorResponse(torch.as_tensor(energy_nodes), torch.as_tensor(thetas_rad), torch.as_tensor(response),
                            name=f"{name} {thickness_cm * 10:.2f} mm, {label}, {deposition} deposition")


def tabulated_detector_response(energy_kev: ArrayLike, response: ArrayLike, theta_rad: Optional[ArrayLike] = None,
                                name: str = "tabulated detector") -> DetectorResponse:
    """Build a detector response from a user table, as a function of energy and optionally of the incidence angle.

    Args:
        energy_kev (ArrayLike): [E] ascending table energies in keV.
        response (ArrayLike): [E] response per incident photon (keV deposited, or counts), the same at every angle, or
            [E, T] per energy and angle.
        theta_rad (ArrayLike, optional): [T] ascending angles in rad to the panel normal, required for a [E, T] table.
            Defaults to None.
        name (str, optional): label of the response. Defaults to "tabulated detector".

    Returns:
        DetectorResponse: the response, float64 tables on the CPU.
    """
    energy = torch.as_tensor(_float64_array(energy_kev).reshape(-1))
    table = torch.as_tensor(_float64_array(response))
    if energy.numel() > 1 and not bool((energy[1:] > energy[:-1]).all()):
        raise ValueError("energy_kev must be ascending")
    if table.dim() == 1:
        if theta_rad is not None:
            raise ValueError("theta_rad applies to a [E, T] response table only")
        theta = torch.tensor([0.0, math.pi / 2], dtype=torch.float64)
        table = table[:, None].expand(-1, 2).clone()
    else:
        if theta_rad is None:
            raise ValueError("a [E, T] response table needs theta_rad")
        theta = torch.as_tensor(_float64_array(theta_rad).reshape(-1))
        if theta.numel() > 1 and not bool((theta[1:] > theta[:-1]).all()):
            raise ValueError("theta_rad must be ascending")
    return DetectorResponse(energy, theta, table, name=name)


# ---- anti-scatter grid ------------------------------------------------------------------------------

@dataclass(frozen=True, eq=False)
class GridResponse:
    """Anti-scatter-grid transmission lookup table G(E, theta1, theta2) at the grid angles of :func:`grid_angles`.

    Queries are interpolated trilinearly and clamped to the end nodes; the absolute values of the angles are used.

    Attributes:
        energy_kev (Tensor): [E] ascending node energies in keV.
        theta1_rad (Tensor): [T1] ascending angles >= 0 in rad in the v-source plane, from the focusing direction.
        theta2_rad (Tensor): [T2] ascending angles >= 0 in rad in the u-source plane, from the panel normal.
        transmission (Tensor): [E, T1, T2] transmitted fraction of the photons incident on the grid.
        focal_distance_cm (float, optional): distance of the focal line from the panel in cm, which defines the
            focusing direction (``math.inf``: unfocused); None uses ``default_focal_distance`` of the geometry (the
            source-detector distance, or unfocused for a parallel beam). Defaults to None.
        name (str): label of the response. Defaults to "grid".
        septa_along (str): direction of the septa (lamellae) on the panel, "channels" (along u, repeating along the
            rows) or "rows" (along v, repeating along the channels); it sets the axes of :func:`grid_angles`.
            Defaults to "channels".
        crossed (GridResponse, optional): a second set of septa in the other direction (a crossed or 2-D grid); the
            transmission is the product of the two (:meth:`transmission_at`). Defaults to None.
    """

    energy_kev: Tensor
    theta1_rad: Tensor
    theta2_rad: Tensor
    transmission: Tensor
    focal_distance_cm: Optional[float] = None
    name: str = "grid"
    septa_along: str = "channels"
    crossed: Optional["GridResponse"] = None

    def __post_init__(self) -> None:
        """Check that ``transmission`` is [E, T1, T2], the septa direction and the crossed septa."""
        shape = (self.energy_kev.numel(), self.theta1_rad.numel(), self.theta2_rad.numel())
        if tuple(self.transmission.shape) != shape:
            raise ValueError(f"transmission must be [E, T1, T2] = {list(shape)}, got {tuple(self.transmission.shape)}")
        if self.septa_along not in SEPTA_DIRECTIONS:
            raise ValueError(f"septa_along must be one of {SEPTA_DIRECTIONS}, got {self.septa_along!r}")
        if self.crossed is not None and (self.crossed.septa_along == self.septa_along
                                         or self.crossed.crossed is not None):
            raise ValueError("the crossed septa must run in the other direction and have no crossed septa of their own")

    @property
    def depends_on_angles(self) -> bool:
        """True unless the transmission is the same for every angle (as for ``no_grid``)."""
        table = self.transmission
        return self.crossed is not None or not bool((table == table[:, :1, :1]).all())

    def transmission_at(self, group_energy: Tensor, omega: Tensor, pixel_positions: Tensor, geometry,
                        angle: float) -> Tensor:
        """Transmission of photons arriving at pixels, from their grid angles (:func:`grid_angles`).

        With crossed septa the two sets act one after the other: the transmission is the product of the two tables,
        each at the grid angles of its own septa direction.

        Args:
            group_energy (Tensor): [G] energies in keV.
            omega (Tensor): [K, 3] or [..., 3] unit photon directions in the recon frame.
            pixel_positions (Tensor): [rows, channels, 3], or [..., 3] broadcastable with ``omega``, in cm.
            geometry (ConeGeometry or ParallelGeometry): the scan geometry.
            angle (float): view angle in rad.

        Returns:
            Tensor: [G, ...] transmission, as :meth:`at` for the grid angles.
        """
        theta1, theta2 = grid_angles(omega, pixel_positions, geometry, angle, self.focal_distance_cm,
                                     self.septa_along)
        transmission = self.at(group_energy, theta1, theta2)
        if self.crossed is not None:
            transmission = transmission * self.crossed.transmission_at(group_energy, omega, pixel_positions,
                                                                       geometry, angle)
        return transmission

    def at(self, group_energy: Tensor, theta1: Tensor, theta2: Tensor) -> Tensor:
        """Interpolate the table trilinearly at group energies and grid angles.

        Args:
            group_energy (Tensor): [G] energies in keV.
            theta1 (Tensor): [...] angles in the v-source plane in rad.
            theta2 (Tensor): [...] angles in the u-source plane in rad, broadcastable with ``theta1``.

        Returns:
            Tensor: [G, ...] transmission, on the device and in the dtype of ``theta1``.
        """
        device, dtype = theta1.device, theta1.dtype
        theta1, theta2 = torch.broadcast_tensors(theta1, theta2.to(device, dtype))
        energy_nodes, theta1_nodes, theta2_nodes, table = _tables_on(
            self, ("energy_kev", "theta1_rad", "theta2_rad", "transmission"), device, dtype)
        e = group_energy.to(device, dtype).reshape(-1)
        ie0, ie1, we = _bracket(energy_nodes, e)
        table_at_energy = table[ie0] + (table[ie1] - table[ie0]) * we[:, None, None]  # [G, T1, T2]
        i10, i11, w1 = _bracket(theta1_nodes, theta1.abs())
        i20, i21, w2 = _bracket(theta2_nodes, theta2.abs())
        a00 = table_at_energy[:, i10, i20]
        a01 = table_at_energy[:, i10, i21]
        a10 = table_at_energy[:, i11, i20]
        a11 = table_at_energy[:, i11, i21]
        a0 = a00 + (a01 - a00) * w2
        a1 = a10 + (a11 - a10) * w2
        return a0 + (a1 - a0) * w1


# converter screens: (NCrystal configuration of each component with {enrichment}, mass fraction), density in g/cm^3
NEUTRON_SCREENS = {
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

    For a neutron library (``SolverConfig(particle="neutron")``). A neutron at angle theta to the normal is absorbed
    with probability ``1 - exp(-Sigma_a(E) t / cos(theta))``, and every capture gives the same light (4.8 MeV for 6Li,
    conversion electrons for Gd), so the response counts neutrons. Scattering inside the screen is neglected.

    Args:
        screen (str, optional): a ``NEUTRON_SCREENS`` name. Defaults to "lithium_fluoride_zinc_sulfide".
        thickness_cm (float, optional): screen thickness t in cm. Defaults to 0.005.
        lithium6_enrichment (float, optional): 6Li atom fraction of the lithium. Defaults to 0.95.
        density (float, optional): screen density in g/cm^3. Defaults to None (the ``NEUTRON_SCREENS`` density).
        energies (np.ndarray, optional): table energies in keV. Defaults to None (0.1 meV to 1 eV, log-spaced).
        thetas (np.ndarray, optional): table angles in rad. Defaults to None (0 to 89.5 degrees).

    Returns:
        DetectorResponse: counts per incident neutron, float64 tables on the CPU.
    """
    import NCrystal

    if screen not in NEUTRON_SCREENS:
        raise ValueError(f"screen must be one of {tuple(NEUTRON_SCREENS)}, got {screen!r}")
    if not 0.0 <= lithium6_enrichment <= 1.0:
        raise ValueError("lithium6_enrichment must be in [0, 1]")
    components, nominal_density = NEUTRON_SCREENS[screen]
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


def no_grid() -> GridResponse:
    """Build the response of no grid, transmission 1 for every energy and angle.

    Returns:
        GridResponse: the constant table.
    """
    e = torch.tensor([1.0, 1000.0], dtype=torch.float64)
    t = torch.tensor([0.0, math.pi / 2], dtype=torch.float64)
    return GridResponse(e, t, t.clone(), torch.ones(2, 2, 2, dtype=torch.float64), name="no grid")


def _theta_nodes_grid() -> np.ndarray:
    """Return theta1 nodes, dense from 0 to 10 degrees where the lamella shadow opens and coarser up to 89.5 degrees.

    Returns:
        np.ndarray: [N] angles in rad.
    """
    # dense near 0 where the lamella shadow opens (cut-off at atan((pitch - t)/h) ~ 5 deg for the default grid)
    return np.radians(np.unique(np.concatenate([np.linspace(0.0, 10.0, 401), np.linspace(10.0, 89.5, 160)])))


def focused_1d_grid(ratio: float = 10.0, lamella_thickness_cm: float = 0.0036, lamella_height_cm: float = 0.15,
                    pitch_cm: float = 1.0 / 60.0, focal_distance_cm: float = 150.0,
                    mass_attenuation: Optional[MassAttenuation] = None, lead_density: float = RHO_LEAD,
                    energies: Optional[ArrayLike] = None, theta1: Optional[ArrayLike] = None) -> GridResponse:
    """Build the transmission of a focused 1-D lead grid with a geometric lamella-shadow model.

    Lamellae of thickness t and height h repeat with pitch p along v and are focused on a line through the focal spot
    parallel to u; a photon tilted by theta1 passes the interspace (open fraction) or crosses a mean lead path L_s,
    ``G = open + (1 - open) * exp(-mu_Pb(E) * rho_Pb * L_s)``, independent of theta2.

    Args:
        ratio (float, optional): nominal grid ratio, used only in the name (the geometry is set by t, h and p).
            Defaults to 10.0.
        lamella_thickness_cm (float, optional): lamella thickness t in cm. Defaults to 0.0036.
        lamella_height_cm (float, optional): lamella height h in cm. Defaults to 0.15.
        pitch_cm (float, optional): lamella pitch p in cm. Defaults to 1/60 (60 lines per cm).
        focal_distance_cm (float, optional): distance of the focal line from the panel in cm, stored for
            :func:`grid_angles`. Defaults to 150.0.
        mass_attenuation (Callable, optional): mass attenuation ``mu_Pb`` in cm^2/g as a function of keV (numpy in and
            out); None uses :func:`lead_mass_attenuation`. Defaults to None.
        lead_density (float, optional): lead density ``rho_Pb`` in g/cm^3. Defaults to ``RHO_LEAD`` (11.35).
        energies (ArrayLike, optional): table energies in keV; None uses 10 to 150 keV every 0.5 keV. Defaults to None.
        theta1 (ArrayLike, optional): table angles theta1 in rad; None uses nodes dense from 0 to 10 degrees.
            Defaults to None.

    Returns:
        GridResponse: the response, float64 tables on the CPU.
    """
    p, t, h = float(pitch_cm), float(lamella_thickness_cm), float(lamella_height_cm)
    if not (0.0 <= t < p) or h < 0:
        raise ValueError("need 0 <= lamella thickness < pitch and height >= 0")
    nominal = h / (p - t)
    energy_nodes = np.sort(np.asarray(np.linspace(10.0, 150.0, 281) if energies is None else
                                      (energies.detach().cpu().numpy() if isinstance(energies, Tensor) else energies),
                                      dtype=np.float64).reshape(-1))
    theta1_nodes = np.sort(np.asarray(_theta_nodes_grid() if theta1 is None else
                                      (theta1.detach().cpu().numpy() if isinstance(theta1, Tensor) else theta1),
                                      dtype=np.float64).reshape(-1))
    # [E]
    mu = np.asarray((lead_mass_attenuation if mass_attenuation is None else mass_attenuation)(energy_nodes))
    tan_theta1 = np.abs(np.tan(np.clip(theta1_nodes, -math.pi / 2 + 1e-9, math.pi / 2 - 1e-9)))
    cos_theta1 = np.cos(theta1_nodes)
    open_frac = np.maximum(0.0, (p - t) - h * tan_theta1) / p  # [T1]
    shadow = 1.0 - open_frac
    with np.errstate(divide="ignore", invalid="ignore"):
        path = np.where(shadow > 0, (t / p) * h / cos_theta1 / np.where(shadow > 0, shadow, 1.0), 0.0)
    # [E, T1]
    transmission = open_frac[None, :] + shadow[None, :] * np.exp(-mu[:, None] * lead_density * path[None, :])
    theta2_nodes = np.array([0.0, math.pi / 2])
    table = np.repeat(transmission[:, :, None], 2, axis=2)
    return GridResponse(torch.as_tensor(energy_nodes), torch.as_tensor(theta1_nodes), torch.as_tensor(theta2_nodes),
                        torch.as_tensor(table), focal_distance_cm=float(focal_distance_cm),
                        name=f"focused 1D grid (nominal {ratio:g}:1, h/(p-t) = {nominal:.1f}), {1 / p:.0f} lp/cm "
                             f"(geometric model)")


def anti_scatter_grid(geometry: Optional[ConeGeometry], septum_thickness_cm: float,
                      septum_height_cm: Optional[float] = None, *, ratio: Optional[float] = None,
                      lines_per_cm: Optional[float] = None, septum_material="lead", interspace_material="air",
                      focal_distance_cm: Optional[float] = None, pitch_cm: Optional[float] = None,
                      septa_along: str = "channels", density: Optional[float] = None,
                      interspace_density: Optional[float] = None, model: str = "analytic",
                      detector: Optional[DetectorResponse] = None, energies: Optional[ArrayLike] = None,
                      theta1: Optional[ArrayLike] = None, theta2: Optional[ArrayLike] = None,
                      backend=None) -> GridResponse:
    """Build an anti-scatter grid from its septa and interspace, with the attenuation from the photon data.

    The default model is analytic (:func:`grid_model.grid_signal_transmission`): the signal behind the grid relative
    to the signal without it, from the photons that cross it without interacting plus the first-order scatter and the
    fluorescence of the septa (and of a solid interspace) that reach the detector layer. ``model="septum_shadow"`` is
    the geometric septum-shadow model of :func:`focused_1d_grid` with the septum material's attenuation, which ignores
    the interspace, the grid's secondaries and theta2. Septa in both directions (a crossed or 2-D grid) transmit the
    product of the two 1-D transmissions.

    Args:
        geometry (ConeGeometry or ParallelGeometry, optional): the panel; needed for the default pitch and focal
            distance. None requires the pitch (``pitch_cm`` or ``lines_per_cm``) and ``focal_distance_cm``.
        septum_thickness_cm (float): septum thickness t in cm.
        septum_height_cm (float, optional): septum height h in cm (along the panel normal); give it or ``ratio``.
            Defaults to None.
        ratio (float, optional): grid ratio ``h / (p - t)``, which sets the height. Defaults to None.
        lines_per_cm (float, optional): septa per cm, ``1 / p``; give it or ``pitch_cm``. Defaults to None.
        septum_material (str or Material, optional): septum material. Defaults to "lead".
        interspace_material (str or Material, optional): material between the septa ("aluminium", "carbon_fibre",
            ...); the analytic model only. Defaults to "air".
        focal_distance_cm (float, optional): distance of the focal line from the panel in cm, ``math.inf`` for an
            unfocused grid. Defaults to None (``default_focal_distance``: the source-detector distance of a cone beam,
            focused at the focal spot; unfocused for a parallel beam).
        pitch_cm (float, optional): septum pitch p in cm, of both directions for ``"both"``. Defaults to None
            (``1 / lines_per_cm``, else the detector pixel pitch across the septa).
        septa_along (str, optional): "channels" (septa along u, repeating along the rows), "rows" (septa along v,
            parallel to the rotation axis, repeating along the channels) or "both" (septa along u and v, as in the
            2-D collimators of CT detectors). Defaults to "channels".
        density (float, optional): septum density in g/cm^3. Defaults to None (the nominal density).
        interspace_density (float, optional): interspace density in g/cm^3. Defaults to None (the nominal density).
        model (str, optional): "analytic" or "septum_shadow". Defaults to "analytic".
        detector (DetectorResponse, optional): the detector layer that scores the analytic model's signal. Defaults to
            None (0.6 mm of CsI, ``detector_response(deposition="fluorescence_escape")``).
        energies (ArrayLike, optional): table energies in keV; None uses 10 to 150 keV every 0.5 keV, then 160 nodes
            logarithmically spaced up to 20 MeV. Defaults to None.
        theta1 (ArrayLike, optional): table angles theta1 in rad; None uses nodes dense up to twice the cut-off angle
            ``atan((p - t) / h)`` and coarser up to 89.5 degrees. Defaults to None.
        theta2 (ArrayLike, optional): table angles theta2 in rad of the analytic model; None uses every 10 degrees
            up to 80 degrees and 89.5 degrees. Defaults to None.
        backend (photon_data.XcomXraylibBackend, optional): photon data. Defaults to None (loaded on first use).

    Returns:
        GridResponse: the response, float64 tables on the CPU.
    """
    if model not in GRID_MODELS:
        raise ValueError(f"model must be one of {GRID_MODELS}, got {model!r}")
    if pitch_cm is not None and lines_per_cm is not None:
        raise ValueError("give pitch_cm or lines_per_cm, not both")
    if lines_per_cm is not None:
        if not lines_per_cm > 0:
            raise ValueError(f"lines_per_cm must be positive, got {lines_per_cm}")
        pitch_cm = 1.0 / float(lines_per_cm)
    if (septum_height_cm is None) == (ratio is None):
        raise ValueError("give septum_height_cm or ratio, exactly one")
    if septa_along == "both":
        options = dict(ratio=ratio, septum_material=septum_material, interspace_material=interspace_material,
                       focal_distance_cm=focal_distance_cm, pitch_cm=pitch_cm, density=density,
                       interspace_density=interspace_density, model=model, detector=detector, energies=energies,
                       theta1=theta1, theta2=theta2, backend=backend)
        along_channels = anti_scatter_grid(geometry, septum_thickness_cm, septum_height_cm, septa_along="channels",
                                           **options)
        along_rows = anti_scatter_grid(geometry, septum_thickness_cm, septum_height_cm, septa_along="rows", **options)
        name = along_channels.name.replace("focused 1D grid", "focused crossed grid").replace(
            "septa along the channels", "septa along the channels and the rows")
        return replace(along_channels, crossed=along_rows, name=name)
    if septa_along not in SEPTA_DIRECTIONS:
        raise ValueError(f"septa_along must be one of {SEPTA_DIRECTIONS + ('both',)}, got {septa_along!r}")
    if pitch_cm is None or focal_distance_cm is None:
        if geometry is None:
            raise ValueError("pass the geometry, or both the pitch (pitch_cm or lines_per_cm) and focal_distance_cm")
    p = float(pitch_cm if pitch_cm is not None else
              (geometry.delta_det_row if septa_along == "channels" else geometry.delta_det_channel))
    f = float(focal_distance_cm if focal_distance_cm is not None else default_focal_distance(geometry))
    t = float(septum_thickness_cm)
    h = float(septum_height_cm) if septum_height_cm is not None else float(ratio) * (p - t)
    if not (0.0 <= t < p) or h < 0 or (model == "analytic" and h == 0):
        raise ValueError(f"need 0 <= septum thickness < pitch ({p:g} cm) and height > 0")
    energy_nodes = _nodes(energies, _default_energy_nodes())
    if theta1 is None:
        cutoff_deg = math.degrees(math.atan2(p - t, h))
        dense = np.radians(np.linspace(0.0, min(89.5, 2.0 * cutoff_deg), 401))
        theta1 = np.unique(np.concatenate([dense, _theta_nodes_grid()]))
    from .photon_data import resolve_backend

    backend = resolve_backend() if backend is None else backend
    septum_name, rho, _ = material_entry(septum_material, density, backend)
    label = (f"{septum_name} septa {t * 10:.3g} mm x {h * 10:.3g} mm at {p * 10:.3g} mm pitch "
             f"(ratio {h / (p - t):.1f})")
    if model == "septum_shadow":
        mass_attenuation = material_cross_sections(septum_material, energy_nodes, backend)["total"]
        grid = focused_1d_grid(lamella_thickness_cm=t, lamella_height_cm=h, pitch_cm=p, focal_distance_cm=f,
                               mass_attenuation=lambda e: np.interp(e, energy_nodes, mass_attenuation),
                               lead_density=rho, energies=energy_nodes, theta1=theta1)
        return replace(grid, septa_along=septa_along,
                       name=f"focused 1D grid, {label}, septa along the {septa_along}")
    from .grid_model import grid_signal_transmission

    theta1_nodes = _nodes(theta1, _theta_nodes_grid())
    theta2_nodes = _nodes(theta2, np.radians(np.append(np.arange(0.0, 81.0, 10.0), 89.5)))
    parts = grid_signal_transmission(p, t, h, strip_material=septum_material, interspace_material=interspace_material,
                                     detector=detector, strip_density=density, interspace_density=interspace_density,
                                     energies=energy_nodes, theta1=theta1_nodes, theta2=theta2_nodes, backend=backend)
    table = np.clip(parts["direct"] + parts["secondary"], 0.0, 1.0)
    interspace_name = material_entry(interspace_material, interspace_density, backend)[0]
    return GridResponse(torch.as_tensor(energy_nodes), torch.as_tensor(theta1_nodes), torch.as_tensor(theta2_nodes),
                        torch.as_tensor(table), focal_distance_cm=f, septa_along=septa_along,
                        name=f"focused 1D grid, {label}, {interspace_name} interspace, septa along the {septa_along} "
                             f"(analytic model)")


# ---- responses averaged over the energy groups ---------------------------------------------------------------

def _group_step_nodes(library) -> list[tuple[int, float, float, Tensor]]:
    """Energy nodes of a table that is constant over each group, and the fine energies of each group.

    Each group gets two nodes just inside its edges (and around its group energy), so that a table holding the same
    value at both returns it anywhere inside the group.

    Args:
        library (MultigroupLibrary): the library (``group_edges``, ``group_energy``, ``fine_group``).

    Returns:
        list[tuple[int, float, float, Tensor]]: per group, its index, its two node energies in keV and the bool mask
        of its fine energies.
    """
    edges = library.group_edges.detach().cpu().to(torch.float64)
    energy = library.group_energy.detach().cpu().to(torch.float64)
    fine_group = library.fine_group.detach().cpu()
    out = []
    for g in range(int(energy.numel())):
        high, low = float(edges[g]), float(edges[g + 1])
        inset = min(1e-3, 0.25 * (high - low))
        e = float(energy[g])
        out.append((g, min(low + inset, e), max(high - inset, e), fine_group == g))
    return out


def group_averaged_responses(detector: DetectorResponse, grid_response: GridResponse,
                             library) -> tuple[DetectorResponse, GridResponse]:
    """Average a detector and a grid response over the fine energies of each group of a library.

    The detector response of group g becomes the mean over its fine energies weighted by the source photons
    (``fine_weight``), and the grid transmission the mean weighted by the source photons times the detector response
    at normal incidence, since it multiplies a signal; the angle nodes are kept. A group without source photons keeps
    the responses at its group energy. The new tables are constant over each group, so an evaluation at the group
    energy, as the solver does, returns the group's mean.

    Args:
        detector (DetectorResponse): the detector response.
        grid_response (GridResponse): the grid response (with its crossed septa).
        library (MultigroupLibrary): the library (``fine_energy``, ``fine_weight``, ``fine_group``, ``group_edges``,
            ``group_energy``).

    Returns:
        (DetectorResponse, GridResponse): the averaged responses, float64 tables on the CPU.
    """
    fine_energy = library.fine_energy.detach().cpu().to(torch.float64)
    fine_weight = library.fine_weight.detach().cpu().to(torch.float64)
    group_energy = library.group_energy.detach().cpu().to(torch.float64)
    groups = _group_step_nodes(library)
    theta = detector.theta_rad.to(torch.float64)
    normal = detector.at(fine_energy, torch.zeros(1, dtype=torch.float64))[:, 0]  # [K]

    def averaged(values_at, weight: Tensor) -> tuple[Tensor, Tensor]:
        """Step table [2G, ...] of the weighted group means of ``values_at(energies)`` and its energy nodes."""
        nodes, rows = [], []
        for g, low, high, mask in groups:
            w = weight[mask]
            if bool(mask.any()) and float(w.sum()) > 0:
                mean = torch.tensordot(w, values_at(fine_energy[mask]), dims=1) / w.sum()
            else:
                mean = values_at(group_energy[g:g + 1])[0]
            nodes += [low, high]
            rows += [mean, mean]
        order = sorted(range(len(nodes)), key=lambda i: nodes[i])
        return torch.tensor([nodes[i] for i in order], dtype=torch.float64), torch.stack([rows[i] for i in order])

    nodes, table = averaged(lambda e: detector.at(e, theta), fine_weight)
    averaged_detector = DetectorResponse(nodes, theta, table, name=f"{detector.name} (group-averaged)")

    def averaged_grid(grid: GridResponse) -> GridResponse:
        """The grid table (and its crossed septa) averaged over each group."""
        t1 = grid.theta1_rad.to(torch.float64)
        t2 = grid.theta2_rad.to(torch.float64)
        theta1, theta2 = t1[:, None].expand(-1, t2.numel()), t2[None, :].expand(t1.numel(), -1)
        nodes, table = averaged(lambda e: grid.at(e, theta1, theta2), fine_weight * normal)
        crossed = None if grid.crossed is None else averaged_grid(grid.crossed)
        return replace(grid, energy_kev=nodes, transmission=table, crossed=crossed,
                       name=f"{grid.name} (group-averaged)")

    return averaged_detector, averaged_grid(grid_response)


# ---- angles -------------------------------------------------------------------------------------------

def default_focal_distance(geometry) -> float:
    """Focal distance of a grid built for a geometry.

    It is the source-detector distance of a cone beam (a grid focused at the focal spot) and infinite for a parallel
    beam (an unfocused grid, septa parallel to the panel normal).

    Args:
        geometry (ConeGeometry or ParallelGeometry): the scan geometry.

    Returns:
        float: the focal distance in cm, ``math.inf`` for a parallel beam.
    """
    return math.inf if geometry.is_parallel else float(geometry.source_detector_dist)


def detector_angle(omega: Tensor, geometry: ConeGeometry, angle: float,
                   pixel_positions: Optional[Tensor] = None) -> Tensor:
    """Compute the angle theta0 between the photon direction and the inward panel normal ``-n_hat``.

    Args:
        omega (Tensor): [..., 3] photon directions in the recon frame (any length).
        geometry (ConeGeometry): the scan geometry.
        angle (float): view angle in rad.
        pixel_positions (Tensor, optional): [..., 3] panel points broadcastable with ``omega`` whose local normal is
            used on a curved panel (``ConeGeometry.local_panel_axes``). Defaults to None, the normal at the panel
            center.

    Returns:
        Tensor: [...] angles theta0 in rad.
    """
    _, _, n_hat = geometry.panel_axes(angle)
    n = device_tensor(n_hat, omega.device, omega.dtype)
    if geometry.use_curved_detector and pixel_positions is not None:
        n = geometry.local_panel_axes(pixel_positions.to(omega.device, omega.dtype), angle)[2]
    c = (omega * (-n)).sum(-1) / torch.linalg.norm(omega, dim=-1)
    return torch.arccos(c.clamp(-1.0, 1.0))


def grid_angles(omega: Tensor, pixel_positions: Tensor, geometry: ConeGeometry, angle: float,
                focal_distance: Optional[float] = None, septa_along: str = "channels") -> tuple[Tensor, Tensor]:
    """Compute the grid angles (theta1, theta2) of photons arriving at pixels.

    The grid is 1-D, its lamellae run along u and repeat along v, focused on the line parallel to u at
    ``focal_distance`` from the panel along ``n_hat``; theta1 is the angle in the v-source plane from the focusing
    direction and theta2 the angle in the u-source plane from the panel normal. Septa along the rows swap the roles of
    u and v. On a curved panel the axes are those of the surface at each pixel (``ConeGeometry.local_panel_axes``):
    septa along the channels focus on the line at ``focal_distance`` along the normal from the central row of each
    column, septa along the rows on the line at ``focal_distance`` along each pixel's normal (the source axis for the
    source-detector distance).

    Args:
        omega (Tensor): [K, 3] or [..., 3] unit photon directions in the recon frame.
        pixel_positions (Tensor): [rows, channels, 3], or [..., 3] broadcastable with ``omega``, pixel positions in
            cm in the recon frame.
        geometry (ConeGeometry): the scan geometry.
        angle (float): view angle in rad.
        focal_distance (float, optional): distance of the focal line from the panel in cm, ``math.inf`` for an
            unfocused grid; None uses ``default_focal_distance(geometry)`` (focused at the focal spot of a cone beam,
            unfocused for a parallel beam). Defaults to None.
        septa_along (str, optional): "channels" (lamellae along u) or "rows" (lamellae along v). Defaults to
            "channels".

    Returns:
        (Tensor, Tensor): theta1 and theta2 in rad, [K, rows, channels] for ``omega`` [K, 3] with ``pixel_positions``
        [rows, channels, 3], else the broadcast shape [...].
    """
    device, dtype = pixel_positions.device, pixel_positions.dtype
    omega = omega.to(device, dtype)
    if septa_along not in ("channels", "rows"):
        raise ValueError(f"septa_along must be one of {SEPTA_DIRECTIONS}, got {septa_along!r}")
    u_hat, v_hat, n_hat = (device_tensor(a, device, dtype) for a in geometry.panel_axes(angle))
    if focal_distance is None:
        focal_distance = default_focal_distance(geometry)
    focal_distance = float(focal_distance)
    unfocused = math.isinf(focal_distance)  # the septa are parallel to the panel normal
    panel_center = device_tensor(geometry.panel_center(angle), device, dtype)
    if omega.dim() == 2 and pixel_positions.dim() == 3:
        a = -omega[:, None, None, :]  # [K, 1, 1, 3]
        pixels = pixel_positions[None]
    else:
        a = -omega
        pixels = pixel_positions
    if geometry.use_curved_detector:  # the axes of the cylinder at each pixel
        u_hat, v_hat, n_hat = geometry.local_panel_axes(pixels, angle)
        if unfocused:
            focus = None
        elif septa_along == "channels":  # focal line at the central row of each column
            focus = pixels - ((pixels - panel_center) * v_hat).sum(-1, keepdim=True) * v_hat + focal_distance * n_hat
        else:  # focal line along each pixel's own normal
            focus = pixels + focal_distance * n_hat
    else:
        focus = None if unfocused else panel_center + focal_distance * n_hat
    if septa_along == "rows":  # the septa repeat along u: theta1 in the u-normal plane
        u_hat, v_hat = v_hat, u_hat
    a_normal = (a * n_hat).sum(-1)
    theta_a = torch.atan2((a * v_hat).sum(-1), a_normal)
    if focus is None:  # an unfocused grid: theta1 from the panel normal (broadcast over the pixels)
        theta1 = theta_a + torch.zeros_like(pixels[..., 0])
    else:
        f = focus - pixels
        theta_f = torch.atan2((f * v_hat).sum(-1), (f * n_hat).sum(-1))
        theta1 = theta_a - theta_f
    theta2 = torch.atan2((a * u_hat).sum(-1), a_normal)
    theta1, theta2 = torch.broadcast_tensors(theta1, theta2)
    return theta1, theta2
