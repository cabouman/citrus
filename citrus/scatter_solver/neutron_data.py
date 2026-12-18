"""Point-wise neutron interaction data for the neutron library builder, from NCrystal.

The module resolves each reference material to an NCrystal configuration (``Material.neutron_data``, the NCrystal
data files of ``NEUTRON_CATALOGUE`` for catalogue materials, or an amorphous solid of the composition) and serves its
scattering and absorption cross sections, its Bragg reflections and its sampled incoherent and inelastic scattering
to ``neutron_library`` through :class:`NCrystalMaterial`. Energies are in keV at the interface (eV inside NCrystal),
wavelengths in Angstrom, mass cross sections in cm^2/g; docs/source/design_notes.rst, "Neutron data", describes the
data.
"""

from __future__ import annotations

import hashlib
import warnings
from typing import Sequence

import numpy as np

from .cross_sections import (MATERIAL_CATALOGUE, Material, _SYMBOL_TO_Z, _xraylib_atomic_mass, material_definition,
                             parse_formula)

__all__ = [
    "NEUTRON_CATALOGUE",
    "AMORPHOUS_DEBYE_TEMPERATURE_K",
    "NCrystalMaterial",
    "neutron_material_configuration",
    "neutron_mass_attenuation",
]

# NCrystal data files of catalogue materials (``cross_sections.MATERIAL_CATALOGUE`` names); the catalogue's density
# replaces the file's. Other materials take ``Material(..., neutron_data=...)`` or become amorphous solids.
NEUTRON_CATALOGUE = {
    "air": "gasmix::air",
    "air_sea_level": "gasmix::air",
    "water": "stdlib::LiquidWaterH2O_T293.6K.ncmat",
    "polyethylene": "stdlib::Polyethylene_CH2.ncmat",
    "polystyrene": "stdlib::Polystyrene_C8H8.ncmat",
    "polyvinyl_chloride": "stdlib::PVC_C2H3Cl.ncmat",
    "aluminium": "stdlib::Al_sg225.ncmat",
    "beryllium": "stdlib::Be_sg194.ncmat",
    "chromium": "stdlib::Cr_sg229.ncmat",
    "copper": "stdlib::Cu_sg225.ncmat",
    "germanium": "stdlib::Ge_sg227.ncmat",
    "gold": "stdlib::Au_sg225.ncmat",
    "iron": "stdlib::Fe_sg229_Iron-alpha.ncmat",
    "lead": "stdlib::Pb_sg225.ncmat",
    "magnesium": "stdlib::Mg_sg194.ncmat",
    "molybdenum": "stdlib::Mo_sg229.ncmat",
    "nickel": "stdlib::Ni_sg225.ncmat",
    "niobium": "stdlib::Nb_sg229.ncmat",
    "palladium": "stdlib::Pd_sg225.ncmat",
    "platinum": "stdlib::Pt_sg225.ncmat",
    "silicon": "stdlib::Si_sg227.ncmat",
    "silver": "stdlib::Ag_sg225.ncmat",
    "tin": "stdlib::Sn_sg141.ncmat",
    "titanium": "stdlib::Ti_sg194.ncmat",
    "tungsten": "stdlib::W_sg229.ncmat",
    "vanadium": "stdlib::V_sg229.ncmat",
    "zinc": "stdlib::Zn_sg194.ncmat",
    "zirconium": "stdlib::Zr_sg194.ncmat",
}
AMORPHOUS_DEBYE_TEMPERATURE_K = 300.0  # Debye temperature of every element of an amorphous solid
_Z_TO_SYMBOL = {Z: s for s, Z in _SYMBOL_TO_Z.items()}

if not set(NEUTRON_CATALOGUE) <= set(MATERIAL_CATALOGUE):
    raise ImportError(f"NEUTRON_CATALOGUE names outside the catalogue: "
                      f"{set(NEUTRON_CATALOGUE) - set(MATERIAL_CATALOGUE)}")


def _register_in_memory(name: str, text: str) -> str:
    """Register NCMAT text with NCrystal under a name and return the name.

    Args:
        name (str): the in-memory file name.
        text (str): the NCMAT text.

    Returns:
        str: ``name``, loadable by ``NCrystal.load``.
    """
    import NCrystal

    NCrystal.registerInMemoryFileData(name, text)
    return name


def _amorphous_ncmat(definition: Material) -> str:
    """Return the NCMAT text of an amorphous Debye solid with a material's element atom fractions and density.

    Args:
        definition (Material): the material.

    Returns:
        str: the NCMAT v7 text.
    """
    mass_fractions = parse_formula(definition.composition)
    moles = {Z: w / _xraylib_atomic_mass(Z) for Z, w in mass_fractions.items()}
    total = sum(moles.values())
    lines = ["NCMAT v7", "@STATEOFMATTER", "  solid", "@DENSITY", f"  {definition.density:.8g} g_per_cm3"]
    for Z, n in sorted(moles.items()):
        lines += ["@DYNINFO", f"  element {_Z_TO_SYMBOL[Z]}", f"  fraction {n / total:.10g}", "  type vdosdebye",
                  f"  debye_temp {AMORPHOUS_DEBYE_TEMPERATURE_K:g}"]
    return "\n".join(lines) + "\n"


def neutron_material_configuration(material, materials: Sequence = ()) -> str:
    """Return the NCrystal configuration string of a reference material, at the material's nominal density.

    ``Material.neutron_data`` wins, then ``NEUTRON_CATALOGUE`` for a catalogue material, then an amorphous Debye solid
    of the composition, with a warning: crystal structure and chemical binding, for example of hydrogen, are then
    approximate. The material's density is appended and replaces any density of the configuration.

    Args:
        material (str or Material): catalogue name or user-defined material.
        materials (Sequence, optional): reference materials that may define the name. Defaults to ().

    Returns:
        str: the configuration string, loadable by ``NCrystal.load``.
    """
    definition = material_definition(material, materials)
    if definition.neutron_data is not None:
        configuration = definition.neutron_data
    elif definition.is_catalogue_entry() and definition.name in NEUTRON_CATALOGUE:
        configuration = NEUTRON_CATALOGUE[definition.name]
    else:
        warnings.warn(f"material {definition.name!r} has no neutron data: using an amorphous Debye solid of its "
                      f"composition (no crystal structure or chemical binding); give Material(..., neutron_data=...)",
                      RuntimeWarning, stacklevel=3)
        key = hashlib.sha256(f"{definition.composition}|{definition.density}".encode()).hexdigest()[:12]
        configuration = _register_in_memory(f"citrus_amorphous_{key}.ncmat", _amorphous_ncmat(definition))
    return f"{configuration};density={definition.density:.10g}gcm3"


class NCrystalMaterial:
    """NCrystal data of one reference material: cross sections, Bragg reflections and sampled scattering.

    The Bragg part (coherent elastic scattering of a polycrystal) is kept as the reflection list, so that the builder
    can place each reflection's cone exactly; the incoherent elastic and inelastic parts (everything for a material
    without a crystal structure) are sampled from NCrystal with their own seeded random generator.

    Args:
        configuration (str): NCrystal configuration string (``neutron_material_configuration``).
        seed (int, optional): seed of the sampling. Defaults to 12345.

    Attributes:
        configuration (str): the configuration string.
        barn_to_mass (float): cm^2/g per barn per atom.
        crystalline (bool): whether the material has a reflection list.
        temperature_k (float): the material's temperature in K.
        rest: NCrystal scatter process of the incoherent elastic and inelastic parts.
    """

    def __init__(self, configuration: str, seed: int = 12345) -> None:
        """Load the material and, for a crystal, its reflection list."""
        import NCrystal

        self.configuration = configuration
        self.full = NCrystal.load(configuration)
        info = self.full.info
        self.barn_to_mass = float(info.numberdensity) / float(info.density)
        self.temperature_k = float(info.getTemperature())
        self.crystalline = bool(info.isCrystalline()) and info.hasHKLInfo()
        self.rest = NCrystal.createScatterIndependentRNG(
            configuration + (";comp=incoh_elas,inelas" if self.crystalline else ""), int(seed))
        if self.crystalline:
            structure = info.structure_info
            self._bragg_scale = 1.0 / (2.0 * float(structure["volume"]) * float(structure["n_atoms"]))
            hkl = np.array([(h[3], h[4], h[5]) for h in info.hklList()], dtype=np.float64)  # mult, d, |F|^2
            self._bragg_weight = hkl[:, 0] * hkl[:, 1] * hkl[:, 2]
            self._bragg_d = hkl[:, 1]

    def sigma(self, energy_kev: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return the scattering and absorption mass cross sections at energies.

        Args:
            energy_kev (np.ndarray): energies in keV.

        Returns:
            (np.ndarray, np.ndarray): scattering and absorption cross sections in cm^2/g.
        """
        e = np.asarray(energy_kev, dtype=np.float64) * 1e3
        scatter = np.asarray(self.full.scatter.xsect(ekin=e), dtype=np.float64)
        absorption = np.asarray(self.full.absorption.xsect(ekin=e), dtype=np.float64)
        return scatter * self.barn_to_mass, absorption * self.barn_to_mass

    def rest_sigma(self, energy_kev: np.ndarray) -> np.ndarray:
        """Return the incoherent elastic plus inelastic scattering mass cross section at energies.

        Args:
            energy_kev (np.ndarray): energies in keV.

        Returns:
            np.ndarray: cross sections in cm^2/g.
        """
        e = np.asarray(energy_kev, dtype=np.float64) * 1e3
        return np.asarray(self.rest.xsect(ekin=e), dtype=np.float64) * self.barn_to_mass

    def sample_rest(self, energy_kev: float, count: int) -> tuple[np.ndarray, np.ndarray]:
        """Sample the incoherent elastic and inelastic scattering of neutrons of one energy.

        Args:
            energy_kev (float): incident energy in keV.
            count (int): number of samples.

        Returns:
            (np.ndarray, np.ndarray): outgoing energies in keV and cosines of the scattering angle, [count] each.
        """
        energy_ev, mu = self.rest.sampleScatterIsotropic(ekin=float(energy_kev) * 1e3, repeat=int(count))
        return np.asarray(energy_ev, dtype=np.float64) * 1e-3, np.asarray(mu, dtype=np.float64)

    def bragg(self, wavelength: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return the Bragg cross section of every reflection and the cosine of its scattering angle.

        A reflection of spacing d scatters wavelengths below 2 d into the cone ``cos(theta) = 1 - lambda^2 / (2 d^2)``
        with cross section ``lambda^2 m d |F|^2 / (2 V n)`` per atom.

        Args:
            wavelength (np.ndarray): [S] wavelengths in Angstrom.

        Returns:
            (np.ndarray, np.ndarray): cross sections in cm^2/g [S, H] (zero past a reflection's cutoff) and cosines
            [S, H].
        """
        lam = np.asarray(wavelength, dtype=np.float64)[:, None]
        allowed = 2.0 * self._bragg_d[None, :] > lam
        sigma = np.where(allowed, self._bragg_scale * lam ** 2 * self._bragg_weight[None, :], 0.0) * self.barn_to_mass
        cosine = np.clip(1.0 - lam ** 2 / (2.0 * self._bragg_d[None, :] ** 2), -1.0, 1.0)
        return sigma, cosine


def neutron_mass_attenuation(material, energy_kev, materials: Sequence = ()) -> np.ndarray:
    """Return the total mass attenuation (scattering plus absorption) of a material for neutrons.

    Args:
        material (str or Material): catalogue name or user-defined material.
        energy_kev (float or array): energies in keV.
        materials (Sequence, optional): reference materials that may define the name. Defaults to ().

    Returns:
        np.ndarray: attenuation in cm^2/g at each energy.
    """
    scatter, absorption = NCrystalMaterial(neutron_material_configuration(material, materials)).sigma(
        np.atleast_1d(np.asarray(energy_kev, dtype=np.float64)))
    return scatter + absorption
