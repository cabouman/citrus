"""The neutron data of the neutron library builder (citrus/scatter_solver/neutron_data.py): how a reference material
becomes an NCrystal configuration, the catalogue's NCrystal files, and the Bragg reflections against NCrystal's own
coherent elastic cross section.

Skipped when NCrystal is not installed (the ``neutron`` extra).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

NCrystal = pytest.importorskip("NCrystal")

from citrus.scatter_solver import Material  # noqa: E402
from citrus.scatter_solver.neutron_data import (NEUTRON_CATALOGUE, NCrystalMaterial,  # noqa: E402
                                                neutron_mass_attenuation, neutron_material_configuration)

FLUORAPATITE = str(Path(__file__).parent / "data" / "fluorapatite.ncmat")
QUARTZ = "stdlib::SiO2-alpha_sg154_AlphaQuartz.ncmat"


def test_configuration_order():
    """Material.neutron_data wins, then the catalogue's NCrystal file; the nominal density is appended."""
    quartz = Material("quartz", 2.2, "SiO2", neutron_data=QUARTZ)
    assert neutron_material_configuration(quartz) == QUARTZ + ";density=2.2gcm3"
    assert neutron_material_configuration("water") == NEUTRON_CATALOGUE["water"] + ";density=1gcm3"
    assert neutron_material_configuration("aluminium").startswith("stdlib::Al_sg225.ncmat;density=")


def test_amorphous_fallback():
    """A material without neutron data becomes an amorphous solid of its composition and density, with a warning."""
    sand = Material("sand", 1.6, "SiO2")
    with pytest.warns(RuntimeWarning, match="no neutron data"):
        configuration = neutron_material_configuration(sand)
    info = NCrystal.createInfo(configuration)
    assert not info.isCrystalline() and abs(info.density - 1.6) < 1e-6


def test_catalogue_files_load():
    """Every NCrystal file of the catalogue loads at its catalogue density."""
    for name in NEUTRON_CATALOGUE:
        assert NCrystalMaterial(neutron_material_configuration(name)).sigma(np.array([2.5e-5]))[0][0] > 0


def test_bragg_part_of_quartz():
    """The coherent elastic cross section built from the reflection list matches NCrystal's."""
    coherent = NCrystal.load(QUARTZ + ";comp=coh_elas")
    data = NCrystalMaterial(QUARTZ)
    wavelength = np.array([1.0, 1.8, 3.0, 6.0])
    sigma, cosine = data.bragg(wavelength)
    expected = np.asarray(coherent.scatter.xsect(wl=wavelength)) * data.barn_to_mass
    assert np.allclose(sigma.sum(1), expected, rtol=1e-6)
    assert bool((np.abs(cosine) <= 1).all())


def test_fluorapatite_file():
    """The fluorapatite NCMAT file of tests/data (a copy of demo/materials) holds 42 atoms per cell at about
    3.2 g/cm^3 and loads as Material.neutron_data."""
    info = NCrystal.createInfo(FLUORAPATITE)
    assert info.structure_info["n_atoms"] == 42 and abs(info.density - 3.20) < 0.02
    apatite = Material("fluorapatite", 2.6, "Ca5P3O12F", neutron_data=FLUORAPATITE)
    assert NCrystalMaterial(neutron_material_configuration(apatite)).crystalline
    assert neutron_mass_attenuation(apatite, 2.5e-5)[0] > 0
