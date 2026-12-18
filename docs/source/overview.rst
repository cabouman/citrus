Overview
========

Package layout
--------------

``citrus.citrus``
    The CITRUS algorithm: :func:`~citrus.citrus.citrus_recon` (the coupled reconstruction loop),
    :func:`~citrus.citrus.mbir_recon` (the same MBIR loop without the solver, for comparison),
    :func:`~citrus.citrus.citrus_step` (one scatter step of one view; ``citrus_view_step`` from prebuilt fields) and its
    operators ``uncollided_operator``, ``first_collision_operator``, ``multiple_collision_operator``,
    ``accumulator_update_operator``, ``project_scatter``; the primaries of all views (``primary_signals``, MBIRTORCH
    projections of the material maps); the density model (one material map at a time), the line-integral corrections
    of the loop (water linearization, hardening offset, known objects) and the compact per-view state storage.

``citrus.multigrid``
    ``Stage``: the multigrid stages of a ``Schedule``, coarse voxels on binned data first, each stage starting from
    the previous one's volume and scatter state.

``citrus.scatter_solver``
    The LBTE source iteration solver. :class:`~citrus.scatter_solver.scatter_solver.ScatterSolver` assembles the
    stages of one view; the modules hold the stages:

    ============================= ================================================================================
    ``config``                    ``SolverConfig``: every discretization parameter
    ``geometry``                  ``Grid``, ``ConeGeometry``, ``ParallelGeometry`` (MBIRTORCH conventions)
    ``cross_sections``            the material catalogue, the multigroup library container, per-voxel coefficients,
                                  a synthetic test library
    ``photon_data``               the photon data: NIST XCOM cross sections (downloaded on first use), xraylib
                                  angular distributions
    ``cross_section_library``     the library builder from those data, cached on disk
    ``neutron_data``              the neutron data from NCrystal: material configurations, cross sections, Bragg
                                  reflections, sampled scattering
    ``neutron_library``           the neutron library builder from those data, cached on disk
    ``source``                    point source or parallel beam: collimated field, off-focal emission, emission
                                  profile, beam filter
    ``detector``, ``grid_model``  detector responses, neutron screens, anti-scatter grids (analytic model of the septa)
    ``angular_quadrature``        direction sets, real spherical harmonics, the scattering-source operator
    ``linear_discontinuous_cell`` the linear-discontinuous cell equations and their closed-form solve
    ``wavefront``                 the diagonal-plane ordering of the sweep
    ``transport_sweep``           the batched linear-discontinuous discrete-ordinates sweep
    ``source_iteration``          source iteration over collision order
    ``uncollided``                uncollided fluence and first-collision source
    ``scatter_image``             collapsed-cone scatter image, finite-cone footprint, primary image
    ``ray_tracing``               exact Siddon ray tracer behind the ``Projectors`` interface
    ``kernels``                   fused Triton kernels (float32 CUDA) with PyTorch reference paths
    ============================= ================================================================================

``citrus.recon``
    ``mbir_bridge``: the MBIRTORCH ``ConeBeamModel`` or ``ParallelBeamModel`` matching the solver's geometry, FDK or
    the filtered back projection of a parallel beam (with redundancy weights over a range that is not whole
    rotations, left to MBIRTORCH when it applies them, none for a helical scan), the warm-started and resumable MBIR
    iterations, projections onto chunks of views.

``citrus.utilities``
    The WLAB phantom with its grid and its cone-beam and parallel-beam geometries, the interpolating attenuation <->
    density model of the reference materials, the object size and mean composition that set the energy groups, the
    view angles (short scan by default) and helical scans, synthetic data with scatter (``synthesize_cone_beam_data``
    for any density model or volume, ``synthesize_wlab_dataset``), a GPU memory cap and plotting helpers.

Scope of the solver
-------------------

* Photon energies from kV imaging to MV beams: the user's spectrum, or one monoenergetic line, in 6 groups (by
  default) from 10 keV to the spectrum maximum whose edges follow the scattered photons; Compton scattering (no
  Doppler broadening) and Rayleigh scattering with the cross sections of NIST XCOM and the angular distributions of
  xraylib, with an angular table whose nodes follow the forward peaks; photoelectric absorption (and pair production
  at MV) as local deposition.
* Reference materials chosen from a catalogue of compounds, tissues and all elements, or defined by the user
  (``SolverConfig.materials``, :doc:`conventions`, "Materials"); every voxel is a mixture of at most two of them, the
  two whose nominal attenuations bracket its attenuation at the effective energy.
* A point source collimated to a flat or curved panel, with circular or helical views, or a parallel beam; field
  margins past the panel, off-focal emission, an emission profile (from the measured open field) and a beam filter
  whose thickness varies per direction; detector and anti-scatter-grid responses (grid septa along the channels, the
  rows or both) as lookup tables, built from the photon data for any catalogue material or given as a table.
* Thermal and cold neutrons (``SolverConfig(particle="neutron")``): a white beam (a Maxwellian or a measured
  wavelength spectrum) in log-spaced groups; Bragg scattering of polycrystals, incoherent elastic and inelastic
  scattering with transfers up and down in energy, and absorption, from NCrystal; converter screens (6LiF/ZnS,
  Gd2O2S) as detector responses.
* Float32 on CUDA (production; fused Triton kernels) and float64 / CPU (reference and tests).

Repository
----------

``demo/``
    Eight quick-start scripts (:doc:`usage`, "Demos"). ``demo/basic/``: ``demo_basic_1_scatter_solver.py``
    (the scatter solver on one view of the WLAB phantom), ``demo_basic_2_parallel_beam.py`` (a monoenergetic parallel
    beam), ``demo_basic_3_cone_beam.py`` (CITRUS on a circular cone-beam scan), ``demo_basic_4_custom_materials.py``
    (user-defined materials) and ``demo_basic_5_neutron.py`` (neutron CT of a fossil). ``demo/advanced/``:
    ``demo_advanced_1_custom_callbacks.py`` (convergence curves from the callbacks),
    ``demo_advanced_2_helical_cone.py`` (a helical scan on a curved CsI detector with an anti-scatter grid) and
    ``demo_advanced_3_custom_schedules.py`` (CITRUS against other scatter schedules, each built from a view
    function). The spectra, the cached data and the outputs are in ``demo/spectra/``, ``demo/input/`` and
    ``demo/output/``.
``experiments/``
    Reconstructions of measured scans. ``experiments/IGRT/`` holds the scripts of the COBRA2026 pelvis CBCT cases of
    three scanners, each in a low-resolution and a full-resolution version (:doc:`experiments`).
``tests/``
    The test suite (``python -m pytest -q``), including oracle tests: a 1-D slab linear-discontinuous solution,
    particle balance, dense Galerkin assembly, Beer's law, brute-force point-to-point scatter integrals, and the
    identity "N CITRUS steps with fixed densities = N source iterations".
``dev_scripts/``
    Shell scripts (bash; Linux, macOS, Git Bash on Windows): ``create_conda_test_environment.sh``,
    ``clean_install_all.sh``, ``remove_build.sh``, ``deep_clean.sh``, ``run_tests.sh`` (``--slow`` for the slow tests),
    ``build_docs.sh``, ``check_cuda.sh`` (PyTorch / CUDA / Triton availability, the kernel self-checks and the photon
    data), ``wsl_install_test.sh`` (an installation test from GitHub in a fresh environment).
``benchmarks/``
    Benchmarks of the sweep, the first-collision source kernel, the ray tracer and the scatter image per direction
    chunk (``bench_scatter_image.py``), profiles of the CITRUS step per stage (``profile_citrus_step.py``) and per
    kernel (``kernel_profile_step.py``), the GPU memory of the loop (``bench_citrus_memory.py``), the data of
    ``demo_basic_3_cone_beam.py`` at another voxel pitch (``make_demo_data.py``), and ``citrus_study.py``, the CITRUS
    study script with every setting as a flag (:doc:`usage`).
