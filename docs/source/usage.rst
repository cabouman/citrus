Usage and demos
===============

Demos
-----

Eight quick-start scripts in ``demo/`` show how to write a Python script with the CITRUS API: every setting is a
variable in a parameter block at the top, each step has a comment, and the figures are shown at the end. The basic
demos in ``demo/basic/`` cover the solver and one scanner each; the advanced demos in ``demo/advanced/`` follow the
iterations, scan a helix and build custom scatter schedules. The reconstruction demos synthesize their data once and
cache them in ``demo/input/`` under a file name built from the settings that change the data, so later runs load them.

.. code-block:: bash

   python demo/basic/demo_basic_1_scatter_solver.py         # the scatter solver on one view of the WLAB phantom
   python demo/basic/demo_basic_2_parallel_beam.py          # a monoenergetic parallel beam (synchrotron CT)
   python demo/basic/demo_basic_3_cone_beam.py              # CITRUS on a short circular cone-beam scan
   python demo/basic/demo_basic_4_custom_materials.py       # user-defined materials: iodine contrast, dental amalgam
   python demo/basic/demo_basic_5_neutron.py                # neutron CT of a fossil in a white thermal beam
   python demo/advanced/demo_advanced_1_custom_callbacks.py # convergence curves from the callbacks of citrus_recon
   python demo/advanced/demo_advanced_2_helical_cone.py     # a helical scan on a curved detector with a grid
   python demo/advanced/demo_advanced_3_custom_schedules.py # CITRUS against other scatter schedules

``demo_basic_1_scatter_solver.py`` builds the cross-section library of the default reference materials (on first use
it downloads the NIST XCOM photon data and builds the library; both are cached), rasterizes the WLAB phantom (a 30 x 20
x 40 cm water prism with lung, air and bone inserts) on a 1 cm grid, solves one view with the default configuration and
shows the primary signal, the scatter signal and the scatter fraction on the detector.

``demo_basic_2_parallel_beam.py`` reconstructs a breast-sized phantom (``breast_phantom``) imaged by a monoenergetic
parallel beam at 32 keV (``ParallelGeometry.from_grid``, ``monoenergetic_spectrum``), with the air gap between the
rotation axis and the panel as a parameter: the scatter that reaches the panel falls as the gap grows. Its figures show
the truth, the initial filtered-backprojection volume and CITRUS.

``demo_basic_3_cone_beam.py`` is the typical circular cone-beam scenario: a short scan of the WLAB phantom with the
sample 125 kVp spectrum of ``demo/spectra`` (the 6 MV linac spectrum is a commented-out alternative, as is a focused
lead anti-scatter grid, ``anti_scatter_grid``, used by the solvers of the data and of the reconstruction). It
synthesizes the counts with ``synthesize_cone_beam_data``, reconstructs them with ``citrus_recon`` (the default
iteration counts, scatter step on every 8th view), prints the relative RMSE of the initial FDK volume and of CITRUS
against the truth and shows the central slices and central-row profiles of the truth, the initial FDK volume and
CITRUS.

``demo_basic_4_custom_materials.py`` defines an iodine contrast agent and a dental amalgam with ``Material``, puts them
in ``SolverConfig.materials`` next to catalogue names and builds a small head phantom (``dental_head_phantom``: a water
cylinder with a bone rod, a vessel of contrast and an amalgam filling) as a density volume whose rows follow
``solver.materials``. The rays through the amalgam are starved of primary photons. MBIRTORCH's metal artifact
reduction weights (``mbirtorch.gen_weights_mar``, the metal segmented in an FDK of the data with a threshold above
cortical bone's attenuation), passed to CITRUS as ``measurement_weights``, down-weight them, and the demo compares the
initial volume and CITRUS outside the filling.

``demo_basic_5_neutron.py`` reconstructs a neutron CT of a fossil-like section (``fossil_phantom``: a 12 cm cylinder of
quartz sand with a fluorapatite bone wall and an epoxy-filled pore) in a room-temperature thermal beam
(``demo/spectra/spectrum_thermal_neutron.txt``) on a 6LiF/ZnS screen (``neutron_screen_response``), with a parallel
beam. The solver is built with ``SolverConfig(particle="neutron")``, so its library comes from NCrystal, and the
materials carry their NCrystal data (``Material.neutron_data``; fluorapatite from
``demo/materials/fluorapatite.ncmat``). CITRUS corrects the scatter, with the hardening correction referenced to quartz
(``reference_material``) and the bone and the epoxy as further hardening materials; the demo compares the initial volume
and CITRUS.

``demo_advanced_1_custom_callbacks.py`` runs CITRUS on the data of ``demo_basic_3_cone_beam.py`` with ``callback`` and
``mbir_callback``: it records the relative RMSE of the volume against the truth and the sinogram residual
``record["sinogram_nrmse"]`` after every MBIR iteration, prints per outer iteration what its record holds (MBIR
iterations taken, scatter change, accumulator change, timings) and plots the convergence curves.

``demo_advanced_2_helical_cone.py`` scans MBIRTORCH's 3-D Shepp-Logan phantom, turned into densities of bone, soft
tissue, muscle and fat (``shepp_logan_head_phantom``), with a helix (``helical_scan``) on a cylindrical panel
(``ConeGeometry(use_curved_detector=True)``) of energy-integrating CsI (``detector_response("cesium_iodide", ...)``)
behind a CT-style grid: tungsten septa parallel to the rotation axis (``anti_scatter_grid(..., septa_along="rows")``),
each focused on the source. The pitch, the number of turns and the panel height are chosen so that the helix covers the
whole height of the head, whose cross-section changes along z; the demo also shows a coronal slice. Its figures show
the truth, the initial FDK volume and CITRUS.

``demo_advanced_3_custom_schedules.py`` reconstructs the data of ``demo_basic_3_cone_beam.py`` six times with
``citrus_recon`` from the same FDK volume with the same frozen regularization, weights and partition seeds, and only
the ``Schedule`` (:doc:`method`, "Schedules") differs: MBIR only (no scatter updates); sequential (one converged
solve per view from the FDK volume, then frozen, the legacy approach); first-order only (zero sweeps); decoupled (a
fresh converged solve per view every outer iteration); CITRUS (the default); and CITRUS with two scatter sweeps per
outer iteration. Each schedule is built in its own section of the script, after a short warm-up run that builds the
library and compiles the kernels. It shows the central slices of the truth, the FDK volume and each reconstruction
with its relative RMSE and run time, and the relative RMSE after every MBIR iteration with the scatter estimates
marked; the decoupled reconstruction takes the longest.

On a GPU the first run of each reconstruction demo, with the synthesis of its data, takes a few minutes.

CITRUS studies
--------------

``benchmarks/citrus_study.py`` compares CITRUS with MBIR without scatter correction, with every setting as a flag, and
writes figures (central slices, central-row profiles, relative RMSE per outer iteration, estimated vs true
scatter-to-primary ratio of view 0), a summary JSON (the settings, the reference materials, the object size and medium
of the energy groups, the RMSE history, the run times and the peak allocated GPU memory) and optionally the CITRUS
volume to ``demo/output/``. The data sets are cached in ``demo/input/``.

.. code-block:: bash

   python benchmarks/citrus_study.py                      # 180 views over a short scan, 0.5 cm grid, the default
                                                          # numbers of outer and MBIR iterations, scatter step on
                                                          # every 8th view (the setting of demo_basic_3)
   python benchmarks/citrus_study.py --end-view-angle 360 # the same over a full rotation
   python benchmarks/citrus_study.py --full               # 180 views over a full rotation, 0.5 cm grid, 20 outer
                                                          # iterations of 1 MBIR iteration, scatter step on every view
   python benchmarks/citrus_study.py --views 36 --delta-voxel 1 --outer-iterations 10 --scatter-view-stride 1 \
       --mbir-iterations 1                                # a quick run
   python benchmarks/citrus_study.py --materials air,water,bone_cortical_icrp   # three reference materials

Flags:

* ``--views`` (default 180), ``--delta-voxel`` (default 0.5), ``--transport-cell-cm`` (default 1, any ratio to the
  voxel pitch; used by the loop's and the truth's solver), ``--outer-iterations`` and ``--mbir-iterations`` per
  outer iteration (by default those of ``CitrusConfig``);
* ``--start-view-angle`` / ``--end-view-angle`` (degrees; the default end is a short scan), ``--full`` (the full
  rotation configuration above);
* ``--scatter-view-stride`` (default 8), ``--scatter-view-interpolation-order`` (``0``-``3`` or ``none``, default
  ``3``);
* ``--materials`` (the reference materials of the loop's density model, comma-separated catalogue names or user
  materials ``name:density:composition``, at least two;
  default ``air,lung_icrp,adipose_icrp,water,muscle_icru44,soft_tissue_icru44,bone_cortical_icrp``);
* ``--no-resume-error-sinogram`` (restart MBIR from the sinogram every outer iteration);
* ``--I0`` (flat-field counts, default 1e5), ``--seed``, ``--no-noise``, ``--regenerate``, ``--truth-sweep``,
  ``--truth-cone``, ``--save-recon`` (also write the CITRUS volume as ``.npy``), ``--memory-cap-mib`` (PyTorch CUDA
  allocator cap; default 85 percent of the device memory, 0 for none), ``--input`` and ``--out`` (the folders of the
  data sets and the outputs).

The script uses the sample 125 kVp spectrum of ``demo/spectra`` and the full-field WLAB geometry.

Names: the data set is ``demo/input/<tag>.npz`` (with ``<tag>.json``), the tag recording the number of views, the voxel
pitch, the angular range (``_short`` for the default short scan), ``_nonoise``, a transport cell size other than 1 cm,
a finer truth discretization and the data-set format (``_v3``); files of other formats are never loaded. The outputs
are ``demo/output/citrus_<tag>[suffixes]_<figure>.png`` and ``citrus_<tag>[suffixes].json``, with the suffixes
``_materials-<names>`` (a set of reference materials other than the default), ``_restart``
(``--no-resume-error-sinogram``), ``_stride<n>`` (with ``_order<k>`` for an interpolation order other than 3) and
``_outer<N>_mbir<n>`` when either count differs from the default.

The truth solver of the data always uses the seven default reference materials (the phantom is water and bone only),
so ``--materials`` changes only the reconstruction loop and every set runs on the same data. Both reconstructions use
the same frozen regularization (MBIRTORCH's automatic estimate on the scatter-free sinogram), the same FDK
initialization, weights, partition sequence and iteration counts, so the two differ only by the scatter correction.

Angular range: the views are evenly spaced over ``[start, end)`` (endpoint excluded, MBIRTORCH's angle convention).
The default end is a short scan, start + 180 degrees + the in-plane fan angle of the panel,
``2 atan(0.5 num_det_channels delta_det_channel / SDD)`` (``utilities.fan_angle``; on a curved panel
``num_det_channels delta_det_channel / SDD``); ``--end-view-angle 360`` (with the default start 0) is a full
rotation. Over a range that is not whole rotations ``citrus_recon`` / ``mbir_recon`` apply redundancy weights
before MBIRTORCH's FDK or filtered back projection (``recon.mbir_bridge.redundancy_weights``; an MBIRTORCH that
applies them itself does so), except for a helical scan, and the sparse-view interpolation runs along the arc. A
parallel beam has no fan angle: its default range is 180 degrees.

Ground truth: the data come from ``synthesize_wlab_dataset`` ("Synthetic data", below), whose scatter of every view
is computed by the scatter solver from the true densities with a fully converged source iteration, and Poisson noise
is drawn on the primary plus scatter counts. This is an intentional inverse crime for the scatter (the truth and the
correction come from the same solver), so the study measures how well the coupled loop converges, not the accuracy
of the scatter model;
``--truth-sweep 16x32 --truth-cone 32x64`` generates the truth with finer angular discretizations than the loop (8x16,
16x32) to expose the solver's own discretization error.

CITRUS
------

.. code-block:: python

   from citrus import CitrusConfig, citrus_recon, mbir_recon
   from citrus.utilities import wlab_solver

   solver = wlab_solver(delta_voxel, geometry=geometry, device="cuda", spectrum=spectrum)   # or any ScatterSolver
   recon, info = citrus_recon(Y, I0, angles, grid, geometry, solver, CitrusConfig(num_outer_iterations=10))
   baseline, _ = mbir_recon(Y, I0, angles, grid, geometry, CitrusConfig(num_outer_iterations=10),
                            regularization=info["regularization"])

``Y`` are the measured counts ``[views, rows, channels]`` with flat field ``I0``; ``grid`` / ``geometry`` describe the
reconstruction grid and the scanner in MBIRTORCH conventions (:doc:`conventions`). ``info`` holds the per-iteration
records (timings, accumulator change, scatter change), the final scatter-to-primary ratio and scatter-count estimate,
and the frozen regularization. A ``callback(k, X_k, record)`` can track the iterates per outer iteration and an
``mbir_callback(i, X, record)`` per MBIR iteration, i = 0 for the FDK initialization, with
``record["sinogram_nrmse"]`` the relative RMSE of the forward projection of X against the corrected sinogram of its
outer iteration, a convergence measure without ground truth (demo_advanced_1 plots it next to the error against
the truth; the
study script records the error against the truth with it).

The entries of ``info``:

* ``records``: one dict per outer iteration (``records[0]`` for the initial volume X_0, ``records[k]`` for X_k) with
  ``outer_iteration``, ``mbir_iterations``, ``sinogram_nrmse_start`` / ``sinogram_nrmse`` (relative RMSE of A X
  against the corrected sinogram before and after its MBIR iterations, with the resumed error sinogram),
  ``scatter_seconds``, ``mbir_seconds`` (of all its MBIR iterations), ``total_seconds``,
  ``volume_change_relative`` (``|X_k - X_{k-1}| / |X_k|``),
  ``scatter_change_relative`` (from outer iteration 2 on: mean absolute change of the scatter-count estimate over its
  mean absolute value), ``hardening_offset_max`` (with ``hardening_materials``: the largest offset
  ``|ln(P / P_ref)|``) and, on CUDA, ``gpu_peak_allocated_mib``; a record with a scatter stage also holds
  ``negative_fraction`` (voxels clamped by the density model), ``accumulator_change_mean`` /
  ``accumulator_change_max`` (relative accumulator change over the computed views; ``converged_sweeps_mean`` instead
  with ``"converged"``), ``transfer_seconds``,
  ``primary_seconds`` and, at ``scatter_view_stride > 1``, ``interpolation_seconds`` (the last two are part of
  ``scatter_seconds``);
* ``spr`` and ``scatter_counts``: the last scatter-to-primary ratio and scatter-count estimate ``Y - Y_c``,
  ``[views, rows, channels]``;
* ``mbir_iterations_total`` and ``outer_iterations_total`` (the iterations of the whole loop), ``regularization``
  (the frozen sigmas), ``state`` (a description of the accumulator storage, one slot per computed view),
  ``init_recon``, ``model``, ``config``, ``schedule`` (the schedule run, with the counts of the config),
  ``seconds`` and ``fdk_seconds`` (the time of the initial volume);
* ``computed_views`` (``[Vc]`` views with a scatter step) and ``view_interpolated`` (``[V]`` bool, True where the
  scatter is interpolated in angle);
* ``grouping_object_size_cm``, ``grouping_medium`` (the object size and medium of the solver's energy groups, None
  when its group rule is not ``"scattered_fluence"``), ``grouping_applied`` (whether ``citrus_recon`` set them;
  False for a prebuilt library) and ``library_seconds`` (time to build or load a lazy solver's library);
* ``emission_profile``: the source's emission profile derived from an open-field image (None for a number);
* ``scatter_scene_slices``: the first and last slice the scatter scene kept at its last update, the others repeating
  them (``extend_scatter_scene``, else None) and ``water_linearization``: the per-pixel map of
  ``beam_hardening_correction`` (else None);
* with ``Schedule.stages``: ``stages``, the info of every stage, each with ``stage``, ``grid``, ``geometry``,
  ``num_views`` and ``state_carried``.

``mbir_recon`` returns the same entries without those of the scatter solver.

The flat field is a number or the measured open-field image, ``[rows, channels]`` for every view or ``[views, rows,
channels]`` per view, in the same units as the counts (a bowtie or beam filter, the heel effect). An image normalizes
the counts pixel by pixel and gives the solver's source the emission profile of the open field for the duration of the
call (:doc:`method`, "Source emission profile and open field"); a per-pixel detector gain map, if known, separates the
gain from the emission:

.. code-block:: python

   recon, info = citrus_recon(Y, open_field, angles, grid, geometry, solver, config)                  # all emission
   recon, info = citrus_recon(Y, open_field, angles, grid, geometry, solver, config, detector_gain=gain)
   info["emission_profile"]                     # [rows, channels], mean 1
   baseline, _ = mbir_recon(Y, open_field, angles, grid, geometry, config)   # the same normalization, no correction

The source of the solver can open the field past the panel's edges, emit off-focal radiation past the field edge and
carry a beam filter whose thickness per pixel hardens the spectrum per direction (:doc:`method`, "Source emission
profile and open field"). With the filter in the source, the profile derived from the open field holds only what the
filter does not explain; the loop can also extend the scatter scene past the reconstructed slab and correct the beam
hardening (:doc:`method`, "Scatter scene beyond the reconstructed slab" and "Beam hardening"):

.. code-block:: python

   from citrus.scatter_solver import SourceModel, filter_thickness_from_transmission

   thickness = filter_thickness_from_transmission(flood_with / flood_without, solver, "aluminium")  # [rows, channels]
   solver.source = SourceModel(field_margin_channels_cm=4.0, field_margin_rows_cm=2.0,
                               off_focal_distance_cm=distances, off_focal_fraction=fractions,
                               filter_material="aluminium", filter_thickness_cm=thickness)
   config = CitrusConfig(extend_scatter_scene=True, beam_hardening_correction=True,
                         hardening_materials=("bone_cortical_icrp",),
                         measurement_weights=taper,            # e.g. half-fan redundancy weights, 0 on dead pixels
                         air_threshold=0.02,                   # 1/cm: below this, air in the scatter solver's scene
                         known_objects=couch)                  # [R, C, S] attenuation of the couch model
   recon, info = citrus_recon(Y, open_field, angles, grid, geometry, solver, config)
   info["scatter_scene_slices"], info["water_linearization"]    # (first, last slice kept), the per-pixel map

Projections that the scanner has already divided by its flood image take a number as the flat field: an image would
give the solver's source the flat emission profile of a flood-corrected open field. :doc:`experiments` shows these
settings on measured scans of three scanners.

The iteration counts and the view schedule (:doc:`method`, "MBIR iterations per outer iteration" and "Scatter step
on every m-th view"):

.. code-block:: python

   config = CitrusConfig()                    # the schedule's counts: 14 outer iterations of 8 MBIR iterations
   # 20 outer iterations of 2 MBIR iterations: 20 scatter steps, 40 MBIR iterations
   config = CitrusConfig(num_outer_iterations=20, mbir_iterations_per_outer_iteration=2)
   # scatter step on every 4th view, the others interpolated in angle (Catmull-Rom, order 3, by default)
   config = CitrusConfig(num_outer_iterations=10, scatter_view_stride=4, scatter_view_interpolation_order=1)
   recon, info = citrus_recon(Y, I0, angles, grid, geometry, solver, config)
   info["computed_views"], info["view_interpolated"]                    # [Vc] indices, [V] bool

``num_outer_iterations=N`` runs N outer iterations and ``mbir_iterations_per_outer_iteration=n`` runs n MBIR
iterations in each; stronger scatter needs more outer iterations (:doc:`method`, "MBIR iterations per outer
iteration"). Set in the config, the two counts overwrite those of the schedule. ``mbir_recon`` with the same config
runs the same MBIR iterations without the correction.

The schedule (:doc:`method`, "Schedules") sets the counts, a stopping threshold, the scatter sweeps per outer
iteration and the scatter updates; CITRUS, one sweep per outer iteration, is the default:

.. code-block:: python

   schedule = Schedule(scatter_sweeps_per_outer_iteration=2)                 # CITRUS with two sweeps per step
   schedule = Schedule(num_outer_iterations=30, outer_change_threshold=1e-3)  # stop when the volume settles
   schedule = Schedule(scatter_sweeps_per_outer_iteration="converged")        # decoupled: a converged solve per view
   schedule = Schedule(scatter_sweeps_per_outer_iteration="converged", num_scatter_updates=1)  # sequential
   recon, info = citrus_recon(Y, I0, angles, grid, geometry, solver, schedule=schedule)
   info["schedule"], info["outer_iterations_total"]

Multigrid stages (:doc:`method`, "Multigrid stages") run the loop on coarse grids and binned data first. A ``Stage``
gives its voxel size (any factor of at least 1), detector binning and view stride as factors of the full-resolution
grid and data, and its number of outer iterations; the last stage is at full resolution:

.. code-block:: python

   from citrus import Schedule, Stage

   stages = (Stage(voxel_factor=4, row_binning=8, channel_binning=4, view_stride=2, num_outer_iterations=6),
             Stage(voxel_factor=2, row_binning=4, channel_binning=2, num_outer_iterations=3),
             Stage(num_outer_iterations=1))
   # voxels of 5 mm over a 0.947 mm grid: Stage(voxel_factor=0.5 / 0.0947, ...)
   recon, info = citrus_recon(Y, I0, angles, grid, geometry, solver, config, schedule=Schedule(stages=stages))
   info["stages"][0]["grid"], info["stages"][-1]["state_carried"]

The other settings of the schedule and of the config apply to every stage, and so do the MBIR settings and the region of
a given ``model``; the config's ``scatter_view_stride`` counts full-resolution views. ``info`` is the last stage's, with
``info["stages"]`` the info of every stage (with ``"grid"``, ``"geometry"``, ``"num_views"`` and ``"state_carried"``),
and the records the callbacks receive carry ``"stage"``. A stage's grid has round(n / ``voxel_factor``) voxels along
an axis of n, their pitch set so that they fill the full grid's box, so every stage keeps the full grid's transport
grid and with it the scatter state.

``scatter_view_interpolation_order``: 3 cubic Catmull-Rom on 4 neighbors
(default), 2 quadratic (3-point
Lagrange), 1 linear, 0 nearest computed view; ``None`` leaves the skipped views uncorrected (diagnostics only); ignored
at ``scatter_view_stride=1``. ``scatter_view_indices``, ``angular_neighbors``, ``interpolation_weights`` and
``interpolate_scatter`` of ``citrus.citrus`` expose the view subset and the interpolation.

Other settings of ``CitrusConfig``: ``resume_error_sinogram`` (default ``True``: keep MBIRTORCH's error sinogram
between outer iterations instead of recomputing it with a forward projection; the same reconstruction to float
rounding), ``primary_views_per_chunk`` (views per chunk of the primary projections; default: one sinogram of path
lengths), ``gpu_state_budget_mib`` and ``pinned_memory_limit_gib`` (where the per-view accumulators are stored),
``mbir_subsets_per_iteration`` (subsets of pixel columns that an MBIR iteration updates in turn; ``"auto"`` scales
them with the in-plane size of the volume, :doc:`method`, "Subsets per MBIR iteration"), ``energy_kev``,
``min_counts``, ``base_seed``, ``verbose``, ``extend_scatter_scene`` (:doc:`method`, "Scatter scene beyond the
reconstructed slab") and ``beam_hardening_correction`` and ``hardening_materials`` (:doc:`method`, "Beam hardening"),
``mbir_weighting``, ``measurement_weights`` and ``max_measurement_weight`` (:doc:`method`, "MBIR weights"),
``air_threshold`` and ``known_objects`` (:doc:`method`, "What the scatter solver sees").

A curved (cylindrical) panel and helical views are part of the geometry, so the same calls reconstruct them
(:doc:`method`, "Curved panels and helical scans"; :doc:`conventions`, "Frames"):

.. code-block:: python

   from dataclasses import replace
   from citrus.utilities import helical_scan, view_angles

   panel = replace(geometry, use_curved_detector=True)              # channels are arc lengths on the cylinder
   angles = view_angles(720, end_view_angle=4 * math.pi)            # two turns, unwrapped angles
   helix = helical_scan(panel, angles, pitch_cm=12.0)               # 12 cm of table feed per turn
   # or measured shifts: helix = panel.with_helical_z_shifts(angles, z_shifts), MBIRTORCH's helical_z_shifts
   solver = wlab_solver(delta_voxel, geometry=helix, device="cuda", spectrum=spectrum)
   recon, info = citrus_recon(Y, I0, angles, grid, helix, solver)

The grid must hold the whole object the helix illuminates along z. The geometry of the scan and of the solver
must be the same object (the helical table is keyed by the view angles).

A parallel beam (a synchrotron or another collimated beam) is the geometry ``ParallelGeometry``: the panel at
``axis_detector_dist`` from the rotation axis, perpendicular to the beam, and the same calls reconstruct it with
MBIRTORCH's ``ParallelBeamModel`` (:doc:`method`, "Parallel beams"; :doc:`conventions`, "Frames"). MBIRTORCH gives
detector row r the slice r of the volume, so the rows are the slices of the grid:

.. code-block:: python

   from citrus.scatter_solver import ParallelGeometry, anti_scatter_grid
   from citrus.utilities import parallel_wlab_geometry, view_angles

   geometry = ParallelGeometry.from_grid(grid, axis_detector_dist=30.0, num_det_channels=400, delta_det_channel=0.1)
   # the WLAB prism on wlab_grid(delta_voxel): geometry = parallel_wlab_geometry(delta_voxel, axis_detector_dist=30.0)
   angles = view_angles(360, geometry)                              # 180 degrees, the default range of a parallel beam
   septa = anti_scatter_grid(geometry, 0.002, 0.15)                 # unfocused (septa along the beam) by default
   solver = wlab_solver(delta_voxel, geometry=geometry, device="cuda", spectrum=spectrum, grid_response=septa)
   recon, info = citrus_recon(Y, I0, angles, grid, geometry, solver)   # initial volume: filtered back projection

The scatter reaching the panel depends on the air gap ``axis_detector_dist``; the primary does not (no inverse-square
falloff). ``synthesize_cone_beam_data`` and ``synthesize_wlab_dataset(..., geometry=parallel_wlab_geometry(...))``
generate parallel-beam data, and ``recon.mbir_bridge.make_model`` / ``direct_reconstruction`` build the MBIRTORCH
model and the initial volume of either geometry.

The per-view step is available on its own:

.. code-block:: python

   from citrus import CitrusState, citrus_step
   from citrus.citrus import citrus_view_step

   state = CitrusState()
   for k in range(n):                        # densities rho fixed: n steps = n source iterations
       scatter, primary, state = citrus_step(solver, state, rho, grid, angle)
   # the loop's form: prebuilt fields (from X, no density volume), primary computed elsewhere
   scatter, _, state = citrus_view_step(solver, state, fields, angle, primary=False)

Settings
--------

Every setting of the loop (``CitrusConfig``), of its schedule (``Schedule``, ``Stage``) and of the solver
(``SolverConfig``), with its default; the sections above and :doc:`method` explain them, and the API pages
(:doc:`api/citrus`, :doc:`api/multigrid`, :doc:`api/config`) carry the same descriptions. The first setting of each
group names the group.

**CitrusConfig**

.. list-table::
   :header-rows: 1
   :widths: 34 16 50

   * - setting
     - default
     - meaning
   * - ``num_outer_iterations`` (loop)
     - ``None``
     - outer iterations, one scatter correction each; overwrites the schedule's count when set
   * - ``mbir_iterations_per_outer_iteration``
     - ``None``
     - MBIR iterations per outer iteration; overwrites the schedule's count when set
   * - ``mbir_subsets_per_iteration``
     - ``"auto"``
     - subsets of pixel columns an MBIR iteration updates in turn: a number, ``"auto"`` (16 to 64 from the in-plane
       size of the volume, else the model's own schedule), or ``None`` (the model's own schedule)
   * - ``resume_error_sinogram``
     - ``True``
     - keep MBIRTORCH's error sinogram between outer iterations instead of recomputing it
   * - ``base_seed``
     - ``0``
     - seed of the partition sequence of MBIR iteration i, ``[base_seed, i]``
   * - ``verbose``
     - ``False``
     - print one line per outer iteration (timings, fit, accumulator change)
   * - ``scatter_view_stride`` (scatter stage)
     - ``1``
     - scatter step on the views 0, n, 2n, ...; the others are interpolated in angle
   * - ``scatter_view_interpolation_order``
     - ``3``
     - interpolation of the skipped views: 3 Catmull-Rom, 2 quadratic, 1 linear, 0 nearest, None none
   * - ``energy_kev``
     - ``None``
     - effective energy of the density model; None for the spectrum mean of the library
   * - ``extend_scatter_scene``
     - ``False``
     - continue the body along z in the scatter solver's scene: the slices past the last slice the body fills repeat
       that slice
   * - ``beam_hardening_correction``
     - ``False``
     - map the corrected line integrals per pixel to water's monoenergetic line integrals with the solver's primary
       model (spectrum, beam filter, detector and grid)
   * - ``hardening_materials``
     - ``()``
     - library materials whose hardening beyond water is removed with the offset ln(P / P_ref) of the current volume
       before the water linearization
   * - ``mbir_weighting``
     - ``"uniform"``
     - MBIR weight of a measurement: uniform (all the same) or transmission (Y / I0)
   * - ``measurement_weights``
     - ``None``
     - non-negative multipliers of the MBIR weights, [V, Rd, Cd], [Rd, Cd] or [Cd] (e.g. a half-fan overlap taper);
       0 leaves a measurement out of the fit
   * - ``max_measurement_weight``
     - ``None``
     - cap on the transmission weights of ``mbir_weighting="transmission"``
   * - ``air_threshold``
     - ``None``
     - voxels below this attenuation in 1/cm are air in the volume the scatter solver sees
   * - ``known_objects``
     - ``None``
     - [R, C, S] attenuation of objects known in advance (e.g. the couch): in the scatter scene and the primary, their
       line integrals removed from the corrected data
   * - ``grouping_object_size``
     - ``"auto"``
     - object size in cm of the solver's scattered-fluence groups; auto measures the initial volume (escape
       probability)
   * - ``primary_views_per_chunk``
     - ``None``
     - views per chunk of the primary projections; None keeps one sinogram
   * - ``min_counts`` (data and memory)
     - ``1.0``
     - lower clamp of the (corrected) counts before the log
   * - ``gpu_state_budget_mib``
     - ``2600.0``
     - largest total of the per-view accumulators kept on the GPU, in MiB
   * - ``pinned_memory_limit_gib``
     - ``8.0``
     - largest pinned host allocation for the accumulators, in GiB

**Schedule**

.. list-table::
   :header-rows: 1
   :widths: 34 16 50

   * - setting
     - default
     - meaning
   * - ``num_outer_iterations``
     - ``14``
     - outer iterations N, the most with ``outer_change_threshold``
   * - ``outer_change_threshold``
     - ``None``
     - stop after the first outer iteration whose relative change of the volume falls below it
   * - ``mbir_iterations_per_outer_iteration``
     - ``8``
     - MBIR iterations n per outer iteration
   * - ``scatter_sweeps_per_outer_iteration``
     - ``1``
     - transport sweeps per computed view in each outer iteration (0: first-order scatter alone), or ``"converged"``
   * - ``scatter_change_threshold``
     - ``None``
     - with ``"converged"``, the tolerance of each view's source iteration; None uses the solver's
   * - ``num_scatter_updates``
     - ``None``
     - outer iterations, from the first, that make a new scatter estimate; None updates it in every one
   * - ``stages``
     - ``None``
     - multigrid stages, coarse to fine (``Stage``); None runs one stage at full resolution

**Stage**

.. list-table::
   :header-rows: 1
   :widths: 34 16 50

   * - setting
     - default
     - meaning
   * - ``voxel_factor``
     - ``1``
     - voxel size over that of the reconstruction grid, a number >= 1; round(n / factor) voxels per axis, filling
       the grid's box
   * - ``row_binning``, ``channel_binning``
     - ``1``
     - detector rows and channels averaged into one
   * - ``view_stride``
     - ``1``
     - every n-th view is used
   * - ``num_outer_iterations``
     - ``1``
     - outer iterations of the stage

**SolverConfig**

.. list-table::
   :header-rows: 1
   :widths: 34 16 50

   * - setting
     - default
     - meaning
   * - ``num_groups`` (energy)
     - ``6``
     - energy groups
   * - ``group_edges_method``
     - ``"scattered_fluence"``
     - rule of the group edges: scattered_fluence, equal_fluence or log
   * - ``group_edges_kev``
     - ``None``
     - explicit descending group edges in keV (num_groups + 1 values) instead of the rule
   * - ``grouping_object_size_cm``
     - ``20.0``
     - size in cm of the object in the scattered-fluence rule (CITRUS measures it on the initial volume)
   * - ``grouping_medium``
     - ``"auto"``
     - medium of that rule: auto (the object's mean densities), a reference material name or (name, density) pairs
   * - ``energy_min_kev``
     - ``10.0``
     - lowest group edge; photons scattered below it are absorbed
   * - ``legendre_order``
     - ``7``
     - Legendre order L of the scattering kernel
   * - ``num_eta_table``
     - ``2001``
     - nodes of the tabulated transfer in the cosine of the scattering angle
   * - ``angular_table_grid``
     - ``"adaptive"``
     - placement of those nodes: adaptive (by the curvature of the transfer) or uniform
   * - ``materials`` (materials)
     - the seven defaults
     - reference materials of the library and the density model (catalogue names or ``Material`` definitions, at
       least two)
   * - ``num_polar`` (angle)
     - ``8``
     - Gauss-Legendre polar nodes of the sweep quadrature (at least L + 1)
   * - ``num_azimuthal``
     - ``16``
     - equally spaced azimuths of the sweep quadrature (at least 2 L + 1)
   * - ``transport_cell_cm`` (space)
     - ``1.0``
     - edge of the cubic transport cells
   * - ``quadrature_point_spacing_cm``
     - ``0.5``
     - target spacing of the quadrature points of the first-order scatter
   * - ``uncollided_trace_grid``
     - ``"quadrature"``
     - grid the uncollided fluence is traced through: quadrature, coarse or fine
   * - ``source_iteration_tolerance`` (source iteration)
     - ``1.0e-3``
     - stop a converged solve when the last order is below this fraction of the total
   * - ``max_source_iterations``
     - ``30``
     - most sweeps (collision orders) of a converged solve
   * - ``cone_num_polar`` (scatter image)
     - ``16``
     - polar directions of the cone direction set
   * - ``cone_num_azimuthal``
     - ``32``
     - azimuthal directions of the cone direction set
   * - ``direction_chunk``
     - ``8``
     - directions per octant per sweep chunk and per batch of the scatter image (with the fused kernels both take
       more, as many as fit a memory budget)
   * - ``group_averaged_responses`` (responses)
     - ``False``
     - evaluate the detector response and the grid transmission as their means over the fine energies of each group
       instead of at the group energy (groups that straddle an absorption edge)
   * - ``dtype`` (numerics)
     - ``"float32"``
     - float32 (production) or float64 (reference and tests)

The scatter solver
------------------

.. code-block:: python

   import torch
   from citrus.scatter_solver import (ScatterSolver, SolverConfig, build_solver_library, csi_response,
                                      load_spectrum_txt, no_grid)
   from citrus.utilities import wlab_setup

   grid, geometry, rho = wlab_setup(1.0, device="cuda")       # 1 cm grid, 100 x 75 panel, [7, R, C, S] densities
   config = SolverConfig()                                    # 1 cm transport cells, 0.5 cm quadrature points
   spectrum = load_spectrum_txt("demo/spectra/spectrum_125kvp.txt")   # or monoenergetic_spectrum(energy_kev)
   library = build_solver_library(config, spectrum)           # the reference materials config.materials, cached
   solver = ScatterSolver(library, config, geometry, detector=csi_response(0.06), grid_response=no_grid(),
                          device="cuda", dtype=torch.float32)
   result = solver.solve_view(rho, grid, angle=0.0)
   result.scatter_signal, result.primary["signal"], result.scatter_fraction   # [rows, channels]

``rho`` holds the densities (g/cm^3) of the library's reference materials (``library.materials``) on the fine grid (any
voxel size), at most two nonzero per voxel. The transport runs on the grid of ``transport_cell_cm`` cells that covers
the fine box and the first-order quantities on q\ :sup:`3` points per cell (``quadrature_point_spacing_cm``);
``uncollided_trace_grid`` ("quadrature", "coarse" or "fine") sets the grid through which the uncollided fluence is
traced (:doc:`method`, "Options and secondary components"; :doc:`conventions`, "Grids"). ``ViewResult`` also carries
the scalar and planar fluences per group, the source-iteration history, per-stage timings and peak memory;
``solve_view(..., signal_only=True)`` forms the scatter signal alone, without the images per group, when only the
signal is needed.

Detector, grid and source
-------------------------

The detector response, the anti-scatter grid and the source model are arguments of ``ScatterSolver`` (and of
``utilities.wlab_solver``); :doc:`method`, "Detector and grid responses" and "Source emission profile and open field",
describes the models.

.. code-block:: python

   from citrus.scatter_solver import (SourceModel, anti_scatter_grid, bowtie_emission_profile, detector_response,
                                      emission_profile_from_open_field, tabulated_detector_response)

   detector = detector_response("cesium_iodide", 0.06)                           # energy integrating, full deposition
   detector = detector_response("cesium_iodide", 0.06, deposition="fluorescence_escape")   # K x-rays escape
   detector = detector_response("gadolinium_oxysulfide", 0.02, deposition="local")   # thin screen, MV beams
   detector = detector_response("cadmium_telluride", 0.2, mode="photon_counting")
   detector = tabulated_detector_response(energies_kev, response)                # e.g. from a Monte Carlo run
   septa = anti_scatter_grid(geometry, 0.0036, ratio=10, lines_per_cm=60)      # 10:1 lead grid, analytic model
   septa = anti_scatter_grid(geometry, 0.0036, ratio=10, lines_per_cm=60, interspace_material="aluminium",
                             septa_along="rows", detector=detector)            # scored by the panel's detector
   septa = anti_scatter_grid(geometry, 0.002, 0.15, septa_along="rows", septum_material="tungsten")  # one septum
   septa = anti_scatter_grid(geometry, 0.01, 2.0, septa_along="both", septum_material="tungsten")  # per pixel, 2-D
   septa = anti_scatter_grid(geometry, 0.0036, ratio=10, lines_per_cm=60, model="septum_shadow")  # earlier model
   source = SourceModel(emission_profile=bowtie_emission_profile(geometry, edge_weight=0.2))
   source = SourceModel(emission_profile=emission_profile_from_open_field(open_field, solver, detector_gain=gain))
   solver = ScatterSolver(library, config, geometry, detector=detector, grid_response=septa, source=source,
                          device="cuda")

``detector_response`` takes any catalogue material (:doc:`conventions`, "Materials") or ``Material`` with its
nominal density or ``density=``, ``mode`` "energy_integrating" (keV per photon) or "photon_counting", and
``deposition`` "full", "local" or "fluorescence_escape" (the K x-rays of a photoabsorption that leave the layer are
lost). ``anti_scatter_grid`` takes the septum thickness, the height (``septum_height_cm``, or ``ratio``), the septum
and interspace materials (``septum_material``, default lead, ``interspace_material``, default air),
``focal_distance_cm`` (default: the source-detector distance of a cone beam, infinite, an unfocused grid, for a
parallel beam), the pitch (``lines_per_cm`` or ``pitch_cm``; default: the pixel pitch across the septa) and
``septa_along`` ("channels", the default, "rows", or "both" for a crossed or 2-D grid, whose transmission is the
product of the two directions). Its default model, ``"analytic"``, adds the scatter and fluorescence of the septa
that reach the detector to the photons that cross the grid, scored by ``detector`` (default: 0.6 mm of CsI with the
K x-ray escape), and is computed when the grid is built, on the GPU when there is one, and cached;
``model="septum_shadow"`` is the geometric model of earlier versions (:doc:`method`, "Detector and grid
responses"). ``csi_response`` and ``focused_1d_grid`` remain the built-in CsI and lead models.
``SolverConfig(group_averaged_responses=True)`` makes the solver evaluate both responses as their means over each
energy group (``solver.responses()``), which matters when a group straddles the K edge of the septa or of the
scintillator. ``SourceModel(emission_profile=...)`` takes a
``[rows, channels]`` profile, or ``[views, rows, channels]`` with ``emission_profile_angles``. ``citrus_recon`` sets
the profile itself from an open-field image.

Energy groups and the angular table
-----------------------------------

Two settings of ``SolverConfig`` shape the library (:doc:`method`, "Uncollided fluence and first-collision source" and
"Multigroup and spherical-harmonic discretization"):

* ``group_edges_method``: ``"scattered_fluence"`` (default; equal areas under the estimated source-plus-scattered
  fluence of an object of size ``grouping_object_size_cm``, default 20 cm, made of ``grouping_medium``),
  ``"equal_fluence"`` (equal source photon counts) or ``"log"`` (geometric spacing). ``group_edges_kev`` overrides
  the rule.
* ``grouping_medium``: ``"auto"`` (default: measured on the object, water until then), a reference material's name
  (``"aluminium"`` for an aluminium casting, or the name of a ``Material``) or a mapping ``{"water": 0.9,
  "bone_cortical_icrp": 0.2}`` (g/cm^3) of reference materials. The medium is stored as (name, density) pairs sorted
  by name; the library cache key and the balance use the densities rounded to 3 significant digits, with traces below
  1e-3 of the largest density dropped (``cross_section_library.grouping_medium_densities``), so nearly equal media
  share a cached library.
* ``angular_table_grid``: ``"adaptive"`` (default; ``num_eta_table`` nodes placed by the curvature of the transfer) or
  ``"uniform"``.

.. code-block:: python

   from dataclasses import replace
   from citrus.scatter_solver import load_spectrum_txt

   config = replace(SolverConfig(), num_groups=12)                       # adaptive table, scattered-fluence groups
   spectrum = load_spectrum_txt("demo/spectra/spectrum_6mv.txt")         # a 6 MV linac spectrum
   solver = wlab_solver(0.5, config=config, spectrum=spectrum, device="cuda")
   legacy = replace(SolverConfig(), angular_table_grid="uniform", group_edges_method="equal_fluence")  # 0.5 rules

``wlab_solver`` (and ``ScatterSolver(None, config, ..., spectrum=spectrum)``) returns a solver whose library is built
on first use, so
``citrus_recon`` can first measure the object: with ``CitrusConfig.grouping_object_size = "auto"`` (default) it sets
``grouping_object_size_cm`` to the size measured from the escape probability of the initial volume
(``citrus.utilities.object_size_cm``) and, for
``grouping_medium = "auto"``, the medium to the object's mean densities (``grouping_medium_estimate``) before the
first scatter stage builds the library (cached per size and medium); ``info["grouping_object_size_cm"]`` and
``info["grouping_medium"]`` record them. A number in cm sets the size, a named medium skips its estimate; a solver
given a prebuilt library keeps its config. ``synthesize_cone_beam_data`` takes both from the true object before its
first solve.

Reference materials
-------------------

``SolverConfig.materials`` names the reference materials of the library and of the density model, at least two names
of the catalogue (:doc:`conventions`, "Materials") or user-defined materials, in any order; the library sorts them by
nominal attenuation at the effective energy (``library.materials``) and refuses only members that are nearly
equal there. Look density rows up
by name:

.. code-block:: python

   from dataclasses import replace
   from citrus.scatter_solver.cross_sections import material_index
   from citrus.utilities import attenuation_to_densities, wlab_phantom, wlab_solver

   solver = wlab_solver(1.0, config=replace(SolverConfig(), materials=("air", "water", "bone_cortical_icrp")),
                        device="cuda", spectrum=spectrum)
   rho = wlab_phantom(grid, materials=solver.materials, device="cuda")            # [3, R, C, S]
   material_index(solver.library, "water")                                       # 1
   attenuation_to_densities(solver.library, X)                                   # the density model of the loop

The WLAB phantom (and ``synthesize_wlab_dataset``) needs water and bone among the reference materials;
``cross_sections.WATER`` / ``BONE`` are the rows of the default set only.

A material that is not in the catalogue is defined with ``Material(name, density, composition)``, the nominal density
in g/cm^3 and the composition a formula or mass fractions of formulas, elements and catalogue materials
(:doc:`conventions`, "Materials"). It goes into ``SolverConfig.materials`` next to catalogue names, and everything
else refers to it by its name: ``library.materials``, ``material_index``, ``grouping_medium`` and the density rows.

.. code-block:: python

   from citrus.scatter_solver import Material

   contrast = Material("iodine_solution", 1.01, "0.99*water + 0.01*I")        # 1 % iodine by mass in water
   config = replace(SolverConfig(), materials=("air", "water", contrast, "bone_cortical_icrp"))
   solver = wlab_solver(1.0, config=config, device="cuda", spectrum=spectrum)
   solver.materials                    # ('air', 'water', 'iodine_solution', 'bone_cortical_icrp')
   material_index(solver.library, "iodine_solution")                             # 2

Neutrons
--------

``SolverConfig(particle="neutron")`` builds the solver's library from NCrystal (``neutron_library``, the ``neutron``
extra); the geometry, the loop and the reconstruction calls are the same as for photons. The spectrum is a two-column
text file of energy in keV and neutrons per keV, loaded with ``load_spectrum_txt`` like a photon spectrum
(``demo/spectra/spectrum_thermal_neutron.txt`` is a room-temperature Maxwellian). The detector is a converter screen,
``neutron_screen_response(screen, thickness_cm)`` with ``"lithium_fluoride_zinc_sulfide"`` or
``"gadolinium_oxysulfide"``. The energy groups are log-spaced over the spectrum (``num_groups``, or
``group_edges_kev``).

.. code-block:: python

   from citrus.scatter_solver import (Material, ScatterSolver, SolverConfig, load_spectrum_txt,
                                      neutron_screen_response, no_grid)

   quartz = Material("quartz", 2.2, "SiO2", neutron_data="stdlib::SiO2-alpha_sg154_AlphaQuartz.ncmat")
   apatite = Material("fluorapatite", 2.6, "Ca5P3O12F", neutron_data="demo/materials/fluorapatite.ncmat")
   config = SolverConfig(particle="neutron", num_groups=8, materials=("air", quartz, apatite))
   spectrum = load_spectrum_txt("demo/spectra/spectrum_thermal_neutron.txt")
   solver = ScatterSolver(None, config, geometry, spectrum=spectrum,
                          detector=neutron_screen_response("lithium_fluoride_zinc_sulfide", 0.005),
                          grid_response=no_grid(), device="cuda")
   recon, info = citrus_recon(Y, I0, angles, grid, geometry, solver, CitrusConfig(
       beam_hardening_correction=True, reference_material="quartz", hardening_materials=("fluorapatite",)))

A material's neutron data are its NCrystal configuration (:doc:`conventions`, "Materials"): ``neutron_data`` names
one of NCrystal's data files or an NCMAT file, catalogue materials take NCrystal's files, and any other material
becomes an amorphous solid of its composition, with a warning. Water is not the natural reference of the hardening
correction here: hydrogen hardens a neutron beam differently from most solids, so ``reference_material`` should name
the bulk material of the object.

Synthetic data
--------------

``citrus.utilities.synthesize_cone_beam_data(densities, grid, geometry, angles, solver, I0, noise, seed)`` generates
counts with scatter of a cone-beam or parallel-beam scan (``geometry`` is the solver's) for any true object: a density
volume ``rho [M, R, C, S]`` of the solver library's materials, or a density model that gives one material map at a
time (``WlabPhantom``), so that a fine truth grid never holds the M volumes. It returns ``X_true`` (attenuation at the
effective energy), line integrals, ``P``, ``S``, ``Y``, ``SPR``, ``open_field``, the solver's primary and scatter
images and metadata. The primary and the scatter are the solver's detector signals of the true object with its
spectrum: the primary from MBIRTORCH's projections of the material maps (the loop's primary model), the scatter from
one fully converged solve of ``solver`` per view (``meta["data_format"]`` = 3; ``load_dataset`` refuses data written
before, whose primary was monoenergetic). The line integrals ``A X_true`` at the effective energy are kept for
reference. The truth solver may use a finer angular discretization than the solver of the
reconstruction loop. ``synthesize_wlab_dataset(num_views, delta_voxel, I0, noise, seed, out_path, config=...,
geometry=..., start_view_angle=0.0, end_view_angle=None, spectrum=...)`` is the WLAB wrapper used by the demo and the
study script (the spectrum is required unless a prebuilt ``library=`` is given; ``geometry`` defaults to
``full_field_wlab_geometry()``; ``end_view_angle`` None: the short scan start + pi + fan angle, start + pi for a
parallel beam; start + 2 pi for a full rotation); ``save_dataset`` / ``load_dataset`` write and read ``.npz`` +
``.json``.

The scatter-to-primary ratio of the data is that of the solver's detector signals, through the detector response and
behind the grid, as in the CITRUS loop (with the ideal counting detector and no grid of ``wlab_solver`` the signal is
the planar fluence). The truth solver's source model sets the emission profile of the data and
``detector_gain=`` a per-pixel gain map; ``synthesize_wlab_dataset`` passes ``detector=``, ``grid_response=``,
``source=`` and ``detector_gain=`` on. The data's ``open_field`` is the flat field to give ``citrus_recon``: the
number ``I0`` for a uniform source without a gain map, else the image ``I0 g f / mean(f)`` of the gain :math:`g` and
the truth solver's open-field signal :math:`f` with its emission profile, and the counts are
``P = open_field p / f`` and ``S = open_field s / f`` for the solver's primary and scatter signals :math:`p`, :math:`s`:

.. code-block:: python

   source = SourceModel(emission_profile=bowtie_emission_profile(geometry, 0.1))
   septa = anti_scatter_grid(geometry, 0.002, 0.15)
   data = synthesize_wlab_dataset(180, 0.5, source=source, detector_gain=gain, grid_response=septa,
                                  geometry=geometry, spectrum=spectrum)
   recon, info = citrus_recon(data["Y"], data["open_field"], data["angles"], grid, geometry, solver,
                              detector_gain=gain)

The solver's images are in photons/cm^2 per source photon/sr (per unit incident fluence for a parallel beam); its
primary carries the inverse-square and obliquity factors of the point source (none for a parallel beam) and the
polychromatic transmission. Dividing both signals by the open-field signal removes the point-source factors, so
``P / open_field`` is the polychromatic transmission of every pixel and ``SPR = S / P`` the solver's physical ratio.
MBIRTORCH's model is the flat, monochromatic line integral :math:`l = AX` at the effective energy, so the data carry
the beam hardening of the spectrum; ``beam_hardening_correction`` linearizes it in the loop. The density volume
itself is not stored (it is M fine volumes; ``WlabPhantom`` rebuilds it).

The Poisson draws use ``torch.Generator(seed)``, but the rates vary between runs at the float32 rounding level
(atomic accumulation in the CUDA kernels of MBIRTORCH and of the solver), which flips a few draws; save and reuse a
data set when bitwise identity matters.
