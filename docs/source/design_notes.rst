Design notes
============

The main implementation choices of CITRUS and the reason for each; :doc:`method` has the equations.

Cross sections
--------------

**Data and mixing.** The integrated cross sections (coherent, incoherent, photoelectric, pair production) are NIST
XCOM's, interpolated as XCOM's own program does it (log-log cubic splines, separate tables below the K edge, the value
above an edge at the edge); the angular distributions are xraylib's (Klein-Nishina times the incoherent scattering
function, Thomson times the squared form factor) (``photon_data``). Neither needs a compiled dependency: the XCOM
tables are a 173 kB download from NIST, xraylib installs from wheels. XCOM covers 1 keV to 100 GeV including pair
production, and its totals are the values of NIST's attenuation tables. Elements are mixed in
``cross_section_library``, :math:`d\mu_x/d\Omega(E,\eta) = \sum_i w_i \sigma_{x}(Z_i, E)\, \mathrm{pdf}_{x,i}(E, \eta)`,
with each elemental angular shape normalized numerically, so that the scattering of every material integrates to the
XCOM cross section whatever the integral of the shape, and every material of the catalogue is built the same way.

**Spectrum, groups and energy quadrature.** The user supplies the source spectrum (energies in keV, relative photon
density per keV); there is no default, and CITRUS does not simulate tube spectra. A two-column text file is loaded with
``load_spectrum_txt``; the repository's ``demo/spectra`` holds three samples, a W-anode 125 kV spectrum (11 degree
take-off, 0.89 mm Ti filter, 1 keV grid), the Mohan et al. (1985) 6 MV linac spectrum (1 keV nodes to 6 MeV, the
spectrum of the 6 MV validation) and, for neutrons, a room-temperature Maxwellian (``spectrum_thermal_neutron.txt``,
293.6 K, 400 log-spaced nodes from 0.001 to 12 kT). Spectra are piecewise-linear densities integrated exactly, so
characteristic lines are kept. A spectrum of one node (``monoenergetic_spectrum(energy_kev)``, or a one-line file) is a
monoenergetic line: all source photons sit in the fine bin that holds the line, which is evaluated at the line's energy,
so the effective energy and the primary attenuation are exactly those of the line; the groups below it hold the
scattered photons ("scattered_fluence" or "log" edges; "equal_fluence" needs a continuous spectrum). The group edges cut
the estimated total fluence spectrum (source plus scattered photons) into equal areas. Each group is cut into at most
100 equal fine bins of at least 0.5 keV (``fine_energy_grid``; a kV group of 20 keV gets 0.5 keV bins, a MV group of 1
MeV gets 10 keV bins), evaluated at the bin midpoints and weighted with the exact spectrum integral over the bin. The
build time is proportional to the number of bins, so this keeps an MV library as cheap as a kV one; a uniform width can
be forced with ``fine_bin_width_kev``.

The 125 kVp spectrum (``demo/spectra/spectrum_125kvp.txt``, the spectrum of the WLAB validation, 125 nodes at 1 to
125 keV) was computed once with XrayPhysics, ``simulateSpectra`` filtered by
``filterResponse('Ti', 4.506, 0.089)``. The 6 MV spectrum (``demo/spectra/spectrum_6mv.txt``) is the EGSnrc
``mohan6`` histogram (24 bins of 0.25 MeV) written at 1 keV nodes, uniform inside each bin.

**Group edges from the scattered fluence.** Equal source photon counts per group resolve the spectrum the source emits,
but the groups also carry the collided photons, and the multiple-collision scatter consists of downscattered photons.
At kV both spectra cover the same range; at MV the source has few photons in the hundreds of keV where most multiply
scattered photons are, so equal source counts leave a single wide group there, whose group-averaged attenuation is too
coarse. The edges therefore follow an estimate of the total fluence, which the groups have to resolve. A transport
solution is not needed for a grouping: a slowing-down balance in energy alone, with Klein-Nishina downscatter, is
cheap and places the edges where the photons are. Escape matters as much as absorption in an object of patient size,
so the balance has a leakage term set by the object's escape probability, and its medium is the object's mean
composition;
the CITRUS loop measures both on the initial volume and builds the library only after that (a lazy library in
``ScatterSolver``), once per run and cached per size and medium. A known medium (an industrial part of one material)
can be named instead. The same estimate weights the energies within each group: a group constant is an average over
the photons the group carries, and in the lowest groups at MV these are scattered photons near the top of the group,
not the flat or empty source spectrum there, whose weighting would give the group the photoelectric attenuation of its
lowest energies and absorb the multiply scattered photons too early.

The balance is discretized on equal bins of width max(``fine_bin_width_kev`` (0.5 keV when None, the default),
(kVp - ``energy_min_kev``) / 2000) from ``energy_min_kev`` to kVp, with the source photons of each bin integrated
exactly from the piecewise-linear spectrum and the Klein-Nishina probability of landing in each bin integrated in
closed form for a photon at the centre of the source bin (scattering within the bin is kept), and solved by one sweep
from the highest bin down.

**Compton kinematics.** For each fine energy the scattering-angle boundaries of every lower group edge are computed
analytically and each piece is integrated with Gauss-Legendre nodes in :math:`q = \sin(\theta/2)`, which resolves the
forward structure of the form factors. The direct table :math:`\mu_s(\eta)` uses the exact fraction of each fine bin
that lands in the outgoing group, so it is continuous in :math:`\eta` instead of a staircase. Compton photons scattered
below the lowest group edge stay in :math:`\mu_t` and are treated as absorbed.

**Direct table for the first collision.** The within-group transfer blocks contain the Rayleigh forward peak and the
kinematic edge of the within-group Compton ramp, which a Legendre expansion of practical order does not reproduce. The
first-collision source therefore uses the directly tabulated transfer; the truncated expansion serves only the
multiple-collision source, where it conserves :math:`\mu_{s,0}` and the mean cosine exactly.

**Adaptive angular nodes.** The forward peaks of the Rayleigh and Compton transfer narrow with energy. At kV a table
uniform in :math:`\eta` resolves them; at MV they are far narrower than its spacing, and linear interpolation spreads
an unresolved peak over a whole table cell, which overestimates the forward first-order scatter. More uniform nodes
fix this only at a table size that no longer stays in the GPU cache. The nodes are instead placed where the transfer
curves bend, by the density that equalizes the relative error of linear interpolation, with a floor that keeps every
region of :math:`\eta` populated. The placement is a monotone map stored as a small table (512 values) at equally
spaced :math:`q = \sin(\theta/2)`, the variable in which the peaks are smooth and which spreads the forward
direction; a lookup stays index arithmetic (one extra lookup in a table that stays in the L1 cache), and the table
keeps its size. The curves of the catalogue's water and cortical bone place the nodes for every library, so a
material's rows do not depend on the material set. The uniform table remains an option.

The map (``cross_section_library.angular_map``) is built in four steps. Every transfer curve :math:`f_{m,g,g'}(q)`
of the map materials (Compton with the kinematic fraction of every fine bin, plus Rayleigh for :math:`g' = g`) is
evaluated on 20001 points uniform in :math:`q`, from cubic splines through the reference angular quadrature of the
build. The node density is the largest over the curves (those above 1e-6 of the largest curve of the same material
and source group) of :math:`\sqrt{|f''(q)| / \max f}`, smoothed over two knot intervals so that neighbouring node
spacings change gradually. The normalized density is mixed with a floor, :math:`(1 - c)\,\rho / \int\rho + c\,2q`
with :math:`c = 0.1`, so that every region keeps at least a tenth of the node density of a table uniform in
:math:`\eta` (:math:`2q` is that density in :math:`q`) and the map is strictly monotone. Finally :math:`h` is one
minus the cumulative integral of the density from :math:`q = 0` over its total, sampled at the 512 knots and linear
in :math:`q` between them.

**Fine-energy attenuation.** The library also stores the total attenuation of every material at every fine energy
(``fine_energy``, ``fine_mu_t``, ``fine_weight``, ``fine_group``). Since the optical depth at any energy is
:math:`\sum_m P_m m_m(E)`, one ray trace per material gives the exact polychromatic transmission
(``group_transmission``), without the within-group beam hardening of group-averaged attenuation.

On float32 CUDA one kernel sums the fine energies of every ray, group by group (the library sorts them by group),
so no (fine energy, ray) tensor is formed. A source's beam filter is one more term of the optical depth, its path per
ray times its fine mass attenuation, added after the materials; the kernel has it as a compile-time constant
(``FILTER``), so a source without a filter runs the kernel without it, and a filter of zero thickness adds an exact
zero. The filter's fine mass attenuation is computed once per material and library from the photon data
(``source._fine_attenuation``). The PyTorch path evaluates the sum in blocks of at most :math:`2^{22}`
(fine energy, ray) pairs: per block one optical-depth tensor (M fused multiply-adds), an in-place exponential and one
matrix product with the fine-to-group weights, accumulated into the result. The float32 matrix product assumes that
TF32 is off (``torch.backends.cuda.matmul.allow_tf32 = False``, the PyTorch default).

**Source outside the panel.** The field margins, the off-focal emission and the filter are properties of the ray's
point on the panel plane, so the source keeps one rule for every place it enters (uncollided fluence, primary, open
field) and for both beam types. The distance past a corner of the field is the distance to the field rectangle:
a stated rule that reduces to the one-dimensional distance past a single edge, where tables are measured, and a
corner carries little of the off-focal emission. The emission profile and the filter thickness are held at their
edge values past the outermost pixels, the only values known there.

**Scatter scene and beam hardening.** The scene beyond the slab repeats whole slices, the last ones the body fills,
rather than each column's last voxel that every view measures whole: that voxel lies at the edge of the measured
region, where the reconstruction changes from one outer iteration to the next, and repeating it over many slices
fed those changes back into the scatter. The primary is that of the scatter solver's scene, so the
scatter-to-primary ratio compares one volume with itself. The scene has no support of its own: an air threshold
removes the noise that the density model's clamp at 0 turns into matter, and with the start set to 0 outside MBIR's
region nothing else lies beside the object, so the scene needs no mask around it. The water linearization is
tabulated per pixel with the solver's own primary: the filter and the incidence angle both change the spectrum a
pixel sees, and the table is the exact polychromatic model of the loop's primary. A material's hardening beyond water
uses the primary of the current volume twice, as it is and with the material made of water, which reuses the
projections of the scatter update.

**Cache.** ``build_library`` caches the library as ``mglib_<hash>.pt`` in ``$CITRUS_CACHE_DIR`` (default
``~/.cache/citrus``); the key covers the configuration, the spectrum, the backend, the numerical parameters and the
sorted material set, so the photon data are read only once per configuration.

Photon data
-----------

``photon_data`` provides the point-wise data of the library builder, per element Z and photon energy.

**XCOM tables.** The integrated cross sections come from the offline distribution of NIST XCOM 3.1: one table per
element Z = 1..100 (files ``MDATX3.001`` to ``MDATX3.100``), from 1 keV to 100 GeV, in barns/atom, for coherent
scattering (relativistic form factors), incoherent scattering (Klein-Nishina times the incoherent scattering
function), photoelectric absorption (Scofield) and pair production in the nuclear and in the electron field. A file
holds whitespace-separated records: Z and the atomic weight; the number of edges :math:`n_e` and the grid size
:math:`n`; when :math:`n_e > 0` the 1-based grid indices of the edges, their labels and their energies (eV), each
list from the K edge down; the :math:`n` grid energies (eV, ascending); the :math:`n` values of each of the five
cross sections; when :math:`n_e > 0` the number of photoelectric tables below the K edge, their lengths, then all
their energies (MeV) and all their cross sections (barns/atom), from the lowest interval up. Some files end with a
DOS end-of-file mark (Ctrl-Z).

**XCOM interpolation.** CITRUS reproduces the interpolation of XCOM's Fortran program XCOM.f:

* the energy grid lists every absorption edge twice, just below the edge (the energy minus 0.1 eV) and at the edge;
  coherent and incoherent scattering are interpolated by a natural cubic spline in :math:`(\ln E, \ln\sigma)` over
  the grid without the points just below the edges (XCOM.f subroutines SCOF and BSPOL);
* photoelectric absorption above the K edge uses the same spline over the points from the K edge up; below the K
  edge every interval between two edges has its own short table, interpolated linearly in
  :math:`(\ln E, \ln\sigma)` (XCOM.f subroutine BLIN). At an edge energy the value above the edge is taken, so the
  photoelectric cross section jumps at every edge. Elements without edges above 1 keV (Z <= 10) use one spline over
  the whole grid;
* pair production is zero up to its threshold (1.022007 MeV in the nuclear field, 2.044014 MeV in the electron
  field); above it the spline interpolates :math:`\ln\big(\sigma / ((E - E_{th})/E)^3\big)` over the grid points
  from the threshold up, with the value at the threshold extrapolated from the three points above it by XCOM.f's
  formula;
* the mass cross section is :math:`\sigma \cdot 0.60221367 / A` (barns/atom to cm^2/g), with XCOM.f's Avogadro
  factor and the atomic weights :math:`A` of XCOM's table ``ATWTS.DAT``. The total is the sum of the five
  processes, XCOM's "total attenuation with coherent scattering".

**Angular shapes.** The Compton shape is xraylib's ``DCS_Compt``, the Klein-Nishina cross section times the
incoherent scattering function :math:`S(x, Z)`; the Rayleigh shape is xraylib's ``DCS_Rayl``, the Thomson cross
section times the squared atomic form factor :math:`F(x, Z)`; :math:`x = \sin(\theta/2)\,E / 12.3984193` (E in keV,
x per angstrom) is the momentum transfer. xraylib's tables of :math:`S` and :math:`F` start at :math:`x = 10^{-3}`
and :math:`10^{-7}` per angstrom and xraylib refuses smaller :math:`x` (the most forward angles at MeV energies);
there :math:`S` is continued as :math:`S(x_{min})\,(x / x_{min})^2` (it grows as :math:`x^2` from 0) and :math:`F`
is held at :math:`F(x_{min})`. The shapes are kept on xraylib's per-gram scale (xraylib's own atomic weight), since
the builder normalizes each shape to the XCOM cross section of the same process. They cover Z = 1..98.

**Atomic weights.** The atomic weights of XCOM's ``ATWTS.DAT`` (the standard atomic weights NIST uses) serve both
the barns-to-cm^2/g conversion and the mass fractions of chemical formulas. xraylib's ``AtomicWeight`` is not used
for either: it is rounded (H 1.01, O 16.0), which shifts the mass fractions of compounds, and differs from the
standard value for thulium.

Neutron data
------------

``neutron_data`` serves the neutron library builder from NCrystal, as ``photon_data`` serves the photon builder.

**Configurations.** Every reference material becomes an NCrystal configuration string: ``Material.neutron_data`` when
given (an NCrystal data file or the path of an NCMAT file), else NCrystal's file for a catalogue material
(``NEUTRON_CATALOGUE``), else an amorphous Debye solid of the composition with one Debye temperature of 300 K for every
element (``AMORPHOUS_DEBYE_TEMPERATURE_K``), registered in memory. The material's nominal density is appended to the
string and replaces the file's. A crystal's Bragg scattering depends on the structure and the hydrogen of a polymer
or a consolidant on its binding, so the amorphous solid is a last resort and warns.

**Bragg reflections.** For a polycrystal NCrystal's reflection list gives, per reflection, the multiplicity
:math:`m`, the interplanar spacing :math:`d` and the squared structure factor :math:`|F|^2`. A reflection scatters a
neutron of wavelength :math:`\lambda < 2d` at the fixed cosine :math:`\mu = 1 - \lambda^2 / 2d^2` with the cross
section :math:`\lambda^2 m\, d\, |F|^2 / (2 V n)` per atom (cell volume :math:`V`, :math:`n` atoms per cell). The
builder keeps the reflections apart, so each cone lands on its own angle; their sum is NCrystal's coherent elastic
cross section.

**Sampled scattering.** Incoherent elastic and inelastic scattering (bound hydrogen, phonons; all of the scattering
of a material without a reflection list) are sampled from NCrystal with a seeded random generator per material:
outgoing energy and angle for a given incident energy.

Neutron library
---------------

**Groups.** Neutron groups span decades of energy, so without explicit ``group_edges_kev`` they are spaced
geometrically from the low end of the spectrum (where its density falls to ``SPECTRUM_TAIL`` of its peak) to the
higher of its high end and ``UPSCATTER_HEADROOM_KT`` kT of the materials' temperature: a neutron that scatters in
the object can gain energy from its atoms. Each group is cut into equal steps in log energy
(``bins_per_group``); a group the source does not reach (only upscattered neutrons fill it) is weighted with the
Maxwellian of the materials' temperature. A spectrum of one node is a line, evaluated at its energy as for photons.

**Cross sections.** Every fine bin averages the cross sections over ``bragg_subdivisions`` energies inside it, so
the Bragg edges fall inside the groups rather than on a node; the library's ``fine_mu_t`` holds these averages.
The materials are sorted at the effective energy by the same averages, and ``mass_attenuation_preview`` returns them
without a build.

**Transfer.** The Bragg cones of each sub-energy are deposited in the within-group angular table with linear hat
weights and projected on the Legendre polynomials exactly; the sampled scattering is binned by outgoing group, its
angular table smoothed by a Gaussian of ``smoothing_cosine`` in cosine. Sampled neutrons that leave the group
structure stay in the top or bottom group. The transfer has entries on both sides of the diagonal, and absorption
fills ``mu_pe``.

**Cache.** ``build_neutron_library`` caches the library as ``neutron_mglib_<hash>.pt`` next to the photon libraries,
keyed by the build version, the NCrystal version, the configuration, the spectrum, the materials with their NCrystal
configurations and the numerical parameters.

Angular quadratures
-------------------

Real spherical harmonics are evaluated by stable normalized recurrences in :math:`z` and :math:`(x + iy)^k` (no
trigonometric functions, no division by :math:`\sin\theta`). Relation to the complex harmonics of SciPy (which carry
the Condon-Shortley phase): :math:`Y_{l,+k} = \sqrt2 (-1)^k \mathrm{Re}\,Y_l^k`, :math:`Y_{l,-k} = \sqrt2 (-1)^k
\mathrm{Im}\,Y_l^k`. On float32 CUDA one kernel forms the scattering-source moments of every point and moment, all
groups of a moment per program, and writes them in the layout their user contracts without a copy: cell-major for
the sweep, moment-major for the scatter image. The PyTorch path accumulates every non-zero (g_in, g_out) block in place
into the buffer, so its only temporary is one gather of the transfer instead of a broadcast over all group pairs.

With :math:`Q_{lk} = N_{lk} P_l^k / \sin^k\theta`, a polynomial in :math:`z`, the harmonics are
:math:`Y_{l,+k} = \sqrt2\, Q_{lk}(z)\,\mathrm{Re}((x + iy)^k)`, :math:`Y_{l,-k} = \sqrt2\, Q_{lk}(z)\,
\mathrm{Im}((x + iy)^k)` and :math:`Y_{l0} = Q_{l0}(z)`, where :math:`Q_{00} = 1/\sqrt{4\pi}`,
:math:`Q_{kk} = \sqrt{(2k+1)/(2k)}\,Q_{k-1,k-1}`, :math:`Q_{k+1,k} = \sqrt{2k+3}\,z\,Q_{kk}` and
:math:`Q_{lk} = a_{lk}(z\,Q_{l-1,k} - b_{lk}\,Q_{l-2,k})` with :math:`a_{lk} = \sqrt{(4l^2-1)/(l^2-k^2)}` and
:math:`b_{lk} = \sqrt{((l-1)^2-k^2)/(4(l-1)^2-1)}`. The directions are assumed unit-norm and not renormalized.

Transport sweep and source iteration
------------------------------------

**Layout.** Directions are grouped by octant; a chunk of :math:`D_c` directions per octant is swept at once. The
source and the angular fluence of the chunk are cell-major, ``[8, Dc, cells, 4G]``. The fused plane kernel sweeps one
such buffer in place: each lane reads the source of its entry and overwrites it with the angular fluence, and a face
on the vacuum boundary reads zero inflow through a masked load. The PyTorch path keeps the source apart and stores the
fluence in ``[8, Dc, cells + 1, 4G]``, whose last cell is a zero "vacuum cell" that the upstream indices of boundary
faces point to, so a plain gather returns zero inflow. After the chunk the moments are accumulated with one matrix
product straight from the storage, so the angular fluence of all directions is never held at once.

**Chunks.** With the fused kernel the solver takes as many directions per octant as fit a fixed memory budget
(``ScatterSolver.sweep_direction_chunk``, at least ``direction_chunk``, in chunks of equal size): fewer chunks make
fewer plane launches and accumulate the moments with fewer matrix products.

**Source function.** The sweep asks for the source of a chunk with one call ``source_function(direction_index)``
covering all 8 Dc directions of the chunk, octant-major (indices ``o * D8 + d``), so a source formed from moments by a
matrix product reads its moments once per chunk. A cell-major source function (``cell_major``) writes the chunk's
moments in the sweep's own layout, ``[8 Dc, rows, cols, slices, G, 4]``, into the buffer it is given: the solver's
first-collision source (the fused moment kernel writes them so) and scattering source (one matrix product of the
harmonics with cell-major moments) do, and the step's scattering source adds into the first-collision source with
one accumulating product. Any other source function that accepts an ``out`` keyword is lent memory for its
``[8 Dc, G, 4, rows, cols, slices]`` result, which the sweep then transposes; otherwise its result is copied.

**Memory of the source iteration.** The peak during one collision order is the running sum ``phi_total``, the
scattering-source moments T of the previous order and the sweep's moment accumulator (three fields of
:math:`G (L+1)^2 \cdot 4\,N` values for N transport cells) plus the sweep buffer (:math:`8\,D_c\,N \cdot 4G`
values on the fused path, twice that on the PyTorch path); the previous scattering source is released before the next
one is formed.

**Fused plane kernel.** On float32 CUDA one Triton kernel launch solves a whole diagonal plane, in place of the many
small PyTorch operations of the reference plane step. It follows ``linear_discontinuous_cell`` term by term, so both
paths agree to float32 rounding. The planes of a chunk share their tensors, so after the first launch, which compiles
the kernel with the specializations of its arguments, the planes run the compiled binary directly
(``triton_utilities.LaunchSequence``).

The plane kernel runs one lane per (entry, direction, group) of the plane with the group fastest, so the lanes of a
warp read contiguous 4G-value rows of the cell-major storage. Entries of a plane never read each other (their
upstream cells lie on earlier planes), so a plane needs no synchronization inside the kernel; the planes are ordered
by the CUDA stream, one launch per plane. The entries are read from a plane-sorted int32 copy of the sweep plan
(``FlatPlaneIndex``), addressed by the plane start and size, which are launch arguments without value
specialization, so there is one compiled variant per group count and chunk size.

**First-collision sampling correction.** Point samples of the forward-peaked first-collision source at the sweep
directions miss part of its :math:`l = 0` and :math:`l = 1` moments. Matching both moments per quadrature point and
group (``first_collision_sampling_correction``) lets the default sweep quadrature stand in for a finer point-sampled
one. The PyTorch path forms the quadrature sums by float32 matrix products per batch of directions and accumulates
them in float64; the float32 products assume TF32 is off (``torch.backends.cuda.matmul.allow_tf32 = False``, the
PyTorch default). On float32 CUDA one fused kernel accumulates the sums of each point over all sweep directions in
float32, together with the exact moments, without forming the source; both paths give the same factors to float32
rounding.

Scatter image
-------------

**Quadrature points.** All scatter orders are transported on the transport grid; the first-order quantities, which
carry the sharpest structure, are evaluated on a few quadrature points per cell (Acuros CTS, Maslowski et al. 2018,
Section 2.B). The cost of a scatter step then depends on the cell size, not on the reconstruction voxel size. The
points follow a target spacing rather than a fixed count, so larger cells keep the first-order resolution, and they are
never much denser than the data. Only the primary and the resampling of the densities touch the reconstruction grid.

**Uncollided trace.** The default traces the uncollided fluence through the quadrature grid. The coarse trace through
the transport cells smears a material boundary that lies inside a cell, which matters where rays run along such a
face; the fine trace through the reconstruction grid serves validation. All three cost about the same.

**Pair and dense first-collision source.** ``rho_quadrature`` is checked once per density field: where every point has
at most two nonzero materials the pair kernel gathers two table rows per point, otherwise the dense kernel evaluates
all materials. The pair form keeps the cost of a seven-material library close to that of a two-material one.

**Direction context.** Everything of an image that depends only on the view, the direction set and the detector / grid
responses is precomputed once per view (``make_direction_context``): the panel-facing directions and their chunking,
the detector response per direction and the grid response per direction and detector row (exact for a flat panel with
a 1-D grid whose septa run along the channels, whose angles do not depend on the channel). The accumulation of a
chunk is then one batched matrix product, and an LRU of contexts lets the repeated images of a view (every CITRUS
outer iteration) run without host synchronization. The panel-facing selection and the separability of a view, which
need one, are kept with its direction set, which the CITRUS state keeps per view, so a context rebuilt for the view in a
later outer iteration needs none either.

**Host synchronizations.** The small tensors of a view (panel axes, focal spot, the response tables) reach the device
without a host synchronization: ``geometry.device_tensor`` copies them asynchronously from pinned memory, and each
response copies its tables once. The materials to trace are found once per density field
(``MaterialFields.traced_materials``). The scatter solve of a view in the loop then waits for the device only for the
convergence norms of its step.

The detector response depends on a direction only through :math:`\theta_0` and is stored as ``[K, G]``; the grid
response of a flat panel with a 1-D grid is stored as ``[K, G, Rd]``, and the three accumulation weights (fluence,
planar fluence, signal) as one ``[Rd G, 3, K]`` matrix in the rows-outer order of the images, a factor ``Cd / 3``
smaller than per-pixel tables. Separability
is checked numerically on probe directions when the context is built; a panel that fails it (a grid whose septa run
along the rows, or along both directions) falls back to per-pixel weights, and a curved panel has its own context, whose
weights depend on the direction and the channel. The responses are evaluated in float64 and stored in the image dtype.
The panel-facing directions are selected in the image dtype, so a direction grazing the panel plane is kept or dropped
exactly as the projectors see it, and they are stored as one contiguous tensor, so the projectors copy them to the host
once per context. The context does not depend on the voxel grid; the tables that do (sub-cell offsets, footprint
heights) and the spherical harmonics per order are cached in it on first use.

**Image chunks.** With the fused first-collision kernels a chunk of the image holds only the attenuated emission at
the quadrature points, the optical depths and multiple-collision source of the cells, the images and the footprint
matrices of its directions. It then takes as many directions as fit a fixed memory budget
(``ScatterSolver.image_direction_chunk``, at least ``direction_chunk`` and at most 32), since fewer and larger chunks
launch fewer kernels and keep the GPU busy; the PyTorch path, whose temporaries are several times larger, keeps
``direction_chunk``.

**Rows-outer images.** The projections of a chunk are written rows-outer, ``[k, Rd, G, Cd]`` seen as
``[k, G, Rd, Cd]``: the footprint blur along the rows is then one matrix product per direction for all groups at once
instead of one per group, and the accumulation reads the images in place.

**The signal alone.** A CITRUS step needs only the detector signal of the scatter (``signal_only``). The direction
context stores the signal weights as factors, one per direction, one per direction and row, one per direction and
channel, and the septa whose transmission varies along the rows and the channels together, and each set of septa is
classified once per view from the grid angles of a few directions. When the weights of a direction are the same at
every pixel (a flat panel without a grid), the emission kernel sums the groups with them, so one image per direction is
projected, blurred and accumulated instead of G. When they vary along the rows only (a flat panel with septa along the
channels), the rows of every group are blurred, the groups summed with the weights of each row and the channels of the
one image blurred. When they vary along the channels only (a flat panel with septa along the rows, a curved panel
without a grid or with septa along the rows), the channels are blurred first, the groups summed per channel and the
rows of the one image blurred. With crossed septa on a flat panel the rows are blurred and weighted per group, then
the channels. Only a curved panel with septa along the channels needs weights at every pixel; its grid angle is a part
per direction and channel plus a part per pixel, kept by the context, and a 1-D grid table is looked up in the grid
angle alone, so each chunk evaluates its transmission with a few elementwise operations. The projection, the blur and
the sums are linear, so the signal equals that of the full image to float rounding. A converged solve forms the signal
alone on request (``solve_view(signal_only=True)``), as the data synthesis does.

**Direction set and footprint.** The cone product set is limited to the smallest cone about the panel normal that
contains every direction from the transport-grid box to the panel. Per-pixel scatter of a finite direction set carries
ray effects where the emission has sharp structure (insert and object shadows along the beam). The finite-cone
footprint, one box blur per direction with no free parameter, removes most of them at a small cost; splitting the
emission into depth slabs gains little for its cost and is not used.

The covering cone is exact: the polar angle :math:`\arctan(|d_\perp| / d_n)` of :math:`d = p - r` has convex cones
as sublevel sets, so its maximum over the differences of a panel point and a box point is attained at a vertex of
that polytope, a pair of a panel corner and a box corner. If a box corner is not strictly on the source side of the
panel plane the cone is the full hemisphere.

Detector and grid responses
---------------------------

**An analytic grid instead of a calibration.** A real grid's signal response depends on its pitch, its strip
thickness and height, its strip and interspace materials and the detector behind it; above the strip material's K
edge its K x-rays and its scatter add a large share of the signal at oblique incidence, which a shadow model leaves
out. A Monte Carlo table per grid captures that but has to be run again for every other grid. The analytic model
(``grid_model``) computes the same two parts from the geometry and the photon data when the grid is built: the direct
photons exactly (the strip path is piecewise linear in the entry offset, so the mean over one pitch has a closed
form) and the first-order scatter and fluorescence of every point of the strips, scored by the same detector model as
the solver. The tests compare both parts and the detector model with Geant4 results stored in ``tests/data``.

**Directions that resolve the slots.** A photon scattered deep inside a strip reaches the detector only through the
narrow cone of directions that pass the slots, of width about the slot angle :math:`\arctan((p - t)/h)`. The outgoing
directions are therefore slope-parametrized, :math:`(\tan a, \tan b, 1)/|\cdot|`, with Gauss panels in :math:`a`
whose edges scale with the slot angle, dense near :math:`a = 0`; a direction set that does not scale with the grid
undersamples the slots of a high-ratio grid.

**Cost.** Only the incident path, the scattering angle and the deposit depend on the incident direction; the paths
from every emission point to the bottom of the grid along every outgoing direction are computed once per grid. Per
energy the Rayleigh escape is one matrix product for all incident directions, the Compton escape (whose energy depends
on the angle) one batched product per chunk of directions, and every fluorescence line's escape is computed once. The
secondaries are smooth in energy apart from the absorption edges, so they are computed every 5 keV and on both sides
of each edge and interpolated; the direct part, which carries the edges, at every table energy.

**K x-ray escape in the detector.** "full" deposition counts the K x-rays of the scintillator that leave it, which
at the iodine and cesium K edges is a sizeable share of the photon energy, and "local" counts none of the energy of a
photoabsorption that is not given to the photoelectron. The escape model sits between them with the physics that
matters at kV energies: the K x-rays leave by the exact slab escape probability of an isotropic line, depth by depth.
It needs only the element data of the compound, so it applies to any scintillator or semiconductor.

**Averaged responses rather than split groups.** A group that straddles a K edge of the grid or the detector can be
split at the edge, but the edges to split at depend on the grid, the detector and the spectrum, and every split adds a
group to the transport. Averaging the responses over the fine energies of each group fixes the cause (one energy
standing for a group across an edge) for any configuration and costs nothing per view: the averaged tables are
constant over each group, so the solver's evaluations at the group energy are unchanged.

Ray tracing and kernels
-----------------------

``SiddonProjectors`` computes exact line integrals (Siddon / Amanatides-Woo) for the five operations of the solver.
The PyTorch path batches rays with a fixed number of plane crossings per ray and serves as the reference; on float32
CUDA the fused Triton kernels trace every ray in registers, all groups at once. The downstream attenuation uses that
all rays of one direction start at voxel centers and are parallel, so they share the crossing sequence. The kernels
use no atomics, so their results are bitwise reproducible.

The fused first-collision source kernel evaluates the interpolated transfer table, the density mixing and the group
sum in one pass without temporaries. Where the Rayleigh peak of the table is steep, one float32 ulp of :math:`\eta`
moves the interpolation point, so both float32 paths deviate slightly from a float64 evaluation there.

**Fused uses of the first-collision source.** Three more kernels evaluate the source where it is used, so the
``[K, G, rows, cols, slices]`` source is never stored: the sweep's source (the source at the points of each transport
cell, times the sampling correction, restricted to the cell's linear-discontinuous moments), the sums of the sampling
correction (each point over all sweep directions, with the exact moments) and the emission of the scatter image (the
source plus the cell's multiple-collision source, attenuated to the panel, with the per-direction sums of the
footprint's mean height). They share the source evaluation as Triton helper functions, so all four kernels compute it
with the same arithmetic. The mean-height sums, the only reduction across programs, are written per program and added
by PyTorch, so the kernels use no atomics. A program of the sweep's kernels handles 64 points (or cells) on 8 warps,
about two elements of its ``[GP, 64]`` tile per thread. The emission kernel keeps the fluence of its points through up
to 16 directions and runs 64 points on one warp, or 32 points on two or four warps when the band of the table is
wide; both are the fastest of the sizes tried.

**Siddon traversal.** A segment is parametrized as :math:`\mathbf p(a) = \mathbf p_0 + a(\mathbf p_1 - \mathbf p_0)`,
:math:`a \in [0, 1]`, and clipped to the grid box by the slab method, giving :math:`[a_{lo}, a_{hi}]`. The parameters
of its crossings with the interior voxel planes of each axis are clamped to that interval, merged with its ends and
sorted; consecutive parameters bound sub-segments that each lie in one voxel, found from the sub-segment midpoint,
and the integral is the sum of voxel value times length. Zero-length sub-segments (clamped or coincident crossings,
e.g. through voxel edges and corners) contribute nothing, so the result is exact to rounding for any segment,
including axis-aligned ones and ones that start or end inside the box. The PyTorch path holds
:math:`n_x + n_y + n_z - 1` parameters per ray and works in chunks of at most ``ray_chunk`` rays and
``element_budget`` (ray, plane) pairs; its peak working memory is about ``element_budget`` times (G + 12) scalars.
The kernels need no chunking.

**Fused ray kernel.** Each lane of ``_ray_kernel`` clips its ray like the reference, takes the entry voxel as the
floor of the entry point (ceil - 1 along axes the ray descends, so a ray starting on a plane enters the voxel it
heads into) and then steps to the nearest of the next x, y and z plane crossings (ties in the order x, y, z: the tied
axis follows with a zero-length segment, as the coincident sorted parameters of the reference). The plane parameters
are recomputed from the voxel index at every step with the reference's arithmetic, so no error accumulates along the
ray. The loop runs to the largest per-ray bound of the block, :math:`1 + \sum_a (\lfloor L_a / \Delta_a \rfloor + 1)
+ 1` steps, with finished lanes masked. Each ray integral equals the PyTorch path up to float32 rounding of the
crossing parameters and the summation order. The pixel modes compute each pixel center from the panel center and
axes; with the ``CURVED`` constant they place it on the cylinder (``ConeGeometry.panel_points``, with
:math:`1 - \cos\gamma` written as :math:`2\sin^2(\gamma/2)` to avoid cancellation), and a helical view only moves
the focal spot and the panel center they receive. With the ``PARALLEL`` constant the upstream and primary modes start
each ray at ``p - (p . w + D) w`` from its end point p, the beam direction w and the start-plane distance D, as
``ParallelGeometry.ray_starts`` does; the first-collision kernel then takes the beam direction as the primary
direction of every point.

**Shared downstream crossings.** All rays of one direction start at voxel centers and are parallel, so the distance
to the first plane of each axis is half a voxel for every ray, and the crossings
:math:`t_m = (m + \tfrac12)\Delta_a / |\omega_a|` are the same for all rays of the direction. A program of
``_downstream_shared_kernel`` (one direction, a block of consecutive voxels) runs that scalar sequence once: the axis
choice is uniform across the block, each ray only shifts its voxel index by the shared step, and the loads of a step
are a contiguous strip of the volume. A ray stops at its box exit (per-ray index limits) or at the panel plane
(:math:`t_{end}` = panel distance clamped to [0, box diagonal], the end point of the reference; on a curved panel the
larger root of the ray's intersection with the cylinder, in the reference's cancellation-free form), so the result is
exact for any direction. Directions with :math:`\omega \cdot (-\hat n) \le 0` give +inf; that decision is passed in
as flags computed with the reference's own PyTorch expression, so it agrees bit for bit for grazing directions.

**Kernel transfer table.** The first-collision kernels read the transfer table by diagonals, ``[M, N, D, GP]``
float32 (GP the next power of two of G): entry ``[m, n, d, g]`` is the transfer from group ``g - d`` to group ``g`` at
eta node ``n``, zero for ``g < d`` and for the padding ``g >= G``. A scattered photon loses at most a bounded fraction
of its energy (and upscatter is not kept), so the table is zero beyond some diagonal; only the band of diagonals up to
the last nonzero one is stored, which at kV energies spans a few groups. The source of a point then reads D rows of
GP entries per material and eta node instead of G, all entries of its interpolation in one material form one
contiguous block, the table stays in the L2 cache and neighbouring points hit neighbouring rows. Each diagonal pairs
every outgoing group with its own incoming group, so the uncollided fluence enters as one ``[GP, BLOCK]`` tile per
diagonal, which the kernels load once per program and keep through its directions. In pair mode a block of points
without a second material (most blocks of an object in air) reads the table of its first material only. The re-laid
table is cached per library tensor, device and tensor version and dropped when the library tensor is freed.

**Launch shapes.** The oblique projection runs 64 rays per program with about four elements of its ``[GP, 64]``
tile per thread (32 rays on one warp for a single group, the signal alone), the downstream optical depth 128 voxels
on one warp (64 above eight padded groups), sharing their crossing sequence, and the other modes 128 rays on four
warps; each is the fastest of the shapes tried.

**Kernel launch.** The kernels are compiled without value or alignment specialization of their integer and pointer
arguments, so one binary fits every problem size; ``triton_utilities.launch`` caches it per (kernel, constexpr
values, warps, device) and calls it directly, skipping the argument handling of Triton's public launch path.

Every kernel module runs a tiny self-check against its PyTorch path once per device and falls back to PyTorch on any
failure; ``CITRUS_DISABLE_TRITON=1`` disables all kernels.

MBIRTORCH coupling
------------------

**Geometry.** The solver uses MBIRTORCH's frames verbatim, so ``recon.mbir_bridge.make_cone_model`` is a parameter
copy, including the panel shape (``use_curved_detector``) and the views' z shifts (``helical_z_shifts`` from the
geometry's table at the model's angles, so a sub-model over some views gets their own shifts).
``make_parallel_model`` builds MBIRTORCH's ``ParallelBeamModel`` of a ``ParallelGeometry``, which has no row pitch,
row offset or slice offset of its own (row r is slice r): it checks that the geometry's rows are the grid's slices
instead of copying them, and ``make_model`` chooses the model of the geometry. The
region-of-reconstruction mask is off by default, because the WLAB grid tiles the prism and the mask would drop its
corners. A caller sets a region with ``model.set_params(use_ror_mask=...)``, as the experiments do for the field of
view and the couch.

**Units and devices.** MBIRTORCH projects in value times its arbitrary length unit; the bridge uses cm, so a volume
in 1/cm projects to dimensionless line integrals. MBIRTORCH accepts torch tensors on any device and places them as
float32 on the model device (no copy when they already are); the bridge pins every model to one device
(``configure_devices``, which also switches off MBIRTORCH's automatic multi-GPU layout) and returns torch tensors on
it (``output_sharded=True``), never numpy. MBIRTORCH's kernels run without ``torch.compile`` by default
(``compile_mode="off"``): the compiled kernels are specialized to the image and subset sizes and recompile at every
new size, which over the loop's iteration counts costs more than compiling saves per iteration. ``compile_mode="auto"``
turns it back on for CUDA.

**Projections in chunks of views.** An MBIRTORCH model projects onto all its views at once. To project onto a run
of consecutive views (the per-material path lengths of the loop's primary must not grow to ``[M', V, rows,
channels]``), ``ViewChunkProjector`` builds a sub-model over those angles with ``make_model`` and keeps the
last few in a least-recently-used cache. A sub-model is cheap to build; later projections cost the same per view
as the full model, and its projections equal the matching views of the full model to float
rounding.

**One warm-started iteration.** ``model.recon(sino, weights=W, init_recon=X, max_iterations=k + 1,
first_iteration=k, stop_threshold_change_pct=0)`` runs exactly the k-th iteration of the model's VCD schedule
(``mbir_iterations``): ``recon`` builds the partition sequence of length ``max_iterations`` and drops its first
``first_iteration`` entries, so ``max_iterations`` is the end position. The partitions and the subset order are drawn
from numpy's global RNG, which CITRUS seeds with ``[base_seed, k]`` before every iteration. The regularization is
frozen (``auto_regularize_flag=False``) after one automatic estimate, so that the correction, not a drifting prior,
changes between outer iterations.
Each call draws its partitions anew, so the granularity of iteration k is that of the schedule, while the random
subsets differ from those of one continuous ``recon`` run.

**Subsets per iteration.** The loop sets the model's schedule with ``vcd_partitions``
(``mbir_subsets_per_iteration``). For every subset the engine computes the prior's gradient at the subset's columns,
back-projects the weighted error, forms the direction, forward-projects it, line-searches and updates the error
sinogram: many small kernel launches, per-call geometry of the projector and a few host synchronizations,
whose cost hardly depends on the subset's size. On the volumes of a scatter-correction loop (tens to a few hundred
voxels across) the fixed part dominates at MBIRTORCH's default of 128 subsets, and the GPU idles much of the
iteration. The convergence per iteration, measured as the distance to MBIR's own converged volume, does not improve
once a ray crosses only a few columns of a subset (a subset count of about a quarter of the in-plane extent in
voxels); fewer subsets than that let the columns along a ray share each update and slow the convergence down. The
argument fails on very small grids (a few tens of voxels across, as in the tests), where a few iterations converge
best with many subsets of few columns, so ``"auto"`` changes the schedule only where it asks for 16 to 64 subsets.
The
slowest component in every setting is a slice-to-slice offset near the top and bottom of a volume scanned on a
circle: the scan does not measure structure that varies quickly along z and slowly in the plane there, so only the
prior settles it, at a rate the partitions do not change.

**FDK and FBP.** MBIRTORCH 0.1.2's ``recon_fdk`` and ``recon_fbp`` weight every view by pi / V. Over a range
that is not whole rotations ``mbir_bridge.fdk`` and ``direct_reconstruction`` multiply the line integrals by
(Lambda / pi) w(beta, gamma) (``redundancy_weights``, a port of the weights of cabouman/mbirtorch pull request 30,
with gamma = -atan(u / SDD) in MBIRTORCH's frame, 0 for a parallel beam). When the installed MBIRTORCH's ``recon_fdk``
or ``recon_fbp`` takes ``redundancy_weighting``, CITRUS leaves the weighting to it; a helical scan gets none, since
per-row helical weights gave a worse start near the ends of the helix than MBIRTORCH's coverage-scaled FDK.

**Primary of the loop.** The loop's primary uses MBIRTORCH's projector, the reconstruction's own operator: it averages
the line integral over the pixel like a detector pixel does, and the synthetic data take their primary from the same
model, so the correction is consistent with the data also on the pixels whose rays graze an object face.

**MBIR resume.** MBIRTORCH's public ``recon`` recomputes the error sinogram with one forward projection per call;
``mbir_iterations(..., error_sinogram=, return_checkpoint=True)`` replicates ``recon``'s preparation and calls its
engine with the kept error sinogram. Keeping it costs one sinogram of memory and saves a forward projection per outer
iteration. The forward-model Hessian could be kept as well, but it is a reconstruction-sized volume, so the loop
recomputes it.

The error sinogram must match the initial volume; it is trusted, not checked, and MBIRTORCH updates both it and the
initial volume in place, so the loop passes a copy of the volume. The engine path draws the same partitions and
partition sequence as ``recon`` for the same random state and uses the same regularization, so a resumed call
equals the plain one up to the float rounding of the carried error sinogram.

Multigrid stages
----------------

**Coarse stages first.** Most of the change of the volume, and of its scatter, happens in the first outer
iterations, where MBIR moves the image far from the scatter-corrupted start. A coarse stage takes that change on
binned data, a subset of the views and large voxels, at a small part of the cost of a full-resolution outer iteration,
so the full-resolution stage only sharpens the image. Every stage is a run of the same loop, so the stages need no
code of their own beyond binning the data and building the stage's solver and model.

**One scatter state across the stages.** The accumulators live on the transport grid and the computed views, which
do not depend on the voxel size or the detector binning. Carrying them over keeps the recursion going: a fresh state
at every stage would restart the multiple scatter from the first order and lag the volume again. The views and the
transport grid therefore have to match, which is why ``scatter_view_stride`` counts full-resolution views and why a
stage's grid is built from the full grid: round(n / ``voxel_factor``) voxels along an axis of n, their pitch set so
that they fill the full grid's box. Every stage then has the same box and so the same transport grid, whatever the
full grid's size.
A fractional voxel factor lets the stages use round voxel sizes, such as 5 mm, over a grid on the clinical image's
voxels.

**Binning the inputs.** The counts and the flat field are averaged, like a coarser panel would record them. A
measurement of weight 0, such as a dead pixel, holds no valid count, so a block that contains one is left out rather
than averaged with it. The known objects are averaged over the fine voxels of each coarse voxel, so that a thin shell
keeps its line integrals, where sampling the fine grid at the coarse centres could miss it.

Memory
------

**Densities one material at a time.** The density volume of all M reference materials on the reconstruction grid
would be M reconstruction-sized volumes. The loop instead builds the solver's fields from X one material map at a time
(``ScatterSolver.material_fields_from_attenuation``, ``DensityModel.material`` slab by slab) and the primary projects
the maps one at a time again, so the fine-grid footprint stays at about one map above X. When the maps of all M
materials fit ``FINE_MAP_BUDGET_BYTES``, the fields keep the nonzero ones for the primary of every view of the outer
iteration (``MaterialFields.fine_maps``) instead of evaluating them again per view.
The upstream line integrals of the uncollided fluence (``uncollided.uncollided_path_lengths``) are linear and channel
by channel, so for fields built from the attenuation the solver traces them one material map at a time as well and
concatenates the results.

One material's map is formed without the others (``utilities.attenuation_to_density``): with the material in slot
:math:`s` of the bracketing order and :math:`\mu` the nominal attenuations in that order, the map is
:math:`f\rho^{nom}` on :math:`\mu_{s-1} \le X < \mu_s`, :math:`(1 - f)\rho^{nom}` on :math:`\mu_s \le X < \mu_{s+1}`,
:math:`X / m` for the first material below :math:`\mu_0` and for the last from :math:`\mu_{M-1}` on, and 0
elsewhere. Every voxel value is formed by the same floating-point operations as in ``attenuation_to_densities``
(the scalars are 0-dim tensors in X's dtype, :math:`1 - f` is evaluated as :math:`-f + 1`), so the map equals the
corresponding row of the full model bit for bit; its temporaries are the result, one interpolation weight and two
boolean masks. The bracket tests use X itself: every nominal attenuation is positive, so :math:`X \ge \mu_k`
implies :math:`X > 0`.

**Accumulators.** The per-view accumulator holds :math:`G (L+1)^2 \cdot 4` values per transport cell, which over all
views would dominate the memory. It is stored compactly (the linear-discontinuous cell mean in float16 with one scale
per group and moment, 1/8 of float32), on the GPU when the total fits ``gpu_state_budget_mib``, else in pinned host
memory. The stored, aged accumulator re-enters only through the scattering source of the next sweep, to which its
slopes contribute little.

**Allocator cap.** On Windows, VRAM oversubscription silently spills into system memory; the study script
therefore caps the PyTorch allocator (``citrus.utilities.set_memory_cap``).
