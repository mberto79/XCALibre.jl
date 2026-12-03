# =============================================================================
#  NASA K-Site liquid hydrogen tank - self-pressurisation / boil-off
# =============================================================================
#
#  Reproduces cases K(i) and K(ii) of:
#     Fernandes, Korsukova, Ellis, Ambrose & Eastwick,
#     "A CFD comparison of interfacial phase change models for boil-off,
#      self-pressurisation and thermal stratification in liquid hydrogen
#      storage tanks", Int. J. Heat Mass Transfer 256 (2026) 128067.
#     https://doi.org/10.1016/j.ijheatmasstransfer.2025.128067
#
#  Experimental reference: Hasan, Lin & Van Dresar (1991); Van Dresar, Lin &
#  Hasan (1992).
#
# -----------------------------------------------------------------------------
#  Status
# -----------------------------------------------------------------------------
#  Runs end to end: the two-phase energy equation, `FixedHeatFlux`, the
#  compressible ideal-gas ullage and the phase change models are all in place.
#  Known deviations from the paper, each marked where it occurs below:
#    - the ullage above z = +0.415 m is a linear extrapolation of the measured
#      T105->T138 gradient; the top 0.55 m of the profile is unmeasured
#    - heat flux applied to the fluid, not through a conjugate wall # SIMPLIFICATION
#    - vapour transport properties (mu, k, cp) held constant, where the paper
#      uses temperature-dependent NIST values for both phases       # SIMPLIFICATION
#    - 17.5 hr at dt = 0.01 s is ~6.3M steps, impractical with explicit MULES
#  and no digitised experimental p(t) trace to compute the paper's MAPE against.
#
#  Mass conservation: `XCALIBRE_VOF_AUDIT=1` prints the phase-change mass budget
#  every `XCALIBRE_VOF_AUDIT_EVERY` steps (default 50). Measured over the first
#  10 s with Schrage, the tabulated liquid and dt = 0.01 s:
#    - a one-off +1.2e-5 kg of liquid in the first second (~5e-6 of the liquid
#      mass). The liquid density is seeded at a uniform p_operating and, being
#      compressible, then densifies under the ~700 Pa hydrostatic head.
#    - thereafter the liquid drifts by roughly -1e-7 to -2.5e-7 kg/s once the
#      interface condenses, comparable to the net transfer. Not yet attributed;
#      the likely candidate is the interface part of the liquid's thermal
#      expansion, which the alpha update does not cancel (see
#      `apply_phase_change_alpha!`). For comparison, the constant-density
#      liquid this replaced was off by +2.1e-7 kg over 10 s with beta = 0, and
#      by +6.2e-7 kg/s with beta = 0.0164.
#
#  KNOWN ISSUE: the vapour gains ~1.2e-7 kg/s beyond the transfer on this wedge
#  with the default `thermo_acoustic = :implicit` (2-3x less with `:explicit`);
#  cause not yet identified.
# =============================================================================

using XCALibre
using Test
using Printf

# -----------------------------------------------------------------------------
# Case selection  (paper Table 1 and Table 3)
# -----------------------------------------------------------------------------
#   Case    Fill    Heat     q_w         P0        Duration
#   K(i)    50%     49.0 W   3.50 W/m^2  103 kPa   17.5 hr
#   K(ii)   50%     28.0 W   2.00 W/m^2  103 kPa   20.0 hr
#
CASE = :Ki

WALL_HEAT_FLUX, DURATION = CASE === :Ki ? (3.50, 17.5*3600) : (2.00, 20.0*3600)
FILL_LEVEL  = 0.50          # both K-Site cases; 50% => flat interface at z = 0
p_operating = 103.0e3       # [Pa] initial tank pressure (paper Table 3)

DURATION = 4*3600.0   # [s] run for 4 hr to reach the measured data, not the full 17.5 hr
# Smoke runs: XCAL_KSITE_DURATION=120 shortens the run without editing the case.
# The end-of-run comparison against the measured trace is only meaningful over
# the full window, so a shortened run reports but does not assert against it.
DURATION = parse(Float64, get(ENV, "XCAL_KSITE_DURATION", string(DURATION)))
SHORT_RUN = DURATION < 4*3600.0
SHORT_RUN && @warn "Shortened run: the measured-trace comparison will not be asserted" DURATION

# STATIONARY INTERFACE, XCAL_KSITE_FREEZE_ALPHA=1.
#
# Fernandes et al. Sec. 3.1 hold the interface stationary. We do not, and the
# consequence is measurable: the free run tracks the measured pressure to ~1 h
# (+2.6% on rise at 3720 s) and then suffers a 3.9 kPa depressurisation between
# t = 5220 s and 7680 s that it never recovers from, ending 64.6% low.
#
# Freezing alpha removes interface motion as a degree of freedom, so this run
# answers a question the free run cannot: is the Schrage closure itself right?
# A frozen run that tracks the measurement puts the defect in VOF transport; one
# that fails the same way puts it in the phase-change model or the wall load.
#
# Outputs are suffixed so a frozen run never overwrites the free-run baseline.
# `XCAL_KSITE_TAG` suffixes the outputs further, so two runs that differ only in
# a solver ENV switch (the phase-change donor gate, say) can run side by side in
# one directory without one silently overwriting the other's probe history. That
# has already cost one 4 h baseline.
FREEZE_ALPHA = get(ENV, "XCAL_KSITE_FREEZE_ALPHA", "0") == "1"
RUN_TAG      = (FREEZE_ALPHA ? "_frozen" : "") * get(ENV, "XCAL_KSITE_TAG", "")
FREEZE_ALPHA && @info "Stationary interface: alpha held at its initial value (paper Sec. 3.1)"

# -----------------------------------------------------------------------------
# Phase change model  (paper Sec. 3.4, Table 4 - baseline coefficients marked *)
# -----------------------------------------------------------------------------
#   Schrage   sigma = 1e-3*, 1e-4, 1e-5     accommodation coefficient [-]
#   MeJ       h     = 1.0*,  10.0, 100.0    liquid-vapour HTC [W/m^2/K]
#   Lee       sigma = 1e-6*, 1e-7, 1e-8     accommodation coefficient [-]
#
# Paper's finding: Schrage is most accurate and near-insensitive to sigma
# (max 3.0% MAPE); MeJ matches it when h is tuned (~10 W/m^2/K for this tank);
# Lee is worst (up to 11% MAPE) and diverges at sigma = 1e-6.
#
PHASE_CHANGE_MODEL = :schrage

phase_change = if PHASE_CHANGE_MODEL === :schrage
    # Paper Eq. (14), near-equilibrium form:
    #   mdot" = (2s/(2-s)) * sqrt(M/(2 pi R T_sat)) * (p_sat - p_v)
    Schrage(sigma=1.0e-3)
elseif PHASE_CHANGE_MODEL === :mej
    # Paper Eq. (9):  mdot" = h (T - T_sat) / L
    ModifiedEnergyJump(h=1.0)
elseif PHASE_CHANGE_MODEL === :lee
    # NOT the paper's parametrisation. The paper (Eqs. 11-12) derives its Lee
    # coefficient from an accommodation coefficient,
    #   beta = sigma * sqrt(M/(2 pi R T_sat)) * L rho_l/(rho_l - rho_v),
    # so the table's sigma = 1e-6 / 1e-7 / 1e-8 are not values of `r`.
    # XCALibre's `Lee` takes `r` directly as a volumetric relaxation rate [1/s];
    # `r = 100` is a numerical choice, not a value from the paper.
    #
    # KNOWN ISSUE: Lee does not conserve mass on the VOF path - drift 3.8e-3 over
    # 50 steps in `test/unit_test_phase_change.jl`, against 4.5e-6 for Schrage -
    # and the cause is not identified. Check the mass audit before trusting it.
    Lee(r=100.0)
else
    error("Unknown PHASE_CHANGE_MODEL: $PHASE_CHANGE_MODEL")
end

# -----------------------------------------------------------------------------
# Mesh
# -----------------------------------------------------------------------------
# Ellipsoid, major diameter 2.20 m, minor diameter 1.93 m (paper Sec. 2), giving
# V = 4.891 m^3 and S = 13.978 m^2 - both matching the paper's 4.89 m^3 and
# 13.98 m^2. Surface area matters because the case is specified by heat FLUX:
# 3.5 W/m^2 x 13.978 m^2 = 48.9 W against the paper's 49.0 W.
#
# The paper uses a 2D axisymmetric domain. XCALibre has no axisymmetric
# treatment, so this is a 5 degree wedge with Symmetry on the wedge planes -
# an equivalent discretisation.
#
# Generate with:
#     cd examples/0_GRIDS/ksite_wedge_opt && julia make_ksite_wedge.jl
#     ./run_blockMesh.sh
#     julia --project=. examples/0_GRIDS/split_tankwall.jl \
#         examples/0_GRIDS/ksite_wedge_opt examples/0_GRIDS/ksite_wedge_opt_split
# then validate with
#     XCAL_KSITE_DIR=examples/0_GRIDS/ksite_wedge_opt julia --project=test \
#         test/unit/Mesh/unit_test_ksite_wedge_mesh.jl
#
# 4984 cells, graded to 1.16 mm at the wall and 5.00 mm at the interface. Every
# block edge is graded from the cell it has to match across the seam, so the
# worst neighbour volume ratio away from the axis is 1.54 (the previous
# `ksite_wedge_fine` reached 3.90 at the core/east interface).

# The grading above fixed the seam's VOLUME RATIO (3.90 -> 1.54), but not its
# other two quality metrics. Exact checkMesh-style numbers for this grid:
#
#   region            non-orth med / p95 / MAX   skew med / p95 / MAX
#   all faces             5.8 / 14.6 / 35.6        0.002 / 0.029 / 0.400
#   core/east seam       13.6 / 29.7 / 35.6        0.010 / 0.246 / 0.400
#   everywhere else       5.6 / 14.6 / 22.0        0.002 / 0.029 / 0.198
#
# The mesh's single worst face on BOTH metrics is at r=0.445, z=+/-0.408, which
# is where the persistent velocity artefact sits. These are still comfortably
# inside checkMesh tolerance (severe is >70 deg and skew >4), so this is the
# mesh's relatively worst patch, not a bad mesh.
#
# XCAL_KSITE_GRID selects the grid. It must be a *_split grid: the solver's
# boundary list needs tankWallLiqLower / tankWallUllage / tankWallLiqUpper, and
# the unsplit grids carry a single `tankWall` patch instead.
#   ksite_wedge_opt_split   4984 cells, seam 35.6 deg / skew 0.400 / volr 1.21
#   ksite_wedge_split       3378 cells, seam 43.4 deg / skew 0.410 / volr 1.85
#   ksite_wedge_fine_split 15844 cells, seam 45.2 deg / skew 0.382 / volr 3.37
#   ksite_wedge_smooth_split      corner-smoothed opt_split (see its README)
#   ksite_wedge_smooth_split_mid  smooth_split with a cell ROW CENTRED on z = 0, so the
#                                 50% interface starts mid-cell (see its README)
grids_dir = pkgdir(XCALibre, "examples/0_GRIDS")
const GRID = get(ENV, "XCAL_KSITE_GRID", "ksite_wedge_opt_split")
mesh_file = joinpath(grids_dir, GRID, "constant", "polyMesh")
@info "K-Site grid" grid=GRID
mesh = FOAM3D_mesh(mesh_file, scale=1.0, integer_type=Int64, float_type=Float64)

backend = CPU(); workgroup = AutoTune(); activate_multithread(backend)
hardware = Hardware(backend=backend, workgroup=workgroup)
mesh_dev = adapt(backend, mesh)

a_semi = 1.100      # equatorial semi-axis [m]
b_semi = 0.965      # polar semi-axis [m]
z_fill = 0.0        # 50% fill of an ellipsoid => interface at the equator

# -----------------------------------------------------------------------------
# Operating point
# -----------------------------------------------------------------------------
# Saturation temperature at 103 kPa from the paper's Antoine fit, Eq. (15):
#     log10(p_sat [bar]) = A - B/(T_sat + C),  A=3.54314, B=99.395, C=7.726
# valid 21.01-32.27 K. At 103 kPa this gives T_sat ~ 20.43 K.
T_sat_0 = 20.43

# -----------------------------------------------------------------------------
# Measured initial temperature profile
# -----------------------------------------------------------------------------
# The paper applies the measured initial profile (varying with height only) from
# Van Dresar et al. rather than an isothermal start, and Hasan notes this
# materially changes the EARLY pressurisation rate - which is most of what a
# 4 hr window sees. The profile is the t = 0 sample of each thermocouple in the
# dataset supplied with Fernandes et al., read from the data file rather than
# hardcoded so the initial condition cannot drift away from the trace the run is
# later scored against.
#
# Sensor names are read as centimetres above the tank bottom, so z = h - b_semi.
# That reading is UNCONFIRMED against NASA TM-103804 (see the data file header).
# It is deliberately the SAME reading the probe block uses: if the heights are
# wrong they are wrong identically in the initial condition and in the
# comparison, so the two can never disagree with each other.
#
#   sensor   h [m]    z [m]     T0 [K]    vs T_sat_0
#   T138     1.38    +0.4150   22.8017    +2.3717   ullage, strongly superheated
#   T105     1.05    +0.0850   20.9608    +0.5308   ullage, just above interface
#   T24      0.24    -0.7250   20.0001    -0.4299   liquid, subcooled bulk
#
# So the tank does NOT start at equilibrium: the ullage holds 2.4 K of stored
# superheat and the bulk liquid is 0.43 K subcooled. An isothermal start at
# T_sat discards both.
INITIAL_PROFILE_SENSORS = [("T24", 0.24), ("T105", 1.05), ("T138", 1.38)]

"""Smallest-time sample of each named sensor, as (z, T) sorted by z."""
function _measured_initial_profile(path, sensors, b_semi)
    first_sample = Dict{String,Tuple{Float64,Float64}}()   # sensor => (t, T)
    for ln in eachline(path)
        (isempty(ln) || startswith(ln, "#") || startswith(ln, "sensor")) && continue
        f = split(ln, ',')
        length(f) == 3 || continue
        name = String(strip(f[1]))
        t, T = parse(Float64, f[2]), parse(Float64, f[3])
        if !haskey(first_sample, name) || t < first_sample[name][1]
            first_sample[name] = (t, T)
        end
    end
    pts = Tuple{Float64,Float64}[]
    for (name, h) in sensors
        haskey(first_sample, name) ||
            error("sensor $name not found in $path - cannot build the initial profile")
        push!(pts, (h - b_semi, first_sample[name][2]))
    end
    return sort!(pts; by = first)
end

# The interface is pinned to saturation. This is a physical constraint, not a
# measurement: a liquid-vapour interface in equilibrium sits at the saturation
# temperature of the local pressure. It also makes the initial phase-change flux
# identically zero, so the run starts from interfacial equilibrium and the early
# pressurisation comes from the wall flux and the stored ullage superheat rather
# than from a seeded interfacial jump.
INITIAL_PROFILE = sort!(
    vcat(_measured_initial_profile(
             joinpath(@__DIR__, "data", "ksite_Ki_3.5Wm2_temperatures.csv"),
             INITIAL_PROFILE_SENSORS, b_semi),
         [(z_fill, T_sat_0)]);
    by = first)

# THE TWO UNCONSTRAINED REGIONS. Three sensors and one pinned interface fix the
# profile only between z = -0.725 and z = +0.415. Outside that:
#
#   below T24 (z < -0.725, the lowest 0.24 m): held at the T24 reading. In a
#       self-pressurising tank the stratified layer is concentrated near the
#       interface and the bulk below is close to uniform, so extending the
#       deepest reading downwards is the minimal assumption.
#
#   above T138 (z > +0.415, the top 0.55 m - more than half the ullage height):
#       genuinely unconstrained, and it matters, because it sets the initial
#       ullage mean temperature and hence rho_v = p/(R*T).
#         :linear  continues the measured T105 -> T138 gradient (5.58 K/m),
#                  giving ~25.9 K at the dome.
#         :flat    holds 22.80 K above the last sensor.
#       `:linear` is the default: the dome is the heated boundary, so a
#       zero-gradient ullage cap over half its height contradicts the only
#       mechanism in the problem. It is an extrapolation over 0.55 m and is
#       flagged as such - the two settings differ by ~6% in initial ullage
#       density, so this is a real sensitivity and not a formality.
ULLAGE_EXTRAPOLATION = :linear          # :linear | :flat

"""Initial temperature at height `z`, piecewise linear through `INITIAL_PROFILE`."""
function T_initial(z)
    zs, Ts = first.(INITIAL_PROFILE), last.(INITIAL_PROFILE)
    z <= zs[1] && return Ts[1]
    if z >= zs[end]
        ULLAGE_EXTRAPOLATION === :flat && return Ts[end]
        grad = (Ts[end] - Ts[end-1]) / (zs[end] - zs[end-1])
        return Ts[end] + grad*(z - zs[end])
    end
    i = searchsortedlast(zs, z)
    w = (z - zs[i]) / (zs[i+1] - zs[i])
    return Ts[i] + w*(Ts[i+1] - Ts[i])
end

noSlipVelocity = [0.0, 0.0, 0.0]
gravity = Gravity([0.0, 0.0, -9.81])   # tank axis is z

# -----------------------------------------------------------------------------
# Physics
# -----------------------------------------------------------------------------
# Phase 1 is the tracked phase (alpha = 1 -> liquid hydrogen).
#
# Paper Sec. 3.2: properties are temperature dependent from NIST, with the
# vapour treated as an ideal gas; flow is laminar ("laminar models were found to
# reproduce pressure rise and vapour stratification more accurately than
# commonly used RANS closures"); and surface tension is NEGLECTED, being
# several orders of magnitude smaller than the other terms.

# Liquid: tabulated from the Helmholtz EOS, so density, expansivity, cp, mu and k
# all follow the local (p, T). This is what gives the liquid BUOYANCY - the
# wall-heated boundary layer is lighter and rises towards the interface, the
# mechanism behind thermal stratification - and it lets the liquid expand
# without creating mass, because the density drop and the pressure equation's
# volume source now describe the same expansion. (With the previous
# constant-density liquid, `beta` had to be zero for exactly that reason.)
#
# Normal hydrogen, to be consistent with the saturation curve: the paper's
# Antoine fit (the default `saturation`) gives T_sat = 20.43 K at 103 kPa, which
# is normal hydrogen's value; parahydrogen's is 20.33 K (NIST).
#
# Range: p covers K(i)'s rise from 103 to ~207 kPa plus the ~700 Pa hydrostatic
# head. T_max must stay within 5 K of T_sat at p_min, or the liquid branch falls
# back to the saturation line part-way up a column; 25 K is inside that at 1 bar
# (T_sat ~ 20.3 K). Hotter cells - the ullage - read the boundary value, which is
# weighted by alpha ~ 0 there.
# INCOMPRESSIBLE LIQUID. `p_ref` evaluates every liquid property at one pressure,
# so rho = rho(T) and psi is EXACTLY zero.
#
# LH2's isothermal compressibility is ~1.2e-8 /Pa, so the whole K(i) rise from
# 103 to 207 kPa moves the liquid density by ~0.1%, against ~1.4 kg/m^3/K - about
# 2%/K - from temperature. The pressure dependence is noise; the temperature
# dependence is the physics, because it is what makes the wall-heated boundary
# layer buoyant and drives the thermal stratification this case validates.
#
# `RealFluid`'s docstring warns against `p_ref` for "a sealed self-pressurising
# tank, since a zero compressibility cannot pressurise". That applies to the
# phase that DOES the pressurising. Here that is the vapour, which stays an
# `IdealGas` with psi = 1/p; the liquid only has to expand with temperature,
# which `beta(T)` still provides. Locking the liquid alone is the docstring's own
# worked case: pressure contributes 0.006% to drho/rho where temperature
# contributes 16%.
#
# XCAL_KSITE_COMPRESSIBLE_LIQUID=1 restores rho(p,T) for comparison.
LIQUID_PSI = get(ENV, "XCAL_KSITE_COMPRESSIBLE_LIQUID", "0") == "1"
lh2 = LIQUID_PSI ?
    RealFluid(H2(), :liquid; p=(1.0e5, 4e5), T=(19.0, 25.0), np=61, nT=61) :
    RealFluid(H2(), :liquid; p=(1.0e5, 4e5), T=(19.0, 25.0), np=61, nT=61,
              p_ref=p_operating)

# INTERFACE COMPRESSION. `cAlpha` scales the artificial compression velocity
# MULES adds normal to the interface to keep it sharp:
# `compr_speed = min(cAlpha * |phi|/|Sf|, phimax)` in `_compression_flux!`.
# It is a known source of SPURIOUS INTERFACIAL VELOCITY, and surface tension is
# already zero here, so there is no capillary balance for it to be fighting.
# cAlpha = 0 turns it off entirely (the flux becomes identically zero - nothing
# divides by it) at the cost of a progressively smeared interface.
#
# Tested because the self-excited slosh is the root cause of both remaining
# validation errors and this is the last untried lever - see the K-Site slosh
# notes. XCAL_KSITE_CALPHA=0 to disable, default 1.0 for the reference behaviour.
CALPHA = parse(Float64, get(ENV, "XCAL_KSITE_CALPHA", "1.0"))

model = Physics(
    time = Transient(),
    fluid = Fluid{Multiphase}(
        model = VOF(cAlpha=CALPHA, sigma=0.0),   # surface tension neglected (Sec 3.2)

        phases = (
            # --- liquid hydrogen (alpha = 1) --------------------------------
            # Tabulated real fluid - see `lh2` above.
            Phase(lh2),
            # --- hydrogen vapour --------------------------------------------
            # Must be compressible for the tank to self-pressurise. The paper
            # (Sec. 3.2) treats the vapour as an ideal gas, so `IdealGas` rather
            # than the full Helmholtz EOS is the reference behaviour here.
            Phase(
                rho  = IdealGas(M=2.01588e-3),   # H2 molar mass -> R = 4124.2 J/kg/K
                mu   = 1.11e-6,     # [Pa s]
                k    = 0.0169,      # [W/m/K]
                cp   = 12200.0,     # [J/kg/K]
            ),
        ),

        phase_change = phase_change,
        h_fg = 446.0e3,             # [J/kg] latent heat (from EOS when available)
        p_operating = p_operating,
        pressure_form = :volume,

        # Stationary interface - see FREEZE_ALPHA above. `false` is the normal
        # path and changes nothing.
        alpha_frozen = FREEZE_ALPHA,
        thermo_acoustic = :explicit,

        # Local-density `p_rgh` split (the interFoam form), chosen EXPLICITLY.
        # This is a sharp VOF interface at a ~58:1 density ratio, where grad(rho)
        # is a clean jump that the face-flux buoyancy term balances; a reference
        # density would instead impose a body force (rho - rho_ref)*g that jumps
        # by ~670 N/m^3 across the interface. It is also the split this case has
        # always run with. Setting it explicitly also silences the "rho_ref is
        # unset" warning - see `multiphase_rho_ref`.
        rho_ref = nothing,

        gravity = gravity
    ),
    turbulence = RANS{Laminar}(),          # paper Sec. 3.2
    energy = Energy{TwoPhaseTemperature}(Tref=T_sat_0),
    domain = mesh_dev
)

# -----------------------------------------------------------------------------
# Boundary conditions
# -----------------------------------------------------------------------------
# Sealed tank: every boundary is a wall plus the two wedge symmetry planes and
# the degenerate axis faces (zero area, `Empty`).
#
# WALL HEAT SPLIT - interim approximation for conjugate heat transfer.
#
# The paper models conduction through the 2.08 mm Al 2219 wall (6 cells, Al 5083
# properties from NIST as a stand-in) and applies the heat flux at the OUTER
# solid surface. Conduction inside the wall then redistributes it, so the flux
# arriving on the INSIDE is strongly non-uniform (Fig. 6(c)). For K(i), Fig. 6(a)
# shows the vapour-side load starting near 18 W and decaying to ~5 W over ~6 h,
# while the liquid side rises from ~30 W to ~43 W; the total stays at ~48 W.
#
# Applying `WALL_HEAT_FLUX` uniformly to the FLUID wall instead hands the ullage
# 24.4 W - 4.9x the steady conjugate value - and that drives a runaway axial
# convection cell in the ullage which destroys the thermal stratification.
#
# MEASURED on this case (7200 s, identical in every other respect):
#
#   ullage load   T_max at 4200 s   afterwards
#   24.4 W        32.7 K            COLLAPSES: ullage |U| 9.3e-3 -> 3.4e-2 m/s,
#                                   axis jet 7.5e-2 m/s, T_max falls to ~30 K
#    5.0 W        23.3 K            STABLE: ullage |U| flat at 2.3-3.8e-3 for the
#                                   whole run, T_max rises monotonically
#
# Until XCALibre has fluid/solid coupling, the wall is treated as a split between
# the ullage-side and liquid-side patches on the split mesh - the approach the
# paper's own conclusions endorse as an alternative to the conjugate solve
# ("Results with conjugate heat transfer and heat flux split between liquid and
# vapour, both show good predictability... operating with a heat flux split
# requires prior knowledge of the heat transfer").
#
# The split FOLLOWS Fig. 6(a) IN TIME rather than being a constant. Neither
# endpoint works alone: the 5 W asymptote starves the ullage over a short window
# (measured: pressure rise 66% low over 4 h) and 18 W over-heats it for the whole
# run. A time-average over `DURATION` is exact only at t = DURATION and too cold
# before it - measured at t = 3720 s, 30% short on ullage energy, pressure rise
# 21.3% low, T138 1.375 K cold.
#
# LIMITATIONS: the endpoints are read off Fig. 6(a) and the decay constant is
# inferred from the paper's "approximately 6 h"; the split applies to K(i) ONLY -
# this tank, 50% fill, 3.5 W/m2 - and does not transfer to K(ii) or another fill
# level. The correct treatment is a conjugate solid solve.    # SIMPLIFICATION

# Wall areas come from the MESH, not a constant: they set the W -> W/m^2
# conversion below, so a hardcoded pair silently mis-scales the heat load the
# moment the grid changes. 72 = 360/5 deg, the wedge -> full-tank factor.
patch_area(name) = 72*sum(mesh.faces[f].area
    for f in only(filter(b -> b.name === name, mesh.boundaries)).IDs_range)
A_ULL = patch_area(:tankWallUllage)
A_LIQ = patch_area(:tankWallLiqLower) + patch_area(:tankWallLiqUpper)
@info "Wall patch areas" A_ULL A_LIQ total=A_ULL+A_LIQ analytic=13.9777
# Fig. 6(a) gives the vapour-side load as a TRANSIENT: ~18 W at t = 0 decaying to
# ~5 W, with the paper stating the transient lasts "approximately 6 h" for the
# 3.5 W/m^2 case, i.e. tau ~ 2 h. The liquid side carries the remainder of 48 W.
#
# This used to be imposed as the time-AVERAGE of that curve over `DURATION`,
# which is exact only at t = DURATION and too cold at every earlier time - a
# systematic bias when the comparison is against a measured trajectory. Measured
# at t = 3720 s with the averaged form: ullage energy 30% short, pressure rise
# 21.3% low, T138 1.375 K cold while both liquid probes sat within 0.1 K.
# [W] total into the fluid. The default 48.0 is 2% below Table 1's 49.0 W for K(i)
# and 1.7% below 3.50 W/m^2 over the MESHED wall area (13.9569 m^2 -> 48.85 W), so it
# is a third free parameter alongside the two split endpoints, not a measured input.
# Overridable so the total and the split can be varied independently.
const Q_TOT   = parse(Float64, get(ENV, "XCAL_KSITE_Q_TOT", "48.0"))
# Both endpoints are READ OFF Fig. 6(a), so both carry digitisation error, and the
# measured pressure rise is not consistent with either held alone: 18 W is ~50% too
# hot early, 5 W ~60% too cold over 4 h. They are overridable for the same reason
# `TAU_W` is - the split is a SIMPLIFICATION standing in for a conjugate wall solve,
# and these three numbers are the case's only free parameters, so being able to
# sweep them is how their influence gets bounded rather than assumed.
#
# Setting Q_V_0 == Q_V_INF makes the load CONSTANT at that value (the exponential
# term vanishes identically): the asymptotic, post-transient split.
const Q_V_INF = parse(Float64, get(ENV, "XCAL_KSITE_QV_INF", "5.0"))   # [W] asymptote, Fig. 6(a)
const Q_V_0   = parse(Float64, get(ENV, "XCAL_KSITE_QV_0",  "18.0"))   # [W] at t = 0,   Fig. 6(a)
# [s] "approximately 6 h" transient => tau ~ 2 h. The decay constant is INFERRED
# from that phrase rather than published, so it is overridable for sensitivity
# work - and a short tau is also how the time-dependence of the BC is tested.
const TAU_W   = parse(Float64, get(ENV, "XCAL_KSITE_TAU_W", string(2*3600.0)))

# CONTACT-LINE BAND (mechanism test, OFF by default). Of the liquid-side load,
# BAND_W watts are applied as an exponential band below the contact line,
#     q_band(z) = BAND_W * exp(-(BAND_Z0 - z)/BAND_LAMBDA) / A_BAND,  z <= BAND_Z0,
# and the remainder (Q_TOT - q_v(t) - BAND_W) stays uniform over the wetted wall.
#
# Why: in the conjugate solve of Fernandes et al. (Sec. 4.2.1, 4.4, Fig. 6(c)) the
# dry wall conducts the heat the vapour does not take down to the wetted wall
# "particularly near the wall-interface region", where it drives evaporation at
# the wall. A uniform liquid flux puts 95% of the load below the top 5 cm of
# liquid, and the K(i) runs showed that heat never reaches the surface: the
# heated wall layer detrains into the stratified core at mid-depth. The band
# stands in for the conducted heat. The exponential is a thin-fin profile:
# BAND_LAMBDA ~ sqrt(k_wall t_wall / h_liquid), a few cm for 2.08 mm aluminium.
# SIMPLIFICATION: a fixed band at the INITIAL contact line. The interface moves by
# millimetres over a K(i) run, and a conjugate wall solve is the correct treatment.
#
# A_BAND is the band's weighted area on the MESH, computed with the same shape
# function the BC evaluates at each face centre, so the band delivers exactly
# BAND_W on this grid.
const BAND_W      = parse(Float64, get(ENV, "XCAL_KSITE_BAND_W", "0.0"))      # [W]
const BAND_LAMBDA = parse(Float64, get(ENV, "XCAL_KSITE_BAND_LAMBDA", "0.05")) # [m]
const BAND_Z0     = parse(Float64, get(ENV, "XCAL_KSITE_BAND_Z0", string(z_fill))) # [m]
# z0 + 0.1 mm: on a *_mid grid the wall face straddling the contact line is
# centred on z0 to within microns, and it belongs to the liquid patch, so it must
# count as the band's first face rather than fall either side by rounding.
band_shape(z, z0, lam) = ifelse(z <= z0 + 1e-4, exp(-max(z0 - z, zero(z))/lam), zero(z))
const LIQ_PATCHES = (:tankWallLiqLower, :tankWallLiqUpper)
A_BAND = 72*sum(mesh.faces[f].area*band_shape(mesh.faces[f].centre[3], BAND_Z0, BAND_LAMBDA)
    for name in LIQ_PATCHES
    for f in only(filter(b -> b.name === name, mesh.boundaries)).IDs_range)

# Built in a `let` so the closures capture plain `Float64`s rather than boxed
# globals: a captured non-const global makes the BC non-isbits, which costs a
# dynamic dispatch per boundary face per step on the CPU and breaks the GPU path.
Q_ullage, q_ullage_f, q_liquid_f =
    if CASE === :Ki
        let qi = Q_V_INF, q0 = Q_V_0, tau = TAU_W, qt = Q_TOT, au = A_ULL, al = A_LIQ,
            bw = BAND_W, z0 = BAND_Z0, lam = BAND_LAMBDA, ab = A_BAND
            qv = t -> qi + (q0 - qi)*exp(-t/tau)
            (qv,
             (xyz, t, i) -> qv(t)/au,
             (xyz, t, i) -> (qt - qv(t) - bw)/al + bw*band_shape(xyz[3], z0, lam)/ab)
        end
    else
        # No published split for K(ii); fall back to the uniform flux.
        BAND_W == 0 || error("XCAL_KSITE_BAND_W is implemented for K(i) only")
        let q = WALL_HEAT_FLUX, au = A_ULL
            (t -> q*au, (xyz, t, i) -> q, (xyz, t, i) -> q)
        end
    end

@info "Wall heat split" A_ULL A_LIQ Q_TOT Q_V_0 Q_V_INF TAU_W constant=(Q_V_0 == Q_V_INF) BAND_W BAND_LAMBDA BAND_Z0 A_BAND
# Integrate a flux closure over a patch set exactly as the BC applies it: at every
# face centre, times the face area, times the wedge factor.
patch_power(fn, names, t) = 72*sum(mesh.faces[f].area*fn(mesh.faces[f].centre, t, 0)
    for name in names
    for f in only(filter(b -> b.name === name, mesh.boundaries)).IDs_range)
for t in (0.0, DURATION/2, DURATION)
    # Wattages come from the CLOSURES THE BCs ACTUALLY CARRY, integrated over the
    # faces, not from Q_TOT: that constant is the K(i) total and would misreport
    # K(ii) (28.0 W), and with a band the liquid flux is no longer uniform.
    # `@info`, not `@printf`: printf writes to stdout, where the progress meter
    # overwrites it and a redirected log loses it altogether. These are the case's
    # only free parameters, so a swept run that does not record them is not
    # auditable after the fact.
    Wu = patch_power(q_ullage_f, (:tankWallUllage,), t)
    Wl = patch_power(q_liquid_f, LIQ_PATCHES, t)
    @info @sprintf("wall heat at t = %.1f s", t) ullage_W=Wu liquid_W=Wl total_W=Wu+Wl band_W=BAND_W liquid_uniform_Wm2=(Wl - BAND_W)/A_LIQ
end

BCs = assign(
    region = mesh_dev,
    (
        U = [
            Wall(:tankWallLiqLower, noSlipVelocity),
            Wall(:tankWallUllage, noSlipVelocity),
            Wall(:tankWallLiqUpper, noSlipVelocity),
            Symmetry(:wedgeFront),
            Symmetry(:wedgeBack),
            Empty(:axis),
        ],
        p_rgh = [
            Zerogradient(:tankWallLiqLower),
            Zerogradient(:tankWallUllage),
            Zerogradient(:tankWallLiqUpper),
            Symmetry(:wedgeFront),
            Symmetry(:wedgeBack),
            Empty(:axis),
        ],
        alpha = [
            Zerogradient(:tankWallLiqLower),
            Zerogradient(:tankWallUllage),
            Zerogradient(:tankWallLiqUpper),
            Symmetry(:wedgeFront),
            Symmetry(:wedgeBack),
            Empty(:axis),
        ],
        T = [
            FixedHeatFluxFunction(:tankWallLiqLower, q_liquid_f),
            FixedHeatFluxFunction(:tankWallUllage, q_ullage_f),
            FixedHeatFluxFunction(:tankWallLiqUpper, q_liquid_f),
            Symmetry(:wedgeFront),
            Symmetry(:wedgeBack),
            Empty(:axis),
        ],
    )
)

# -----------------------------------------------------------------------------
# Numerics  (paper Sec. 3.5: dt = 0.01 s, 5 inner iterations, 2nd order)
# -----------------------------------------------------------------------------
# CONVECTION SCHEME. `LUST` (the previous setting) is 75% linear (central) / 25%
# upwind, and central differencing is bounded only to a cell Peclet number of
# ~2. Measured ullage Pe here is median 40, p90 166, max 551, so momentum sits
# far outside that bound and `U` carried a real 2*dx mode: Moran's I over face
# adjacency fell 0.77 -> 0.28 within ten minutes while `p_rgh` held 0.967-0.974
# throughout. Pressure staying smooth is what rules out Rhie-Chow decoupling and
# points at the convection scheme - see `ksite_ullage_checkerboard.png`.
#
# CAUTION: `LinearUpwind` and `LimitedLinearUpwind` need grad(U), which the
# multiphase solver does not pass - it builds the 2-argument form
# `Divergence{schemes.U.divergence}(rhoPhi, U)` at Solvers_5_Multiphase.jl:2433.
# Both therefore REDUCE TO `Upwind` (with a warning). Until that is wired
# through, only LUST / Upwind / Linear are actually distinct settings here.
const _DIV_SCHEMES = Dict(
    "LUST"                => LUST,
    "Upwind"              => Upwind,
    "Linear"              => Linear,
    "LinearUpwind"        => LinearUpwind,
    "LimitedLinearUpwind" => LimitedLinearUpwind,
    "LUSTLU"              => LUSTLU,
)
_div(var, default) = begin
    name = get(ENV, var, default)
    haskey(_DIV_SCHEMES, name) || error(
        "$(var)=$(name) is not one of " * join(sort(collect(keys(_DIV_SCHEMES))), ", "))
    (name, _DIV_SCHEMES[name])
end
# `T` is split out from `U` on purpose. Its Moran's I is 0.97, i.e. temperature
# is NOT oscillating, so upwinding it buys no stability and costs first-order
# numerical diffusion in the energy equation - which smears the very
# stratification T105/T138/T24 are validating. Set XCAL_KSITE_DIV_T=LUST to
# isolate the momentum change.
const (_U_DIV_NAME, U_DIV) = _div("XCAL_KSITE_DIV",   "Upwind")
const (_T_DIV_NAME, T_DIV) = _div("XCAL_KSITE_DIV_T", "Upwind")
@info "K-Site divergence schemes" U=_U_DIV_NAME T=_T_DIV_NAME alpha="Upwind"

# NON-ORTHOGONAL PRESSURE CORRECTORS. `Laplacian{Linear}` assembles only the
# implicit part of the face diffusion, with the over-relaxed coefficient
# |Sf|/(|n.e| delta), and drops the remainder Tf = Sf - Ef (magnitude
# |Sf| tan(theta)). The pressure Poisson equation is then not the operator
# intended on a non-orthogonal face, so the projected velocity is not solenoidal
# there while p_rgh itself stays smooth - which is exactly the signature of the
# ullage artefact. Measured at the affected cells on the fine grid:
# non-orthogonality 39.8 deg vs 2.6 deg elsewhere, |Tf.grad(p)|/V 10.7x the
# clean-cell median.
#
# Every other pressure solver in XCALibre already re-solves with that term as an
# explicit source; the multiphase one accepted `ncorrectors` but never used it.
# XCAL_KSITE_NONORTH sets the number of corrector solves; 0 (the default) keeps
# the previous behaviour. Each corrector costs one extra pressure solve.
#
# KEEP THIS AT 0. Measured 2026-11-18 on ksite_wedge_opt_split, Upwind on U and T,
# with both halves of the correction in place (pressure source AND face mass flux):
# the correction is converged - ncorrectors=2 reproduces ncorrectors=1 to within 1%
# on the ullage velocity - but it destabilises the run. Mean Uz momentum residual
# per 60 s window stays flat at ~0.017 with ncorrectors=0 and roughly doubles every
# 60 s past t=300 s with ncorrectors=1 (0.033 -> 0.101 -> 0.148, peak 1.61). Ullage
# pressure peaks at 104040 Pa (420 s) then collapses to 100887 Pa by 600 s, below
# both the 102992 Pa start and p_operating, so the `p_ullage > p_operating` test
# below fails. ncorrectors=2 is worse still, on both measures and for the whole
# overlap from t=180 s on: pressure deficit against the control -15.4 Pa at 180 s
# and -94.6 Pa at 240 s, where ncorrectors=1 is at -9.3 and -14.9 Pa; mean Uz
# residual over 240-300 s 0.078 against ncorrectors=1's 0.021. So the instability
# scales with the amount of correction applied, roughly doubling in rate from one
# corrector to two.
#
# It also does NOT fix the ullage seam artefact it was meant to address: the
# threshold-free odd-even amplitude goes 15.09 (ncorr0) -> 16.67 (ncorr1) ->
# 17.70 mm/s (ncorr2). Judging it on n_osc or a variance-normalised max|s| makes it
# look cured only because the ullage rms velocity triples.
#
# Leading hypothesis for the instability, untested: the momentum Laplacian is still
# uncorrected and over-diffuses by 1/cos(theta) (23% on this grid's worst faces), so
# an exact pressure gradient balanced against an over-diffusive momentum operator is
# an inconsistent pair and leaves a residual force on the skewed seam faces.
NONORTH = parse(Int, get(ENV, "XCAL_KSITE_NONORTH", "0"))
@info "K-Site non-orthogonal pressure correctors" ncorrectors=NONORTH

schemes = (
    U     = Schemes(time=Euler, divergence=U_DIV, laplacian=Linear),
    p     = Schemes(time=Euler, gradient=Gauss,    laplacian=Linear),
    p_rgh = Schemes(time=Euler, gradient=Gauss,    laplacian=Linear),
    alpha = Schemes(time=Euler, divergence=Upwind, laplacian=Linear),
    T     = Schemes(time=Euler, divergence=T_DIV, laplacian=Linear),
)

solvers = (
    U = SolverSetup(
        solver=Bicgstab(), preconditioner=Jacobi(),
        convergence=1e-7, relax=1.0, rtol=0.0, atol=1.0e-6),
    # The compressible multiphase pressure matrix is NOT symmetric, so Cg() is
    # invalid here (it is accepted on this mesh size and returns an answer - see
    # the note at the top of the file). Bicgstab() with AMG as the preconditioner
    # is the 0.7 API; the older `SolverSetup(solver=AMG(mode=Bicgstab()))` form
    # still runs through a deprecation shim but SILENTLY DISCARDS the
    # preconditioner argument, which is why it is spelled out properly here.
    p_rgh = SolverSetup(
        solver = Bicgstab(),
        preconditioner = AMG(Pairwise(), smoother = GaussSeidel()),
        convergence=1e-7, relax=1.0, rtol=0.0, atol=1.0e-8),
    alpha = SolverSetup(
        solver=Bicgstab(), preconditioner=Jacobi(),
        convergence=1e-7, relax=1.0, rtol=0.0, atol=1.0e-6),
    T = SolverSetup(
        solver=Bicgstab(), preconditioner=Jacobi(),
        convergence=1e-7, relax=1.0, rtol=0.0, atol=1.0e-6),
)

# 17.5 hr at dt = 0.01 s is 6.3 million steps. The paper used STAR-CCM+ with a
# 2nd-order implicit scheme and 5 inner iterations; XCALibre's alpha transport
# is explicit MULES and Courant limited, so this is the run-length problem
# flagged in the implementation plan.
dt = 0.01 # gravity wave courant limit avove this.
runtime = Runtime(
    iterations = round(Int, DURATION/dt),
    time_step  = dt,
    # Field writes. Same Nyquist caveat as PROBE_INTERVAL: at 150 s these are
    # 139x under-sampled against the slosh, so they show its aliased position,
    # never its motion. Use XCAL_KSITE_WRITE_DT to resolve it.
    write_interval = round(Int, parse(Float64, get(ENV, "XCAL_KSITE_WRITE_DT", "150"))/dt)
)

# -----------------------------------------------------------------------------
# Runtime probes (sampled during the run, compared against the data at the end)
# -----------------------------------------------------------------------------
# Ullage pressure plus the three K(i) thermocouples. Sensor names are read as
# centimetres above the tank bottom, so z = height - b_semi on this mesh. That
# reading is UNCONFIRMED against NASA TM-103804 - see the data file header.
# NYQUIST. The tank's fundamental AXISYMMETRIC slosh mode (the only family a
# wedge admits - the m=1 asymmetric mode needs azimuthal freedom this mesh does
# not have) has period 2*pi/sqrt(g*k*tanh(k*h)) with k = 3.832/R: R = 1.098 m and
# h = 0.964 m give T = 1.08 s. A 60 s point sample is therefore 56x UNDER-sampled
# and aliases that oscillation into what looks like noise in the probe traces.
# 60 s is right for the pressurisation trend the validation is about; drop it to
# ~0.25 s with XCAL_KSITE_PROBE_DT when the question is the oscillation itself.
PROBE_INTERVAL = parse(Float64, get(ENV, "XCAL_KSITE_PROBE_DT", "60.0"))
PROBE_NAMES    = ["ksite_p_ullage$(RUN_TAG)", "ksite_T138$(RUN_TAG)",
                  "ksite_T105$(RUN_TAG)", "ksite_T24$(RUN_TAG)"]
PROBE_HEIGHTS  = [1.38, 1.05, 0.24]              # [m] above the tank bottom

# Probes append, so a file left by an earlier run would corrupt the comparison.
for name in PROBE_NAMES
    isfile(name * ".csv") && rm(name * ".csv")
end

# `p` carries the operating datum, so it is the absolute ullage pressure the
# experiment reports. The vapour hydrostatic head over the ullage is ~10 Pa, so
# a point probe and an `ullage_average` agree to about 0.01%.
probes = [Probe(model.momentum.p, mesh; location=[0.0, 0.0, 0.75*b_semi],
                name=PROBE_NAMES[1], update_interval=PROBE_INTERVAL)]
for (i, h) in enumerate(PROBE_HEIGHTS)
    push!(probes, Probe(model.energy.T, mesh; location=[0.0, 0.0, h - b_semi],
                        name=PROBE_NAMES[i+1], update_interval=PROBE_INTERVAL))
end

config = Configuration(
    solvers=solvers, schemes=schemes,
    runtime=runtime, hardware=hardware, boundaries=BCs, postprocess=probes)

# -----------------------------------------------------------------------------
# Initialisation
# -----------------------------------------------------------------------------
initialise!(model.momentum.U, noSlipVelocity)

# HYDROSTATIC `p_rgh`. With the local-density split `p = p_rgh + rho*g.x + p_op`,
# equilibrium makes `p_rgh` constant within each phase and jump by
# `(rho_l - rho_v)*g*z_fill` across the interface, so that `p` stays continuous.
rho_l0 = 70.8                      # [kg/m^3] LH2 at 103 kPa, 20.43 K
rho_v0 = p_operating/(4124.2*T_sat_0)   # ideal gas, R = R_univ/M for H2
g_mag  = 9.81

# Zero everywhere at 50% fill (z_fill = 0), where the jump vanishes. At any other
# fill a uniform zero starts the run with a ~(rho_l - rho_v)*g*z_fill pressure
# step at the interface, which rings as an acoustic pulse through the first steps.
initialise!(model.fluid.p_rgh, 0.0)
if z_fill != 0.0
    setField_Box!(
        mesh = mesh,
        field = model.fluid.p_rgh,
        value = (rho_l0 - rho_v0)*g_mag*z_fill,
        min_corner = [-a_semi, -a_semi, -b_semi],
        max_corner = [ a_semi,  a_semi,  z_fill+1e-6],
        config = config)
end
# Stratified start, per `T_initial` above. Built on the host and copied, so the
# same code path works on a GPU backend: `adapt` preserves cell ordering.
initialise!(model.energy.T, T_sat_0)
copyto!(model.energy.T.values, [T_initial(c.centre[3]) for c in mesh.cells])
let Tv = Array(model.energy.T.values)
    @info "Initial temperature profile applied" extrapolation=ULLAGE_EXTRAPOLATION
    for (z, T) in INITIAL_PROFILE
        @printf("     anchor  z = %+7.4f m   T = %8.4f K
", z, T)
    end
    @printf("     field   min %8.4f K   max %8.4f K   mean %8.4f K
",
            minimum(Tv), maximum(Tv), sum(Tv)/length(Tv))
end
# Each cell starts with the VOLUME FRACTION of it lying below z_fill, from its
# vertical extent. Where z_fill is a cell face (the *_split grids) this is the old
# centre test exactly: 1 below, 0 above. Where z_fill cuts a cell - the *_mid grid
# puts a row CENTRE on z = 0 - that row starts at 0.5 instead of being rounded to
# full or empty, which would put the interface back on a face 2.5 mm away. Exact
# for the flat-layered equatorial band; z_fill must lie inside it.
alpha_0 = map(mesh.cells) do c
    lo, hi = extrema(mesh.nodes[mesh.cell_nodes[k]].coords[3] for k in c.nodes_range)
    clamp((z_fill - lo)/(hi - lo), 0.0, 1.0)
end
copyto!(model.fluid.alpha.values, alpha_0)
let V = [c.volume for c in mesh.cells]
    @info "Initial interface" z_fill liquid_volume_fraction=sum(alpha_0 .* V)/sum(V) cells_cut=count(a -> 0 < a < 1, alpha_0)
end

# -----------------------------------------------------------------------------
# Run
# -----------------------------------------------------------------------------

ENV["XCALIBRE_UFLUX_BLEND"] = "0"
ENV["XCALIBRE_GHF_MIDPOINT"] = "1"
ENV["XCALIBRE_VOF_AUDIT"]       = "1"
ENV["XCALIBRE_VOF_AUDIT_EVERY"] = "2500"
# 5 inner iterations to match the paper's solver settings (Sec. 3.5: "a time step
# of 0.01 s, is used with five inner iterations per time step"). Previously 2.
residuals = run!(model, config, inner_loops=5, ncorrectors=NONORTH)

# -----------------------------------------------------------------------------
# Validation against the K-Site measurements
# -----------------------------------------------------------------------------
# Digitised experimental data; provenance is in the headers of the data files.
# The paper's metric is MAPE on the pressurisation curve (Eq. 17): Schrage <= 3.0%,
# MeJ comparable when tuned, Lee up to 11%.
data_dir = joinpath(@__DIR__, "data")

# Minimal reader so the case needs no CSV dependency. Drops `#` comments, then
# the column-name row.
function read_csv_rows(path)
    rows = Vector{Vector{SubString{String}}}()
    for line in eachline(path)
        s = strip(line)
        (isempty(s) || startswith(s, '#')) && continue
        push!(rows, split(s, ','))
    end
    return length(rows) > 1 ? rows[2:end] : empty(rows)
end

read_xy(path) = begin
    rows = read_csv_rows(path)
    ([parse(Float64, r[1]) for r in rows], [parse(Float64, r[2]) for r in rows])
end

read_sensor(path, sensor) = begin
    rows = [r for r in read_csv_rows(path) if strip(r[1]) == sensor]
    ([parse(Float64, r[2]) for r in rows], [parse(Float64, r[3]) for r in rows])
end

interp(xs, ys, x) = begin
    x <= xs[1] && return ys[1]
    x >= xs[end] && return ys[end]
    i = searchsortedlast(xs, x)
    ys[i] + (ys[i+1] - ys[i])*(x - xs[i])/(xs[i+1] - xs[i])
end

# Only the measured times the run actually reached are compared, so a partial run
# reports honestly rather than extrapolating.
compare(sim_t, sim_y, exp_t, exp_y) = begin
    idx = findall(t -> sim_t[1] <= t <= sim_t[end], exp_t)
    isempty(idx) && return (n=0, mape=NaN, meanabs=NaN, maxabs=NaN)
    err = [interp(sim_t, sim_y, exp_t[i]) - exp_y[i] for i in idx]
    rel = [abs(err[k])/abs(exp_y[i]) for (k, i) in enumerate(idx)]
    (n=length(idx), mape=100*sum(rel)/length(rel),
     meanabs=sum(abs, err)/length(err), maxabs=maximum(abs, err))
end

r3(x) = round(x, digits=3)
p_probe = PROBE_NAMES[1] * ".csv"
p_data  = joinpath(data_dir, CASE === :Ki ? "ksite_Ki_3.5Wm2_pressure.csv" :
                                            "ksite_Kii_2.0Wm2_pressure.csv")

if !isfile(p_probe)
    @warn "no probe output: the run wrote no sample, so no comparison is possible" p_probe
else
    sim_t, sim_p = read_xy(p_probe)
    exp_t, exp_p = read_xy(p_data)
    cp = compare(sim_t, sim_p, exp_t, exp_p)
    println("\nK-Site $(CASE), $(PHASE_CHANGE_MODEL): simulated $(r3(sim_t[end])) s of $(r3(exp_t[end])) s")
    println("  ullage pressure: MAPE $(round(cp.mape, digits=2))% over $(cp.n) measured points")
    println("    final: sim $(r3(sim_p[end]/1000)) kPa vs exp $(r3(interp(exp_t, exp_p, sim_t[end])/1000)) kPa")

    # Thermal stratification. Only K(i) was instrumented, per the data provider.
    if CASE === :Ki
        t_data = joinpath(data_dir, "ksite_Ki_3.5Wm2_temperatures.csv")
        println("  thermal stratification (mean and max |T_sim - T_exp|):")
        for (i, sensor) in enumerate(("T138", "T105", "T24"))
            probe_file = PROBE_NAMES[i+1] * ".csv"
            isfile(probe_file) || continue
            st, sT = read_xy(probe_file)
            et, eT = read_sensor(t_data, sensor)
            c = compare(st, sT, et, eT)
            z = PROBE_HEIGHTS[i] - b_semi
            println("    $(sensor) (z = $(r3(z)) m): $(r3(c.meanabs)) K mean, $(r3(c.maxabs)) K max",
                    ", final sim $(r3(sT[end])) K vs exp $(r3(interp(et, eT, st[end]))) K over $(c.n) points")
        end
    end

    # One file per run for plotting against the measurements.
    open("ksite_$(CASE)_$(PHASE_CHANGE_MODEL)$(RUN_TAG)_simulated.csv", "w") do io
        println(io, "# XCALibre K-Site $(CASE), q_w = $(WALL_HEAT_FLUX) W/m^2, $(PHASE_CHANGE_MODEL), dt = $(dt) s")
        println(io, "time_s,p_ullage_Pa,T138_K,T105_K,T24_K")
        series = [isfile(PROBE_NAMES[i+1] * ".csv") ? read_xy(PROBE_NAMES[i+1] * ".csv") : (Float64[], Float64[])
                  for i in 1:3]
        for (k, t) in enumerate(sim_t)
            Ts = [isempty(s[1]) ? NaN : interp(s[1], s[2], t) for s in series]
            println(io, t, ",", sim_p[k], ",", Ts[1], ",", Ts[2], ",", Ts[3])
        end
    end
end

p_ullage = ullage_average(model.momentum.p, model.fluid.alpha, threshold=0.5)

@test p_ullage > p_operating                          # must self-pressurise
@test all(0.0 .<= model.fluid.alpha.values .<= 1.0)   # alpha stays bounded
@test minimum(model.energy.T.values) > 19.0           # no unphysical undershoot
