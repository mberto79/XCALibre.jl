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

grids_dir = pkgdir(XCALibre, "examples/0_GRIDS")
mesh_file = joinpath(grids_dir, "ksite_wedge_opt_split", "constant", "polyMesh")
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
lh2 = RealFluid(H2(), :liquid; p=(1.0e5, 4e5), T=(19.0, 25.0), np=61, nT=61)

model = Physics(
    time = Transient(),
    fluid = Fluid{Multiphase}(
        model = VOF(cAlpha=1.0, sigma=0.0),   # surface tension neglected (Sec 3.2)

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
# Until XCALibre has fluid/solid coupling, the wall is treated the way the paper
# treats MHTB (Sec. 3.6): a CONSTANT split between the ullage-side and
# liquid-side wall patches, on the split mesh. Because the true
# load is transient, the constant used is the TIME-AVERAGE of the Fig. 6(a) curve
# over this run's `DURATION` - the steady 5 W alone starves the ullage over a
# short window (measured: pressure rise 66% low over 4 h), while 18 W alone
# over-heats it for the whole run.
#
# LIMITATIONS: the endpoints are read off Fig. 6(a) and the decay constant is
# inferred from "approximately 6 h"; the split applies to K(i) ONLY - this tank,
# 50% fill, 3.5 W/m2 - and does not transfer to K(ii) or another fill level. The
# correct treatment is a conjugate solid solve.               # SIMPLIFICATION

# Wall areas come from the MESH, not a constant: they set the W -> W/m^2
# conversion below, so a hardcoded pair silently mis-scales the heat load the
# moment the grid changes. 72 = 360/5 deg, the wedge -> full-tank factor.
patch_area(name) = 72*sum(mesh.faces[f].area
    for f in only(filter(b -> b.name === name, mesh.boundaries)).IDs_range)
A_ULL = patch_area(:tankWallUllage)
A_LIQ = patch_area(:tankWallLiqLower) + patch_area(:tankWallLiqUpper)
@info "Wall patch areas" A_ULL A_LIQ total=A_ULL+A_LIQ analytic=13.9777
if CASE === :Ki
    Q_TOT, Q_V_INF, Q_V_0 = 48.0, 5.0, 18.0     # [W] Fig. 6(a) endpoints
    TAU_W = 2*3600.0                            # [s] ~6 h transient => tau ~ 2 h
    qv_W = Q_V_INF + (Q_V_0 - Q_V_INF)*(TAU_W/DURATION)*(1 - exp(-DURATION/TAU_W))
    q_ullage, q_liquid = qv_W/A_ULL, (Q_TOT - qv_W)/A_LIQ
else
    # No published split for K(ii); fall back to the uniform flux.
    q_ullage = q_liquid = WALL_HEAT_FLUX
end
@info "Wall heat split" q_ullage q_liquid ullage_W=q_ullage*A_ULL liquid_W=q_liquid*A_LIQ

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
            FixedHeatFlux(:tankWallLiqLower, q_liquid),
            FixedHeatFlux(:tankWallUllage, q_ullage),
            FixedHeatFlux(:tankWallLiqUpper, q_liquid),
            Symmetry(:wedgeFront),
            Symmetry(:wedgeBack),
            Empty(:axis),
        ],
    )
)

# -----------------------------------------------------------------------------
# Numerics  (paper Sec. 3.5: dt = 0.01 s, 5 inner iterations, 2nd order)
# -----------------------------------------------------------------------------
schemes = (
    U     = Schemes(time=Euler, divergence=LUST, laplacian=Linear),
    p     = Schemes(time=Euler, gradient=Gauss,    laplacian=Linear),
    p_rgh = Schemes(time=Euler, gradient=Gauss,    laplacian=Linear),
    alpha = Schemes(time=Euler, divergence=Upwind, laplacian=Linear),
    T     = Schemes(time=Euler, divergence=LUST, laplacian=Linear),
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
    write_interval = round(Int, 150/dt)
)

# -----------------------------------------------------------------------------
# Runtime probes (sampled during the run, compared against the data at the end)
# -----------------------------------------------------------------------------
# Ullage pressure plus the three K(i) thermocouples. Sensor names are read as
# centimetres above the tank bottom, so z = height - b_semi on this mesh. That
# reading is UNCONFIRMED against NASA TM-103804 - see the data file header.
PROBE_INTERVAL = 60.0                            # [s] of flow time per sample
PROBE_NAMES    = ["ksite_p_ullage", "ksite_T138", "ksite_T105", "ksite_T24"]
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
initialise!(model.fluid.alpha, 0.0)                       # vapour everywhere
setField_Box!(
    mesh = mesh,
    field = model.fluid.alpha,
    value = 1.0,
    min_corner = [-a_semi, -a_semi, -b_semi],
    max_corner = [ a_semi,  a_semi,  z_fill+1e-6],
    config = config)

# -----------------------------------------------------------------------------
# Run
# -----------------------------------------------------------------------------

ENV["XCALIBRE_UFLUX_BLEND"] = "0"
ENV["XCALIBRE_GHF_MIDPOINT"] = "1"
ENV["XCALIBRE_VOF_AUDIT"]       = "1"
ENV["XCALIBRE_VOF_AUDIT_EVERY"] = "2500"
residuals = run!(model, config, inner_loops=2)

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
    open("ksite_$(CASE)_$(PHASE_CHANGE_MODEL)_simulated.csv", "w") do io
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
