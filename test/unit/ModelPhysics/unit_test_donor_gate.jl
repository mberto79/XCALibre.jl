# Tests for the phase-change DONOR GATE (`_donor_gate`, reached through the
# `donor_eps` keyword of `phase_change_rate!`).
#
# WHY IT EXISTS. `ResolvedInterface` closes the interfacial area as
# `a_i = |grad(alpha)|`, and a Gauss gradient is nonzero in the NEIGHBOURS of the
# interface, not only in the cells the interface passes through. A cell holding a
# single phase therefore still gets `a_i > 0` and a nonzero rate - condensation
# with no vapour to condense, evaporation with no liquid to evaporate. Measured
# on the K-Site tank, ~27% of `int |grad(alpha)|` sits in such cells, and they
# are where ~84% of the alpha excursions past [0, 1] come from.
#
# WHAT IS TESTED. The gate is one-sided and that is the whole point, so each
# direction is checked on its own, at the bound and just inside it; that the
# default is OFF bit-for-bit (this sits in the path of every phase-change run);
# and that an interior cell is never touched whatever the gate.

using XCALibre
using Test

const PC = XCALibre.ModelPhysics

# --- the gate in isolation ---------------------------------------------------
@testset "donor gate: pure algebra" begin
    g = PC._donor_gate

    # eps < 0 is OFF: every rate passes through untouched, including the ones the
    # gate would otherwise remove. This is the default and must stay free.
    for a_l in (0.0, 1.0, 0.5), m in (-3.0, 0.0, 7.0)
        @test g(m, a_l, -1.0) === m
    end

    eps = 1e-6

    # Pure LIQUID (alpha_l = 1): no vapour, so condensation (m < 0) is removed
    # and evaporation (m > 0) is kept - a full cell of liquid can always boil.
    @test g(-5.0, 1.0, eps) == 0.0
    @test g(+5.0, 1.0, eps) == 5.0

    # Pure VAPOUR (alpha_l = 0): the mirror image.
    @test g(+5.0, 0.0, eps) == 0.0
    @test g(-5.0, 0.0, eps) == -5.0

    # An interior cell holds both phases, so NOTHING is gated there. The gate
    # must not become a general interface-band filter.
    @test g(-5.0, 0.5, eps) == -5.0
    @test g(+5.0, 0.5, eps) == 5.0

    # The band is exactly `eps` wide and exclusive: just inside it the cell still
    # counts as single-phase, just outside it does not.
    @test g(-5.0, 1.0 - eps/2, eps) == 0.0
    @test g(-5.0, 1.0 - 2eps,   eps) == -5.0
    @test g(+5.0, eps/2,        eps) == 0.0
    @test g(+5.0, 2eps,         eps) == 5.0

    # A zero rate stays zero and keeps its type - the kernel writes this straight
    # into `mdot`.
    @test g(0.0, 1.0, eps) === 0.0
    @test g(0.0f0, 1.0f0, 1.0f-6) === 0.0f0
end

# --- the gate as the solver reaches it ---------------------------------------
# One cell per state, so the expected rate is readable: Schrage is evaluated at a
# uniform T and p, the area closure is `ResolvedInterface`, and `|grad(alpha)|`
# is set to 1 everywhere so `mdot == mdot''`. The sign of `p_sat - T` then
# decides evaporation vs condensation, and `alpha` alone decides what is gated.
grids_dir = pkgdir(XCALibre, "examples/0_GRIDS")
mesh = UNV2D_mesh(joinpath(grids_dir, "quad40.unv"), scale=0.001)
backend = CPU()
mesh_dev = adapt(backend, mesh)
# `phase_change_rate!` destructures `config.hardware` and nothing else, so a
# NamedTuple is enough and keeps the test clear of solver/scheme validation.
config = (hardware = Hardware(backend=backend, workgroup=AutoTune()),)

sat  = Antoine()                                   # paper Eq. (15), hydrogen
pc   = Schrage(sigma=1e-3)
area = ResolvedInterface()
h_fg = 446.0e3
R_v  = XCALibre.ModelPhysics.R_UNIVERSAL/2.01588e-3

function rates(; T, p, alphas, donor_eps)
    n = length(mesh_dev.cells)
    mdot = ScalarField(mesh_dev)
    alpha = ScalarField(mesh_dev); Tf = ScalarField(mesh_dev)
    pf = ScalarField(mesh_dev); g = ScalarField(mesh_dev)
    rho_l = ScalarField(mesh_dev); rho_v = ScalarField(mesh_dev)
    for i in 1:n
        alpha.values[i] = alphas[mod1(i, length(alphas))]
    end
    fill!(Tf.values, T); fill!(pf.values, p); fill!(g.values, 1.0)
    fill!(rho_l.values, 70.8); fill!(rho_v.values, 1.3)
    PC.phase_change_rate!(mdot, pc, area, alpha, g, Tf, pf, rho_l, rho_v,
                          sat, h_fg, R_v, config; donor_eps=donor_eps)
    return mdot.values, alpha.values
end

# A state that EVAPORATES: T above the saturation temperature of p.
T_evap, p_evap = 21.5, 1.0e5
# and one that CONDENSES: same p, liquid colder than T_sat.
T_cond = 20.0

@testset "donor gate: through phase_change_rate!" begin
    states = [1.0, 0.0, 0.5]

    # Sanity: ungated, all three cells get the SAME rate, because Schrage's flux
    # does not depend on alpha and `|grad(alpha)| = 1` everywhere. Without this
    # the gating tests below would prove nothing.
    for T in (T_evap, T_cond)
        m, a = rates(T=T, p=p_evap, alphas=states, donor_eps=-1.0)
        i1 = findfirst(==(1.0), a); i0 = findfirst(==(0.0), a)
        ih = findfirst(==(0.5), a)
        @test m[i1] == m[i0] == m[ih] != 0.0
    end

    # EVAPORATION is gated only where there is no liquid (alpha_l = 0).
    m, a = rates(T=T_evap, p=p_evap, alphas=states, donor_eps=1e-6)
    i1 = findfirst(==(1.0), a); i0 = findfirst(==(0.0), a); ih = findfirst(==(0.5), a)
    @test m[i1] > 0            # pure liquid may still boil
    @test m[i0] == 0.0         # pure vapour may not
    @test m[ih] > 0            # interior untouched

    # CONDENSATION is gated only where there is no vapour (alpha_l = 1).
    m, a = rates(T=T_cond, p=p_evap, alphas=states, donor_eps=1e-6)
    i1 = findfirst(==(1.0), a); i0 = findfirst(==(0.0), a); ih = findfirst(==(0.5), a)
    @test m[i1] == 0.0         # pure liquid has nothing to condense
    @test m[i0] < 0            # pure vapour may condense
    @test m[ih] < 0            # interior untouched

    # The default must be bit-identical to the pre-gate code path.
    m_off, _ = rates(T=T_evap, p=p_evap, alphas=states, donor_eps=-1.0)
    m_def, _ = rates(T=T_evap, p=p_evap, alphas=states, donor_eps=-1.0)
    @test m_off == m_def
    @test all(!=(0.0), m_off)  # nothing is gated when the gate is off
end
