# Tests for `alpha_frozen = true` - the stationary-interface option.
#
# Fernandes et al. (2026) Sec. 3.1 hold the liquid-vapour interface stationary.
# Matching that removes interface motion as a degree of freedom, so a
# disagreement with the paper is attributable to the phase-change closure rather
# than to VOF transport.
#
# The option freezes the ADVECTIVE motion of the interface only. Phase change
# still updates `alpha`, and that distinction is the whole point: see the
# negative-pressure test below for what happens when it does not.

using XCALibre
using Test

using XCALibre.Solvers: multiphase_alpha_frozen

grids_dir = pkgdir(XCALibre, "examples/0_GRIDS")
mesh = UNV2D_mesh(joinpath(grids_dir, "quad40.unv"), scale=0.001)
backend = CPU(); hardware = Hardware(backend=backend, workgroup=AutoTune())
mesh_dev = adapt(backend, mesh)

noSlip = [0.0, 0.0, 0.0]
M_H2  = 2.01588e-3
L_H2  = 446.0e3
RHO_L = 70.8
SAT   = Antoine()
P0    = 103.0e3

"""
A sealed two-phase box. `pc = nothing` removes phase change entirely, which is
how the transport tests isolate advection; `U0` seeds a flow so that there is
some advection to suppress in the first place.
"""
function build_frozen(; frozen, iterations, dt, pc=Schrage(sigma=1.0e-3),
                        superheat=0.0, U0=noSlip)
    T_sat = saturation_temperature(SAT, P0)
    props = (model = VOF(cAlpha=1.0, sigma=0.0),
             phases = (Phase(rho=RHO_L, mu=13.2e-6, k=0.100, cp=9660.0, beta=0.0164),
                       Phase(rho=IdealGas(M=M_H2), mu=1.11e-6, k=0.0169, cp=12200.0)),
             saturation = SAT,
             h_fg = L_H2,
             p_operating = P0,
             alpha_frozen = frozen,
             gravity = Gravity([0.0, 0.0, 0.0]))
    fluid = pc === nothing ? Fluid{Multiphase}(; props...) :
                             Fluid{Multiphase}(; props..., phase_change = pc)
    model = Physics(
        time = Transient(), fluid = fluid,
        turbulence = RANS{Laminar}(),
        energy = Energy{TwoPhaseTemperature}(Tref=T_sat),
        domain = mesh_dev)

    BCs = assign(region=mesh_dev, (
        U = [Wall(:inlet, noSlip), Wall(:outlet, noSlip),
             Wall(:bottom, noSlip), Wall(:top, noSlip)],
        p_rgh = [Zerogradient(:inlet), Zerogradient(:outlet),
                 Zerogradient(:bottom), Zerogradient(:top)],
        alpha = [Zerogradient(:inlet), Zerogradient(:outlet),
                 Zerogradient(:bottom), Zerogradient(:top)],
        T = [Zerogradient(:inlet), Zerogradient(:outlet),
             Zerogradient(:bottom), Zerogradient(:top)]))

    s = Schemes(time=Euler, divergence=Upwind, laplacian=Linear, gradient=Gauss)
    b() = SolverSetup(solver=Bicgstab(), preconditioner=Jacobi(),
                      convergence=1e-10, relax=1.0, rtol=0.0, atol=1e-14)
    config = Configuration(
        solvers=(U=b(), p_rgh=b(), alpha=b(), T=b()),
        schemes=(U=s, p=s, p_rgh=s, alpha=s, T=s),
        runtime=Runtime(iterations=iterations, time_step=dt, write_interval=-1),
        hardware=hardware, boundaries=BCs)

    initialise!(model.momentum.U, U0)
    initialise!(model.fluid.p_rgh, 0.0)
    initialise!(model.fluid.alpha, 0.0)
    setField_Box!(mesh=mesh, field=model.fluid.alpha, value=1.0,
                  min_corner=[0.0, 0.0, -0.5], max_corner=[1.0, 0.5, 0.5],
                  config=config)
    initialise!(model.energy.T, T_sat + superheat)
    return model, config
end

NSTEPS = 50
DT     = 1.0e-3
FLOW   = [0.05, 0.0, 0.0]          # seeds advection across the interface

@testset "alpha_frozen: default is off, and the flag is read" begin
    m, _  = build_frozen(frozen=false, iterations=1, dt=DT)
    mf, _ = build_frozen(frozen=true,  iterations=1, dt=DT)
    @test multiphase_alpha_frozen(m.fluid)  == false
    @test multiphase_alpha_frozen(mf.fluid) == true
    # The default must survive a fluid that never mentions the key at all.
    @test multiphase_alpha_frozen((physics_properties = (h_fg = 1.0,),)) == false
end

@testset "alpha_frozen: advection is suppressed, bit for bit" begin
    # No phase change, so the ONLY thing that could move alpha is transport.
    model, cfg = build_frozen(frozen=true, iterations=NSTEPS, dt=DT,
                              pc=nothing, U0=FLOW)
    a0 = copy(model.fluid.alpha.values)
    run!(model, cfg)
    @test model.fluid.alpha.values == a0          # exact, not approximate
end

@testset "alpha_frozen: the control actually advects" begin
    # Without this the test above passes for the wrong reason - a frozen field
    # that was never going to move proves nothing.
    model, cfg = build_frozen(frozen=false, iterations=NSTEPS, dt=DT,
                              pc=nothing, U0=FLOW)
    a0 = copy(model.fluid.alpha.values)
    run!(model, cfg)
    moved = maximum(abs, model.fluid.alpha.values .- a0)
    @info "alpha movement in the unfrozen control" moved
    @test moved > 1e-6
end

@testset "alpha_frozen: phase change still reaches alpha" begin
    # REGRESSION. Freezing alpha against phase change too is physically
    # inconsistent: the volume phase change sources into the pressure equation
    # and the liquid it consumes from alpha are two halves of one statement.
    # Dropping the sink made K-Site reach -2.9 kPa absolute in 3.4 s, which then
    # threw out of `saturation_temperature`. So alpha MUST still respond here.
    model, cfg = build_frozen(frozen=true, iterations=NSTEPS, dt=DT,
                              superheat=0.5)
    a0 = copy(model.fluid.alpha.values)
    run!(model, cfg)
    moved = maximum(abs, model.fluid.alpha.values .- a0)
    @info "alpha response to phase change while frozen" moved
    @test moved > 0.0
    @test all(0.0 .<= model.fluid.alpha.values .<= 1.0)
end

@testset "alpha_frozen: pressure stays physical" begin
    # The direct guard on the failure above: absolute pressure must stay positive
    # and finite, since a negative one is what `saturation_temperature` throws on.
    model, cfg = build_frozen(frozen=true, iterations=NSTEPS, dt=DT,
                              superheat=0.5)
    run!(model, cfg)
    p_abs = P0 .+ model.fluid.p_rgh.values
    @test all(isfinite, p_abs)
    @test minimum(p_abs) > 0.0
    @test all(isfinite, model.energy.T.values)
    @test all(isfinite, model.momentum.U.x.values)
end
