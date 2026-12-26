using XCALibre, ForwardDiff
using LinearAlgebra

# The pressure drop of the flow over a backward-facing step, with its derivatives: how much each input matters, the
# uncertainty that those of the inputs give it, and the inlet speed for a wanted drop. The case is an ordinary one,
# written as a function of its parameters and with their number type as its `value_type`

grids_dir = pkgdir(XCALibre, "examples/0_GRIDS")
domain = UNV2D_mesh(joinpath(grids_dir, "backwardFacingStep_10mm.unv"), scale=0.001)

function flow(p)
    speed, nu = p
    model = Physics(time=Steady(), flow=Incompressible(), material=Newtonian(; nu); domain)
    boundaries = (
        U = [Dirichlet(:inlet, [speed, 0.0, 0.0]), Zerogradient(:outlet), Wall(:wall, [0.0, 0.0, 0.0]), Wall(:top, [0.0, 0.0, 0.0])],
        p = [Zerogradient(:inlet), Dirichlet(:outlet, 0.0), Wall(:wall), Wall(:top)])
    solvers = (
        U = SolverSetup(solver=Bicgstab(), preconditioner=Jacobi(), convergence=1e-8, relax=0.7, rtol=1e-2),
        p = SolverSetup(solver=Cg(), preconditioner=Jacobi(), convergence=1e-8, relax=0.3, rtol=1e-3))
    config = Configuration(; solvers, boundaries, schemes=(U=Schemes(divergence=Upwind()), p=Schemes()), initial=(U=[speed, 0.0, 0.0], p=0.0))
    # a run with derivatives stops when they have converged too
    Simulation(model, config; runtime=Runtime(iterations=3000), output=nothing, value_type=eltype(p))
end

quietly(f) = redirect_stdout(f, devnull) # without the log of each run
pressure_drop(p) = surface_average(quietly(() -> run!(flow(p))), :p, :inlet) # over the density (m²/s²)

p = [1.5, 1e-3] # inlet speed (m/s), kinematic viscosity (m²/s)

# NEW SECTION: which input matters

drop = pressure_drop(p)
gradient = ForwardDiff.gradient(pressure_drop, p)
@info "Pressure drop $drop m²/s²; 1 % more of an input changes it by (%)" speed=gradient[1]*p[1]/drop viscosity=gradient[2]*p[2]/drop

# NEW SECTION: uncertainty

σ = [0.02, 0.05] .* p # standard deviations: 2 % of the speed, 5 % of the viscosity
@info "Uncertainty of the pressure drop: ± $(norm(gradient .* σ)) m²/s²"

# NEW SECTION: the inlet speed for a wanted drop

# Newton's method: each step is one run, which gives the drop and its derivative
function speed_for(target, nu; speed)
    for _ ∈ 1:10
        run = pressure_drop([ForwardDiff.Dual(speed, 1.0), ForwardDiff.Dual(nu, 0.0)])
        miss = ForwardDiff.value(run) - target
        @info "speed $speed m/s: $miss m²/s² from the target"
        abs(miss) < 1e-6*target && return speed
        speed -= miss/ForwardDiff.partials(run, 1)
    end
    error("no speed found for a drop of $target m²/s²")
end
speed = speed_for(1.2drop, p[2]; speed=p[1])

# NEW SECTION: second derivatives

# how the sensitivities themselves change: the drop near `p` is drop + g⋅δ + δ⋅H⋅δ/2
H = ForwardDiff.hessian(pressure_drop, p)
δ = [0.15, 0.0] # 10 % more speed
@info "10 % more speed: the drop by a run, to first and to second order" pressure_drop(p + δ) drop + gradient⋅δ drop + gradient⋅δ + δ⋅(H*δ)/2
