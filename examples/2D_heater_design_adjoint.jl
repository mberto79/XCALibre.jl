using XCALibre, ForwardDiff
using LinearAlgebra

# Inverse design with many parameters: the heat flux of each of 10 heaters under a plate with cold sides such that the
# area above the middle ones is as close as possible to a wanted temperature. The discrete adjoint gives the gradient
# with respect to all of them for one run and one more linear solve

const HEATERS = 10
const T_wanted, T_sides = 350.0, 300.0 # K
const kappa = 15.0 # W/m/K

grids_dir = pkgdir(XCALibre, "examples/0_GRIDS")
domain = UNV2D_mesh(joinpath(grids_dir, "laplace_2d_mesh.unv"), scale=1/60) # 0.1 m by 0.1 m
const left, right = extrema(node -> node.coords[1], domain.nodes)

# the plate as a function of the heat flux of each heater (kW/m²), side by side along the bottom
function plate(q)
    heater(x) = clamp(ceil(Int, HEATERS*(x[1] - left)/(right - left)), 1, HEATERS)
    model = Physics(time=Steady(), material=ConductingSolid(; kappa, rho=8000.0, cp=500.0), energy=Conduction(); domain)
    config = Configuration(
        solvers=(T=SolverSetup(solver=Cg(), preconditioner=Jacobi(), convergence=1e-10, relax=1.0, rtol=1e-12, atol=1e-14),),
        schemes=(T=Schemes(laplacian=Orthogonal()),),
        boundaries=(T=[Dirichlet(:left_wall, T_sides), Dirichlet(:right_wall, T_sides), Zerogradient(:upper_wall),
            NeumannFunction(:bottom_wall, (x, t, i) -> 1000*q[heater(x)]/kappa)],),
        initial=(T=T_sides,))
    Simulation(model, config; runtime=Runtime(iterations=5), output=nothing, value_type=eltype(q))
end

# mean square distance from the wanted temperature in the area of interest: a function of the temperature of one cell,
# summed over the cells. A small price on the fluxes keeps them moderate
inside(x) = abs(x[1] - (left + right)/2) < (right - left)/4 && x[2] < (right - left)/5
const V, V_inside = sum(cell -> cell.volume, domain.cells), sum(cell -> inside(cell.centre)*cell.volume, domain.cells)
const PRICE = 1e-3 # K²/(kW/m²)²
objective(T, cell, q) = inside(cell.centre)*(T - T_wanted)^2*cell.volume/V_inside + PRICE*sum(abs2, q)*cell.volume/V
gradient(q) = quietly(() -> adjoint_gradient(plate, objective, q))
quietly(f) = redirect_stdout(f, devnull) # without the log of each run

# NEW SECTION: check

# the first derivative by differences of two runs
J(q) = sum(objective.(quietly(() -> run!(plate(q)))[:T].values, domain.cells, Ref(q)))
q = fill(10.0, HEATERS)
g, h = gradient(q), [k == 1 ? 1.0 : 0.0 for k ∈ 1:HEATERS]
@info "dJ/dq₁" adjoint=g[1] differences=(J(q + h) - J(q - h))/2

# NEW SECTION: design

# conjugate gradients: J is quadratic in q, so its gradient is linear and the step along d is exact
function design(q; steps)
    g = gradient(q)
    d = -g
    for k ∈ 1:steps
        Hd = gradient(q + d) - g
        q += (g⋅g)/(d⋅Hd)*d
        next = g + (g⋅g)/(d⋅Hd)*Hd
        d = -next + (next⋅next)/(g⋅g)*d
        g = next
        @info "Step $k: √J = $(sqrt(J(q))) K"
    end
    q
end
@info "Before: √J = $(sqrt(J(q))) K"
q = design(q; steps=6)
@info "Heat flux of the heaters (kW/m²): $(join(round.(q, digits=1), ", "))"
