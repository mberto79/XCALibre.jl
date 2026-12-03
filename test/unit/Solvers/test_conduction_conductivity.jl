using XCALibre
using Test

# Steady 1D conduction across the 6 x 6 plate (x in [-3, 3]): fixed T on the left,
# a fixed heat flux q LEAVING through the right, adiabatic top and bottom. The
# exact solution is linear, T(x) = T0 - q*(x + 3)/k, so the cell values must match
# it to solver tolerance - and they depend on k only through q/k.
#
# Every other conduction test uses k = 1, where k and 1/k coincide; this one uses
# k != 1 on both solid models, so a Laplacian coefficient of 1/k (which solves
# the problem for a conductivity of 1/k: T(3) = 400 - q*k*6, i.e. about -16658 K
# for aluminium at 20 K) cannot pass.

mesh = UNV2D_mesh(joinpath(pkgdir(XCALibre, "examples/0_GRIDS"), "laplace_2d_mesh.unv"))
hardware = Hardware(backend=CPU(), workgroup=1024)

const T0 = 400.0    # [K] left wall
const q  = 100.0    # [W/m^2] leaving through the right wall

function solve_slab(solid)
    model = Physics(time=Steady(), solid=solid, energy=Energy{Conduction}(), domain=mesh)
    BCs = assign(
        region = mesh,
        (T = [
            Dirichlet(:left_wall, T0),
            FixedHeatFlux(:right_wall, -q),   # value is the INWARD flux
            Zerogradient(:bottom_wall),
            Zerogradient(:upper_wall)
        ],)
    )
    solvers = SolverSetup(solver=Cg(), preconditioner=Jacobi(),
        convergence=1e-12, relax=1.0, rtol=0.0, atol=1e-12)
    config = Configuration(solvers=solvers, schemes=Schemes(laplacian=Linear),
        runtime=Runtime(iterations=5, write_interval=-1, time_step=1),
        hardware=hardware, boundaries=BCs)
    initialise!(model.energy.T, T0)
    run!(model, config; progress=false)
    return model.energy.T.values
end

exact(k) = [T0 - q*(c.centre[1] + 3.0)/k for c in mesh.cells]

@testset "conduction Laplacian uses k, not 1/k" begin
    for k in (2.0, 28.43)    # 28.43 W/m/K: Al 5083 at 20 K
        T = solve_slab(Solid{Uniform}(k=k))
        @test maximum(abs.(T .- exact(k))) < 1e-6
    end

    # NonUniform with a constant conductivity: the NIST-style fit
    # log10(k) = c1 + c2*log10(T) + ... reduces to k = 10^c1 when c2..c9 = 0.
    k = 28.43
    const_fit(v) = MaterialCoefficients(c1=log10(v), c2=0.0, c3=0.0, c4=0.0, c5=0.0,
                                        c6=0.0, c7=0.0, c8=0.0, c9=0.0)
    T = solve_slab(Solid{NonUniform}(k=const_fit(k), cp=const_fit(500.0), rho=2700.0))
    @test maximum(abs.(T .- exact(k))) < 1e-6
end
