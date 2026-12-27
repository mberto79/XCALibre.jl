using XCALibre, XCALibre.Testing
using LinearAlgebra, StaticArrays

# The permeability of a pore with throats from the creeping flow through one period of it: the ends are `Periodic` and a uniform force
# stands for the mean pressure gradient, <U> = -K/μ ∇P. Between straight walls a distance h apart K = h²/12

# walls at y = ±(1 - a cos(2πx))/2, one throat per period
function pore(a)
    mesh = test_mesh_2d(48, 32; lengths=(1.0, 1.0), origin=(0.0, -0.5))
    mesh.node_coords .= [SVector(x[1], x[2]*(1 - a*cos(2π*x[1])), 0.0) for x ∈ mesh.node_coords]
    compute_geometry!(mesh)
end

function permeability(mesh; nu=1.0, force=1e-3)
    ends = Periodic(:left, :right)
    model = Physics(flow=Incompressible(), material=Newtonian(; nu), sources=(U=(force, 0, 0),), domain=mesh)
    config = Configuration(algorithm=SIMPLEC(pref=0.0),
        solvers=(U=SolverSetup(relax=0.95), p=SolverSetup(rtol=1e-2)), schemes=(U=Schemes(), p=Schemes()),
        boundaries=(U=[ends, Wall(:bottom), Wall(:top)], p=[ends, Wall(:bottom), Wall(:top)]), initial=(U=(0.0, 0.0, 0.0), p=0.0))
    sim = run!(Simulation(model, config; time=Steady(iterations=2000, stop_when=Converged(1e-7)), output=nothing))
    V = mesh.cell_volume
    nu*sum(sim[:U].x.values .* V)/force # over a cell of unit size
end

for a ∈ (0.0, 0.2, 0.4)
    @info "throat of $(round(1 - a; digits=1)) in a pore of $(round(1 + a; digits=1))" K=permeability(pore(a)) straight=1/12
end
