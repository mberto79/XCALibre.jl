using Plots
using XCALibre
using Flux
using StaticArrays
using Statistics
using LinearAlgebra
# using CUDA

actual(y) = begin
    H = 1 # channel height
    H2 = H/2
    h = y - H2
    vx = (1.0 - (h/H2)^2.0)
    return vx
end

inflowNetwork = Chain(
    Dense(1 => 6, sigmoid),
    Dense(6 => 1)) |> f64

y_actual = [0:0.01:1;] # array of y-values for plotting
vx_actual = actual.(y_actual)

# Generate training dataset
y_train = hcat(rand(0:(0.1/100):0.1, 100)...)./0.1
vx_train = actual.(y_train)

# Test locations selected randomly
y_test = hcat(rand(0:(0.1/100):0.1, 100)...)./0.1
vx_untrained = inflowNetwork(y_test)

plot(
    y_actual, vx_actual, label="Actual", 
    frame_style=:box, foreground_color_legend = nothing,
    xlabel="Dimensionless distance", ylabel="Normalised velocity")
scatter!(y_train', vx_train', label="Training data")
scatter!(y_test', vx_untrained', label="Untrained output")


loss(inflowNetwork, y, vx) = mean(abs2.(inflowNetwork(y) .- vx))

opt =  Flux.setup(Adam(), inflowNetwork)
data = [(y_train, vx_train)]
for epoch in 1:20000
    Flux.train!(loss, inflowNetwork, data, opt)
end
loss(inflowNetwork, data[1]...,)

vx_trained = inflowNetwork(y_test)


plot(
    y_actual, vx_actual, label="Actual", 
    frame_style=:box, foreground_color_legend = nothing,
    xlabel="Dimensionless distance", ylabel="Normalised velocity")
scatter!(y_test', vx_trained', label="Trained output")


# the inlet: the network gives the velocity profile from the scaled height of each face
struct NNInlet{P,N,T} <: AbstractBoundary
    patch::P
    network::N  # any callable on device arrays: move it with gpu(net) to run on a GPU
    Umax::T     # scales the network output
    H::T        # inlet height, scales the input
end

# at bind: storage for the patch, on the device, in the mesh float type
XCALibre.Discretise.setup(bc::NNInlet, patch) = (height=face_array(patch, 1), Ux=face_array(patch))

# at start-up and on every outer pass: one batched inference for the patch
function XCALibre.Discretise.prepare!(bc::NNInlet, patch, data, clock)
    H = bc.H # bound locally: the closure must not capture bc
    map!(centre -> centre[2]/H, vec(data.height), patch.centres)
    data.Ux .= bc.Umax .* vec(bc.network(data.height))
end

# per face, in the framework's kernels, which receive the BC without its network
XCALibre.Discretise.kernel_view(bc::NNInlet) = NNInlet(bc.patch, nothing, bc.Umax, bc.H)
@inline XCALibre.Discretise.boundary_law(bc::NNInlet, face, data, step) = Value(SVector(data.Ux[face.patch_index], 0, 0))

grids_dir = pkgdir(XCALibre, "examples/0_GRIDS")
grid = "backwardFacingStep_5mm.unv"
mesh_file = joinpath(grids_dir, grid)

mesh = UNV2D_mesh(mesh_file, scale=0.001)

velocity = [0.5, 0.0, 0.0]
nu = 1e-3
Re = velocity[1]*0.1/nu

model = Physics(
    time = Steady(),
    flow = Incompressible(), material = Newtonian(nu = nu),
    domain = mesh
    )

BCs = (
        U = [
            NNInlet(:inlet, inflowNetwork, 0.5, 0.1),
            Extrapolated(:outlet),
            Wall(:wall, [0.0, 0.0, 0.0]),
            Wall(:top, [0.0, 0.0, 0.0])
        ],
        p = [
            Extrapolated(:inlet),
            Dirichlet(:outlet, 0.0),
            Wall(:wall),
            Wall(:top)
        ]
    )

schemes = (
    U = Schemes(divergence = Linear()),
    p = Schemes()
)


solvers = (
    U = SolverSetup(
        solver      = Bicgstab(),
        preconditioner = Jacobi(),
        convergence = 1e-8,
        relax       = 0.7,
        rtol = 1e-4
    ),
    p = SolverSetup(
        solver      = Cg(),
        preconditioner = Jacobi(),
        convergence = 1e-8,
        relax       = 0.3,
        rtol = 1e-4
    )
)

runtime = Runtime(iterations=500)
# runtime = Runtime(iterations=1) # hide


config = Configuration(
    solvers=solvers, schemes=schemes, boundaries=BCs, initial = (U = velocity, p = 0.0))

GC.gc()


sim = run!(Simulation(model, config; runtime = runtime, output = Output(every = Iterations(500)), workgroup = 1024))
