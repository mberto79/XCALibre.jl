# Advanced: Inflow condition using Machine Learning (`Flux.jl`)

# Introduction
---

In this example a simple neural network is constructed and used to define an inlet boundary condition for the x-component of the velocity vector. This example serves to illustrate how other packages from the Julia ecosystem can be integrated into `XCALibre.jl` to extend its functionality. In particular, this example will show how to build a basic neural network using `Flux.jl` to represent a parabolic velocity profile and how this neural network can be used to define an inlet condition in `XCALibre.jl`. 

The inlet is a boundary condition of its own: a type holding the network, the storage it needs on its patch (`setup`), a batched inference over the patch (`prepare!`) and the value of each face (`boundary_law`). The framework sizes the storage, calls the network outside kernels and keeps the network out of the kernels (`kernel_view`), so the same code runs on a CPU or a GPU. The contract of a boundary condition is in `?check_bc`; `docs/templates/bc_template.jl` is a template.

# Set up steps
---


### Install and load modules

To be able to run this example the following modules need to be installed. This can be done by entering into package mode (using "]" in the REPL) and typing the following:

```julia
add Plots, XCALibre, Flux, StaticArrays, LinearAlgebra
```

This will download and install the required packages. Once installed, the packages can be loaded as follows:

```@example flux
using Plots
using XCALibre
using Flux
using StaticArrays
using Statistics
using LinearAlgebra
nothing # hide
```

### Build a neural network model

Next, a neural network will be created to return a parabolic velocity profile. In this case, the training data will be generated using an analytical expression. 

```@example flux

actual(y) = begin
    H = 1.0 # channel height
    H2 = H/2.0
    h = y - H2
    vx = (1.0 - (h/H2)^2.0)
    return vx
end

```

And define a simple 2-layer neural network to model the inlet function:

```@example flux
inflowNetwork = Chain(
    Dense(1 => 6, sigmoid),
    Dense(6 => 1)) |> f64
```

Now, we generate the training and testing datasets using the analytical function. The neural network is not yet trained but it can already be used (of course, the prediction is not yet very useful). The various datasets, and initial model predictions are shown in the figure below.

```@example flux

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
savefig("flux_comparison_untrained.svg"); nothing # hide
```

![](flux_comparison_untrained.svg)

The next step is to train the model as shown below. Finally, to make sure that the model has trained correctly, it is tested with at randomly generated points and the output compared with the analytical function as shown in the figure below.

```@example flux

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
savefig("flux_comparison.svg"); nothing # hide
```
![](flux_comparison.svg)


### Define the inlet condition

The inlet holds the network and the two numbers that scale its input and output (the network was trained on values between 0 and 1). It is a subtype of `AbstractBoundary`, with the patch name as its first field.

```@example flux
struct NNInlet{P,N,T} <: AbstractBoundary
    patch::P
    network::N  # any callable on device arrays: move it with gpu(net) to run on a GPU
    Umax::T     # scales the network output
    H::T        # inlet height, scales the input
end
```

`setup` returns the storage of the condition on its patch, made once when the simulation is built: here the network's input (one row, a column per face) and the velocity it gives. `face_array` makes them on the device of the mesh, in its float type; the user never counts faces.

```@example flux
XCALibre.Discretise.setup(bc::NNInlet, patch) = (height=face_array(patch, 1), Ux=face_array(patch))
```

`prepare!` fills that storage on the whole patch, outside kernels, at start-up and on every outer pass: one call of the network for every face. Here the inlet does not change, so a single inference would do; it is repeated to show the interface. A condition whose inputs are flow quantities rather than coordinates returns `FeatureBuffer(patch, (:U, :p))` from `setup` and calls `pack!` here.

```@example flux
function XCALibre.Discretise.prepare!(bc::NNInlet, patch, data, clock)
    H = bc.H # bound locally: the closure must not capture bc
    map!(centre -> centre[2]/H, vec(data.height), patch.centres)
    data.Ux .= bc.Umax .* vec(bc.network(data.height))
end
```

Finally, the kernels receive the condition without its network (`kernel_view`), and `boundary_law` gives the value of each face from the storage.

```@example flux
XCALibre.Discretise.kernel_view(bc::NNInlet) = NNInlet(bc.patch, nothing, bc.Umax, bc.H)
@inline XCALibre.Discretise.boundary_law(bc::NNInlet, face, data, step) = Value(SVector(data.Ux[face.patch_index], 0, 0))
```

The mesh is loaded next.

```@example flux
grids_dir = pkgdir(XCALibre, "examples/0_GRIDS")
grid = "backwardFacingStep_5mm.unv"
mesh_file = joinpath(grids_dir, grid)

mesh = UNV2D_mesh(mesh_file, scale=0.001)
nothing # hide
```

### Run simulation

The final step is to set up and run the simulation; the inlet is given like any other condition, `NNInlet(:inlet, inflowNetwork, 0.5, 0.1)`.

```@example flux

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
runtime = Runtime(iterations=1) # hide


config = Configuration(
    solvers=solvers, schemes=schemes, boundaries=BCs, initial = (U = velocity, p = 0.0))

GC.gc()


output = Output(every = Iterations(500))
output = nothing # hide
sim = run!(Simulation(model, config; runtime, output))

nothing # hide
```

# Simulation result
---

![Comparison with OpenFOAM](figures/04/BFS_neural_network_profile.png)