# Validation: Laplace Solver in 2D Solid Medium

# Introduction
---
This tutorial introduces laplace solver that can operate in either steady-state or transient mode, with constant material properties or properties that vary with the temperature.

The example simulation below consist of a simple 2D square domain with two Dirichlet walls and two Neumann 0 flux walls. It is expected to produce a diagonal line of constant value when solving laplace/heat equation.

# Mesh
---

The mesh used in this tutorial is a structured 2D grid (the mesh files `laplace_2d_mesh.unv` or `finer_mesh_laplace.unv` can be found in the `examples` directory). The mesh represents a rectangular region with four boundaries:

- `:left_wall`
- `:right_wall`
- `:bottom_wall`
- `:upper_wall`

## Boundary Conditions

|Boundary name | Field | Boundary condition |
| ------------ | ----- | ------------------ |
| `:left_wall` | `T`   | Dirichlet (0.0 K) |
| `:right_wall` | `T`   | Zero-gradient       |
| `:bottom_wall` | `T`   | Dirichlet (1.0 K) |
| `:upper_wall` | `T`   | Zero-gradient       |


# Simulation Setup File
---

The conduction case solves a single field, the temperature `T`; `schemes`, `solvers` and `boundaries` are keyed by it like those of any other case.

```julia
using XCALibre

grids_dir = pkgdir(XCALibre, "examples/0_GRIDS")
grid = "laplace_2d_mesh.unv"
mesh_file = joinpath(grids_dir, grid)
mesh = UNV2D_mesh(mesh_file, scale=0.001)

backend = CPU() # CUDABackend() on NVIDIA GPUs
mesh_dev = adapt(backend, mesh)

model = Physics(
    time = Steady(),
    material = ConductingSolid(rho = 7850.0, cp = 480.0, kappa = 10.0),
    energy = Conduction(),
    domain = mesh_dev
)

left_wall_temp = 0.0
bottom_wall_temp = 1.0

BCs = (
        T = [     
            Dirichlet(:left_wall, left_wall_temp),
            Zerogradient(:right_wall),
            Dirichlet(:bottom_wall, bottom_wall_temp),
            Zerogradient(:upper_wall)
        ],
    )

solvers = (T = SolverSetup(
    solver         = Cg(),
    preconditioner = Jacobi(),
    convergence    = 1e-8,
    relax          = 0.8,
    rtol           = 1e-4,
    atol           = 1e-5
),)

schemes = (T = Schemes(laplacian = Corrected()),)

runtime = Runtime(iterations=10)

config = Configuration(
    solvers=solvers,
    schemes=schemes,
    boundaries=BCs
)

GC.gc(true)

sim = run!(Simulation(model, config; runtime = runtime, output = Output(every = Iterations(10))))

```
# Results
---

The temperature field shows diagonal line of constant temperature of `0.5 K`, as expected:
![Uniform Case Result](figures/06/uniform.png)

# Material Properties
---
`ConductingSolid` takes the density `rho`, the specific heat `cp` and the conductivity `kappa`; a transient case uses all three, a steady one only `kappa`. Example:


| Property       | Value     | Units         |
|----------------|-----------|---------------|
| `k` (conductivity) | 54.0      | W/m·K         |
| `ρ` (density)      | 7850.0    | kg/m³         |
| `c_p` (specific heat) | 480.0     | J/kg·K        |


```julia
material = ConductingSolid(rho=7850.0, cp=480.0, kappa=54.0)
```

For higher fidelity simulations, `cp` and `kappa` can be laws of the temperature, here those of a predefined material:
```julia
k, cp = material_coefficients(Aluminium())
material = ConductingSolid(rho=2700.0, cp=cp, kappa=k)
```
This will ensure that the solver computes **k** and **cp** for each cell as a function of temperature.  
The general form of the equation for both coefficients is:

``\log(k) = a + b\log(T) + c \log(T)^2 + d \log(T)^3 + e \log(T)^4 + f \log(T)^5 + g \log(T)^6 + h \log(T)^7 + i \log(T)^8``

where *a*, *b*, *c*, *d*, *e*, *f*, *g*, *h*, and *i* are the fitted coefficients, and **T** is the temperature of a cell.

Currently, 3 material models are pre-defined: `Steel()`, `Aluminium()`, and `Copper()`. The coefficients for those materials were taken from [Cryogenic Material Properties Database by Marquardt (2002)](https://www.researchgate.net/publication/226513158_Cryogenic_Material_Properties_Database), and work well for temperatures between 4 and 300 Kelvin. A custom material can also be defined:

```julia
# Define your custom coefficient vectors for k and cp:
k_coeffs = MaterialCoefficients(
    c1=-1.4087, c2=1.3982, c3=0.2543, c4=-0.6260, c5=0.2334,
    c6=0.4256, c7=-0.4658, c8=0.1650, c9=-0.0199
)
cp_coeffs = MaterialCoefficients(
    c1=22.0061, c2=-127.5528, c3=303.6470, c4=-381.0098, c5=274.0328,
    c6=-112.9212, c7=24.7593, c8=-2.239153, c9=0.0
)

material = ConductingSolid(rho=7850.0, cp=cp_coeffs, kappa=k_coeffs)
```


# Results with temperature-dependent properties

The following settings were changed for this configuration with temperature-dependent properties:

```julia
grid = "finer_mesh_laplace.unv"

model = Physics(
    time = Transient(),
    material = ConductingSolid(rho=2700.0, cp=cp, kappa=k),
    energy = Conduction(),
    domain = mesh_dev
    )

left_wall_temp = 10.0
bottom_wall_temp = 20.0
```

![NonUniform Case Result](figures/06/nonuniform.png)

The difference compared to the solution with constant properties can be clearly seen. Temperature distribution in cryogenic range is more complex and becomes increasingly non-linear the lower you go. In fact, setting boundary conditions to 0 and 1 Kelvin as in previous case would result in divergence, which is a more realistic result considering that 0 K boundary would violate the third law of thermodynamics.