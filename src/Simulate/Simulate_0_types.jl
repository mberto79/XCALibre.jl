export Configuration

"""
    Configuration(; algorithm=nothing, schemes, solvers, boundaries, initial=(;), time=nothing)

The numerics of a case: what the `Simulation` binds the `Physics` with.

- `algorithm`: `SIMPLE()`, `PISO()`, `CSIMPLE()`, ...; omitted, `default_algorithm(physics)` picks it.
- `schemes`: per field, `U = Schemes(divergence=Upwind(), ...)`.
- `solvers`: per solved field, `p = SolverSetup(...)`.
- `boundaries`: per field, the conditions of every patch, `U = [Dirichlet(:inlet, v), Zerogradient(:outlet), ...]`;
  `Periodic(:top, :bottom)` couples a pair of patches.
- `initial`: per field, its value at the start: a number or vector, a function of the position `x -> ...`
  (`x::SVector{3}`), `Box(...)`, `Sphere(...)` or `PotentialFlow()`; unlisted fields start at zero.
  `initial = FromSimulation(sim)` starts from the fields of a finished simulation on the same mesh.
- `time`: the time scheme of every field, `Euler()`, `CrankNicolson()` or `BDF2()`; `Euler()` for a
  transient `Physics`, `SteadyState()` for a steady one.

# Example

```julia
config = Configuration(
    schemes = (U = Schemes(divergence=Upwind()), p = Schemes()),
    solvers = (U = SolverSetup(...), p = SolverSetup(...)),
    boundaries = (U = [Dirichlet(:inlet, [1.0, 0, 0]), Zerogradient(:outlet), Wall(:wall)], p = [...]),
    initial = (U = [1.0, 0, 0],),
)
```
"""
# boundaries untyped: a case's conditions (closures, patch order) do not respecialise the driver and solvers
struct Configuration{A,SC,SL,I,TM,RT,HW}
    algorithm::A
    schemes::SC
    solvers::SL
    boundaries
    initial::I
    time::TM
    runtime::RT # the run settings the region's numerics hold, from Simulation(...; runtime)
    hardware::HW
end
Adapt.@adapt_structure Configuration

function Configuration(; algorithm=nothing, schemes, solvers, boundaries, initial=(;), time=nothing, runtime=nothing,
        hardware=nothing, postprocess=nothing)
    postprocess === nothing || throw(ArgumentError("Configuration takes no postprocess: give the monitors to the " *
        "simulation, `Simulation(model, config; runtime, monitors=(...))`"))
    Configuration(algorithm, schemes, solvers, boundaries, initial, time, runtime, hardware)
end

# the backend and workgroup kernels launch with, from Simulation(...; backend, workgroup)
@kwdef struct Hardware{B,W}
    backend::B
    workgroup::W
end
Adapt.@adapt_structure Hardware