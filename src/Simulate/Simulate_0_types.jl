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
- `time`: the time scheme of every field, `Euler()`, `CrankNicolson()`, `BDF2()`, `TRBDF2()`, ...; `Euler()` for a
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
struct Configuration{A,SC,SL,I,TM}
    algorithm::A
    schemes::SC
    solvers::SL
    boundaries # untyped: a case's conditions (closures, patch order) do not respecialise the driver and solvers
    initial::I
    time::TM
end
Adapt.@adapt_structure Configuration

function Configuration(; algorithm=nothing, schemes, solvers, boundaries, initial=(;), time=nothing, runtime=nothing,
        hardware=nothing, postprocess=nothing)
    runtime === nothing || throw(Removed08("Configuration(runtime=...)", "give `Simulation(model, config; runtime)`"))
    hardware === nothing || throw(Removed08("Configuration(hardware=...)",
        "put the mesh on the backend, `adapt(backend, mesh)`, and give `Simulation(model, config; workgroup)`"))
    postprocess === nothing || throw(Removed08("Configuration(postprocess=...)", "give `Simulation(model, config; monitors=(...))`"))
    Configuration(algorithm, schemes, solvers, boundaries, initial, time)
end
