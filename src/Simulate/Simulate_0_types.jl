export Configuration
export Hardware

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
struct Configuration{A,SC,SL,BC,I,TM,RT,HW,PP}
    algorithm::A
    schemes::SC
    solvers::SL
    boundaries::BC
    initial::I
    time::TM
    runtime::RT # the 0.7 form, and the run settings the region's numerics hold
    hardware::HW
    postprocess::PP
end
Adapt.@adapt_structure Configuration

Configuration(; algorithm=nothing, schemes, solvers, boundaries, initial=(;), time=nothing, runtime=nothing, hardware=nothing,
    postprocess=nothing) =
    Configuration(algorithm, schemes, solvers, boundaries, initial, time, runtime, hardware, postprocess)

"""
    hardware = Hardware(backend, workgroup)

Struct used to configure the backend.

# Inputs

- `backend`: used to specify the backend e.g. `CPU()`, `CUDABackend()` or other backends supported by `KernelAbstraction.jl`
- `workgroup::Int` this is an integer specifying the number of workers that cooperate in a parallel run. For GPUs this could be set to the size of the device's warp e.g. `workgroup = 32`. On CPUs, the default value in `KernelAbstractions.jl` is currently `workgroup = 1024`.

# Output

This function returns a `Hardware` object with the fields `backend` and `workgroup` which are accessed by internally in `XCALibre.jl` to execute a given kernel in the target `backend`.
"""
@kwdef struct Hardware{B,W}
    backend::B
    workgroup::W
end
Adapt.@adapt_structure Hardware