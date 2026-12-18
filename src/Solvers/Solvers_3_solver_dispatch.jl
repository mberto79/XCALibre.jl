export run!

"""
    function run!(
        model::Physics, config; 
        output=VTK(), pref=nothing, ncorrectors=0, inner_loops=0, progress=true
        )

        # here an internal function is used for solver dispatch
        return residuals
    end

This is the top level API function to initiate a simulation. It uses the user-provided `model` defined as a `Physics` object to dispatch to the appropriate solver.

# Dispatched flow solvers

- Steady incompressible (SIMPLE algorithm for coupling)
- Transient incompressible (PISO algorithm for coupling)
- Steady weakly compressible (SIMPLE algorithm for coupling)
- Transient weakly compressible (PISO algorithm for coupling)

On a distributed mesh only the incompressible SIMPLE and PISO solvers, the Laplace solver and the
density-based solver (`SupersonicFlow`) are supported; any other solver or model errors rather
than solving each rank's block on its own.

Calling `run!` again on the same model continues from its current fields, including the face mass
flux of the last iteration, and retraces the uninterrupted run. Re-initialising the fields (e.g.
with `initialise!`) between calls starts afresh.

# Input arguments
- `model` reference to a `Physics` model defined by the user.
- `config` Configuration structure defined by the user with solvers, schemes, runtime and hardware structures configuration details.
- `output` select the format used for simulation results from `VTK()` or `OpenFOAM()` (default = `VTK()`)
- `pref` Reference pressure value for cases that do not have a pressure defining BC (default = `nothing`)
- `ncorrectors` number of non-orthogonality correction loops (default = `0`)
- `inner_loops` number to inner loops used in transient solver based on PISO algorithm (default = `0`)
- `progress` show a progress bar with the iteration and residuals (default = `true`). Use `progress=false` for large-scale runs that are not on a local PC, e.g. cluster batch jobs. Distributed runs never show it
- `transpose_stress` include the explicit part of the viscous stress, ∇·(μ_eff dev2((∇U)ᵀ)), in the momentum equation of the incompressible, compressible and multiphase solvers (default = `true`). It is zero for a constant viscosity in incompressible flow and needed wherever the effective viscosity varies, e.g. with a turbulence model; `false` drops it
- `consistent` steady solvers (`simple!` and `csimple!`) only: use the consistent (SIMPLEC) pressure–velocity coupling, which needs little or no pressure under-relaxation and keeps steady transonic runs stable for common relaxation factors; see `simple!` and `csimple!` (default = `false`)
- `checkpoint` write the state of the run, e.g. `Checkpoint(every=Iterations(1000), keep=2)` (default = `nothing`)
- `restart` continue from a checkpoint, `LatestCheckpoint()` or `"checkpoints/<iteration>"`, repeating the uninterrupted run; or from decomposed results written with `output=OpenFOAM()`: the iteration (steady) or time (transient) of a written time directory, or its name, whose first step is backward Euler (default = `nothing`)

# Output

This function returns a `NamedTuple` for accessing the residuals (e.g. `residuals.Ux`). The fields available within the returned `residuals` tuple depend on the solver used. For example, for an incompressible solver, a x-momentum equation residual can be retrieved accessing the `Ux` field i.e. `residuals.Ux`. Look at reference guide for each dispatch method to find out which fields are available.

# Example 

```julia
residuals = run!(model, config) 

# to access the pressure residual

residuals.p 
```

"""
run!() = nothing # dummy function for providing general documentation
