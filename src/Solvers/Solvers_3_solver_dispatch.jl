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
- `pref` Reference pressure value for cases that do not have a pressure defining BC. Incompressible solvers only (default = `nothing`)
- `ncorrectors` number of non-orthogonality correction loops (default = `0`)
- `inner_loops` number to inner loops used in transient solver based on PISO algorithm (default = `0`)
- `progress` show a progress bar with the iteration and residuals (default = `true`). Use `progress=false` for large-scale runs that are not on a local PC, e.g. cluster batch jobs. Distributed runs never show it
- `transpose_stress` include the explicit part of the viscous stress, ∇·(μ_eff dev2((∇U)ᵀ)), in the momentum equation of the incompressible, compressible and multiphase solvers (default = `true`). It is zero for a constant viscosity in incompressible flow and needed wherever the effective viscosity varies, e.g. with a turbulence model; `false` drops it
- `consistent` steady solvers (`simple!` and `csimple!`) only: use the consistent (SIMPLEC) pressure–velocity coupling, which needs little or no pressure under-relaxation and keeps steady transonic runs stable for common relaxation factors; see `simple!` and `csimple!` (default = `false`)
- `restart` resume an incompressible run on a distributed mesh from results it wrote with `output=OpenFOAM()`: the iteration (steady) or time (transient) of a written time directory, or that directory's name. The resumed run continues from that point up to `iterations` and retraces the uninterrupted run (default = `nothing`)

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


run!(
    model::Physics{T,F,SO,M,Tu,E,D,BI}, config;
    output=VTK(), pref=nothing, ncorrectors=0, inner_loops=3, progress=true,
    transpose_stress=true
    ) where{T,F<:Multiphase,SO,M,Tu,E,D,BI} =
begin
    # This method dispatches on the fluid alone, so without this check an
    # unsupported energy model would be accepted by the `Physics` constructor
    # and then silently ignored by the multiphase solver.
    _assert_supported_multiphase_energy(model.energy)

    residuals = multiphase!(
        model, config,
        output=output,
        pref=pref,
        ncorrectors=ncorrectors,
        inner_loops=inner_loops, progress=progress,
        transpose_stress=transpose_stress
        )
    return residuals
end

# `Energy{Isothermal}` builds to `nothing`.
_assert_supported_multiphase_energy(::Nothing) = nothing
_assert_supported_multiphase_energy(::TwoPhaseTemperature) = nothing
_assert_supported_multiphase_energy(energy) = throw(ArgumentError(
    """`$(typeof(energy).name.wrapper)` is not supported by the multiphase solver. \
Use `Energy{Isothermal}()` or `Energy{TwoPhaseTemperature}(Tref=...)`.

`SensibleEnthalpy` and `InternalEnergy` are single-phase models: they read \
`model.fluid.cp`, `.R` and `.gamma`, which `Multiphase` does not define."""))

# Laplace solver (steady)
"""
    run!(
        model::Physics{T,F,SO,M,Tu,E,D,BI}, config;
        output=VTK(), pref=nothing, ncorrectors=0, inner_loops=0, progress=true
        ) where{T,F,SO<:Uniform,M,Tu,E,D,BI} = 
    begin
        residuals = laplace!(model, config, pref=pref)
        return residuals
    end

    
Top-level entry point for solving the Laplace (heat conduction) equation on `model.domain`.  
Optionally runs in steady or transient mode and can call CryogenicConduction energy model for high fidelity (k and cp are recomputed at each iteration).


# Input
- `model` represents the `Physics` model defined by user.
- `config` Configuration structure defined by user with solvers, schemes, runtime and hardware structures configuration details.
- `output` select the format used for simulation results from `VTK()` or `OpenFOAM()` (default = `VTK()`)
- `pref` Reference pressure value for cases that do not have a pressure defining BC. Incompressible solvers only.

# Output

This function returns a `NamedTuple` for accessing the residuals (e.g. `residuals.Ux`) with the following entries:

    
- `T`   - (Vector?) of temperature residuals for each iteration.
"""
run!(
    model::Physics{T,F,SO,M,Tu,E,D,BI}, config;
    output=VTK(), pref=nothing, ncorrectors=0, inner_loops=0, progress=true,
    petsc_options=""
    ) where{T,F,SO,M,Tu,E<:Conduction,D,BI} =
begin
    residuals = laplace!(
        model, config,
        output=output,
        pref=pref,
        ncorrectors=ncorrectors,
        inner_loops=inner_loops, progress=progress,
        petsc_options=petsc_options
        )
    return residuals
end


# Incompressible solver (steady)
"""
    run!(
        model::Physics{T,F,M,Tu,E,D,BI}, config;
        output=VTK(), pref=nothing, ncorrectors=0, inner_loops=0, progress=true
        ) where{T<:Steady,F<:Incompressible,M,Tu,E,D,BI} = 
    begin
        residuals = simple!(model, config, pref=pref)
        return residuals
    end

Calls the incompressible steady solver using the SIMPLE algorithm.

# Input
- `model` represents the `Physics` model defined by user.
- `config` Configuration structure defined by user with solvers, schemes, runtime and hardware structures configuration details.
- `output` select the format used for simulation results from `VTK()` or `OpenFOAM()` (default = `VTK()`)
- `pref` Reference pressure value for cases that do not have a pressure defining BC. Incompressible solvers only.

# Output

This function returns a `NamedTuple` for accessing the residuals (e.g. `residuals.Ux`) with the following entries:

- `Ux`  - Vector of x-velocity residuals for each iteration.
- `Uy`  - Vector of y-velocity residuals for each iteration.
- `Uz`  - Vector of y-velocity residuals for each iteration.
- `p`   - Vector of pressure residuals for each iteration.
"""
run!(
    model::Physics{T,F,M,Tu,E,D,BI}, config;
    output=VTK(), pref=nothing, ncorrectors=0, inner_loops=0, progress=true,
    petsc_options="", restart=nothing,
    transpose_stress=true, consistent=false
    ) where{T<:Steady,F<:Incompressible,M,Tu,E,D,BI} =
begin
    residuals=nothing
    residuals = simple!(
        model, config,
        output=output,
        pref=pref,
        ncorrectors=ncorrectors,
        inner_loops=inner_loops, progress=progress,
        petsc_options=petsc_options,
        restart=restart,
        transpose_stress=transpose_stress,
        consistent=consistent
    )

    return residuals
end

# Incompressible solver (steady) with multiple reference frames (MRF)
"""
    run!(
        model::Physics{T,F,M,Tu,E,D,BI}, config;
        output=VTK(), pref=nothing, ncorrectors=0, inner_loops=0, progress=true
        ) where{T<:Steady,F<:Incompressible,M,Tu,E,D,BI} = 
    begin
        residuals = simple!(model, config, pref=pref)
        return residuals
    end

Calls the incompressible steady solver using the SIMPLE-MRF algorithm.

# Input
- `model` represents the `Physics` model defined by user.
- `config` Configuration structure defined by user with solvers, schemes, runtime and hardware structures configuration details.
- `output` select the format used for simulation results from `VTK()` or `OpenFOAM()` (default = `VTK()`)
- `pref` Reference pressure value for cases that do not have a pressure defining BC. Incompressible solvers only.

# Output

This function returns a `NamedTuple` for accessing the residuals (e.g. `residuals.Ux`) with the following entries:

- `Ux`  - Vector of x-velocity residuals for each iteration.
- `Uy`  - Vector of y-velocity residuals for each iteration.
- `Uz`  - Vector of y-velocity residuals for each iteration.
- `p`   - Vector of pressure residuals for each iteration.
"""
run!(
    model::Physics{T,F,M,Tu,E,D,BI}, config; 
    output=VTK(), pref=nothing, ncorrectors=0, inner_loops=0, progress=true,
    transpose_stress=true
    ) where{T<:Steady,F<:Incompressible_MRF,M,Tu,E,D,BI} = 
begin
    residuals = simple_MRF!(
        model, config, 
        output=output,
        pref=pref, 
        ncorrectors=ncorrectors, 
        inner_loops=inner_loops, progress=progress,
        transpose_stress=transpose_stress
        )
    return residuals
end


# Incompressible solver (transient)
"""
    run!(
        model::Physics{T,F,M,Tu,E,D,BI}, config; 
        output=VTK(), pref=nothing, ncorrectors=0, inner_loops=0, progress=true
        ) where{T<:Transient,F<:Incompressible,M,Tu,E,D,BI} = 
    begin
        residuals = piso!(model, config, pref=pref); #, pref=0.0)
        return residuals
    end

Calls the incompressible transient solver using the PISO algorithm.

# Input

- `model` represents the `Physics` model defined by user.
- `config` Configuration structure defined by user with solvers, schemes, runtime and hardware structures configuration details.
- `output` select the format used for simulation results from `VTK()` or `OpenFOAM()` (default = `VTK()`)
- `pref` Reference pressure value for cases that do not have a pressure defining BC. Incompressible solvers only.

# Output

This function returns a `NamedTuple` for accessing the residuals (e.g. `residuals.Ux`) with the following entries:

- `Ux`  - Vector of x-velocity residuals for each iteration.
- `Uy`  - Vector of y-velocity residuals for each iteration.
- `Uz`  - Vector of y-velocity residuals for each iteration.
- `p`   - Vector of pressure residuals for each iteration.

"""
run!(
    model::Physics{T,F,S,M,Tu,E,D,BI}, config; 
    output=VTK(), pref=nothing, ncorrectors=0, inner_loops=2, progress=true
    ) where{T<:Transient,F<:Incompressible,S,M<:EFM,Tu,E,D,BI} = 
begin
    
    residuals=filmModel!(
        model,config,
        output=output,
        inner_loops=inner_loops, progress=progress
    )
    return residuals
end

run!(
    model::Physics{T,F,S,M,Tu,E,D,BI}, config;
    output=VTK(), pref=nothing, ncorrectors=0, inner_loops=2, progress=true,
    petsc_options="", restart=nothing,
    transpose_stress=true
    ) where{T<:Transient,F<:Incompressible,S,M,Tu,E,D,BI} =
begin
    residuals = piso!(
        model, config,
        output=output,
        pref=pref,
        ncorrectors=ncorrectors,
        inner_loops=inner_loops, progress=progress,
        petsc_options=petsc_options,
        restart=restart,
        transpose_stress=transpose_stress
    )
    return residuals
end

# Weakly Compressible solver (steady)
"""
    run!(
        model::Physics{T,F,M,Tu,E,D,BI}, config; 
        output=VTK(), pref=nothing, ncorrectors=0, inner_loops=0, progress=true
        ) where{T<:Steady,F<:WeaklyCompressible,M,Tu,E,D,BI} = 
    begin
        residuals = csimple!(model, config, pref=pref); #, pref=0.0)
        return residuals
    end

Calls the compressible steady solver using the SIMPLE algorithm for weakly compressible fluids.

# Input

- `model` represents the `Physics` model defined by user.
- `config` Configuration structure defined by user with solvers, schemes, runtime and hardware structures configuration details.
- `output` select the format used for simulation results from `VTK()` or `OpenFOAM()` (default = `VTK()`)
- `pref` Reference pressure value for cases that do not have a pressure defining BC. Incompressible solvers only.

# Output

This function returns a `NamedTuple` for accessing the residuals (e.g. `residuals.Ux`) with the following entries:

- `Ux`  - Vector of x-velocity residuals for each iteration.
- `Uy`  - Vector of y-velocity residuals for each iteration.
- `Uz`  - Vector of y-velocity residuals for each iteration.
- `p`   - Vector of pressure residuals for each iteration.
- `e`   - Vector of energy residuals for each iteration.

"""
run!(
    model::Physics{T,F,M,Tu,E,D,BI}, config; 
    output=VTK(), pref=nothing, ncorrectors=0, inner_loops=0, progress=true,
    transpose_stress=true, consistent=false
    ) where{T<:Steady,F<:WeaklyCompressible,M,Tu,E,D,BI} = 
begin
    residuals = csimple!(
        model, config, 
        output=output,
        pref=pref, 
        ncorrectors=ncorrectors, 
        inner_loops=inner_loops, progress=progress,
        transpose_stress=transpose_stress,
        consistent=consistent
        )
    return residuals
end

# Compressible solver (steady)
run!(
    model::Physics{T,F,M,Tu,E,D,BI}, config; 
    output=VTK(), pref=nothing, ncorrectors=0, inner_loops=0, progress=true,
    transpose_stress=true, consistent=false
    ) where{T<:Steady,F<:Compressible,M,Tu,E,D,BI} = 
begin
    residuals = csimple!(
        model, config, 
        output=output,
        pref=pref, 
        ncorrectors=ncorrectors, 
        inner_loops=inner_loops, progress=progress,
        transpose_stress=transpose_stress,
        consistent=consistent
        )
    return residuals
end

# Weakly Compressible solver (transient)
"""
    run!(
        model::Physics{T,F,M,Tu,E,D,BI}; 
        output=VTK(), pref=nothing, ncorrectors=0, inner_loops=0, progress=true
        ) where{T<:Transient,F<:WeaklyCompressible,M,Tu,E,D,BI} = 
    begin
        residuals = cpiso!(model, config)
        return residuals
    end

Calls the compressible transient solver using the PISO algorithm for weakly compressible fluids.

# Input
- `model` represents the `Physics` model defined by user.
- `config` Configuration structure defined by user with solvers, schemes, runtime and hardware structures configuration details.
- `output` select the format used for simulation results from `VTK()` or `OpenFOAM()` (default = `VTK()`)
- `pref` Reference pressure value for cases that do not have a pressure defining BC. Incompressible solvers only.

# Output

This function returns a `NamedTuple` for accessing the residuals (e.g. `residuals.Ux`) with the following entries:

- `Ux`  - Vector of x-velocity residuals for each iteration.
- `Uy`  - Vector of y-velocity residuals for each iteration.
- `Uz`  - Vector of y-velocity residuals for each iteration.
- `p`   - Vector of pressure residuals for each iteration.
- `e`   - Vector of energy residuals for each iteration.
"""
run!(
    model::Physics{T,F,M,Tu,E,D,BI}, config;
    output=VTK(), pref=nothing, ncorrectors=0, inner_loops=2, outer_loops=1, progress=true,
    transpose_stress=true
    ) where{T<:Transient,F<:WeaklyCompressible,M,Tu,E,D,BI} = 
begin
    residuals = cpiso!(
        model, config, 
        output=output,
        pref=pref, 
        ncorrectors=ncorrectors, 
        inner_loops=inner_loops, outer_loops=outer_loops, progress=progress,
        transpose_stress=transpose_stress
        )
    return residuals
end

# Compressible solver (transient)
run!(
    model::Physics{T,F,M,Tu,E,D,BI}, config;
    output=VTK(), pref=nothing, ncorrectors=0, inner_loops=2, outer_loops=1, progress=true,
    transpose_stress=true
    ) where{T<:Transient,F<:Compressible,M,Tu,E,D,BI} =
begin
    residuals = cpiso!(
        model, config,
        output=output,
        pref=pref,
        ncorrectors=ncorrectors,
        inner_loops=inner_loops, outer_loops=outer_loops, progress=progress,
        transpose_stress=transpose_stress
        )
    return residuals
end

# Density-based solver (explicit, for supersonic/hypersonic flows)
"""
    run!(
        model::Physics{T,F,M,Tu,E,D,BI}, config;
        output=VTK(), pref=nothing, ncorrectors=0, inner_loops=0, progress=true
        ) where{T,F<:SupersonicFlow,M,Tu,E,D,BI}

Calls the explicit density-based solver using the Rusanov (Local Lax-Friedrichs) flux
for supersonic/hypersonic compressible flows.

# Input
- `model` represents the `Physics` model defined by user.
- `config` Configuration structure defined by user.
- `output` select the format used for simulation results (default = `VTK()`)

# Output

Returns a `NamedTuple` with the field:
- `rho` - Vector of density L2 residuals for each iteration.
"""
run!(
    model::Physics{T,F,M,Tu,E,D,BI}, config;
    output=VTK(), pref=nothing, ncorrectors=0, inner_loops=0, progress=true, forces=nothing
    ) where{T,F<:SupersonicFlow,M,Tu,E,D,BI} =
begin
    residuals = godunov!(model, config, output=output, progress=progress, forces=forces)
    return residuals
end