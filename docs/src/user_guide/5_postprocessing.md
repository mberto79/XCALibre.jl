# Post-processing
*Information about postprocessing XCALibre.jl results*

## ParaView
---

All solvers in XCALibre.jl will write simulation results in formats that can be loaded directly in [ParaView](https://www.paraview.org/), which is the leading open-source project for scientific visualisation and postprocessing. More information about how to use [ParaView](https://www.paraview.org/) can be found in the [resources](https://www.paraview.org/resources/) page on their website.

XCALibre.jl can output simulation results to either `VTK` compliant formats or `OpenFOAM` format. XCALibre.jl uses two different `VTK` formats depending on the type of flow solver used. For 2D simulations, the results are written to file using the `.vtk` file format. 3D simulations are written using the unstructured `VTK` file format, `.vtu`. 

`Output(format=OpenFOAM())` writes an OpenFOAM case in its binary format: the mesh once under `constant/polyMesh` (a 2D mesh one cell thick, with an `empty` patch `frontAndBack`), and at each write a time directory with the fields (scalars, vectors, tensors and symmetric tensors), the face flux `phi` and `uniform/time`. OpenFOAM's utilities (`checkMesh`, `foamToVTK`) and ParaView read it. When the case directory already holds the simulation's own mesh in `constant/polyMesh` (an OpenFOAM case run with XCALibre.jl), that mesh is kept, with its patch types and zones; another mesh there is replaced, with a warning. Every time directory is also a restart point (`restart=<iteration or time>`) and a source of initial values (`FromFile`, in [Initialising fields](@ref)).

!!! note

    A limitation of the current `VTK` writers in XCALibre.jl is that boundary information is stored along with internal mesh cell information, and results are stored at cell centres only. Thus, care must be taken when visualising results at boundary faces. Boundary information for `fixedValue` boundaries is displayed corrently when the results are saved in the `OpenFOAM` format. 

## Monitors

Field averages, probes, forces and the other run-time post-processing are monitors: they name fields and patches (`:U`, `:wall`), so they are written before the model exists, and are given to the simulation with `monitors`. Monitors that make a field (averages, RMS, Q-criterion) write it with the results; the others write `postProcessing/<name>.csv`.

```julia
monitors = [FieldAverage(:U), FieldRMS(:U), FieldAverage(:p; start=AtIteration(1000)), Probe(:U, (1.0, 2.0, 3.0))]
sim = run!(Simulation(model, config; runtime, monitors))
```

For transient simulations an average is a time average, each time step weighted by its length; for steady simulations it is an average over iterations. A monitor's fields are read from the simulation like the flow's (`sim[:U_mean]`).

```@docs; canonical=false
FieldAverage
FieldRMS
ReynoldsStress
Qcriterion
CylindricalVelocity
Probe
```

On a distributed mesh the rank that owns the cell nearest a probe samples it and rank 0 writes the file.

### Forces and patch averages

Forces and patch averages are monitors, written while the run goes (`postProcessing/<name>.csv`), and
queries on the simulation after it, with the same numbers. They name fields and patches, so they can be
listed before the model exists:

```julia
monitors = [Forces((:wing, :flap); p_ref=101325.0, point=[0.25, 0.0, 0.0], every=Iterations(10)),
    SurfaceAverage(:p, :outlet), SurfaceAverage(:U, :outlet; weight=MassFlux())]
sim = run!(Simulation(model, config; runtime, monitors))
F = forces(sim, :wing)            # F.pressure, F.viscous, F.moment, F.patch, F.time
forces(sim, :wing; units=true)   # the same as quantities in N and N*m (`using Unitful`)
surface_average(sim, :p, :outlet)
volume_average(sim, :p)
```

```@docs; canonical=false
Forces
forces
SurfaceAverage
surface_average
```

The header of each series names the units of its columns (`time [s],Fpx [N],...,Mz [N*m]`, `Cd [-]`), and
`describe(sim)` (also `case.json`) lists the units of every field and of each monitor's columns; the numbers are SI.
`YPlus` also writes the `y⁺` of its patch with the results: in OpenFOAM output the patch values of a field `yplus`,
in VTK output a surface file `<results>_yplus_<patch>.vtp`.

Other monitors by name:

```@docs; canonical=false
ForceCoefficients
YPlus
Courant
FlowRate
MassBalance
MomentumFlux
FieldMinMax
VolumeAverage
```

A run can stop on a monitored value, by the name of its series: `Converged` when it has settled, `Below`
when it is small enough. A tuple stops when all its criteria are met:

```julia
runtime = Runtime(iterations=5000,
    stop_when=(Converged(), Converged(:coefficients_cylinder, :Cd; window=200, rtol=1e-4)))
monitors = [ForceCoefficients(:cylinder; Uref=1.0, Aref=0.1), MassBalance()]
```

```@docs; canonical=false
Converged
Below
```

Models, sources, boundary conditions and monitors reduce over a patch with `surface_integral`, and keep
the values on a patch with `PatchField`:

```@docs; canonical=false
surface_integral
Area
MassFlux
patch_faces
PatchField
```

### Example: Volume integrals and averages

Volume integrals of scalar and vector fields run on the field's backend (CPU or GPU).

```@docs; canonical=false
volume_integral
weighted_volume_integral
volume_average
total_volume
```

For example, the volume-averaged velocity of a run is `volume_average(sim, :U)`; in a monitor, `volume_average(region, φ)`.
