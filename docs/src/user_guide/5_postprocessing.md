# Post-processing
*Information about postprocessing XCALibre.jl results*

## ParaView
---

All solvers in XCALibre.jl will write simulation results in formats that can be loaded directly in [ParaView](https://www.paraview.org/), which is the leading open-source project for scientific visualisation and postprocessing. More information about how to use [ParaView](https://www.paraview.org/) can be found in the [resources](https://www.paraview.org/resources/) page on their website.

XCALibre.jl can output simulation results to either `VTK` compliant formats or `OpenFOAM` format. XCALibre.jl uses two different `VTK` formats depending on the type of flow solver used. For 2D simulations, the results are written to file using the `.vtk` file format. 3D simulations are written using the unstructured `VTK` file format, `.vtu`. 

!!! note

    A limitation of the current `VTK` writers in XCALibre.jl is that boundary information is stored along with internal mesh cell information, and results are stored at cell centres only. Thus, care must be taken when visualising results at boundary faces. Boundary information for `fixedValue` boundaries is displayed corrently when the results are saved in the `OpenFOAM` format. 

## Available functions

Although [ParaView](https://www.paraview.org/) offers considerable flexibility for postprocessing results, users may also wish to carry out more advanced or different analyses on their CFD results. At present XCALibre.jl offers a limited set of built-in runtime postprocessing functions, currently these include time averaging a scalar or vector field over a specified range of iterations, and also the root mean square (RMS) of the fluctuations of a field. 
### Example: Calculate runtime averaged field 
As an example, to average any Scalar or Vector field an instance of `FieldAverage` must be created. For transient simulations this is a time average, each time step weighted by its length, and for steady simulations it is an average over iterations. 
```@docs; canonical=false
FieldAverage
```
Once created this is simply passed to the `Configuration` object as an extra argument with the keyword `postprocess`. For example to average the velocity field over the whole simulation, 
```julia
postprocess = FieldAverage(model.momentum.U; name = "U_mean")
config = Configuration(solvers=solvers, schemes=schemes, runtime=runtime, hardware=hardware, boundaries=BCs, postprocess=postprocess)
```
The rest of the case would remain exactly the same. 
### Example: Calculate field RMS 
The RMS of a Scalar of Vector field can be obtained in a similar way to the time averaged field, instead an instance of `RMS` is created which has the following definition. 
```@docs; canonical=false
FieldRMS
```
The RMS of the velocity field can be easily calculated by creating an instance of `FieldRMS` and passing it to the `Configuration` object with the keyword `postprocess`, with the rest of the case remaining unchanged.
```julia
postprocess = FieldRMS(model.momentum.U; name = "U_rms")
config = Configuration(solvers=solvers, schemes=schemes, runtime=runtime, hardware=hardware, boundaries=BCs, postprocess=postprocess)
```
## Example: Calculate the Reynolds Stress Tensor
The Reynolds Stress Tensor can be obtained using the constructor `ReynoldsStress`, which has to be passed to the `Configuration` object. 
```@docs; canonical=false
ReynoldsStress
```
## Example: Calculate the Q-criterion
The Q-criterion can be obtained using the constructor `Qcriterion`, which has to be passed to the `Configuration` object. `Qcriterion(model.momentum.U; location=AtNode())` evaluates it at the mesh nodes and writes it as point data (VTK) or a point field (OpenFOAM); cells (`AtCell()`) are the default until 0.8.0, nodes from then on.
```@docs; canonical=false
Qcriterion
```
## Example: Put a probe at a location in the compuational domain and output to file
To create a probe, before creating the `Configuration` object, create an instance of `Probe`.
```@docs; canonical=false
Probe
```
For example to probe velocity at location `[1.0, 2.0, 3.0]`:
```julia
postprocess = Probe(model.momentum.U, mesh; location=[1.0, 2.0, 3.0], name="velocity probe at [1,2,3]")
config = Configuration(solvers=solvers, schemes=schemes, runtime=runtime, hardware=hardware, boundaries=BCs, postprocess=postprocess)
```
On a distributed mesh pass the distributed mesh and create the probe on every rank; the rank that
owns the nearest cell samples it and rank 0 writes the file.

### Example: Post-process multiple fields 
To post-process multiple fields as a time, a vector of objects can be passed instead e.g. 
```julia
postprocess = [FieldRMS(model.momentum.U; name = "U_rms"), FieldAverage(model.momentum.U; name = "U_mean"), FieldAverage(model.momentum.p; name = "p_mean")]
config = Configuration(solvers=solvers, schemes=schemes, runtime=runtime, hardware=hardware, boundaries=BCs, postprocess=postprocess)
```


If more functionality is required, defining new custom postprocessing functions is reasonably straight-forward since these can be written in pure Julia. In this section, examples of postprocessing functions will be provided as an illustration. 

!!! note

    At present the postprocessing functions available in XCALibre.jl shown below will only execute on CPUs and should be considered experimental. Once we settle on a "sensible" (maintainable and extensible) API, we plan to offer a larger selection of postprocessing tools which are likely to include more options for runtime postprocessing.

### Example: Calculate boundary average

In this example, a function is shown that can be used to calculate the average on a user-provided boundary. 

```@docs; canonical=false
boundary_average
```

### Forces and patch averages

Forces and patch averages are monitors, written while the run goes (`postProcessing/<name>.csv`), and
queries on the simulation after it, with the same numbers. They name fields and patches, so they can be
listed before the model exists:

```julia
postprocess = [Forces((:wing, :flap); p_ref=101325.0, point=[0.25, 0.0, 0.0], every=Iterations(10)),
    SurfaceAverage(:p, :outlet), SurfaceAverage(:U, :outlet; weight=MassFlux())]
sim = Simulation(model, Configuration(...; postprocess))
run!(sim)
F = forces(sim, :wing)            # F.pressure, F.viscous, F.moment, F.patch, F.time
surface_average(sim, :p, :outlet)
volume_average(sim, :p)
```

```@docs; canonical=false
Forces
forces
SurfaceAverage
surface_average
```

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
runtime = Runtime(iterations=5000, time_step=1, write_interval=500,
    stop_when=(Converged(), Converged(:coefficients_cylinder, :Cd; window=200, rtol=1e-4)))
postprocess = [ForceCoefficients(:cylinder; Uref=1.0, Aref=0.1), MassBalance()]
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

The functions of earlier releases give the same numbers as `forces`:

```@docs; canonical=false
pressure_force
viscous_force
```

### Example: Volume integrals and averages

Volume integrals of scalar and vector fields run on the field's backend (CPU or GPU).

```@docs; canonical=false
volume_integral
weighted_volume_integral
volume_average
total_volume
```

For example, the volume-averaged velocity of a model is `volume_average(model.domain, model.momentum.U)`; in a monitor, `volume_average(region, φ)`.
