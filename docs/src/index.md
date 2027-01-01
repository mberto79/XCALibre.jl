# XCALibre.jl

*XPU CFD Algorithms and libraries*

## What is XCALibre.jl?
---

XCALibre.jl (pronounced as the mythical sword *Excalibur*) is a general purpose Computational Fluid Dynamics (CFD) library for 2D and 3D simulations on structured/unstructured grids using the finite volume method. XCALibre.jl has been designed to act as a platform for developing, testing and using *XPU CFD Algorithms and Libraries* to give researchers in both academia and industry alike a tool that can be used to test out ideas easily within a framework that offers acceptable performance. To this end, XCALibre.jl has been implemented to offer both CPU multi-threaded capabilities or GPU acceleration using the same codebase (thanks to the unified programming framework provided by [KernelAbstractions.jl](https://juliagpu.github.io/KernelAbstractions.jl/stable/)). XCALibre.jl also offers a friendly API for those users who are interested in running CFD simulations with the existing solvers and models built into XCALibre.jl. 

## Why XCALibre.jl?
---

For CFD researchers whose research involves developing new numerical methods, turbulence models, or novel CFD methodologies, the development process can be taxing when using commercial packages and their imagination might be constrained by having to adhere to either limited access to internal code functionality or exhausted as they reformulate their ideas to fit within any interfaces provided by the code. There are excellent open source CFD packages where access to functionality or internals is available, however, they are either written in static languages such as C/C++ or dynamic languages such as Python. In static languages, the resulting code is likely highly performant but implementation can be slow and often has a high learning curve (especially if the developer/researcher has no prior knowledge of the language). On the other hand, dynamic languages such as Python can offer a nice development experience at the cost of low runtime or reduced performance. The development of XCALibre.jl was motivated when we discovered the Julia programming language, which promises an interactive and enjoyable implementation experience whilst being able to generate performant code. Thanks to the tools available in the Julia ecosystems (see [Main dependencies](@ref)) it is also possible to generate CPU and GPU code using Julia. As an added bonus, XCALibre.jl can also link readily with the entire Julia ecosystem, including machine learning frameworks such as Flux.jl, Lux.jl, Knet.jl, etc. Thanks to a user-friendly API, ultimately, we hope that XCALibre.jl can be useful to anyone who has an interest in CFD. Enjoy and give us [feedback](@ref #10).


## Main features
---

### Multiple backends
XCALibre.jl embraces parallelism out-of-the-box on all the compute backends supported by [KernelAbstractions.jl](https://juliagpu.github.io/KernelAbstractions.jl/stable/). That is,

* GPU acceleration on Nvidia, AMD and Intel hardware (Apple hardware is not supported yet)
* Multi-threaded runs on CPUs

!!! note
    
    GPU functionality has only been tested on Nvidia hardware due to availability. However, AMD and INTEL GPUs should also work correctly. Please open an issue if this is not the case so we can investigate. Apple hardware is currently not supported since sparse matrices have not yet been implemented in `Metal.jl`. Notice that some hardware may only support `Float32` operations, in such cases, the mesh should be loaded using the keyword argument `float_type=Float32` (please refer to the [Pre-processing](@ref) section in the user guide). 

### Mesh formats
XCALibre.jl uses its own mesh format to allow the geometry and boundary information to be stored in a format that is suitable for both CPU and GPU calculations. `XCALibre.jl` does not yet provide mesh generation tools. Therefore, some mesh conversion tools for the following mesh formats are provided:

* OpenFOAM meshes for 3D simulations (ascii only)
* UNV meshes for 2D simulations (ascii only)
* UNV meshes for 3D simulations (ascii only)

!!! note

    Although the mesh conversion tools for the OpenFOAM format can import grids designed for 2D simulations, it is not possible to use OpenFOAM grids for 2D cases (at present, support for 2D OpenFOAM grids is in progress). Instead, use a 2D grid generated in the .unv format. Also for 2D grids some requirements must be met when defining the geometry (see [Mesh generation and requirements](@ref))

### Solvers
XCALibre.jl ships with algorithms for steady and transient simulations. A case picks one with `Configuration(algorithm=...)`, or takes the default of its physics:

* [Steady incompressible flows](@ref XCALibre.Solvers.SIMPLE): `SIMPLE()`
* [Steady weakly compressible and compressible flows](@ref XCALibre.Solvers.CSIMPLE): `CSIMPLE()`
* [Transient incompressible flows](@ref XCALibre.Solvers.PISO): `PISO()`
* [Steady and transient incompressible flows, velocity and pressure solved together](@ref XCALibre.Solvers.Coupled): `Coupled()`
* [Transient weakly compressible and compressible flows](@ref XCALibre.Solvers.CPISO): `CPISO()`
* [Density-based compressible flows with shock capturing](@ref XCALibre.Solvers.Godunov): `Godunov()`
* [Heat conduction in solids](@ref XCALibre.Solvers.HeatConduction): `HeatConduction()`
* Two-phase flows with a sharp interface (`VOFPISO()`) or a dispersed phase (`DriftFluxPISO()`), thin films (`FilmPISO()`), alone or under a gas and on curved surfaces, and rotating zones (multiple reference frames, `RotatingZone`) in every pressure-based algorithm but the two-phase ones

### Turbulence and energy models
The list of turbulence models available is expected to expand. The following turbulence models are already available in XCALibre.jl:

* Reynolds-Averaged Navier-Stokes (RANS)
  - ``k-\omega`` - available in low-Reynolds (wall-resolving) and in high-Reynolds (wall functions) mode
  - ``k-\omega`` SST - blends ``k-\omega`` near walls with ``k-\epsilon`` in the free stream
  - ``k-\omega`` LKE - transitional model using the Laminar Kinetic Energy concept to model transition onset
  
* Large Eddy Simulation (LES with implicit filtering)
  * Smagorinsky - classic eddy-viscosity sub-grid scale Smagorinsky model
  * WALE - Wall-Adapting Local Eddy-viscosity sub-grid scale model
  * KEquation - transport equation for the sub-grid kinetic energy

### Boundary conditions 
* User defined functions
* Neural network defined BCs

### Numerical schemes
* Linear - second order schemes for gradients, laplacian and divergence terms
* Upwind - first order upwind-biased scheme for divergence terms
* LUST (divergence) - mixed order upwind-biased scheme for divergence terms
* LinearUpwind (divergence) - second order upwind scheme (deferred correction); `Limited(s)` bounds the face value of any convection scheme
* TVD(limiter) (divergence) - bounded second order scheme with the `VanLeer()`, `MinMod()` or `Superbee()` limiter
* Midpoint - skew-corrected scheme for gradient calculations
* LsqMidpoint - skew-corrected scheme from the least-squares gradient, exact for linear fields
* SkewCorrected - linear interpolation taken to the centre of a skewed face, for the flux of the velocity on tetrahedra (`Schemes(interpolation=...)`)
* LeastSquares - inverse-distance weighted least-squares gradient scheme, exact for linear fields on skewed meshes
* Euler - first order semi-implicit time scheme
* CrankNicolson, GeneralizedAlpha(ρ∞) - second order midpoint time schemes; BDF2 - second order backward differentiation; TRBDF2, ESDIRK3, ESDIRK4 - multi-stage implicit schemes of second, third and fourth order with an error estimate for adaptive steps (PISO, CPISO, Coupled, transient HeatConduction, implicit Godunov)

### Models written as their equations

A model is a struct with its parameters, the fields it owns, and its equations. This one transports a scalar with the flow:

```julia
import XCALibre.ModelFramework: fields, update!

struct PassiveScalar <: AbstractModel
    Sc_t::Float64
end
fields(::PassiveScalar) = (phi=FieldSpec(ScalarField),)
@maths update!((; phi, phif, nu, nut, Sc_t)::PassiveScalar) =
    solve!(Time(phi) + Divergence(phif, phi) - Laplacian(nu + nut/Sc_t, phi) == 0)
```

The schemes, boundary conditions and solver of `phi` are those of the case, and the model runs on every backend and on distributed meshes. The [Contributor Guide](contributor_guide.md) describes the form.

## Planned development
---

The architecture leaves room for the following, none of which needs a new solver loop or a change of the case file:

* Moving and deforming meshes, adaptive refinement
* Solid mechanics and fluid-structure interaction
* Species transport and combustion, radiation in participating media
* Euler-Euler multiphase flow and Lagrangian particles
* The ``k-\epsilon`` turbulence model

The API may still change with user feedback; every change comes with a message that gives the new form and an entry in the migration guide.

## Main dependencies
---

XCALibre.jl is possible (and relies) on the functionality provided by other packages in the Julia ecosystem. For a full list of direct dependencies please refer to the Project.toml file included with this repository. We are thankful to the teams that have helped develop and maintain every single of our dependencies. Major functionality is provided by the following:

* KernelAbstractions.jl - provides a unified parallel programming framework for CPUs and GPUs
* Krylov.jl - provide solvers for linear systems at the heart of XCALibre.jl
* LinearOperators.jl - wrappers for matrices and linear operators
* Atomix.jl - enable atomix operations to ensure race conditions are avoided in parallel kernels
* CUDA.jl, AMD.jl, Metal.jl and OneAPI.jl - not direct dependencies but packages enable GPU usage in Julia

## Related projects
---

There are other wonderful fluid simulation packages available in the Julia ecosystem (please let us know if we missed any):

* [Oceananigans.jl](https://github.com/CliMA/Oceananigans.jl) 
* [Waterlilly.jl](https://github.com/WaterLily-jl/WaterLily.jl) 
* [Trixi.jl](https://github.com/trixi-framework/Trixi.jl)
  