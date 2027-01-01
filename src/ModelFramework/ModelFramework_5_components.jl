export AbstractComponent

# NEW SECTION: models without a mesh

"""
    AbstractComponent <: AbstractModel

A model without a mesh that the regions of a simulation are coupled to (an engine cycle, a pump, a lumped battery),
given as `Simulation(...; components=(core=EngineCore(...),))`. It is a parameter struct with the contract of a model
([`AbstractModel`](@ref)) and implements:

- `ports(component)`: the names of its ports, `(:inlet, :outlet)`, each joined to a patch by an `Interface`; or patches it
  faces itself, `(:gas => :liner, :disc => :rim)`. Required.
- `update!(component)`: required, marked `@maths`. Called at the start of every coupling pass, before the regions. A port named in its
  signature gives what its patch has (`inlet.T0`, `inlet.mdot`), and
  `set!(outlet; p0, T0)` gives what the patch shall have; the law of the interface has the names. Fluxes are
  positive from the first side of the interface to the second.
- `fields(component)`: its named values, `(T=ScalarSpec(300.0),)`, stored with `T .= ...`, `old(T)` at the start of the time step, kept by
  checkpoints and written to `postProcessing/<name>/values.csv`; and face data on the patches it faces,
  `(q_rad=PatchFieldSpec(patches),)`, a vector per patch, which boundary conditions read with `on_patch(:q_rad)`.
- `residuals(component)`, by default the relative change of each of its values in the last pass, with their tolerances `tolerance(component, name)` (`1e-6`): logged in `sim.log.<name>`, and
  tested by the coupling loop and by `Converged()`.
- `start!`, `begin_step!`, `max_dt`, `checkpoint_state` and `restore_state!`, as a model has them.

It runs on the host with the same inputs on every rank, and must give the same result on each: one that reads a file or
calls another code does it on one rank, `broadcast(component.region, x)`. `component.region.clock` is the clock.
`XCALibre.Testing.test_component` checks one.
"""
abstract type AbstractComponent <: AbstractModel end

"""
    ports(component)

The ports of an [`AbstractComponent`](@ref): names, or the patches it faces as `:region => :patch`.
"""
function ports end

"""
    tolerance(component::Bound, name)

The tolerance of the residual `name` that `residuals(component)` gives: `Converged()` tests against it. Default `1e-6`.
"""
tolerance(component::Bound{<:AbstractComponent}, name) = 1e-6

contract(::Type{<:AbstractComponent}) = (required=(ports, update!), optional=(fields, start!, begin_step!, residuals,
    tolerance, max_dt, checkpoint_state, restore_state!, units))
