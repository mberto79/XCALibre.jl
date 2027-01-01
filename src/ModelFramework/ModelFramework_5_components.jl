export AbstractComponent

# NEW SECTION: models without a mesh

"""
    AbstractComponent <: AbstractModel

A model without a mesh that the regions of a simulation are coupled to (an engine cycle, a pump, a lumped battery),
given as `Simulation(...; components=(core=EngineCore(...),))`. It is a parameter struct with the contract of a model
([`AbstractModel`](@ref)) and implements:

- `ports(component)`: the names of its ports, `(:inlet, :outlet)`, each joined to a patch by an `Interface`; or patches it
  faces itself, `(:gas => :liner, :disc => :rim)`. Required.
- `update!(component)`: required. Called at the start of every coupling pass, before the regions. `component.inlet` is a
  port: reading it gives what its patch has (`component.inlet.T0`, `component.inlet.mdot`), and
  `set!(component.outlet; p0, T0)` gives what the patch shall have; the law of the interface has the names. Fluxes are
  positive from the first side of the interface to the second.
- `fields(component)`: its named values, `(T_out=ScalarSpec(),)`, written with `set!(component.T_out, x)`, kept by
  checkpoints and written to `postProcessing/<name>/values.csv`; and face data on the patches it faces,
  `(q_rad=PatchFieldSpec(patches),)`, a vector per patch, which boundary conditions read with `on_patch(:q_rad)`.
- `residuals(component)`, with their tolerances `convergence(component, name)` (`1e-6`): logged in `sim.log.<name>`, and
  tested by the coupling loop and by `Converged()`.
- `setup`, `start!`, `begin_step!`, `max_dt`, `checkpoint_state` and `restore_state!`, as a model has them.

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
    convergence(component::Bound, name)

The tolerance of the residual `name` that `residuals(component)` gives: `Converged()` tests against it. Default `1e-6`.
"""
convergence(part, name) = 0.0 # a residual of a model of a region is logged only
convergence(component::Bound{<:AbstractComponent}, name) = 1e-6

contract(::Type{<:AbstractComponent}) = (required=(ports, update!), optional=(fields, setup, start!, begin_step!, residuals,
    convergence, max_dt, checkpoint_state, restore_state!, units))
