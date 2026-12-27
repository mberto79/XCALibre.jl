# Conjugate heat transfer: air over a heated plate

# Introduction
---
Air at 300 K flows between a symmetry plane and a steel plate held at 350 K at its base. The temperature of the plate's surface is not known beforehand: it is the one at which the heat the plate conducts equals the heat the air takes. The case has two regions, each with its own mesh, physics and numerics, joined by an [`Interface`](@ref) with the law [`ConjugateHeat`](@ref).

The script is `examples/2D_channel_conjugate_heat.jl`. It builds both meshes with the built-in 2D block mesher.

# The regions
---

A region is a `(Physics, Configuration)` pair, written as for a case of its own. The one difference is on the patches of the interface: the temperature `T` takes no condition there. Velocity and pressure are not coupled, so the wall keeps theirs.

```julia
air_numerics = Configuration(
    ...
    boundaries = ( # none for `T` on :bottom, which is an interface
        U = [Dirichlet(:left, velocity), Extrapolated(:right), Wall(:bottom, [0.0, 0.0, 0.0]), Symmetry(:top)],
        p = [Extrapolated(:left), Dirichlet(:right, 1e5), Wall(:bottom), Symmetry(:top)],
        T = [Dirichlet(:left, 300.0), Extrapolated(:right), Symmetry(:top)]
    )
)
plate_numerics = Configuration(
    ...
    boundaries = (T=[Zerogradient(:left), Zerogradient(:right), Dirichlet(:bottom, 350.0)],)
)
```

# The simulation
---

```julia
sim = Simulation(
    regions = (air = (air, air_numerics), plate = (plate, plate_numerics)),
    interfaces = (surface = Interface(:air => :bottom, :plate => :top; law=ConjugateHeat()),),
    time = Steady(iterations=2000),
    output = Output(every=Iterations(1000)),
    monitors = [InterfaceBalance(:surface), :plate => FieldMinMax(:T)]
)
run!(sim)
```

The temperatures of the two regions are solved together in each iteration (`coupling=Monolithic()`, the default). The run stops when the equations of both regions have converged and the two heat flows agree within the `rtol` of the interface. `results/results.pvd` opens both regions in ParaView, and `postProcessing/surface/balance.csv` holds the heat flow into each region and their imbalance at every iteration. After the run, `sim[:plate => :T]` is the temperature of the plate and `sim.log.surface.imbalance` the history of the imbalance.
