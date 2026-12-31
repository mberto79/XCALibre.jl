# Derivatives of a simulation: sensitivity, uncertainty and design

# Introduction
---
A run gives one result. Its derivatives with respect to the inputs say how much each input matters, how uncertain the result is, and which inputs give a wanted result. `XCALibre.jl` gives them exactly, to the tolerance of the solvers, with `using ForwardDiff`: the case stays as it is, written as a function of its parameters. This page has two cases:

- a laminar flow over a backward-facing step with two parameters (`examples/2D_BFS_sensitivity.jl`), for any flow, steady or transient, with few parameters;
- the heaters under a plate, ten parameters (`examples/2D_heater_design_adjoint.jl`), with the discrete adjoint, whose cost does not depend on their number.

# A flow with two parameters
---

The function `flow` builds the simulation for an inlet speed and a viscosity. Only `value_type` is new: the fields, coefficients and boundary values take the number type of the parameters, so that they can carry derivatives.

```julia
using XCALibre, ForwardDiff

function flow(p)
    speed, nu = p
    model = Physics(flow=Incompressible(), material=Newtonian(; nu); domain)
    ... # boundaries, solvers and schemes as in any case, with `speed` at the inlet
    Simulation(model, config; time=Steady(iterations=3000), output=nothing, value_type=eltype(p))
end

quietly(f) = redirect_stdout(f, devnull) # without the log of each run
pressure_drop(p) = surface_average(quietly(() -> run!(flow(p))), :p, :inlet)
```

`ForwardDiff.gradient` runs it once, for both derivatives:

```julia
p = [1.5, 1e-3] # inlet speed (m/s), kinematic viscosity (m²/s)
drop = pressure_drop(p)
gradient = ForwardDiff.gradient(pressure_drop, p)
```

The drop is 0.520 m²/s². One per cent more speed raises it by 0.76 %, one per cent more viscosity by 1.24 %. (The step recovers part of the dynamic pressure, so the drop grows less than linearly with the speed.)

**Uncertainty.** With standard deviations of 2 % for the speed and 5 % for the viscosity, the drop has, to first order, one of

```julia
σ = [0.02, 0.05] .* p
norm(gradient .* σ) # 0.033 m²/s²
```

**Design.** Which speed gives a drop 20 % higher? Newton's method takes the drop and its derivative from one run:

```julia
run = pressure_drop([ForwardDiff.Dual(speed, 1.0), ForwardDiff.Dual(nu, 0.0)])
speed -= (ForwardDiff.value(run) - target)/ForwardDiff.partials(run, 1)
```

| Run | Speed (m/s) | Distance from the target (m²/s²) |
|---|---|---|
| 1 | 1.5000 | -1.0e-1 |
| 2 | 1.8950 | -7.5e-3 |
| 3 | 1.9280 | -5.3e-5 |
| 4 | 1.9282 | -2.3e-9 |

**Second derivatives.** `ForwardDiff.hessian(pressure_drop, p)` gives how the sensitivities themselves change, for Newton's method on an optimum or a second-order estimate of the drop near `p`.

The time of a run grows with the number of parameters, by about one more linear solve per parameter in each solve. For tens of parameters use the adjoint, if the case allows it.

# Ten heaters, with the adjoint
---

A plate 10 cm wide has its sides at 300 K and ten heaters along its base. Which heat fluxes bring the area above the middle ones to 350 K? The heat fluxes are the values of a boundary condition:

```julia
function plate(q) # kW/m²
    ...
    NeumannFunction(:bottom_wall, (x, t, i) -> 1000*q[heater(x)]/kappa)
    ...
    Simulation(model, config; time=Steady(iterations=5), output=nothing, value_type=eltype(q))
end
```

[`adjoint_gradient`](@ref) differentiates a sum over the cells of a function of the solution, the cell and the parameters. Here it is the mean square distance from 350 K in the area of interest, plus a small price on the fluxes:

```julia
objective(T, cell, q) = inside(cell.centre)*(T - 350)^2*cell.volume/V_inside + PRICE*sum(abs2, q)*cell.volume/V

gradient(q) = adjoint_gradient(plate, objective, q)
```

One run and one solve with the transposed matrix give all ten derivatives. With them, six steps of conjugate gradients, written out in the script, bring the root of the objective from 32.0 to 7.6 K, with the fluxes (kW/m²)

```
35.3, 39.0, 46.1, 17.5, 18.7, 14.1, 18.8, 45.9, 39.0, 35.3
```

This form of the adjoint is for one steady equation (heat conduction, a transported scalar).

# Twenty pieces of a heated wall, with the adjoint of a flow
---

Which part of the lower wall of a water duct, 3 m long and 10 cm high, is best heated? The flow is turbulent and buoyant, with wall functions, and the temperatures of twenty pieces of the wall are the parameters. The results are sums over the faces of a patch (or over the cells, `CellSum`) of a function of the fields there, by their names:

```julia
outlet_heat = PatchSum(:right, (w, face, T_wall) -> 1000.0*4180.0*w.phif*(w.T - 293.0))
inlet_pressure = PatchSum(:left, (w, face, T_wall) -> 1000.0*w.p*face.area/0.1)

dJ = adjoint_gradient(duct, outlet_heat, fill(323.0, 20))
```

One run and one adjoint give the twenty derivatives, in about the time of the run on this mesh of 960 cells; dual numbers through the run give the same to twelve digits. It works for the steady algorithms (`SIMPLE`, `SIMPLEC`, `CSIMPLE`, `CSIMPLEC`) with any turbulence and energy model, on one process. Its linear system holds all unknowns, and the memory for its LU factorisation limits the mesh: 2 GiB for 10⁴ cells in 2D. The script is `examples/2D_duct_wall_heating_adjoint.jl`.

# What to look out for
---

- The derivatives are those of the discrete solution, so the solvers must converge: a steady run stops when its derivatives have converged too, and a transient run needs a tight `rtol`.
- Give the parameters similar sizes (kW/m² rather than W/m²), as for any optimisation.
- `output=nothing`, and no monitors: a run that carries derivatives writes no files.
- With explicit terms (a non-orthogonal mesh with `Corrected()`, `LinearUpwind`, a limiter) `adjoint_gradient` needs `using Enzyme` too.
- A model of your own can be differentiated as well: see *Derivatives* in the contributor guide and `examples/2D_transport_sensitivity.jl`, which compares both ways with finite differences.
