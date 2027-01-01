* added: `Physics(sources = (φ = (...),))` reaches the equation of any solved field: functions `(x, t) -> Su`, pointwise `AbstractSource`s (`source` returns `(Su, Sp)`, `Sp ≤ 0`) and field sources.
* added: Source keys `continuity` (mass source of the pressure equation) and `alpha` (volume fraction, taken by MULES as `Su + Sp α`).
* added: `dependencies` of sources and models may name gradients, `grad(:T)`, sharing the one an algorithm binds.
* added: `test_source` in `XCALibre.Testing` and `docs/templates/source_template.jl`.
* added: Cell groups: `add_cellgroup!(mesh, :name, shape)` with `Box`, `Sphere`, `Cylinder`, `Cone`, `Rectangle`, `Circle`, `∪`, `∩`, `setdiff` or a predicate; `cellgroups`, `cellgroup`.
* added: OpenFOAM `cellZones` and UNV volume groups are read as cell groups; groups are written as `cellZones` and as the binary VTK cell array `cellgroup`.
* added: A source with a `group` field acts in that cell group only.
* added: Distributed meshes carry cell groups to every rank, ghost cells included (partitioning, repartition, decomposed OpenFOAM cases).
* added: `RotatingZone(:group; omega, axis, origin)` works in `SIMPLE`, `PISO`, `CSIMPLE` and `CPISO` (distributed in `SIMPLE` and `PISO`), with the rothalpy work term with `SensibleEnthalpy`.
* added: `CylindricalVelocity(:U; axis, origin)` monitor writes the velocity in radial, tangential and axial components.
* added: `sim[name]` reads the fields of monitors (`sim[:U_mean]`, `sim[:Up]`).
* breaking: `RotatingZone` takes a cell group instead of `radius_inner`/`radius_outer`; walls in the zone must move with it or be surfaces of revolution.
* breaking: Partition files are format 3 (with cell groups); files written by earlier versions must be regenerated with `partition_mesh`.
* removed: `SIMPLE_MRF` (an error naming `SIMPLE()`), `get_mesh_name` and `output_directory`.
* changed: The face fluxes of a rotating zone are relative to the frame from start-up, so MRF results differ from 0.8.2 in the first iterations.
* fixed: The MULES predictor subtracts `α⁰ ∇·ϕ`, so a uniform `α` stays uniform where `∇·ϕ ≠ 0` (solver tolerance, a `continuity` source); VOF results change at round-off.
