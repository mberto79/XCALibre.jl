* added: `FeatureBuffer(region, names; location)` and `pack!`: the features of a learned model as a matrix on the device, one column per owned cell or patch face, gathered in one pass.
* added: Features are fields by name (a row per component), `:wall_distance`, `:cell_volume` and `invariants(:gradU)`; an unknown name is an error listing the known ones.
* added: `FeatureBuffer(patch, names)` in a boundary condition's `setup`: the values of the patch cells, resolved at bind and packed in `prepare!`.
* added: `owned(region, φ)`, the owned cells of a field, and `gather(v, mesh)`, its owned values on rank 0 in the serial cell order.
* added: `Sample(features; targets, every)` writes training data with the feature list of a model; monitors may write a `table` per due step.
* added: `docs/templates/learned_model_template.jl`, a learned eddy viscosity that passes `test_model` on 1 and 2 ranks.
* changed: The neural-network inlet example is a boundary condition with `setup`, `prepare!` and `boundary_law`.
* breaking: `owned_cells(v, mesh)` is `owned(mesh, v)`.
