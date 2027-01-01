* changed: every boundary condition is a struct `{P,V}(patch, value)`; read its patch with `patch_index(bc)` and `patch_faces(bc)`. `bc.ID` and `bc.IDs_range` work until 0.8.0.
* changed: boundary values take the element type of their field when the run binds; `Wall(:wall)` on `U` is no-slip, and a value of the wrong kind is a named error.
* added: `@maths boundary_law((; U, value)::MyBC) = Value(...)` defines a boundary condition by one response (`Value`, `Gradient`, `Mixed`, `DiffusiveFlux`, `Tangential`, `LaggedValue`); matrix rows, face values and fluxes follow.
* added: `specialise(bc, E)` and `kernel_view(bc)` for conditions whose value needs converting or holds data kernels do not read.
* added: The signature of a condition names what it reads; `fields` and `prepare!` give it patch arrays renewed every outer pass; `cell_source`, `cell_constraint`, `cell_value` act on its wall cells.
* changed: wall functions are boundary conditions with cell hooks; turbulence models no longer call them, and `Equation` has no `constraint` keyword.
* added: `InletOutlet(patch, value)`: zero gradient on outflow, `value` on inflow.
* changed: a boundary condition without `boundary_law` or a `patch` field is an error when bound; `contract(AbstractBoundary)` lists the optional functions.
* added: `test_bc(bc)` in `XCALibre.Testing` checks a new boundary condition; `docs/templates/bc_template.jl` is a worked example.
* added: `foam_patch_type(bc)` sets the OpenFOAM patch type written for a field; `couples_cells(bc)` marks conditions that couple cells.
* changed: `Source(Pk)` in an equation whose boundary conditions add production is an error at bind; write `Production(Pk)`.
