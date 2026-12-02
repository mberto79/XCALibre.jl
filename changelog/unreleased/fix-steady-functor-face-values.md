* fixed: `DirichletFunction` with an `XCALibreUserFunctor` whose `steady` field is `true` now writes its boundary face values, so the boundary mass flux matches the prescribed velocity.
* fixed: `NeumannFunction` now writes the owner-cell value to its boundary faces.
* changed: An `XCALibreUserFunctor` no longer needs a `steady` field; the field is ignored if present.
