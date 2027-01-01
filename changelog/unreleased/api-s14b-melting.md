* added: Face groups: named faces inside a UNV mesh, or `add_facegroup!(mesh, :plate, shape)`, are labels that change no result; `facegroups` lists them.
* added: `add_baffle(mesh, :plate)` makes a face group a wall of zero thickness, with one condition for both sides.
* added: OpenFOAM `faceZones` are read as face groups, serial or decomposed, and written with the mesh by `Output(format=OpenFOAM())`.
* fixed: UNV meshes with a named face inside the mesh, an outer face in no group or a face in two groups left cells open without a message.
* changed: UNV readers refuse outer faces in no group and faces in two groups.
* changed: Partition files (`rank_<r>.xdm`) carry the face groups: regenerate them with `partition_mesh`.
* added: Two-phase flows (`VOF`, `DriftFlux`) take `energy = SensibleEnthalpy(Tref=...)`: the temperature of the mixture, with `cp` and `kappa` given per phase as numbers or laws of `T`.
* added: `Newtonian(...; melting=Melting(T_solidus, T_liquidus, L))`: a phase that melts and freezes, with its liquid fraction `f_l`.
* added: `ConjugateHeat()` couples a two-phase region.
* fixed: With `outer_loops` of 3 or more the volume fraction of `VOFPISO` could leave [0, 1] at large density ratios.
* fixed: The conductivity between two cells of unequal size weights them by their distances to the face.
* fixed: Solver tolerances given in Float64 are accepted on a Float32 mesh.
* added: `MushyZoneDarcy(C=...)`, a source of `U` that holds the solid of a melting phase still.
* added: `Evaporation(phase; T_boiling, L, molar_mass)`: mass, latent heat and recoil pressure of a liquid that evaporates in a `VOF` flow.
* added: `sources = (interface_pressure = ...,)`: a pressure on the surface of the first phase of a `VOF` flow.
* added: `sources(model, physics)`: a model feeds the equations of other components; `ProportionalTo(field, c)` is the source `c φ`.
* added: `interface_facets!`, `gather!` and `sum_by_cell!` for models that work on the surface of a two-phase flow; `examples/2D_laser_melting.jl` traces a laser with them.
* fixed: Named values of a model (`ScalarSpec`) are read by name, as `sim[:name]` and in `dependencies`.
