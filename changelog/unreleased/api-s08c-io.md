* changed: `FOAMWriter` and `PFOAMWriter` are removed; `Output(format=OpenFOAM())` writes through one `FoamWriter`.
* changed: `Output(format=OpenFOAM())` in serial writes OpenFOAM binary, the same writer as decomposed output and checkpoints: 2D meshes one cell thick with a `frontAndBack` empty patch, tensors and symmetric tensors, `phi` and `uniform/time`.
* fixed: OpenFOAM vector and tensor lists are counted in elements, not components; OpenFOAM utilities read them.
* changed: An OpenFOAM case whose `constant/polyMesh` is the simulation's mesh keeps it (patch types, zones); another mesh there is replaced with a warning.
* added: `FromFile(dir)` initial values from an OpenFOAM time directory (this writer's or OpenFOAM's, binary or ASCII), for every field or per field, serial or decomposed.
* added: `restart=<iteration or time>` from serial OpenFOAM output, as on a distributed mesh; also of `HeatConduction` runs.
* added: `AtPatch(patch)`, the location of values on one boundary patch; `YPlus` writes its wall field `yplus` with the results (OpenFOAM patch values, VTK `.vtp`).
* added: `row_units(monitor, region)`, the dimensions of a monitor's columns.
* changed: Series headers carry units (`time [s],Fpx [N]`, `Cd [-]`; a steady run's `time` has none); a script reading columns by name drops the ` [unit]`.
* added: `describe(sim)` and `case.json` list the units of fields and monitor columns.
* added: `forces(sim, patch; units=true)` returns quantities (`using Unitful`).
* changed: `SI.Dimension` prints named units (N, Pa, W) or a fraction of base units (`m^2/s`, `kg/(m*s)`).
