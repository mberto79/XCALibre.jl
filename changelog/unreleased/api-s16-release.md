* fixed: on MPI a simulation can be continued after another case was made: each keeps its own PETSc solvers, freed once every rank has dropped it. It crashed.
* fixed: `CrankNicolson()` and `GeneralizedAlpha(ρ∞)` diverged on non-orthogonal meshes, even at small Courant numbers. Their explicit terms now start from the values of the last solves.
* changed: the examples `2D_cylinder_U.jl`, `2D_cylinder_U_AMG.jl` and `2D_cylinder_U_mpi.jl` use `BDF2()`; the guide states the Courant number above which a second-order scheme needs two outer passes.
* fixed: the transonic cylinder examples are transient, as their steady form diverges; `2D_compression_corner.jl` gives the temperature limits to the energy model.
* fixed: 0.7 forms left in `2D_flatplate_laminar.jl`, `2D_pitzDailyLES.jl`, `3D_box_UNV_mesh.jl` and `benchmark/divergence_assembly.jl`; `T3A_SST.jl` uses the T3A mesh of the repository.
* added: examples of derivatives, `2D_BFS_sensitivity.jl` (sensitivity, uncertainty and design of a flow) and `2D_heater_design_adjoint.jl` (ten parameters with the adjoint), with a page in the documentation.
* added: 3D examples in the present API: `3D_BFS.jl`, `3D_BFS_mpi.jl`, `3D_BFS_periodic_LES.jl` and `3D_squarebend_compressible.jl`.
* added: the guide says how to bound the memory of the host in long GPU runs (`--heap-size-hint`).
* changed: the documentation runs the code of its example pages when it is built, and no longer shows the lines meant to be hidden.
* changed: `test/gate/gate.jl` runs every file on every backend in its own process, as many as fit in memory, in under 30 minutes; CI runs it in three parallel jobs (`XCAL_GATE_PART`).
* added: `flux_memory` of `PISO`, `CPISO`, `VOFPISO` and `Coupled`: `FullFluxMemory()`, `LimitedFluxMemory()` (the form of 0.7) or `NoFluxMemory()`.
* changed: LES models take `NoFluxMemory()` by default. The large scales of decaying turbulence are 4 to 6% below experiment, instead of 21 to 30%.
