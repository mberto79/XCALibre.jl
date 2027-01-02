* added: models without a mesh as `components` of a `Simulation`, joined to patches of its regions by ports with `Interface(...; map=Averaged(; weight), relax)`.
* added: `FlowPort()`, the flow through a patch taken from and given to a component by pressure or mass flow, with total temperature, turbulence and swirl.
* added: `SurfaceRadiation`, grey-diffuse radiation between surfaces of one or several regions, and `ConjugateHeat(extra_flux=...)`, which adds it at an interface.
* added: `ExternalWall`, a wall that loses heat by convection and radiation to surroundings outside the case.
* added: `XCALibre.Testing.test_component` and a component template; `view_factors` between flat faces.
* fixed: a `PatchFieldSpec` could not be allocated.
