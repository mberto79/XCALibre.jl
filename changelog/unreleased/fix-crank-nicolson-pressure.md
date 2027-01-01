* fixed: `CrankNicolson` runs of `piso!` and `cpiso!` with `ncorrectors` above zero could diverge on non-orthogonal meshes: the old pressure in the face flux lacked the non-orthogonal part.
* changed: `CrankNicolson` without arguments is `CrankNicolson(0.9)`, formally first order, as pressure and forces alternated from step to step; `CrankNicolson(1)` gives the previous second-order rule.
