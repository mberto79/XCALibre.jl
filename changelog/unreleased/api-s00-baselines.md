* added: `check_mesh(mesh)` prints and returns the size, patches and quality figures of a mesh, with hints for bad volumes, high non-orthogonality and likely unit errors; also on distributed meshes.
* changed: Installing XCALibre caches the methods of small SIMPLE, PISO and k-omega runs, so the first iteration comes about 2.5 times sooner; precompilation takes about 13 s longer.
* removed: The one-element `get_float` and `get_int` arrays of `Mesh2` and `Mesh3`; the float and integer types come from the mesh arrays. Partition files keep their format.
