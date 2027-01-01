# Pre-processing
*First steps required to set up a simulation*

## Mesh generation and requirements
---

As with all CFD solvers, defining a suitable mesh is one of the most important steps. XCALibre.jl does not provides mesh generation utilities (yet). Thus, the user will have to generate the grids using external mesh generation tools. However, XCALibre.jl does provide a number of mesh conversion tools to allow user to import their grids. 

XCALibre.jl is an unstructured Finite Volume Method (FVM) library, therefore, we are able to support grids of arbitrary polyhedral cells. In XCALibre.jl a cell-centred FVM approach has been implemented, which is popular since it allows the representation of complex geometries and it is used by most commercial and many open source CFD solvers.

!!! units

    XCALIbre.jl does not enforce units strictly. Units are implicitly provided by the mesh. You can use the `scale` keyword when importing a mesh to control the units used e.g. if the mesh file was created in millimetres, set `scale=0.001` to work in metres. Thus, it is important to ensure that consistent units are used through all configuration entries. It is highly recommended that SI units are used. 

### Mesh conversion

XCALibre.jl at present supports `.unv` mesh formats (which can be generated using [SALOME](https://www.salome-platform.org/)) for simulations in 2D and 3D domains. XCALibre.jl also supports the [OpenFOAM](https://openfoam.org/) mesh format for simulations in 3D only (for now). 

!!! note

    Currently, XCALibre.jl only supports loading mesh files stored in ASCII format. Please ensure that when saving grid files they are not saved in binary format. Most mesh generation programmes offer the option to export in ASCII (text-based) formats.

The following functions are provided for importing mesh files:

```@docs; canonical=false
UNV2D_mesh
UNV3D_mesh
FOAM3D_mesh
```

These conversion functions will read mesh information and generate a mesh object (`Mesh2` or `Mesh3` depending on whether the mesh is 2D or 3D, respectively) with the following properties:

```@docs; canonical=false
Mesh3
```

### Mesh reordering

Every kernel that loops over cells reads the values of each cell's neighbours, so its speed depends on how close those neighbours sit in memory. Some mesh generators number cells in an order that scatters neighbours across the whole mesh (unstructured tetrahedral meshes in particular), which leaves CPU caches and GPU memory transactions mostly unused. `reorder_mesh!` renumbers the cells, faces and nodes of a loaded mesh so that neighbours sit close together; the geometry and boundary patches are unchanged, and a mesh that is already well ordered is left as it is. Meshes are read in the numbering of their files; reordering is applied only when requested:

```julia
mesh = reorder_mesh!(UNV3D_mesh(mesh_file, scale=0.001))
```

```@docs
reorder_mesh!
```

### Mesh check

`check_mesh` prints the size, bounding box, patches and quality of a loaded mesh (cell volumes, non-orthogonality, skewness and aspect ratio) and returns the figures as a `NamedTuple`. Call it after loading a mesh: a zero or negative cell volume is an error, and very non-orthogonal faces or a bounding box that suggests the wrong units give a warning with a hint.

```julia
mesh = UNV2D_mesh(mesh_file, scale=0.001)
check_mesh(mesh)
```

```@docs
check_mesh
```



### Mesh limitations and requirements

In this section we summarise the key limitations of the mesh loaders presented above, and we also highlight specific requirements. 

#### UNV mesh files
* Only ASCII files are supported
* For 2D simulations the mesh must be contained in the X-Y plane only
* In 3D only hex, tet and prism elements are supported

#### OpenFOAM mesh files
* ASCII and binary files are read, uncompressed
* `cellZones` are read as cell groups and `faceZones` as face groups, also from a decomposed case; `pointZones` are ignored
* Boundary groups (`inGroups`) are read and ignored, so they do not need to be deleted manually
* Boundary information is not preserved (walls, symmetry, etc)
* 2D setups are not currently supported (but will be)

## Cell groups
---

A cell group names a set of cells, so that a source or a rotating zone can act on it (`group=:name`). A cell belongs
to one group at most. Groups are added to the mesh before it is adapted to a backend or distributed, from a shape (a
cell is in when its centre is), a function `x -> Bool` or a list of cell indices:

```julia
mesh = UNV3D_mesh(mesh_file)
add_cellgroup!(mesh, :fan, Cylinder([0, 0, -0.1], [0, 0, 0.1], 0.3; inner=0.05)) # an annulus about z
add_cellgroup!(mesh, :heater, Box([1, 0, 0], [1.2, 0.2, 0.2]) ∪ Sphere([2, 0, 0], 0.1))
cellgroups(mesh)        # [:fan => (cells = 4210, volume = 0.054), :heater => (...)]
cellgroup(mesh, :fan)   # the cells of :fan
mesh_dev = adapt(backend, mesh)
```

The shapes are `Box`, `Sphere`, `Cylinder` and `Cone` (a frustum) in 3D, `Rectangle` and `Circle` (an annulus with
`inner`) in 2D, combined with `∪`, `∩` and `setdiff`. `Box` and `Sphere` with `inside=` are also initial values
(`initial=(T = Box(lo, hi; inside=350.0, outside=300.0),)`). OpenFOAM `cellZones` and UNV volume groups are read as
cell groups. Groups are written with the results: as `cellZones` by `Output(format=OpenFOAM())` (a `constant/polyMesh` that is the
simulation mesh already stays as it is), and as the cell array
`cellgroup` (the group's position in `cellgroups(mesh)`, 0 for none) in binary VTK files (the default). A distributed mesh carries its
groups to every rank, ghost cells included.

```@docs; canonical=false
add_cellgroup!
cellgroups
cellgroup
XCALibre.Mesh.Box
XCALibre.Mesh.Rectangle
XCALibre.Mesh.Sphere
XCALibre.Mesh.Circle
XCALibre.Mesh.Cylinder
XCALibre.Mesh.Cone
```

## Face groups and baffles
---

A face group names faces inside the mesh, as a cell group names cells. The name is a label: the faces stay ordinary
interior faces, the flow crosses them and the results are those of the mesh without the name. A face belongs to one
group at most.

* In a UNV file, a group of faces (3D) or edges (2D) on the outside of the mesh is a patch, which takes a boundary
  condition for each field; one inside the mesh is a face group. Every outer face must be in a group.
* In an OpenFOAM mesh, the interior faces of each of the `faceZones` are a face group. Its outer faces are in a patch
  already, so a zone with outer faces only (as `createBaffles` leaves) makes no group. The `flipMap` is not kept: a face
  group has no direction.
* `add_facegroup!` names faces of any mesh by a shape (a face is in when its centre is; use a thin `Box`), a function
  or a list of face indices.

`add_baffle` turns a face group into a wall of zero thickness: each face becomes two boundary faces, one per side, in
the patch of the group's name, and one condition holds on both sides.

```julia
mesh = UNV3D_mesh("tank.unv")
add_facegroup!(mesh, :plate, Box([0.499, 0, 0], [0.501, 0.5, 1])) # not needed when the file names the faces
facegroups(mesh)                 # [:plate => (faces = 128, area = 0.5)]
mesh = add_baffle(mesh, :plate)  # a new mesh, with the patch :plate
mesh_dev = adapt(backend, mesh)
```

Then give `:plate` a condition for each field, such as `Wall(:plate, [0, 0, 0])` on `U`. Groups and baffles are made
before the mesh is adapted to a backend or distributed. A group of the file with outer and interior faces is an error
when the case is set up: `add_baffle` makes one patch of them all, or take the interior faces out of the group.

A name never splits a mesh into regions. For a case with several regions, such as conjugate heat transfer, export one
mesh per region: in Salome, build the mesh on the partitioned geometry so that the faces between the solids match, put
the volumes of each region in a group, make a mesh of each group with *Copy Mesh*, name the shared faces in both, and
export each to its own UNV file.

```@docs; canonical=false
add_facegroup!
facegroups
facegroup
add_baffle
```

## Backend selection
---

In XCALibre.jl the mesh object is very important, as it will not only provide geometry information about the simulation/s, but it is also used to automatically dispatch methods to run on the appropriate backend. Therefore, users must first select the backend they wish to use for the simulations, and then "adapt" the mesh to use the correct backend. 

`XCALIbre.jl` aims to work with all the backends supported by [KernelAbstractions.jl](https://juliagpu.github.io/KernelAbstractions.jl/stable/). However, since internally `XCALibre.jl` uses sparse arrays to reduce its memory footprint, some GPU backends are not currently supported since this functionality is not yet available. Thus, currently only a subset of backends are supported:

* CPU (multithreaded and tested)
* NVidia GPUs (tested)
* AMD GPUs (not tested - feedback welcome)

Selecting a given backend is straight-forward. The examples below show how to assign a backend (CPU or GPU) to the symbol `backend` and converting the mesh object to run a simulation on the corresponding backend. The converted mesh is assigned to the symbol `mesh_dev` for clarity.

### CPU backend

Selecting the CPU backend is straight-forward. See the example below. Notice that `CPU()` is a backend type provided by [KernelAbstractions.jl](https://juliagpu.github.io/KernelAbstractions.jl/stable/) which we re-export for convenience. The CPU backend runs on the threads Julia was started with (`julia -t 8`).

CPU Example 
```julia
mesh = # call function to load mesh e.g. UNV2_mesh, UNV3_mesh or FOAM3D_mesh
backend = CPU()
mesh_dev = mesh # dummy reference to emphasise the mesh in on our chosen dev (or backend)
```

#### Multi-socket CPUs: NUMA placement

On nodes with several NUMA domains (e.g. two-socket servers), memory is fastest when each thread works on data held in its own domain. Linux places a page in the domain of the thread that first writes it, but the mesh and the sparse matrices are built on a single thread, so without further steps all threads read them from one domain. Following the [KernelAbstractions.jl advice](https://juliagpu.github.io/KernelAbstractions.jl/stable/examples/numa_aware/), pin the threads and give the simulation a static backend, `Simulation(model, config; runtime, backend=CPU(static=true))`: its fields, equations and matrices are then allocated so that each thread first writes the chunk it later works on. Pass the mesh through [`first_touch`](@ref) before building the model to place it the same way:

```julia
using ThreadPinning
pinthreads(:cores)                              # threads must stay on their cores
mesh = # call function to load mesh e.g. UNV3_mesh or FOAM3D_mesh
mesh = first_touch(mesh)                        # place the mesh itself
# ... build the model and configuration on `mesh`, then
sim = Simulation(model, config; runtime, backend=CPU(static=true)) # chunk c of every loop runs on thread c
```

Results are unchanged; only where the memory lives changes. On a two-socket node with 16 NUMA domains this cut a 10M-cell steady RANS run on 96 threads by 31%; on a single-socket machine it makes no difference. Do not combine it with `numactl --interleave`, which overrides first-touch placement.

### GPU backends 

To execute the code on GPUS, the process is also quite simple, but does require a few additional steps.
* Install the corresponding Julia library that supports your hardware. For NVidia GPUs, the [CUDA.jl](https://github.com/JuliaGPU/CUDA.jl) package is required. For AMD GPUs, the [AMDGPU.jl](https://github.com/JuliaGPU/AMDGPU.jl) package is needed.
* Move the mesh object to the backend device using the `adapt` method, which for convenience we re-export from [Adapt.jl](https://github.com/JuliaGPU/Adapt.jl)

Example for Nvidia GPU
```julia
mesh = # call function to load mesh e.g. UNV2_mesh, UNV3_mesh or FOAM3D_mesh
backend = CUDABackend()
mesh_dev = adapt(backend, mesh) # make mesh object backend compatible and move to GPU
```

Example for AMD GPU
```julia
mesh = # call function to load mesh e.g. UNV2_mesh, UNV3_mesh or FOAM3D_mesh
backend = ROCBackend()
mesh_dev = adapt(backend, mesh) # make mesh object backend compatible and move to GPU
```

Long runs on a GPU with many linear-solver iterations leave small objects in the memory of the host, which Julia clears late: it can grow by several GB. On a machine with little memory, or with several ranks, give Julia a limit, e.g. `julia --heap-size-hint=1500M case.jl`.

## Workgroup size
---

The backend of a case is that of its mesh. The number of work items that cooperate in a kernel is chosen
automatically; `Simulation(model, config; runtime, workgroup=32)` sets it, e.g. to the warp size of a GPU.