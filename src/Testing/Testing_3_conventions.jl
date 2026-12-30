
"""
    CONVENTION_RULES

The coding rules [`check_conventions`](@ref) checks, as `rule = message`.
"""
const CONVENTION_RULES = (
    abstractfloat_bound = "type bound `<:AbstractFloat`: use `<:Real` so dual numbers and other value types fit",
    generated = "`@generated` function: write a plain method (or recursion over a tuple) instead",
    hardware_argument = "`config`, `backend` or `workgroup` argument: take fields and let `launch!` pick the backend",
    mesh_read = "`x.mesh` or `(; mesh) = x` read: reach the mesh through a bound object or the region",
    hardware_unpack = "`(; backend, workgroup)` unpack: use `launch!`, `foreach_cell` or `foreach_face`",
    untyped_lookup = "untyped container (`Dict()`, `Any` element type): give the key and value types",
    nested_index = "`@index` inside an expression or assigned into an array: bind it alone (`i = @index(Global)`); KernelAbstractions below 0.9.45 rejects the rest",
    periodic = "periodic name in solver or model code (src/Solvers, src/ModelPhysics): reach face pairs through the connection loop (Calculate_7_connections.jl)",
    solver_kernel = "`@kernel` or `launch!` in solver or model code: write the maths, formulas and equations in a function marked `@maths`; add the missing generic operation to the framework",
    loop_formula = "a loop (`@cells`, `@faces`, `foreach_cell`, `foreach_face`, `face_term!`) or a function over fields (`Formula(f, ...)`) in solver, model or monitor code: write the formula in a function marked `@maths`, a long or branching one with a function of numbers used with a dot; where one pass gives several results or iterates in a cell, say so in a comment above the loop, `# loop: ...`",
    mesh_traversal = "mesh connectivity (`ownerCells`, `cell_faces`, `cell_neighbours`, boundary cell tables) in solver or model code: use a framework operation over faces or cells",
    unbound_interpolation = "`interpolate!` given its fields, scheme or mesh in solver or model code: name the face values in a function marked `@maths`, `mean(φ)`, `upwind(φ, ϕ)` or `convected(φ, ϕ)`",
    case_name = "function named after a case (`_internal`, `_boundary`, `kernel`, `2D`, `3D`): one generic operation that dispatches on the kind",
    matrix_leak = "sparse-matrix internals (`nzval`, `rowval`, `rowptr`, `colval`) outside src/Solve, src/Discretise, src/Equations, src/ModelFramework: use or add a matrix operation there",
    io_leak = "file-system call (`open`, `mkpath`, `isfile`, `readdir`, ...) outside src/IOFormats, src/Driver and the mesh readers: use or add an IO operation there",
    geometry_leak = "geometry formula (`cross`) outside src/Mesh: use or add a geometry operation there",
    duplicate_definition = "one-line definition whose body another function already has: one home for the formula, the other composes it",
    detached_docstring = "string alone at top level: a comment between a docstring and its definition detaches it; put the comment above the docstring",
)

# rules checked only in files under one of these directories
const _SOLVER_DIRS = ("Solvers", "ModelPhysics")
const _RULE_DIRS = (periodic = _SOLVER_DIRS, solver_kernel = _SOLVER_DIRS, loop_formula = (_SOLVER_DIRS..., "Postprocess"), mesh_traversal = _SOLVER_DIRS, unbound_interpolation = (_SOLVER_DIRS..., "Postprocess", "Driver", "Preprocess"))
# rules checked only outside the home of their concern
const _RULE_HOMES = (matrix_leak = ("Solve", "Discretise", "Equations", "ModelFramework"),
    io_leak = ("IOFormats", "Driver", "FoamMesh", "UNV2", "UNV3"), geometry_leak = ("Mesh",))
const _MATRIX_INTERNALS = (:nzval, :rowval, :rowptr, :colval)
const _FILE_CALLS = (:open, :mkpath, :mkdir, :isfile, :isdir, :readdir, :readlines, :rm, :mv, :cp)
const _CONNECTIVITY = (:ownerCells, :face_ownerCells, :cell_faces, :cell_faces_range, :cell_neighbours, :cell_nsign,
    :boundary_cells, :boundary_cellsID, :boundary_cell_faces, :boundary_cell_faces_range, :cell_sides)
const _CASE_NAME = r"_internal|_boundary|kernel|2D|3D"
_in_scope(rule, file) = (!haskey(_RULE_DIRS, rule) || any(∈(splitpath(file)), _RULE_DIRS[rule])) &&
    (!haskey(_RULE_HOMES, rule) || !any(∈(splitpath(file)), _RULE_HOMES[rule]))

const _HARDWARE_NAMES = (:config, :backend, :workgroup)

"""
    check_conventions(path; exclude=()) -> Dict(rule => [(file, line), ...])

Checks a `.jl` file, or every `.jl` file under a directory, against the coding rules in
[`CONVENTION_RULES`](@ref); files whose names are in `exclude` are skipped. XCALibre's CI runs it on
`src/` with a budget per rule that may only go down.
"""
function check_conventions(path::AbstractString; exclude=())
    hits = Dict(rule => Tuple{String,Int}[] for rule ∈ keys(CONVENTION_RULES))
    bodies = Dict{String,Symbol}() # one-line body => the first function that has it
    files = isdir(path) ?
        [joinpath(d, f) for (d, _, fs) ∈ walkdir(path) for f ∈ fs if endswith(f, ".jl")] : [path]
    for file ∈ sort(files)
        basename(file) ∈ exclude && continue
        text = read(file, String)
        ex, lines = Meta.parseall(text; filename=file), split(text, '\n')
        signatures = IdDict{Expr,Nothing}() # a definition's own signature is not a call
        _walk(ex, 0) do e, line
            haskey(signatures, e) && return
            if e.head ∈ (:function, :(=)) && length(e.args) == 2
                call = _signature_call(e.args[1])
                isnothing(call) || (signatures[call] = nothing)
                isnothing(call) || _duplicate!(hits, bodies, call, e, file, line)
            end
            rule = _rule(e)
            isnothing(rule) || !_in_scope(rule, file) || rule === :loop_formula && _has_reason(lines, line) || push!(hits[rule], (file, line))
        end
    end
    hits
end

_has_reason(lines, line) = line > 1 && startswith(lstrip(lines[line-1]), "# loop:")
# a one-line body of some size (a formula, not a forward or a constant) that another function name already has
function _duplicate!(hits, bodies, call, e, file, line)
    e.head === :(=) && call.args[1] isa Symbol || return
    body = _strip_lines(e.args[2])
    body isa Expr && _size(body) >= 8 || return
    key = string(body)
    first = get!(bodies, key, call.args[1])
    first === call.args[1] || push!(hits[:duplicate_definition], (file, line))
end
# a macro call keeps its line slot (as `nothing`): without it, it prints as the bare macro name
_strip_lines(e::Expr) = e.head === :macrocall ? Expr(:macrocall, e.args[1], nothing, map(_strip_lines, e.args[3:end])...) :
    (b = filter(a -> !(a isa LineNumberNode), map(_strip_lines, e.args)); e.head === :block && length(b) == 1 ? b[1] : Expr(e.head, b...))
_strip_lines(x) = x
_size(e::Expr) = 1 + sum(_size, e.args; init=0)
_size(x) = 1

function _walk(f, ex, line)
    ex isa Expr || return line
    f(ex, line)
    for a ∈ ex.args
        a isa LineNumberNode ? (line = a.line) : _walk(f, a, line)
    end
    line
end

function _rule(e::Expr)
    body = e.head === :module ? e.args[3].args : e.head === :toplevel ? e.args : ()
    any(a -> a isa String || a isa Expr && a.head === :string, body) && return :detached_docstring
    e.head === :<: && last(e.args) === :AbstractFloat && return :abstractfloat_bound
    e.head === :macrocall && e.args[1] === Symbol("@generated") && return :generated
    e.head === :macrocall && e.args[1] === Symbol("@kernel") && return :solver_kernel
    e.head === :macrocall && e.args[1] ∈ (Symbol("@cells"), Symbol("@faces")) && return :loop_formula
    e.head === :call && e.args[1] === :launch! && return :solver_kernel
    if e.head ∈ (:function, :(=)) && length(e.args) == 2
        call = _signature_call(e.args[1])
        !isnothing(call) && any(∈(_HARDWARE_NAMES), _argnames(call.args[2:end])) && return :hardware_argument
        lhs = e.args[1]
        e.head === :(=) && lhs isa Expr && lhs.head === :tuple && !isempty(lhs.args) &&
            lhs.args[1] isa Expr && lhs.args[1].head === :parameters &&
            any(∈((:backend, :workgroup)), _argnames(lhs.args[1].args)) && return :hardware_unpack
        e.head === :(=) && lhs isa Expr && lhs.head === :tuple && !isempty(lhs.args) &&
            lhs.args[1] isa Expr && lhs.args[1].head === :parameters &&
            :mesh ∈ _argnames(lhs.args[1].args) && return :mesh_read
        e.head === :(=) && lhs isa Expr && lhs.head === :tuple && !isempty(lhs.args) &&
            lhs.args[1] isa Expr && lhs.args[1].head === :parameters &&
            any(∈(_CONNECTIVITY), _argnames(lhs.args[1].args)) && return :mesh_traversal
        !isnothing(call) && call.args[1] isa Symbol && occursin(_CASE_NAME, String(call.args[1])) && return :case_name
    end
    if e.head === :call
        e.args[1] === :Dict && length(e.args) == 1 && return :untyped_lookup
        e.args[1] ∈ _FILE_CALLS && return :io_leak
        e.args[1] === :cross && return :geometry_leak
        e.args[1] === :interpolate! && length(e.args) > 2 && return :unbound_interpolation
        e.args[1] ∈ (:foreach_cell, :foreach_face, :face_term!, :Formula) && return :loop_formula
    end
    e.head === :. && length(e.args) == 2 && e.args[2] isa QuoteNode && e.args[2].value ∈ _MATRIX_INTERNALS && return :matrix_leak
    e.head === :. && length(e.args) == 2 && e.args[2] == QuoteNode(:mesh) && return :mesh_read
    e.head === :. && length(e.args) == 2 && e.args[2] isa QuoteNode && e.args[2].value ∈ _CONNECTIVITY && return :mesh_traversal
    e.head === :curly && e.args[1] ∈ (:Dict, :Vector, :Array) && :Any ∈ e.args[2:end] && return :untyped_lookup
    e.head === :ref && e.args[1] === :Any && return :untyped_lookup
    any(_is_index, e.args) && !_index_bound_alone(e) && return :nested_index
    any(a -> a isa Symbol && occursin("periodic", lowercase(String(a))), e.args) && return :periodic
    nothing
end

_is_mesh(a) = a ∈ (:mesh, :domain) || a isa Expr && (a.head === :. ? a.args[2] ∈ (QuoteNode(:mesh), QuoteNode(:domain)) : a.head === :call && a.args[1] === :mesh)
_is_index(a) = a isa Expr && a.head === :macrocall && a.args[1] === Symbol("@index")
_index_bound_alone(e) = e.head === :(=) && _is_index(e.args[2]) &&
    (e.args[1] isa Symbol || e.args[1] isa Expr && e.args[1].head === :tuple && all(a -> a isa Symbol, e.args[1].args))

# the call inside a definition's left side, or nothing when the left side is not a call
function _signature_call(lhs)
    while lhs isa Expr && lhs.head ∈ (:where, :(::))
        lhs = lhs.args[1]
    end
    lhs isa Expr && lhs.head === :call ? lhs : nothing
end

_argnames(args) = reduce(vcat, map(_argname, args); init=Symbol[])
_argname(a::Symbol) = [a]
function _argname(a::Expr)
    a.head ∈ (:kw, :(::), :..., :(=)) && return _argname(a.args[1])
    a.head === :parameters && return _argnames(a.args)
    Symbol[]
end
_argname(a) = Symbol[]
