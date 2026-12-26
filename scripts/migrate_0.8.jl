# Rewrites XCALibre 0.7 case scripts in the 0.8 form, as the table of docs/src/migration_0.8.md:
#   julia scripts/migrate_0.8.jl file.jl...
# Each file is rewritten in place; the forms it cannot rewrite are listed as hand edits ("HAND file:line ...").
const JS = Base.JuliaSyntax

struct Edit
    range::UnitRange{Int}
    text::String
end

mutable struct Script
    src::String
    file::String
    edits::Vector{Edit}
    hand::Vector{String}
    initial::Vector{Pair{String,String}}
    run_at::Int # byte where the (first) run! statement ends: field reads after it read the simulation
    steady::Bool
    flow::Symbol # :incompressible, :compressible, :supersonic, :multiphase, :film, :mrf, :solid
    time::Union{Nothing,String}
    runtime::Any # the node of Configuration(runtime=...)
    postprocess::Union{Nothing,String}
    workgroup::Union{Nothing,String}
    write_interval::Union{Nothing,String}
    runs::Int # run! calls in the script
    godunov::Bool # a density-based case: its schemes entries flux, reconstruction go to Godunov, time_stepping to `time`
    pseudo_time::Union{Nothing,String} # the arguments of a LocalTimeStepping
    outer_loops::Union{Nothing,String}
    convergence::Vector{Pair{String,String}} # field => SolverSetup(convergence=...)
    limits::Dict{String,String} # field => SolverSetup(limit=...)
    tuples::Dict{String,Any} # `name = (...)` assignments: the NamedTuple a keyword names
end
Script(src, file) = Script(src, file, Edit[], String[], Pair{String,String}[], typemax(Int), true, :incompressible,
    nothing, nothing, nothing, nothing, nothing, 0, false, nothing, nothing, Pair{String,String}[], Dict{String,String}(), Dict{String,Any}())

# NEW SECTION: syntax helpers

kind(n) = JS.kind(n)
# the source is indexed by bytes: node ranges are byte ranges, and only ASCII bytes are compared
bytes(src, r) = String(codeunits(src)[r])
byte(s, i) = Char(codeunit(s.src, i))
blank(s, i) = codeunit(s.src, i) ∈ (0x20, 0x09, 0x0a, 0x0d)
# a node's bytes without the whitespace and comments before it, which an argument node includes
function range(s::Script, n)
    r = JS.byte_range(n)
    i = first(r)
    while i <= last(r)
        if blank(s, i)
            i += 1
        elseif byte(s, i) == '#'
            i = something(findnext(==(UInt8('\n')), codeunits(s.src), i), last(r)) + 1
        else
            break
        end
    end
    i:last(r)
end
text(s::Script, n) = strip(bytes(s.src, range(s, n)))
line(s::Script, n) = count(==(UInt8('\n')), codeunits(s.src)[1:first(range(s, n))]) + 1
parent(n) = n.parent
kids(n) = something(JS.children(n), ())
iscall(n) = kind(n) == JS.K"call"
callee(s, n) = iscall(n) ? text(s, kids(n)[1]) : ""

# keyword arguments of a call, name => value node, in order (also after `;`)
function kwargs(s, n)
    out = Pair{String,Any}[]
    for c ∈ kids(n)[2:end]
        if kind(c) == JS.K"=" && kind(kids(c)[1]) == JS.K"Identifier"
            push!(out, text(s, kids(c)[1]) => kids(c)[2])
        elseif kind(c) == JS.K"parameters"
            foreach(p -> kind(p) == JS.K"=" && push!(out, text(s, kids(p)[1]) => kids(p)[2]), kids(c))
        end
    end
    out
end
kwnode(s, n, name) = (i = findfirst(c -> _kwname(s, c) == name, _kwlist(n)); i === nothing ? nothing : _kwlist(n)[i])
# `name = value`, or `name` alone after `;`
_kwname(s, c) = kind(c) == JS.K"=" ? text(s, kids(c)[1]) :
    kind(c) == JS.K"Identifier" && kind(parent(c)) == JS.K"parameters" ? text(s, c) : nothing
_kwlist(n) = [c for c ∈ kids(n)[2:end] for c ∈ (kind(c) == JS.K"parameters" ? kids(c) : (c,))]
positional(n) = [c for c ∈ kids(n)[2:end] if kind(c) ∉ (JS.K"=", JS.K"parameters")]
kw(s, n, name) = (k = kwnode(s, n, name); k === nothing ? nothing : kind(k) == JS.K"=" ? text(s, kids(k)[2]) : text(s, k))

edit!(s, r, t) = push!(s.edits, Edit(r, t))
replace!(s, n, t) = edit!(s, range(s, n), t)

# deletes a keyword argument with its separating comma
function drop_kw!(s, n)
    r = range(s, n)
    # alone on its line (with its comma): the line goes
    a = findprev(==(UInt8('\n')), codeunits(s.src), first(r))
    b = findnext(==(UInt8('\n')), codeunits(s.src), last(r))
    if a !== nothing && b !== nothing && all(i -> blank(s, i), a+1:first(r)-1) &&
            all(i -> blank(s, i) || byte(s, i) == ',', last(r)+1:b-1)
        return edit!(s, a+1:b, "")
    end
    i = first(r) - 1
    while i > 0 && blank(s, i); i -= 1; end
    if byte(s, i) == ','
        edit!(s, i:last(r), "")
    else # first argument: take the comma after it
        j = last(r) + 1
        while j <= ncodeunits(s.src) && blank(s, j); j += 1; end
        j <= ncodeunits(s.src) && byte(s, j) == ',' || return edit!(s, r, "")
        j += 1
        while j <= ncodeunits(s.src) && byte(s, j) ∈ (' ', '\t'); j += 1; end
        edit!(s, first(r):(j - 1), "")
    end
end

# adds `items` (`name = value` texts) before the closing parenthesis of call `n`
function add_kw!(s, n, items)
    isempty(items) && return
    r = range(s, n)
    i = last(r) - 1
    # skip keywords this pass deletes: the separator follows the last one kept
    while blank(s, i) || any(e -> i ∈ e.range && isempty(e.text), s.edits); i -= 1; end
    sep = byte(s, i) ∈ (',', '(', ';') ? (byte(s, i) == '(' ? "" : " ") : ", "
    any(e -> (i + 1) ∈ e.range, s.edits) ? edit!(s, last(r):last(r)-1, sep * join(items, ", ")) :
        edit!(s, (i+1):i, sep * join(items, ", "))
end

# deletes a whole statement: its line if alone on it, else the statement and a `;` before it
function drop_statement!(s, n)
    r = range(s, n)
    a = findprev(==(UInt8('\n')), codeunits(s.src), first(r)); a = a === nothing ? 1 : a + 1
    b = findnext(==(UInt8('\n')), codeunits(s.src), last(r)); b = b === nothing ? ncodeunits(s.src) : b
    if all(i -> blank(s, i), a:first(r)-1) && all(i -> blank(s, i) || byte(s, i) == ';', last(r)+1:b)
        edit!(s, a:b, "")
    else
        i = first(r) - 1
        while i > 0 && byte(s, i) ∈ (' ', ';'); i -= 1; end
        edit!(s, (i+1):last(r), "")
    end
end

hand!(s, n, msg) = push!(s.hand, "HAND $(s.file):$(line(s, n)) $msg")

function walk(f, n)
    f(n)
    foreach(c -> walk(f, c), kids(n))
end

# NEW SECTION: what the script describes (first pass)

const FLOWS = Dict("Incompressible" => :incompressible, "WeaklyCompressible" => :compressible, "Compressible" => :compressible,
    "SupersonicFlow" => :supersonic, "Multiphase" => :multiphase, "Incompressible_MRF" => :mrf)

const PART = r"^\w+\.(momentum|turbulence|energy|fluid|solid)\.(\w+)$"

function survey!(s, tree)
    walk(tree) do n
        kind(n) == JS.K"=" && kind(kids(n)[1]) == JS.K"Identifier" && kind(kids(n)[2]) == JS.K"tuple" &&
            (s.tuples[text(s, kids(n)[1])] = kids(n)[2])
        kind(n) == JS.K"=" && text(s, kids(n)[1]) == "time_stepping" && (s.time = text(s, kids(n)[2]))
        _conserved(s, n) && push!(s.convergence, text(s, kids(n)[1]) => text(s, kids(kids(kids(n)[2])[1])[2]))
        c = callee(s, n)
        if c == "Physics"
            t = kw(s, n, "time"); t !== nothing && (s.steady = startswith(t, "Steady"))
            f = kw(s, n, "fluid")
            f !== nothing && (m = match(r"^Fluid\{(\w+)\}", f)) !== nothing && (s.flow = get(FLOWS, m[1], :incompressible))
            kw(s, n, "solid") !== nothing && (s.flow = :solid)
            kw(s, n, "momentum") !== nothing && (s.flow = :film)
        elseif c == "Schemes" && (t = kw(s, n, "time")) !== nothing && !startswith(t, "SteadyState")
            s.time = _time_scheme(t)
        elseif c == "Runtime" && (w = kw(s, n, "write_interval")) !== nothing
            s.write_interval = w
        elseif c == "LocalTimeStepping"
            s.pseudo_time = _named(join(("$k=$(text(s, v))" for (k, v) ∈ kwargs(s, n)), ", "), LOCAL)
            s.steady = true
        elseif c == "SolverSetup" && (f = _field(s, n)) !== nothing
            t = kw(s, n, "convergence"); t === nothing || f == "y" || push!(s.convergence, f => t)
            t = kw(s, n, "limit"); t === nothing || (s.limits[f] = t)
        elseif c == "Hardware" && (w = kw(s, n, "workgroup")) !== nothing
            s.workgroup = w
        elseif c == "Configuration"
            r = kwnode(s, n, "runtime"); r === nothing || kind(r) != JS.K"=" || (s.runtime = kids(r)[2])
            p = kw(s, n, "postprocess"); p === nothing || (s.postprocess = p)
        elseif c == "run!" && length(positional(n)) == 2
            s.runs += 1
            s.outer_loops = something(kw(s, n, "outer_loops"), Some(s.outer_loops))
            s.run_at == typemax(Int) && (s.run_at = last(range(s, n)))
        elseif c == "initialise!" && length(positional(n)) == 2 && first(range(s, n)) < s.run_at &&
                (m = match(PART, text(s, positional(n)[1]))) !== nothing && kind(parent(n)) ∉ (JS.K"&&", JS.K"||", JS.K"if")
            push!(s.initial, m[2] => text(s, positional(n)[2]))
        end
    end
end

# the field a setting is given to, `U = SolverSetup(...)` in a tuple
_field(s, n) = (p = parent(n); p !== nothing && kind(p) == JS.K"=" && kind(kids(p)[1]) == JS.K"Identifier" &&
    parent(p) !== nothing && kind(parent(p)) ∈ (JS.K"tuple", JS.K"parameters") ? _new_name(text(s, kids(p)[1])) : nothing)
# the entry `rho = (convergence=...,)` of the solvers of a density-based case
_conserved(s, n) = kind(n) == JS.K"=" && text(s, kids(n)[1]) ∈ ("rho", "rhoU", "rhoE") && kind(kids(n)[2]) == JS.K"tuple" &&
    length(kids(kids(n)[2])) == 1 && startswith(text(s, kids(kids(n)[2])[1]), "convergence")
_new_name(f) = f == "he" ? "T" : String(f)
_named(t, names) = foldl((t, (a, b)) -> replace(t, Regex("\\b$a\\s*=") => "$b="), names; init=t)

_time_scheme(t) = (b = replace(t, r"\(.*\)$" => ""); b * "()")

# NEW SECTION: the rewrite (second pass)

const SCHEME_TYPES = ("Linear", "Upwind", "LUST", "LUSTDC", "LUSTLU", "LinearUpwind", "Gauss", "LeastSquares", "Midpoint",
    "Orthogonal", "Corrected", "NoLimiter", "SteadyState", "Euler", "BDF2", "CrankNicolson")
const LIMITERS = ("FaceBased", "MFaceBased", "CellBased")

function rewrite!(s, tree)
    walk(tree) do n
        c = callee(s, n)
        kind(n) == JS.K"=" && text(s, kids(n)[1]) == "he" && kind(parent(n)) == JS.K"tuple" && replace!(s, kids(n)[1], "T")
        kind(n) == JS.K"tuple" && !isempty(kids(n)) && all(k -> _conserved(s, k), kids(n)) && return replace!(s, n, "(;)")
        c == "Physics" ? physics!(s, n) :
        c == "assign" ? assign!(s, n) :
        c == "Configuration" ? configuration!(s, n) :
        c == "Runtime" ? replace!(s, n, _time_src(s, n)) :
        c ∈ ("Schemes", "SolverSetup") && _field(s, n) == "y" ? drop_kw!(s, parent(n)) : # the wall distance solves nothing by default
        c == "Schemes" ? (schemes!(s, n); per_field!(s, n)) :
        c == "SolverSetup" ? (solver_setup!(s, n); per_field!(s, n)) :
        c ∈ LIMITERS && !isempty(positional(n)) ? replace!(s, n, c * "()") :
        c == "run!" && length(positional(n)) == 2 ? run!(s, n) :
        c == "initialise!" && (m = match(PART, text(s, get(positional(n), 1, n)))) !== nothing ? initialise!(s, n, m) :
        c == "activate_multithread" ? drop_statement!(s, n) :
        (m = match(r"^(Energy|RANS|LES)\{(\w+)\}$", c)) !== nothing && !_physics_kw(s, n) ? model!(s, n, m) :
        c == "FixedTemperature" ? fixed_temperature!(s, n) :
        c == "AdaptiveTimeStepping" ? adaptive!(s, n) :
        c ∈ ("simple!", "piso!", "cpiso!", "csimple!", "laplace!", "godunov!", "multiphase!", "filmModel!") ?
            hand!(s, n, "$c(model, config; ...): give run!(Simulation(model, config; time, ...)) with the algorithm in Configuration") :
        startswith(c, "Divergence{") ? hand!(s, n, "$c: give the scheme instance, Divergence(flux, φ; scheme=...) in an Equation") :
        startswith(c, "Viscosity{") && !_inside(s, n, "Fluid{") ? hand!(s, n, "$c: give the viscosity, `nu` a number or `mu = Sutherland(...)`") :
        c == "Hardware" ? drop_statement!(s, _assignment(n)) :
        c ∈ ("pressure_force", "viscous_force") ? force!(s, n, c) :
        c == "boundary_average" ? boundary_average!(s, n) :
        c == "stress_tensor" ? hand!(s, n, "stress_tensor is removed: -ν_eff (∇U + ∇Uᵀ) from a `Grad` of `sim[:U]` if needed") :
        c == "construct_periodic" && length(positional(n)) == 4 ?
            replace!(s, n, "(Periodic($(text(s, positional(n)[3])), $(text(s, positional(n)[4]))),)") :
        c ∈ ("wall_shear_stress", "setField_Box!", "setField_Circle2D!", "setField_Sphere3D!",
            "setField_Expression!", "potential_flow!", "construct_periodic", "volume_integral", "volume_average",
            "total_volume", "weighted_volume_integral", "FieldAverage", "FieldRMS", "ReynoldsStress", "Probe", "Qcriterion") ?
            hand!(s, n, "$c: see the table of migration_0.8.md") : nothing
    end
end

# the statement of an initialise! line, also when a test wraps it (`@test initialise!(...) === nothing`)
function _statement(n)
    p = parent(n)
    while p !== nothing && kind(p) ∈ (JS.K"call", JS.K"macrocall", JS.K"comparison")
        n, p = p, parent(p)
    end
    n
end
# inside a call to a callee starting with `prefix` (the rewrite of that call covers it)
_inside(s, n, prefix) = (p = parent(n); p !== nothing && (startswith(callee(s, p), prefix) || _inside(s, p, prefix)))
_assignment(n) = (p = parent(n); p !== nothing && kind(p) == JS.K"=" ? p : n)

function physics!(s, n)
    for (name, v) ∈ kwargs(s, n)
        k = kwnode(s, n, name)
        t = text(s, v)
        if name == "time"
            drop_kw!(s, k)
        elseif name == "fluid"
            fluid!(s, k, v, t)
        elseif name == "solid"
            m = match(r"^Solid\{(?:Uniform|NonUniform)\}\((.*)\)$"s, t)
            m === nothing || occursin(r"\bmaterial\s*=", m[1]) ? hand!(s, k, "solid = $t: give material = ConductingSolid(rho=..., cp=..., kappa=...)") :
                replace!(s, k, "material = ConductingSolid(" * _solid_args(s, k, m[1]) * ")")
        elseif name == "momentum"
            m = match(r"^Momentum\{EFM\}\(;?(.*)\)$"s, t)
            m === nothing ? hand!(s, k, "momentum = $t: give flow = EFM(...) with the film keywords (sigma, beta, theta_m, ...)") :
                replace!(s, k, "flow = EFM(" * strip(foldl((a, r) -> replace(a, r), EFM_KEYWORDS; init=m[1])) * ")")
        elseif name == "turbulence"
            t == "RANS{Laminar}()" ? drop_kw!(s, k) :
                replace!(s, v, _model_src(t))
        elseif name == "energy"
            t == "Energy{Isothermal}()" ? drop_kw!(s, k) :
                s.flow === :supersonic ? replace!(s, v, "TotalEnergy()") :
                replace!(s, v, replace(replace(t, r"^Energy\{(\w+)\}" => s"\1"), r"\)$" => haskey(s.limits, "T") ? ", T_limits=$(s.limits["T"]))" : ")"))
        end
    end
end

# a steady conduction run reads neither rho nor cp (0.7 defaults 0): any value serves
function _solid_args(s, k, args)
    args = replace(args, r"\bk\s*=" => "kappa =")
    missing = [n for n ∈ ("rho", "cp") if !occursin(Regex("\\b$n\\s*="), args)]
    isempty(missing) && return args
    s.steady || (hand!(s, k, "ConductingSolid: give $(join(missing, " and ")) (0.7 took 0)"); return args)
    join([args; ["$n = 1.0" for n ∈ missing]], ", ")
end

# the initial value of a part field goes to Configuration(initial=...); set again for a later run with the same
# value it goes too (each Simulation applies it), with another value it is a hand edit
function initialise!(s, n, m)
    v = text(s, positional(n)[2])
    p = parent(n)
    p !== nothing && kind(p) ∈ (JS.K"&&", JS.K"||", JS.K"if") &&
        return hand!(s, n, "initialise! under a condition: give the value in Configuration(initial=...) only when the field exists")
    first(range(s, n)) < s.run_at || (m[2] => v) ∈ s.initial ? drop_statement!(s, _statement(n)) :
        hand!(s, n, "initialise! before a later run: give that Simulation its own Configuration(initial=...)")
end

# a model written outside Physics (a variable, an argument); in Physics, physics! rewrites it
_physics_kw(s, n) = (p = parent(n); p !== nothing && kind(p) == JS.K"=" && (q = parent(p)) !== nothing &&
    (callee(s, q) == "Physics" || (kind(q) == JS.K"parameters" && callee(s, parent(q)) == "Physics")))
function model!(s, n, m)
    m[1] == "RANS" && m[2] == "Laminar" ? replace!(s, n, "nothing") :
    m[1] == "Energy" && m[2] == "Isothermal" ? replace!(s, n, "Isothermal()") :
        replace!(s, n, _model_src(text(s, n)))
end

# RANS{KOmegaSST}(walls=(:wall,)) -> KOmegaSST(): the walls are the Wall patches of U
_model_src(t) = replace(replace(t, r"^(RANS|LES|Energy)\{(\w+)\}" => s"\2"), r"\(\s*walls\s*=\s*\([^)]*\)\s*,?\s*" => "(",
    r",\s*walls\s*=\s*\([^)]*\)" => "")

const ADAPTIVE = ("dt" => "initial", "maxCo" => "max_courant", "minShrink" => "min_shrink", "maxGrow" => "max_grow")
const LOCAL = ("maxCo" => "max_courant", "startCo" => "start_courant")
adaptive!(s, n) = replace!(s, n, _adaptive_src(s, n))
function _adaptive_src(s, n)
    names, items = Dict(ADAPTIVE), String[]
    for (k, v) ∈ kwargs(s, n)
        k == "maxAlphaCo" ? hand!(s, n, "maxAlphaCo = $(text(s, v)): give VOFPISO(max_interface_courant = ...)") :
            push!(items, "$(get(names, k, k)) = $(text(s, v))")
    end
    "Adaptive(" * join(items, ", ") * ")"
end

# FixedTemperature(patch, T=value, converter) -> Dirichlet(patch, value): the energy model converts
function fixed_temperature!(s, n)
    p, T = positional(n), kw(s, n, "T")
    T === nothing || isempty(p) ? nothing : replace!(s, n, "Dirichlet($(text(s, p[1])), $T)")
end

const EFM_KEYWORDS = (r"\bσ\s*=" => "sigma=", r"\bβ\s*=" => "beta=", r"\bθm\s*=" => "theta_m=")

function fluid!(s, k, v, t)
    m = match(r"^Fluid\{(\w+)\}\((.*)\)$"s, t)
    m === nothing && return hand!(s, k, "fluid = $t: give flow = ... and material = ...")
    kind, args = m[1], m[2]
    if kind == "Incompressible"
        replace!(s, k, (s.flow === :film ? "" : "flow = Incompressible(), ") * "material = Newtonian($args)")
    elseif kind ∈ ("WeaklyCompressible", "Compressible", "SupersonicFlow")
        args = replace(args, r"\bPr\s*=\s*([^,]*[^,\s])" => s"kappa = PrandtlNumber(\1)")
        args = replace(args, r"\bnu\s*=\s*Viscosity\{SutherlandViscosity\}\(" => "mu = Sutherland(")
        flow = kind == "WeaklyCompressible" ? "WeaklyCompressible()" : "Compressible()"
        replace!(s, k, "flow = $flow, material = IdealGas($args)")
        kind == "SupersonicFlow" && (s.godunov = true)
    else
        hand!(s, k, "fluid = Fluid{$kind}(...): see migration_0.8.md (VOF/DriftFlux + TwoPhaseMixture, MRF: sources)")
    end
end

function assign!(s, n)
    p = positional(n)
    length(p) == 1 || return hand!(s, n, "assign(...): give the boundaries NamedTuple")
    # the call around the NamedTuple goes; edits inside it (conditions) still apply
    r, q = range(s, n), range(s, p[1])
    edit!(s, first(r):first(q)-1, "")
    edit!(s, last(q)+1:last(r), "")
end

function configuration!(s, n)
    for name ∈ ("runtime", "hardware", "postprocess")
        k = kwnode(s, n, name)
        k === nothing || drop_kw!(s, k)
    end
    items = String[]
    isempty(s.initial) || push!(items, "initial = (" * join(("$k = $v" for (k, v) ∈ s.initial), ", ") *
        (length(s.initial) == 1 ? ",)" : ")"))
    s.godunov && push!(items, godunov!(s, n))
    add_kw!(s, n, items)
end

# conduction took one Schemes and one SolverSetup; 0.8 takes them per field, as every algorithm
function per_field!(s, n)
    p = parent(n)
    s.flow === :solid && p !== nothing && kind(p) == JS.K"=" && kids(p)[2] === n || return
    r = range(s, n)
    edit!(s, first(r):first(r)-1, "(T = ")
    edit!(s, last(r)+1:last(r), ",)")
end

# Runtime(iterations, time_step, write_interval) -> Steady(; iterations, stop_when) or Transient(scheme; dt, iterations)
function _time_src(s, n)
    callee(s, n) == "Runtime" || return text(s, n)
    items = ["iterations = $(something(kw(s, n, "iterations"), "1"))"]
    if s.steady
        stop = _converged(s.convergence)
        stop === nothing || push!(items, "stop_when = $stop")
        return "Steady(" * join(items, ", ") * ")"
    end
    dt = kwnode(s, n, "time_step")
    v = dt === nothing ? nothing : kids(dt)[2]
    v === nothing || pushfirst!(items, "dt = " * (callee(s, v) == "AdaptiveTimeStepping" ? _adaptive_src(s, v) : text(s, v)))
    s.outer_loops === nothing || push!(items, "outer_loops = $(s.outer_loops)")
    "Transient(" * (s.time ∈ (nothing, "Euler()") ? "" : s.time * "; ") * join(items, ", ") * ")"
end
# the residual of most fields, then those of the others; 1e-7 for all is the default
function _converged(given)
    isempty(given) && return nothing
    values = last.(given)
    most = argmax(v -> count(==(v), values), values)
    others = ["$k=$v" for (k, v) ∈ given if v != most]
    isempty(others) && most == "1e-7" ? nothing : "Converged($most" * (isempty(others) ? "" : "; " * join(others, ", ")) * ")"
end

const GODUNOV_SCHEMES = ("flux", "reconstruction")
function godunov!(s, n)
    k = kwnode(s, n, "schemes")
    v = k === nothing ? nothing : kind(k) == JS.K"=" ? kids(k)[2] : k
    v !== nothing && kind(v) == JS.K"Identifier" && (v = get(s.tuples, text(s, v), v))
    v === nothing || kind(v) != JS.K"tuple" && (hand!(s, n, "density-based case: give Configuration(algorithm = Godunov(; flux, reconstruction)) from the schemes entries"); return "algorithm = Godunov()")
    items = [c for c ∈ kids(v) if kind(c) == JS.K"=" && text(s, kids(c)[1]) ∈ GODUNOV_SCHEMES]
    foreach(c -> drop_kw!(s, c), items)
    i = findfirst(c -> kind(c) == JS.K"=" && text(s, kids(c)[1]) == "time_stepping", collect(kids(v)))
    i === nothing || drop_kw!(s, kids(v)[i])
    integrator = something(s.time, "FEuler()")
    given = [replace(text(s, c), r"MUSCL\{(\w+)\}\(\)" => s"MUSCL(\1())") for c ∈ items]
    s.pseudo_time === nothing || push!(given, "pseudo_time = LocalTimeStepping($integrator; $(s.pseudo_time))")
    "algorithm = Godunov(" * join(given, ", ") * ")"
end

# the residual that ends a run goes to Steady(stop_when=...), a range to the energy model or the algorithm
function solver_setup!(s, n)
    for name ∈ ("convergence", "limit", "float_type")
        k = kwnode(s, n, name)
        k === nothing || drop_kw!(s, k)
    end
    f = kwnode(s, n, "limit") === nothing ? nothing : _field(s, n)
    f ∈ (nothing, "T", "p") || hand!(s, n, "limit of $f: no longer a solver setting")
end

function schemes!(s, n)
    k = kwnode(s, n, "time")
    k === nothing || drop_kw!(s, k)
    for (name, v) ∈ kwargs(s, n)
        t = text(s, v)
        name == "laplacian" && t == "Linear" ? replace!(s, v, "Corrected()") :
        name == "limiter" && t == "nothing" ? replace!(s, v, "NoLimiter()") :
        t ∈ ("BoundedUpwind", "BoundedUpwind()") ? replace!(s, v, "Bounded(Upwind())") :
        t ∈ ("LimitedLinearUpwind", "LimitedLinearUpwind()") ? replace!(s, v, "Limited(LinearUpwind())") :
        t ∈ SCHEME_TYPES ? replace!(s, v, t * "()") : nothing
    end
end

# the algorithm run! keywords select, with the keywords it takes
const ALGORITHM_KEYWORDS = Dict("SIMPLE" => ("ncorrectors", "pref"), "SIMPLEC" => ("ncorrectors", "pref"),
    "PISO" => ("ncorrectors", "pref", "inner_loops"), "CSIMPLE" => ("ncorrectors", "pref"),
    "CSIMPLEC" => ("ncorrectors", "pref"), "CPISO" => ("ncorrectors", "pref", "inner_loops"),
    "VOFPISO" => ("pref", "inner_loops", "ncorrectors"), "FilmPISO" => ("inner_loops",), "HeatConduction" => ())
function algorithm(s, consistent)
    s.flow === :solid && return "HeatConduction"
    s.flow === :film && return "FilmPISO"
    s.flow === :multiphase && return "VOFPISO"
    s.flow === :compressible && return s.steady ? (consistent ? "CSIMPLEC" : "CSIMPLE") : "CPISO"
    s.steady ? (consistent ? "SIMPLEC" : "SIMPLE") : "PISO"
end

function run!(s, n)
    model, config = (text(s, a) for a ∈ positional(n))
    kws = Dict(kwargs(s, n))
    consistent = haskey(kws, "consistent") && text(s, kws["consistent"]) == "true"
    haskey(kws, "consistent") && text(s, kws["consistent"]) ∉ ("true", "false") &&
        hand!(s, n, "consistent=$(text(s, kws["consistent"])): give the algorithm, e.g. `$(algorithm(s, true))()` or `$(algorithm(s, false))()`")
    a = algorithm(s, consistent)
    akw = ["$k = $(text(s, kws[k]))" for k ∈ ALGORITHM_KEYWORDS[a] if haskey(kws, k)]
    haskey(s.limits, "p") && push!(akw, "p_limits = $(s.limits["p"])")
    format = haskey(kws, "output") ? text(s, kws["output"]) : nothing
    w = s.write_interval
    w === nothing || tryparse(Int, w) !== nothing ||
        (hand!(s, n, "write_interval = $w: give output = Output(every = Iterations(n)) or nothing"); w = nothing)
    output = w === nothing || w == "-1" ? "nothing" :
        "Output(" * join(filter(!isnothing, (w == "0" ? nothing : "every = Iterations($w)",
            format === nothing ? nothing : "format = $format")), ", ") * ")"
    sim = ["time = $(s.runtime === nothing ? "runtime" : _time_src(s, s.runtime))", "output = $output"]
    s.postprocess === nothing || push!(sim, "monitors = $(s.postprocess)")
    s.workgroup === nothing || push!(sim, "workgroup = $(s.workgroup)")
    # 0.7 runs wrote over each other's files; 0.8 refuses unless told
    (s.runs > 1 || _repeated(n)) && push!(sim, "overwrite = true")
    for (k, v) ∈ kws
        k ∈ ("outer_loops", "ncorrectors", "pref", "inner_loops", "consistent", "output") || push!(sim, "$k = $(text(s, v))")
    end
    (isempty(akw) && !consistent) || hand_algorithm!(s, n, config, "$a($(join(akw, ", ")))")
    p = parent(n)
    # a run whose result is dropped is kept as `sim`, which the field reads after it use
    bare = p !== nothing && kind(p) ∈ (JS.K"block", JS.K"toplevel")
    replace!(s, n, (bare ? "sim = " : "") * "run!(Simulation($model, $config; $(join(sim, ", "))))")
    p !== nothing && kind(p) == JS.K"=" && (lhs = text(s, kids(p)[1])) != "sim" && (replace!(s, kids(p)[1], "sim"); _residuals!(s, lhs))
end

_repeated(n) = (p = parent(n); p !== nothing && (kind(p) ∈ (JS.K"function", JS.K"for", JS.K"while") || _repeated(p)))

# run! keywords become Configuration(algorithm = ...): added to the Configuration call of this script
hand_algorithm!(s, n, config, a) = push!(s.hand, "ALGORITHM $a") # applied by configuration_algorithm!

# a residual tuple read after the run: the series of the run log
_residuals!(s, name) = push!(s.hand, "RESIDUALS $name")

# a field of the model read after the run is the field of the simulation
function after_run!(s)
    for m ∈ eachmatch(r"\(;\s*([\w,\s]+?)\s*\)\s*=\s*model\.(momentum|turbulence|energy|fluid|solid)\b", s.src)
        names = strip.(split(m[1], ','))
        m.offset > s.run_at && edit!(s, m.offset:(m.offset + ncodeunits(m.match) - 1),
            join(names, ", ") * " = " * join(("sim[:$n]" for n ∈ names), ", "))
    end
    for m ∈ eachmatch(r"\bmodel\.(momentum|turbulence|energy|fluid|solid)\.(\w+)", s.src)
        m.offset > s.run_at ? edit!(s, m.offset:(m.offset + ncodeunits(m.match) - 1), "sim[:$(m[2])]") :
            !endswith(s.src[1:prevind(s.src, m.offset)], "initialise!(") && push!(s.hand, "HAND $(s.file):$(count(==(UInt8(10)), codeunits(s.src)[1:m.offset]) + 1) $(m.match) before the run: give its value in Configuration(initial = ($(m[2]) = ...,)), a function of the cell centre x if it varies")
    end
    for m ∈ eachmatch(r"\(\s*x\s*,\s*y\s*,\s*z\s*\)\s*->", s.src)
        push!(s.hand, "HAND $(s.file):$(count(==(UInt8(10)), codeunits(s.src)[1:m.offset]) + 1) (x, y, z) -> ...: an initial value function takes the cell centre as one vector, x -> ... x[1] ...")
    end
    for m ∈ eachmatch(r"\bhardware\.(backend|workgroup)\b", s.src)
        edit!(s, m.offset:(m.offset + ncodeunits(m.match) - 1), m[1])
    end
end

function force!(s, n, c)
    p = positional(n)
    length(p) == 3 || return hand!(s, n, "$c: give forces(sim, patch)")
    replace!(s, n, "forces(sim, $(text(s, p[1]))).$(c == "pressure_force" ? "pressure" : "viscous")")
end

function boundary_average!(s, n)
    p = positional(n)
    m = length(p) == 4 ? match(r"\.(\w+)$", text(s, p[2])) : nothing
    m === nothing ? hand!(s, n, "boundary_average: give surface_average(sim, :field, patch)") :
        replace!(s, n, "surface_average(sim, :$(m[1]), $(text(s, p[1])))")
end

# NEW SECTION: driver

function apply(src, edits)
    sort!(edits; by=e -> (first(e.range), -length(e.range)))
    out, at = IOBuffer(), 1
    for e ∈ edits
        first(e.range) < at && continue # inside an edit already made (a node and its parent)
        write(out, bytes(src, at:first(e.range)-1), e.text)
        at = max(at, last(e.range) + 1)
    end
    write(out, bytes(src, at:ncodeunits(src)))
    String(take!(out))
end

function migrate(file)
    src = read(file, String)
    s = Script(src, file)
    tree = JS.parseall(JS.SyntaxNode, src; filename=file)
    survey!(s, tree)
    rewrite!(s, tree)
    after_run!(s)
    algorithms = [h[11:end] for h ∈ s.hand if startswith(h, "ALGORITHM ")]
    residuals = [h[11:end] for h ∈ s.hand if startswith(h, "RESIDUALS ")]
    filter!(h -> !startswith(h, "ALGORITHM ") && !startswith(h, "RESIDUALS "), s.hand)
    out = apply(src, s.edits)
    if !isempty(algorithms) # a second pass adds the algorithm to the Configuration call
        s2 = Script(out, file)
        walk(JS.parseall(JS.SyntaxNode, out; filename=file)) do n
            callee(s2, n) == "Configuration" && add_kw!(s2, n, ["algorithm = $(first(algorithms))"])
        end
        out = apply(out, s2.edits)
    end
    for r ∈ unique(residuals) # residuals.Ux -> the initial residuals of the run log
        out = replace(out, Regex("\\b$r\\.(\\w+)") => s"sim.log.\1.initial_residual")
        occursin(Regex("\\b$r\\b"), replace(out, r"#.*" => "")) && push!(s.hand, "HAND $(s.file) `$r` read whole: the run returns the Simulation, its residuals are in sim.log")
    end
    write(file, out)
    foreach(println, s.hand)
    s
end

abspath(PROGRAM_FILE) == (@__FILE__) && foreach(ARGS) do f
    try
        migrate(f)
    catch e
        println("ERROR $f: ", sprint(showerror, e))
    end
end
