# NEW SECTION: extension points and their kinds, found in the loaded modules (no registry)

const EXTENSION_POINTS = (models=AbstractModel, algorithms=AbstractAlgorithm, monitors=AbstractMonitor, boundary_conditions=AbstractBoundary,
    time_schemes=TimeScheme, convection_schemes=ConvectionScheme, diffusion_schemes=DiffusionScheme,
    gradient_schemes=GradientScheme, gradient_limiters=GradientLimiter, sources=AbstractSource,
    courant_criteria=Driver.CourantCriterion, time_step_limits=Driver.TimeStepLimit,
    linear_solvers=Solve.AbstractLinearSolver, preconditioners=PreconditionerType, materials=AbstractMaterial,
    integrators=AbstractIntegrator, run_times=TimeIntegration.AbstractRunTime, state_fluxes=StateFlux, interface_laws=AbstractInterfaceLaw, components=AbstractComponent)
const PHYSICS_KEYWORDS = (flow=ModelPhysics.AbstractFlow, material=AbstractMaterial,
    turbulence=AbstractTurbulenceModel, energy=AbstractEnergyModel)

"""
    XCALibre.components()

The concrete kinds of each extension point, by category (`algorithms`, `monitors`,
`boundary_conditions`, schemes by role, `sources`, ...), and under `physics` the kinds each keyword
of `Physics` accepts. Found among the loaded modules, so the kinds of a package or script that
extends XCALibre are listed too. `describe(T)` describes one.
"""
function components()
    types = _loaded_types()
    kinds(root) = sort!([T for T ∈ types if T <: root && !isabstracttype(Base.unwrap_unionall(T))]; by=string)
    merge(map(kinds, EXTENSION_POINTS), (; physics=map(kinds, PHYSICS_KEYWORDS)))
end

# every named type of the loaded modules (and Main), as its unparameterised wrapper; an IdSet: a Set
# compares types with ==, a subtype test each, minutes on a first call
function _loaded_types()
    seen, types = Set{Module}(), Base.IdSet{Any}()
    function walk(mod)
        mod ∈ seen && return
        push!(seen, mod)
        for n ∈ names(mod; all=true)
            (isdefined(mod, n) && !Base.isdeprecated(mod, n)) || continue
            x = getfield(mod, n)
            x isa Module && parentmodule(x) === mod && walk(x)
            x isa Type && (U = Base.unwrap_unionall(x)) isa DataType && push!(types, U.name.wrapper)
        end
    end
    foreach(walk, Base.loaded_modules_array())
    walk(Main)
    types
end

# NEW SECTION: describe(T)

Base.@nospecializeinfer function Driver.describe(@nospecialize(T::Type{<:Union{EXTENSION_POINTS..., PHYSICS_KEYWORDS...}}))
    U = Base.unwrap_unionall(T)
    point = _extension_point(T)
    c = ModelFramework.contract(T)
    fnames(fs) = [nameof(f) for f ∈ fs]
    if isabstracttype(U)
        return (; name=string(T), extension_point=point,
            contract=c === nothing ? nothing : (required=fnames(c.required), optional=fnames(c.optional)),
            kinds=[T′ for T′ ∈ _loaded_types() if T′ <: T && !isabstracttype(Base.unwrap_unionall(T′))])
    end
    defaults = hasmethod(T, Tuple{}) ? try Driver._data(T()) catch; nothing end : nothing
    own(fs) = [(name=nameof(f), defined=_defines(f, T, point)) for f ∈ fs]
    (; name=string(nameof(T)), extension_point=point, supertype=string(nameof(supertype(U))),
        fields=[(name=n, type=string(t)) for (n, t) ∈ zip(fieldnames(U), fieldtypes(U))], defaults,
        keywords=unique!(reduce(vcat, (collect(Base.kwarg_decl(m)) for m ∈ methods(T)); init=Symbol[])),
        contract=c === nothing ? nothing : (required=own(c.required), optional=own(c.optional)))
end

# the most specific extension point of T (a key of EXTENSION_POINTS or PHYSICS_KEYWORDS), or nothing
Base.@nospecializeinfer function _extension_point(@nospecialize(T))
    points = [p for p ∈ pairs(merge(EXTENSION_POINTS, PHYSICS_KEYWORDS)) if T <: last(p)]
    isempty(points) ? nothing : first(points[argmin([count(q -> last(q) <: last(p), points) for p ∈ points])])
end

# a method of f taking T (`f(..., kind, ...)`, `f(::Type{<:Kind})` or `f(::Bound{<:Kind})`) that is not
# the extension point's default
Base.@nospecializeinfer function _defines(@nospecialize(f), @nospecialize(T), point)
    root = point === nothing ? Any : merge(EXTENSION_POINTS, PHYSICS_KEYWORDS)[point]
    # loops, not closures: a closure capturing T would be compiled for every kind
    forms = (T, Type{<:T}, Driver.Bound{<:T})
    defaults = (root, Type{<:root}, Driver.Bound{<:root})
    for m ∈ methods(f), P ∈ Base.unwrap_unionall(m.sig).parameters[2:end]
        Base.isvarargtype(P) && continue
        P = Base.rewrap_unionall(P, m.sig)
        # a method on part of T's family (Wall{<:Any,<:SVector}) counts
        for k ∈ 1:3
            _meets(forms[k], P) && !(defaults[k] <: P) && return true
        end
    end
    false
end
# Bound{<:KOmega} and Bound{<:BareMonitor} meet only in Bound{Union{}}, which binds nothing
Base.@nospecializeinfer function _meets(@nospecialize(A), @nospecialize(P))
    I = Base.unwrap_unionall(typeintersect(A, P))
    I !== Union{} && !(I isa DataType && I <: Driver.Bound && I.parameters[1] === Union{})
end
