module XCALibreUnitfulExt

using XCALibre, Unitful
using XCALibre: SVector
using XCALibre.ModelFramework: SI, log_temperature
using XCALibre.Discretise: XCALibreUserFunctor
import XCALibre.ModelFramework: to_si, has_units, si_dimension, with_units
import XCALibre.Mesh: length_scale

const BASE_DIMENSIONS = (Unitful.𝐌, Unitful.𝐋, Unitful.𝐓, Unitful.𝚯, Unitful.𝐍, Unitful.𝐈, Unitful.𝐉)
const BASE_UNITS = (u"kg", u"m", u"s", u"K", u"mol", u"A", u"cd")

dimension_of(d::SI.Dimension) = prod(map(^, BASE_DIMENSIONS, d.exponents))
# named where SI names it (N, Pa), else a product of base units
si_unit(d::SI.Dimension) = (i = findfirst(n -> n[1] == d, SI.names); i === nothing ? prod(map(^, BASE_UNITS, d.exponents)) :
    uparse(SI.names[i][2]))
with_units(x::Union{Real,AbstractArray{<:Real}}, d::SI.Dimension) = x*si_unit(d)

# a bare number promoted among quantities (`[1u"m", 0, 0]`) has NoUnits: it counts as bare
has_units(q::Unitful.AbstractQuantity) = unit(q) != NoUnits
const BASE_NAMES = (:Mass, :Length, :Time, :Temperature, :Amount, :Current, :Luminosity)
function si_dimension(q::Unitful.AbstractQuantity)
    has_units(q) || return nothing
    powers = Dict(typeof(d).parameters[1] => d.power for d ∈ typeof(dimension(q)).parameters[1])
    all(isinteger, values(powers)) || throw(ArgumentError("$(unit(q)) has a fractional power"))
    SI.Dimension(map(n -> Int(get(powers, n, 0)), BASE_NAMES))
end

function to_si(q::Unitful.AbstractQuantity, d, name)
    has_units(q) || return to_si(ustrip(q), d, name)
    D = SI.dimension(d)
    D isa SI.Dimension || throw(ArgumentError("$name takes no units: give it as a bare number in SI"))
    dimension(q) == dimension_of(D) || throw(ArgumentError("$name is given in $(unit(q)), which is not a unit of " *
        "$D$(_hint(q, D))"))
    d isa SI.Difference && q isa Unitful.AffineQuantity && throw(ArgumentError(
        "$name is a difference: give it in K, not $(unit(q))"))
    d == SI.temperature && log_temperature(name, true)
    ustrip(Float64, si_unit(D), q) # °C and °F to K too: Unitful converts affine units
end
_hint(q, d) = dimension(q) == dimension_of(d*SI.density) ? " (a quantity per unit mass: divide by the density)" : ""

# functions run inside kernels, so they must return SI numbers: a sample call finds one that returns quantities
function returns_si(f, name)
    x = SVector(0.0, 0.0, 0.0)
    # the sample looks only for quantities: any other failure is the kernel's to report
    r = try
        applicable(f, x, 0.0, 1) ? f(x, 0.0, 1) : applicable(f, x) ? f(x) : nothing
    catch
        nothing
    end
    has_units(r) && throw(ArgumentError("$name is a function that returns quantities ($r): functions run inside " *
        "kernels, so return SI numbers (`ustrip`)"))
    f
end
to_si(f::Function, d, name) = returns_si(f, name)
to_si(f::XCALibreUserFunctor, d, name) = returns_si(invoke(to_si, Tuple{Any,Any,Any}, f, d, name), name)

function length_scale(u::Unitful.Units, scale)
    dimension(u) == Unitful.𝐋 || throw(ArgumentError("the mesh `unit=$u` is not a length"))
    scale == 1 || throw(ArgumentError("give the mesh `unit` or `scale`, not both"))
    ustrip(Float64, u"m", 1u)
end
length_scale(q::Unitful.AbstractQuantity, scale) = length_scale(unit(q), scale)*ustrip(q)

end
