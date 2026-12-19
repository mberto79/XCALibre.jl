module XCALibreUnitfulExt

using XCALibre, Unitful
using XCALibre: SVector
using XCALibre.ModelFramework: SI
import XCALibre.ModelFramework: to_si, has_units
import XCALibre.Mesh: length_scale

const BASE_DIMENSIONS = (Unitful.𝐌, Unitful.𝐋, Unitful.𝐓, Unitful.𝚯, Unitful.𝐍, Unitful.𝐈, Unitful.𝐉)
const BASE_UNITS = (u"kg", u"m", u"s", u"K", u"mol", u"A", u"cd")

dimension_of(d::SI.Dimension) = prod(map(^, BASE_DIMENSIONS, d.exponents))
si_unit(d::SI.Dimension) = prod(map(^, BASE_UNITS, d.exponents))

has_units(::Unitful.AbstractQuantity) = true

function to_si(q::Unitful.AbstractQuantity, d, name)
    d isa SI.Dimension || throw(ArgumentError("$name takes no units: give it as a bare number in SI"))
    unit(q) == NoUnits && d != SI.dimensionless && throw(ArgumentError( # a bare number promoted among quantities
        "$name mixes quantities and bare numbers: give every component with units, e.g. `[10, 0, 0]u\"m/s\"`"))
    dimension(q) == dimension_of(d) || throw(ArgumentError("$name is given in $(unit(q)), which is not a unit of " *
        "$d$(_hint(q, d))"))
    ustrip(Float64, si_unit(d), q) # °C and °F to K too: Unitful converts affine units
end
_hint(q, d) = d == SI.kinematic_pressure && dimension(q) == dimension_of(SI.pressure) ?
    " (kinematic pressure: divide by the density)" : ""

# functions run inside kernels, so they must return SI numbers: a sample call finds one that returns quantities
function to_si(f::Function, d, name)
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

function length_scale(u::Unitful.Units, scale)
    dimension(u) == Unitful.𝐋 || throw(ArgumentError("the mesh `unit=$u` is not a length"))
    scale == 1 || throw(ArgumentError("give the mesh `unit` or `scale`, not both"))
    ustrip(Float64, u"m", 1u)
end

end
