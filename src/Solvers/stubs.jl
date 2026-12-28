# stubs while the algorithms are converted

export FilmPISO

"""
    FilmPISO(; inner_loops=2, max_capillary_courant=1.0, h_floor=1e-15)

The thickness and velocity of an `EFM` flow, coupled by `inner_loops` correctors per step. `h` is convected by its scheme, `LUST()` for
`Linear()`, under which it is free to oscillate from cell to cell. The step is at most
`max_capillary_courant` of that in which a capillary wave crosses a cell; `h_floor`: the least thickness (m) the wall friction
divides by.
"""
@kwdef struct FilmPISO{C,L} <: AbstractAlgorithm
    inner_loops::Int = 2
    max_capillary_courant::C = 1.0
    h_floor::L = InSI(1e-15)
end
units(::Type{<:FilmPISO}) = (h_floor=SI.distance,)

built_on(::Type{<:FilmPISO}) = :flow
accepts(::Type{<:FilmPISO}, flow) = flow isa EFM
default_algorithm(::EFM, ::Transient) = FilmPISO()
supports(::Type{<:FilmPISO}, ::SteadyState) = false
closes_pass(::Type{<:FilmPISO}) = true
# the wetting field is written after the film's fields
output_fields(solver::Bound{<:FilmPISO}, fields) = [fields; :w => solver.w]

