export ReynoldsStress

struct ReynoldsStress{T<:AbstractField,T2<:AbstractField,S<:AbstractString} <: AbstractAccumulator
    field::T
    name::S
    mean::T
    mean_sq::T2
    rs::T2
    start
    stop
    every
    samples::Base.RefValue{Int}
end

"""
    ReynoldsStress(
    #required arguments
    model.momentum.U; 

    #optional keyword arguments
    start::Union{Real,Nothing},
    stop::Union{Real,Nothing},
    update_interval::Union{Real,Nothing})
Constructor to allocate memory to store the Reynolds Stress Tensor over the calculation window. Once created, should be passed to the `Configuration` object as an argument with keyword `postprocess`

# Input arguments 
- `field`, must be `model.momentum.U`

# Optional arguments
- `start::Union{Real,Nothing}` optional keyword which specifies the start of the Reynolds Stress Tensor calculation window, for **steady** simulations, this is in **iterations**, for **transient** simulations it is in **flow time**.   
- `stop::Union{Real,Nothing}` optional keyword which specifies the end iteration/time of the Reynolds Stress Tensor calculation window. Default value is the last iteration/timestep. 
- `update_interval::Union{Real,Nothing}` optional keyword which specifies how often the Reynolds Stress Tensor is updated and stored (default value is 1 i.e Reynolds Stress Tensor updates every timestep/iteration). Note that the frequency of writing the post-processed fields is specified by the `write_interval` in `Configuration`. 
"""
function ReynoldsStress(field; name::String="Reynolds_Stress", start::Union{Real,Nothing}=nothing,
        stop::Union{Real,Nothing}=nothing, update_interval::Union{Real,Nothing}=nothing)
    field isa VectorField || throw(ArgumentError("Unsupported field type: $(typeof(field))"))
    ReynoldsStress(field, name, VectorField(field.mesh), SymmetricTensorField(field.mesh),
        SymmetricTensorField(field.mesh), start, stop, update_interval, Ref(0))
end

function update!(RS::ReynoldsStress, region)
    n = _next_sample!(RS)
    current_field = RS.field
    _update_running_mean!(RS.mean.x.values, current_field.x.values, n)
    _update_running_mean!(RS.mean.y.values, current_field.y.values, n)
    _update_running_mean!(RS.mean.z.values, current_field.z.values, n)

    _update_running_mean!(RS.mean_sq.xx.values, current_field.x.values .^2,n)
    _update_running_mean!(RS.mean_sq.xy.values, current_field.x.values .* current_field.y.values,n)
    _update_running_mean!(RS.mean_sq.xz.values, current_field.x.values .* current_field.z.values,n)
    _update_running_mean!(RS.mean_sq.yy.values, current_field.y.values .^2,n)
    _update_running_mean!(RS.mean_sq.yz.values, current_field.y.values .* current_field.z.values,n)
    _update_running_mean!(RS.mean_sq.zz.values, current_field.z.values .^2,n)

    @. RS.rs.xx.values = RS.mean_sq.xx.values - RS.mean.x.values^2
    @. RS.rs.xy.values = RS.mean_sq.xy.values - RS.mean.x.values * RS.mean.y.values
    @. RS.rs.xz.values = RS.mean_sq.xz.values - RS.mean.x.values * RS.mean.z.values

    @. RS.rs.yy.values = RS.mean_sq.yy.values - RS.mean.y.values^2
    @. RS.rs.yz.values = RS.mean_sq.yz.values - RS.mean.y.values * RS.mean.z.values

    @. RS.rs.zz.values = RS.mean_sq.zz.values - RS.mean.z.values^2
    return nothing
end

outputs(RS::ReynoldsStress) = (RS.name => RS.rs,)
accumulated_fields(m::ReynoldsStress) = (Symbol(m.name) => m.rs, Symbol(m.name, :_mean) => m.mean, Symbol(m.name, :_mean_sq) => m.mean_sq)
