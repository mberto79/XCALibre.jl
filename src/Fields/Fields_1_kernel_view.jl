# NEW SECTION: kernel views (fields without their mesh)

const _KV = KernelView

Adapt.adapt_structure(::_KV, f::ScalarField) = ScalarField(f.values, ())
Adapt.adapt_structure(::_KV, f::FaceScalarField) = FaceScalarField(f.values, ())
Adapt.adapt_structure(::_KV, f::NodeScalarField) = NodeScalarField(f.values, ())
Adapt.adapt_structure(a::_KV, v::NodeVectorField) = NodeVectorField(adapt(a, v.x), adapt(a, v.y), adapt(a, v.z), ())
Adapt.adapt_structure(a::_KV, t::NodeTensorField) = NodeTensorField((adapt(a, getfield(t, i)) for i ∈ 1:9)..., ())
Adapt.adapt_structure(a::_KV, v::VectorField) =
    VectorField(adapt(a, v.x), adapt(a, v.y), adapt(a, v.z), ())
Adapt.adapt_structure(a::_KV, v::FaceVectorField) =
    FaceVectorField(adapt(a, v.x), adapt(a, v.y), adapt(a, v.z), ())
Adapt.adapt_structure(a::_KV, t::TensorField) = TensorField(
    adapt(a, t.xx), adapt(a, t.xy), adapt(a, t.xz),
    adapt(a, t.yx), adapt(a, t.yy), adapt(a, t.yz),
    adapt(a, t.zx), adapt(a, t.zy), adapt(a, t.zz), ())
Adapt.adapt_structure(a::_KV, t::SymmetricTensorField) = begin
    xx, xy, xz = adapt(a, t.xx), adapt(a, t.xy), adapt(a, t.xz)
    yy, yz, zz = adapt(a, t.yy), adapt(a, t.yz), adapt(a, t.zz)
    SymmetricTensorField(xx, xy, xz, xy, yy, yz, xz, yz, zz, ())
end

# constants and lazy views (Sqr, Dev, ...) carry no array of their own
kernel_backend(::AbstractField) = nothing
kernel_backend(f::Union{ScalarField,FaceScalarField,NodeScalarField}) = KA.get_backend(f.values)
kernel_backend(f::Union{VectorField,FaceVectorField,NodeVectorField}) = kernel_backend(f.x)
kernel_backend(f::Union{TensorField,SymmetricTensorField,NodeTensorField}) = kernel_backend(f.xx)

kernel_index_array(f::Union{ScalarField,FaceScalarField,NodeScalarField}) = f.values
kernel_index_array(v::Union{VectorField,FaceVectorField,NodeVectorField}) = kernel_index_array(v.x)
kernel_index_array(t::Union{TensorField,SymmetricTensorField,NodeTensorField}) = kernel_index_array(t.xx)
