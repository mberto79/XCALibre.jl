# NEW SECTION: kernel views (fields without their mesh)

const _KV = KernelView

Adapt.adapt_structure(::_KV, f::ScalarField) = ScalarField(f.values, ())
Adapt.adapt_structure(::_KV, f::FaceScalarField) = FaceScalarField(f.values, ())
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

kernel_backend(f::AbstractField) = KA.get_backend(f)
kernel_backend(::Union{ConstantScalar,ConstantVector}) = nothing # carries no array

kernel_index_array(f::Union{ScalarField,FaceScalarField}) = f.values
kernel_index_array(v::Union{VectorField,FaceVectorField}) = kernel_index_array(v.x)
kernel_index_array(t::Union{TensorField,SymmetricTensorField}) = kernel_index_array(t.xx)
