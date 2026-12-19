# constants and lazy views (Sqr, Dev, ...) carry no array of their own
kernel_backend(::AbstractField) = nothing
kernel_backend(f::Union{ScalarField,FaceScalarField,NodeScalarField}) = KA.get_backend(f.values)
kernel_backend(f::Union{VectorField,FaceVectorField,NodeVectorField}) = kernel_backend(f.x)
kernel_backend(f::Union{TensorField,SymmetricTensorField,NodeTensorField}) = kernel_backend(f.xx)

kernel_index_array(f::Union{ScalarField,FaceScalarField,NodeScalarField}) = f.values
kernel_index_array(v::Union{VectorField,FaceVectorField,NodeVectorField}) = kernel_index_array(v.x)
kernel_index_array(t::Union{TensorField,SymmetricTensorField,NodeTensorField}) = kernel_index_array(t.xx)
