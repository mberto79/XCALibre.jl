const PartedField = Union{VectorField,FaceVectorField,NodeVectorField,TensorField,SymmetricTensorField,NodeTensorField,StateField}
# constants and lazy views (Sqr, Dev, ...) carry no array of their own
kernel_backend(::AbstractField) = nothing
kernel_backend(f::Union{ScalarField,FaceScalarField,NodeScalarField}) = KA.get_backend(f.values)
kernel_backend(f::PartedField) = kernel_backend(first(parts(f)))

kernel_index_array(f::Union{ScalarField,FaceScalarField,NodeScalarField}) = f.values
kernel_index_array(f::PartedField) = kernel_index_array(first(parts(f)))
