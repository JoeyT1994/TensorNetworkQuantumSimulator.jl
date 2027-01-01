import TNQSTensors
import LinearAlgebra
using TNQSTensors: TensorInterface, Tensor, Index
using .TensorInterface: apply, factorize_svd, truncated_svd

# The tensors of a network, or the site indices it is built on, decide which library does the work.
# The ITensors extension adds its types to the functions in this file and to `TensorInterface`.
is_tensor(t) = false
is_tensor(::Tensor) = true
tensor_type(::Type{Index}) = Tensor
index_type(::Type{Tensor}) = Index
tensor_type(I::Type) = throw(ArgumentError("Expected site indices of one library, got indices of type $I."))
index_type(T::Type) = throw(ArgumentError("Expected tensors of one library, got tensors of type $T."))
tensor_type(siteinds::AbstractDictionary) = tensor_type(eltype(eltype(siteinds)))
index_type(siteinds::AbstractDictionary) = eltype(eltype(siteinds))

mixed_tensors(A, B) = throw(ArgumentError("Cannot mix $A and $B. Convert one with `ITensors.ITensor(t)` or `TensorNetworkQuantumSimulator.Tensor(t)`."))
check_tensor(T::Type, t) = t isa T ? t : mixed_tensors(T, typeof(t))

# The index type of states built without site indices
const DEFAULT_INDEX_TYPE = Ref{Type}(Index)
backend_index_type(::Val{:tnqstensors}) = Index
backend_index_type(::Val{B}) where {B} = throw(ArgumentError(B === :itensor ?
    "Load ITensors before `set_tensor_backend!(:itensor)`." : "Unknown tensor backend $(repr(B)). Choose :tnqstensors or :itensor."))

"""
    set_tensor_backend!(backend::Symbol)

Choose the tensors that new states are built from: `:tnqstensors` (the default) or `:itensor`, which
needs `import ITensors`. Call it once, before building anything. Existing states keep their tensors.
"""
function set_tensor_backend!(backend::Symbol)
    DEFAULT_INDEX_TYPE[] = backend_index_type(Val(backend))
    return backend
end

fresh_index(::Type{Index}, d; kwargs...) = TensorInterface.new_index(d; kwargs...)

contract(a::Tensor, b::Tensor) = a * b
contract(a, b) = mixed_tensors(typeof(a), typeof(b))
contract(a, b, c) = contract(contract(a, b), c)
contract(ts::AbstractVector; sequence = nothing) = TensorInterface.contract(ts; sequence)

tensor_qr(t::Tensor, left; kwargs...) = LinearAlgebra.qr(t, left; kwargs...)
tensor_svd(t::Tensor, left; kwargs...) = LinearAlgebra.svd(t, left; kwargs...)
tensor_factorize(t::Tensor, left; kwargs...) = LinearAlgebra.factorize(t, left; kwargs...)
tensor_eigen(t::Tensor, args...; kwargs...) = LinearAlgebra.eigen(t, args...; kwargs...)

# Gate and gauge updates only need an isometry and its complementary factor.
reduced_split(t::Tensor, rows) = LinearAlgebra.qr(t, rows; matrix_qr = TensorInterface.isometric_split)
