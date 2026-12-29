import TNQSTensors
import LinearAlgebra
using TNQSTensors: TensorInterface, Tensor, Index
using .TensorInterface: apply, factorize_svd, truncated_svd

contract(a::Tensor, b::Tensor) = a * b
contract(a::Tensor, b::Tensor, c::Tensor) = a * b * c
contract(ts::AbstractVector; sequence = nothing) = TensorInterface.contract(ts; sequence)

# Gate and gauge updates only need an isometry and its complementary factor.
reduced_split(t, rows) = LinearAlgebra.qr(t, rows; matrix_qr = TensorInterface.isometric_split)
