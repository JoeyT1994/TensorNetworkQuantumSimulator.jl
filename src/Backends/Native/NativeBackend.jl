# TNQS's own tensors as an implementation of TensorInterface: dense, or in blocks of definite charge,
# with the signs of fermions if that is what the charges count.
module NativeBackend

using Adapt: Adapt, adapt
using LinearAlgebra: LinearAlgebra, I, diag
using Random: Random

import ..TensorInterface as TI

export Tensor, Index

include("sectors.jl")
include("index.jl")
include("layout.jl")
include("tensor.jl")
include("contract.jl")
include("factorize.jl")
include("batch.jl")

# What the fused kernels need to see of a tensor: its flat data and dimensions.
flat_data(t::Tensor) = t.data
flat_dims(t::Tensor) = leg_dims(t.legs)
stored_matrix(t::Tensor) = reshape(t.data, t.legs[1].dim, t.legs[2].dim)
on_gpu(x) = TI.batched_device(x)
on_gpu(x::LinearAlgebra.AdjOrTrans) = on_gpu(parent(x))
# On an RTX 3070, LAPACK including transfers was faster at 64 and cuSOLVER at 128.
const DEVICE_EIGEN_MINDIM = 128

include("../fused_kernels.jl")
include("../gauged_qr.jl")

end
