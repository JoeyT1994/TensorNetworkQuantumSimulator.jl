# Batched kernels on CUDA devices: with CUDA.jl loaded, gate layers and belief propagation on a
# CUDA state run one cuBLAS call per batch of site tensors.
module TensorNetworkQuantumSimulatorCUDAExt

using CUDA: CUDA, CuArray
using LinearAlgebra: BlasFloat
import TensorNetworkQuantumSimulator.TensorInterface as TI

TI.batched_device(::CuArray) = true
TI.release!(A::CuArray) = CUDA.unsafe_free!(A)

# Memory the pool holds but no array uses is available too.
TI.free_memory(::CuArray) = Int(CUDA.free_memory()) + Int(something(CUDA.cached_memory(), 0))

function TI.batched_mul(tA::Char, tB::Char, A::CuArray{T, 3}, B::CuArray{T, 3}) where {T <: BlasFloat}
    return CUDA.CUBLAS.gemm_strided_batched(tA, tB, A, B)
end

function TI.batched_qr!(X::CuArray{T, 3}) where {T <: BlasFloat}
    tau, _ = CUDA.CUBLAS.geqrf_batched!([view(X, :, :, k) for k in axes(X, 3)])
    return Array(reduce(hcat, tau))
end

end
