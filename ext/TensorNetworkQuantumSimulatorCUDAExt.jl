# Batched kernels on CUDA devices: with CUDA.jl loaded, gate layers and belief propagation on a
# CUDA state run one cuBLAS call per batch of site tensors.
module TensorNetworkQuantumSimulatorCUDAExt

using CUDA: CUDA, CuArray
using LinearAlgebra: BlasFloat
import TensorNetworkQuantumSimulator.TensorInterface as TI

TI.batched_device(::CuArray) = true
# similar(::CuArray, ...) allocates in the active CUDA context.
TI.device_key(::CuArray) = (CuArray, CUDA.context())
TI.release!(A::CuArray) = CUDA.unsafe_free!(A)

function TI.parallel_for(f::F, ::CuArray, n, args...) where {F}
    n == 0 || CUDA.@cuda threads = min(n, 256) blocks = cld(n, 256) call_for_thread(f, n, args...)
    return
end
function call_for_thread(f::F, n, args...) where {F}
    k = (Int(CUDA.blockIdx().x) - 1) * CUDA.blockDim().x + CUDA.threadIdx().x
    k <= n && f(k, args...)
    return
end

# Memory the pool holds but no array uses is available too.
TI.free_memory(::CuArray) = Int(CUDA.free_memory()) + Int(something(CUDA.cached_memory(), 0))

# The factors 1 and 0 of a product. CUDA.jl uploads numbers at every call, so newer versions get them as
# arrays that stay on the device.
const FACTORS = Dict{Any, Any}()
const FACTORS_LOCK = ReentrantLock()
function factors(::Type{T}) where {T}
    return @lock FACTORS_LOCK get!(FACTORS, (CUDA.context(), T)) do
        arrays = Tuple{Char, Char, CuArray{T, 1}, CuArray{T, 2}, CuArray{T, 2}, CuArray{T, 1}, CuArray{T, 2}}
        hasmethod(CUDA.CUBLAS.gemm!, arrays) ? (CuArray([one(T)]), CuArray([zero(T)])) : (one(T), zero(T))
    end
end
function TI.matrix_mul!(C::CuArray{T, 2}, A::CuArray{T, 2}, B::CuArray{T, 2}) where {T <: BlasFloat}
    α, β = factors(T)
    return CUDA.CUBLAS.gemm!('N', 'N', α, A, B, β, C)
end

# cuBLAS is up to ten times slower than the device when the summed index is much longer than the others,
# as when a message is closed. It is then split into pieces, whose products are summed.
function TI.batched_mul!(C::CuArray{T, 3}, tA::Char, tB::Char, A::CuArray{T, 3}, B::CuArray{T, 3}) where {T <: BlasFloat}
    α, β = factors(T)
    len = piece_length(size(A, tA == 'N' ? 2 : 1), max(size(C, 1), size(C, 2)))
    size(C, 3) > 1 && len > 0 || return CUDA.CUBLAS.gemm_strided_batched!(tA, tB, α, A, B, β, C)
    if tA == 'N' && tB != 'N'
        return mul_in_pieces!(C, tB, A, B, len)
    elseif tA != 'N' && tB == 'N' && 4 * (sizeof(A) + sizeof(B)) <= TI.free_memory(A)
        # pieces are contiguous only if the summed index comes last
        X, Y = permutedims(A, (2, 1, 3)), permutedims(B, (2, 1, 3))
        mul_in_pieces!(C, tA, X, Y, len)
        foreach(TI.release!, (X, Y))
        return tA == 'C' ? conj!(C) : C
    end
    return CUDA.CUBLAS.gemm_strided_batched!(tA, tB, α, A, B, β, C)
end

# The divisor of n closest to 128, or 0 if it is not worth splitting
function piece_length(n, other)
    n >= 1024 && n >= 8 * other || return 0
    lens = filter(d -> n % d == 0, 64:512)
    return isempty(lens) ? 0 : argmin(d -> abs(log(d / 128)), lens)
end
function mul_in_pieces!(C::CuArray{T, 3}, tB, A, B, len) where {T}
    m, k, count = size(C)
    pieces = size(A, 2) ÷ len
    α, β = factors(T)
    P = CuArray{T, 3}(undef, m, k, pieces * count)
    CUDA.CUBLAS.gemm_strided_batched!('N', tB, α, reshape(A, m, len, :), reshape(B, k, len, :), β, P)
    sum!(reshape(C, m * k, 1, count), reshape(P, m * k, pieces, count))
    TI.release!(P)
    return C
end

# cuBLAS squares the norm of what is left of a column. In single precision that underflows when columns
# are nearly dependent, and the factors are silently wrong, so the factorisation is always in double.
function TI.batched_qr!(X::CuArray{T, 3}) where {T <: Union{Float32, ComplexF32}}
    wide = convert.(promote_type(T, Float64), X)
    tau = TI.batched_qr!(wide)
    X .= wide
    TI.release!(wide)
    return convert(Matrix{T}, tau)
end
# In double precision only columns that vanish entirely underflow. LAPACK takes over what they spoil.
function TI.batched_qr!(X::CuArray{T, 3}) where {T <: Union{Float64, ComplexF64}}
    original = copy(X)
    factored, _ = CUDA.CUBLAS.geqrf_batched!([view(X, :, :, k) for k in axes(X, 3)])
    tau = Array(reduce(hcat, factored))
    # a spoiled column leaves its mark on R as well, even where its own scalar is finite
    top = Array(sum(abs, view(X, 1:size(tau, 1), :, :); dims = (1, 2)))
    spoiled = [k for k in axes(X, 3) if !isfinite(top[k]) || !all(isfinite, view(tau, :, k))]
    if !isempty(spoiled)
        slices = Array(original[:, :, spoiled])
        tau[:, spoiled] = TI.batched_qr!(slices)
        X[:, :, spoiled] = CuArray(slices)
    end
    TI.release!(original)
    return tau
end

end
