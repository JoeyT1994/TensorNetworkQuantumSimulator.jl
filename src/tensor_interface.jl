"""
Operations that TNQS algorithms use to construct, transform and contract tensors.
The selected backend implements these operations for its tensor and index types.
See `docs/src/tensor_interface.md` for the conventions used in TNQS.
"""
module TensorInterface

using LinearAlgebra: LinearAlgebra

# Algorithm selection
"""
    Algorithm{Alg, Kwargs}

Lightweight dispatch token for algorithm selection: `Algorithm("bp"; maxiter = 5)` creates
`Algorithm{:bp}` carrying its keyword arguments; `Algorithm"bp"` is the type for use in
method signatures.
"""
struct Algorithm{Alg, Kwargs <: NamedTuple}
    kwargs::Kwargs
end
Algorithm{Alg}(kwargs::NamedTuple) where {Alg} = Algorithm{Alg, typeof(kwargs)}(kwargs)
Algorithm(alg::Union{String, Symbol}; kwargs...) = Algorithm{Symbol(alg)}(values(kwargs))
Algorithm(alg::Algorithm) = alg

macro Algorithm_str(s)
    return :(Algorithm{$(QuoteNode(Symbol(s)))})
end

function Base.show(io::IO, alg::Algorithm{Alg}) where {Alg}
    print(io, "Algorithm\"", Alg, "\"(", alg.kwargs, ")")
    return nothing
end

# Backend methods live in src/Backends. Ordinary linear algebra uses Julia's
# generics (qr, svd, eigen, etc.) and returns the factors first.
for f in [
        # index queries
        :inds, :commonind, :commoninds, :uniqueinds, :unioninds, :noncommonind,
        :noncommoninds, :hascommoninds, :dim, :plev, :tags, :isgraded,
        # index/tensor transforms
        :dag, :prime, :noprime, :sim, :replaceind, :replaceinds,
        # construction
        :new_index, :from_array, :random_tensor, :onehot, :delta, :dense,
        :combiner, :combinedind, :directsum,
        # contraction / evaluation
        :contract, :scalar, :apply, :inner,
        # diagonal ops
        :map_diag,
        # storage / type queries
        :datatype, :array,
    ]
    @eval function $f end
end

"""
    same_space(i, j)

Whether indices `i` and `j` have interchangeable spaces, including sector structure
and direction. Index identities, prime levels and tags may differ.
"""
function same_space end

"""
    to_cpu(t[, T])

Return an array or tensor on the CPU. For tensors, preserve the indices and
optionally change the scalar type to `T`.
"""
to_cpu(a::Array) = a
to_cpu(a::AbstractArray) = Array(a)

# A backend that supports double precision on the device can promote there.
eigen_input(t, T) = to_cpu(t, T)

"""
    matrix(t, rows, cols)

Return a matrix on the device of `t` with axes ordered as `rows...` then `cols...`.
Within each group the first index varies fastest. Together the two groups must
contain every index exactly once. The returned matrix may share storage with `t`.
"""
function matrix end

"""
    diagonal(t)

Return the diagonal of a two-index tensor as a vector on the same device.
"""
function diagonal end

"""
    factorize_svd(t, left; kwargs...)

Split `t` across `left` and its complement. Return `(L, R, S, error)` where
`L * R` is the approximation, `S` holds the retained singular values and `error`
is the local truncation error. With `ortho = "none"`, the two factors each
absorb a square root of `S`.
"""
function factorize_svd end

"""
    truncated_svd(t, left; trunc)

Return `(U, S, V)` with `U * S * V` the approximation selected by `trunc`.
The diagonal singular-value tensor `S` is a separate factor.
"""
function truncated_svd end

# Backends extend the existing Base function.
const truncate = Base.truncate

# Plain numbers and arrays, for type-promotion utilities.
function scalartype end
scalartype(x) = scalartype(typeof(x))
scalartype(T::Type{<:Number}) = T
scalartype(::Type{<:AbstractArray{T}}) where {T} = T
datatype(A::AbstractArray) = typeof(A)

# Some backends return full contractions as raw numbers.
scalar(x::Number) = x

# Truncation strategies
"""
    TruncationStrategy(maxdim, rtol, degtol)

Truncation rule for [`truncated_svd`](@ref). Keep at most `maxdim` singular values,
drop those at or below `rtol · s₁` and reduce the rank while the gap across the cut
is at most `degtol · s_k`. [`kept_count`](@ref) keeps at least one value.
"""
struct TruncationStrategy
    maxdim::Int
    rtol::Float64
    degtol::Float64
end
"""
    truncation_strategy(; maxdim, rtol = 0.0, degtol = 0.0)

Construct a [`TruncationStrategy`](@ref) from a rank limit and relative tolerances.
"""
truncation_strategy(; maxdim::Integer, rtol::Real = 0.0, degtol::Real = 0.0) =
    TruncationStrategy(Int(maxdim), Float64(rtol), Float64(degtol))

"""
    kept_count(s, trunc::TruncationStrategy)

How many of the singular values `s` (sorted by decreasing magnitude) `trunc` keeps; at least one.
"""
function kept_count(s::AbstractVector{<:Real}, st::TruncationStrategy)
    n = length(s)
    k = min(st.maxdim, n)
    while k > 1 && s[k] ≤ st.rtol * s[1]
        k -= 1
    end
    while k > 1 && k < n && abs(s[k] - s[k + 1]) ≤ st.degtol * abs(s[k])
        k -= 1
    end
    return k
end

# Optional kernels
"""
    fused_gauged_qr(ψ, right, envs, cutoff)

Weight the external legs of `ψ` by the square roots of their environments
and split by QR with `right` on R. Undo the weights on Q using pseudo-inverses,
discarding environment eigenvalues at or below `cutoff` in magnitude.
Return `(Q, R)` or `nothing` for the generic tensor implementation.
"""
fused_gauged_qr(ψ, right, envs, cutoff) = nothing

"""
    fused_norm_message(ψ, sinds, incoming)

Optional fused double-layer BP kernel: the outgoing message on the one bond of `ψ` not covered by
the `incoming` (b, b′) messages, i.e. `contract([incoming; ψ; ψ̄])` with ket and bra sharing the
site indices `sinds` and the bra's virtual legs primed, without forming the double-layer tensor.
"""
fused_norm_message(ψ, sinds, incoming) = nothing

"""
    fused_norm_scalar(ψ, sinds, incoming, ops)

Optional fused single-vertex closure: the scalar `contract([incoming; ψ; ops; ψ̄])`, where `ops`
are (s′, s) operators on site legs `s ∈ sinds` (empty for the norm).
"""
fused_norm_scalar(ψ, sinds, incoming, ops) = nothing

"""
    with_kernel_workspace(f)

Run `f()` with the fused kernels sharing one set of scratch buffers across calls (e.g. a BP
sweep). On return the workspace is held only weakly: the next scope reuses it unless a GC has
collected it in between, so buffers are never kept alive past a GC. Nested scopes share the
outermost workspace.
"""
function with_kernel_workspace(f)
    tls = task_local_storage()
    haskey(tls, :tnqs_kernel_workspace) && return f()
    last = get(tls, :tnqs_kernel_workspace_last, WeakRef()).value
    workspace = last === nothing ? Dict{Any, Any}() : last
    tls[:tnqs_kernel_workspace_last] = WeakRef(workspace)
    return task_local_storage(f, :tnqs_kernel_workspace, workspace)
end

# The current scope's workspace (a Dict for the backend's kernels to pool buffers in), or nothing.
kernel_workspace() = get(task_local_storage(), :tnqs_kernel_workspace, nothing)

# Batched kernels
"""
    wrap_array(A, legs)

A tensor with indices `legs` that takes ownership of the array `A` without copying it.
"""
function wrap_array end

"""
    batched_device(A)

Whether arrays like `A` live on a device where one batched call over many small matrices is much
cheaper than one call per matrix. Batched gate layers and batched belief propagation are the
default exactly for such arrays.
"""
batched_device(A) = false

"""
    free_memory(A)

The memory in bytes still available on the device that holds `A`.
"""
free_memory(A) = Int(Sys.free_memory())

"""
    release!(A)

Give the memory of the array `A` back to its device now rather than at the next garbage
collection. `A` must not be used afterwards; other arrays sharing its memory stay valid.
"""
release!(A) = nothing

"""
    batched_mul(tA, tB, A, B)

The products `op(A[:, :, k]) * op(B[:, :, k])` for every `k`, as one three-dimensional array.
`tA` and `tB` are `'N'`, `'T'` or `'C'`, as in BLAS.
"""
function batched_mul(tA::Char, tB::Char, A::AbstractArray{T, 3}, B::AbstractArray{T, 3}) where {T}
    op(t, X) = t == 'N' ? X : t == 'T' ? transpose(X) : X'
    nb = size(A, 3)
    rows = size(A, tA == 'N' ? 1 : 2)
    cols = size(B, tB == 'N' ? 2 : 1)
    C = similar(A, rows, cols, nb)
    threaded_slices(nb) do k
        LinearAlgebra.mul!(view(C, :, :, k), op(tA, view(A, :, :, k)), op(tB, view(B, :, :, k)))
    end
    return C
end

"""
    batched_qr!(X)

Householder QR of every slice `X[:, :, k]` in place, as LAPACK's `geqrf!` leaves it. Returns the
reflector scalars on the CPU, one column per slice.
"""
function batched_qr!(X::AbstractArray{T, 3}) where {T}
    tau = zeros(T, min(size(X, 1), size(X, 2)), size(X, 3))
    threaded_slices(size(X, 3)) do k
        LinearAlgebra.LAPACK.geqrf!(view(X, :, :, k), view(tau, :, k))
    end
    return tau
end

"""
    threaded_slices(f, n)

Run `f(k)` for `k = 1:n` on all Julia threads, with BLAS held to one thread meanwhile: the work
per slice is small, so the slices are the better place to spend the threads.
"""
function threaded_slices(f, n::Integer)
    if Threads.nthreads() == 1 || n < 2
        foreach(f, 1:n)
        return nothing
    end
    blas_threads = LinearAlgebra.BLAS.get_num_threads()
    LinearAlgebra.BLAS.set_num_threads(1)
    try
        Threads.@threads for k in 1:n
            f(k)
        end
    finally
        LinearAlgebra.BLAS.set_num_threads(blas_threads)
    end
    return nothing
end

export Algorithm, @Algorithm_str

end
