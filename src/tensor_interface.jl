"""
Operations that TNQS algorithms use to construct, transform and contract tensors.
The native tensor library implements these operations for Tensor and Index.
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
        :new_index, :charge_leg, :from_array, :random_tensor, :onehot, :delta, :dense,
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
    ungraded(t)

The tensor or index without its symmetry: every entry stored, on legs without charges.
"""
ungraded(x) = x

"""
    charges(i)

The charge of every basis state of the graded index `i`, in order.
"""
function charges end

"""
    symmetry(i)

The name of the symmetry whose charges the index `i` carries, or `nothing`.
"""
symmetry(i) = nothing

"""
    reduce_charge(symmetry, q)

The charge `q` as the indices of a symmetry give it, such as 0 or 1 for a parity.
"""
function reduce_charge end

"""
    is_fermionic(x)

Whether the index or tensor `x` has fermionic states, so that the order of its legs matters.
"""
is_fermionic(x) = false

"""
    twist(t, is)

`t` with its sign changed wherever the states on the legs `is` hold an odd number of fermions.
"""
twist(t, is) = t

"""
    outward(t, is)

Those of the legs `is` along which charge flows out of `t`. Without a symmetry there are none.
"""
outward(t, is) = eltype(is)[]

"""
    metric_dag(t, is; inverse = false)

The bra of `t`, for closing its legs `is` with their own scalar product. If `ts` is a network whose
open legs are the `is` of all its tensors, contracting it with `metric_dag.(ts, is)` gives its squared
norm. With fermions that differs from the contraction with its bra by the parity of some legs.

Isometries `Q`, with a new leg, that project a network onto `is` by `Q * (Q† * t)` have
`Q† = metric_dag(Q, is)`, and `inverse` recovers `Q` from `Q†`.
"""
metric_dag(t, is; inverse = false) = dag(t)

"""
    basis_projector(i, k)

The bra of basis state `k` of the site index `i`. If `i` is graded, a charge leg of its own takes the
charge of that state out of a projected tensor.
"""
basis_projector(i, k) = onehot(i => k)

"""
    link_index(before, after, maxdim; tags, oversample = 1)

A graded index `l` for joining two parts of a tensor network with the open legs `before` and `after`,
such that a part with the legs `[before; dag(l)]` and one with `[l; after]` conserve charge. Every
charge gets the dimension of a lossless link if that is at most `maxdim` in total. Otherwise about
`oversample * maxdim` states are shared among the charges in proportion to those dimensions.
"""
function link_index end

"""
    gram(m)

The message or density matrix `m`, between legs `i` of a ket and `i′` of its bra, as a positive
operator: contracting a ket with its own bra gives one up to the fermion parity of the legs that
point out of the ket. Applying `gram` again returns `m`.
"""
gram(m) = m

"""
    is_charge_leg(i)

Whether `i` is the one-dimensional leg that carries the total charge of a state, as made by
`charge_leg(n)`. It is not a site index, and it has no primed copy.
"""
is_charge_leg(i) = false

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
    from_matrix(M, outs, ins)

The tensor `t` with `matrix(t, outs, dag.(ins)) == M`, on the legs `outs` and `dag.(ins)`. Entries that
break a symmetry of the legs are dropped, so `M` can carry rounding errors.
"""
from_matrix(M, outs, ins) = from_array(reshape(M, dim(collect(outs)), dim(collect(ins))), collect(outs), collect(ins))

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

# Array, CuArray, etc., independent of the element type and rank.
storage_family(::Type{A}) where {A} = Base.typename(A).wrapper

# Cache keys for buffers and index tables allocated with similar(ref, ...).
# Device backends include the context in which that allocation will live.
device_key(ref) = storage_family(typeof(ref))

# Some backends return full contractions as raw numbers.
scalar(x::Number) = x

# Truncation strategies
# Apply the bond dimension limit first. Then discard as much of the tail as
# the relative weight cutoff allows, retaining at least mindim values.
function kept_singular_values(s::AbstractVector{<:Real}, maxdim, cutoff, mindim = nothing)
    k = min(length(s), something(maxdim, length(s)))
    k >= 1 || throw(ArgumentError("An SVD must keep at least one singular value."))
    isnothing(cutoff) || cutoff >= 0 || throw(ArgumentError("cutoff must be nonnegative."))
    k == length(s) && isnothing(cutoff) && return k, 0.0

    # Scale before squaring so a change of overall amplitude cannot overflow
    # the weights or round the entire spectrum to zero.
    scale = maximum(s)
    isfinite(scale) || throw(DomainError(scale, "Expected finite singular values."))
    lower = max(1, something(mindim, 1))
    if iszero(scale)
        return isnothing(cutoff) ? k : min(k, lower), 0.0
    end
    weight(x) = abs2(x / scale)
    total = sum(weight, s)
    discarded = sum(weight, @view(s[(k + 1):end]); init = zero(total))
    if !isnothing(cutoff)
        while k > lower && discarded + weight(s[k]) <= cutoff * total
            discarded += weight(s[k])
            k -= 1
        end
    end
    return k, discarded / total
end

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
    function TruncationStrategy(maxdim, rtol, degtol)
        maxdim > 0 || throw(ArgumentError("maxdim must be positive."))
        rtol >= 0 && degtol >= 0 || throw(ArgumentError("Truncation tolerances must be nonnegative."))
        return new(maxdim, rtol, degtol)
    end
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
    rows = size(A, tA == 'N' ? 1 : 2)
    cols = size(B, tB == 'N' ? 2 : 1)
    return batched_mul!(similar(A, rows, cols, size(A, 3)), tA, tB, A, B)
end

"""
    batched_mul!(C, tA, tB, A, B)

[`batched_mul`](@ref) into the array `C`.
"""
function batched_mul!(C::AbstractArray{T, 3}, tA::Char, tB::Char, A::AbstractArray{T, 3}, B::AbstractArray{T, 3}) where {T}
    op(t, X) = t == 'N' ? X : t == 'T' ? transpose(X) : X'
    threaded_slices(size(A, 3)) do k
        LinearAlgebra.mul!(view(C, :, :, k), op(tA, view(A, :, :, k)), op(tB, view(B, :, :, k)))
    end
    return C
end

"""
    matrix_mul!(C, A, B)

The matrix product `A * B` into `C`.
"""
matrix_mul!(C, A, B) = LinearAlgebra.mul!(C, A, B)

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

# From the leading rows of a factored slice, the reflector overlaps `S = VᴴV` and the reflector
# scalars `τ`: the factor R, and K with Q = [I; 0] - V K (the compact WY form, as LAPACK's larft).
function qr_factors(top::AbstractMatrix{W}, S, τ) where {W}
    r = size(top, 1)
    R = LinearAlgebra.triu(top)
    V1 = LinearAlgebra.tril(top[:, 1:r], -1) + LinearAlgebra.I
    Tm = zeros(W, r, r)
    for i in 1:r
        Tm[i, i] = τ[i]
        i > 1 && (Tm[1:(i - 1), i] = -τ[i] * (LinearAlgebra.UpperTriangular(Tm[1:(i - 1), 1:(i - 1)]) * S[1:(i - 1), i]))
    end
    return R, Tm * V1'
end

# The reflectors V of factored slices, as the unit lower trapezoids they are stored in
function reflectors(A::AbstractArray{T, 3}, r) where {T}
    m = size(A, 1)
    below = copyto!(similar(A, m, r), [i > j ? one(T) : zero(T) for i in 1:m, j in 1:r])
    eye = copyto!(similar(A, m, r), [i == j ? one(T) : zero(T) for i in 1:m, j in 1:r])
    V = A[:, 1:r, :] .* below .+ eye
    release!(below)
    release!(eye)
    return V
end

"""
    batched_thin_qr!(A)

The factors `Q` and `R` of every slice `A[:, :, k]`, whose data is lost. `R` is on the CPU in double
precision.
"""
function batched_thin_qr!(A::AbstractArray{T, 3}) where {T}
    m, n, nb = size(A)
    r = min(m, n)
    W = promote_type(T, Float64)
    τ = batched_qr!(A)
    top = to_cpu(A[1:r, :, :])
    V = reflectors(A, r)
    S = to_cpu(batched_mul('C', 'N', V, V))
    R, K = zeros(W, r, n, nb), zeros(T, r, r, nb)
    threaded_slices(nb) do k
        Rk, Kk = qr_factors(W.(view(top, :, :, k)), W.(view(S, :, :, k)), W.(view(τ, :, k)))
        R[:, :, k] = Rk
        K[:, :, k] = -Kk
    end
    Q = batched_mul('N', 'N', V, copyto!(similar(V, size(K)), K))
    release!(V)
    eye = copyto!(similar(Q, m, r), [i == j ? one(T) : zero(T) for i in 1:m, j in 1:r])
    Q .+= eye
    return Q, R
end

# Batches of tensors
"""
    batch(ts)

The tensors `ts` stored together, as a vector of tensors that the functions `batched_…` work on with
few device calls, however their sizes and charges differ. `b[ks]` selects some without copying, `dag`,
`prime`, `noprime`, `to_cpu` and `adapt` act on all, and `b[ks] = c` overwrites a range. Contractions of
the same structure can share a dictionary `plans`, which saves working out the data movement again.
"""
function batch end

# Whether two batches are selections from the same one
function shares_data end

"""
    batched_contract(a, b; plans = nothing)

The batch of `a[k] * b[k]`.
"""
function batched_contract end

"""
    batched_inner(a, b; plans = nothing)

The scalar products `inner(a[k], b[k])` in double precision, as an array on the device of the batches.
"""
function batched_inner end

"""
    batched_scale(b, factors; plans = nothing)

The batch of `b[k] * factors[k]`, with `factors` on the device of `b`.
"""
function batched_scale end

"""
    batched_qr(b, lefts)

The factors `Q` and `R` of every `b[k]`, as two batches, with the legs `lefts[k]` on `Q`. The batch `R` is
on the CPU in double precision.
"""
function batched_qr end

"""
    parallel_for(f, ref, n, args...)

Call `f(k, args...)` for `k` in `1:n`, in any order, on the device of the array `ref`.
"""
parallel_for(f::F, ref, n, args...) where {F} = foreach(k -> f(k, args...), 1:n)

"""
    threaded_slices(f, n)

Run independent slices on Julia threads. Leave the process-wide BLAS thread count to the caller.
"""
function threaded_slices(f, n::Integer)
    if Threads.nthreads() == 1 || n < 2
        foreach(f, 1:n)
        return nothing
    end
    Threads.@threads for k in 1:n
        f(k)
    end
    return nothing
end

export Algorithm, @Algorithm_str

end
