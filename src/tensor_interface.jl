#=
Conventions for code using TensorInterface (see docs/src/tensor_interface.md).
  1. Nothing outside src/Backends/ references a tensor library.
  2. Functions the package also extends for its own types are seam functions too: `contract`,
     `truncate`, `inner`, `uniqueinds`, `datatype`, `scalartype`.
  3. Base/LinearAlgebra generics (`qr`, `svd`, `eigen`, `factorize`, `norm`, `normalize`, `dot`,
     `tr`, `*`, `+`, `-`, `copy`, `eltype`, `conj`, `ndims`, `exp`, `sum`, `adapt_structure`) follow
     the ITensors signatures. Factorizations return the factors first and may append more, so
     call sites destructure (`_, R = qr(t, l)`) rather than index.
  4. Indices are identified by id and carry a dimension, prime level, tags and a dual transform
     (`dag`). `A * B` contracts all `commoninds(A, B)`.
  5. Two adjoints: `dag(t)` is the bra of `t` (used site by site to build a bra layer);
     `dag(t, cod)` is the adjoint of `t` as a map with codomain legs `cod`, so that
     `dag(U, cod) * U` is the identity for an isometry `U`; passing `cod` or its complement gives
     the same tensor. They agree on dense and bosonic data but differ by parity twists for
     fermions, so use the right one.
  6. Use `Tensor` and `Index` for dispatch and typed collections. Construct values through
     this interface. Use `host_matrix` or `host_diagonal` for dense numerical routines.
  7. The optional kernels `fused_norm_message` and `fused_norm_scalar` return `nothing`
     when unsupported. The caller then performs the generic contraction.
=#
"""
Operations that TNQS algorithms use to construct, transform and contract tensors.
The selected backend implements these operations for its tensor and index types.
"""
module TensorInterface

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

# Seam verbs, with ITensors semantics unless noted:
# - `isgraded(x)`: whether `x` carries symmetry sectors (dense: false).
# - `new_index(d; tags)`: a fresh index.
# - `from_array(A, inds)`, `from_array(A, outs, ins)`: copy `A` onto the specified legs in
#   order. The second form is a map `ins -> outs`.
# - `dense(t)`: structured (diagonal) storage made explicit.
# - `directsum(a => ia, b => ib; tags)`: direct sum along paired legs, on a new summed bond;
#   returns the sum and that bond.
# - `contract(ts; sequence)`: `sequence = nothing` lets the backend choose. `apply(o, t)` is
#   `noprime(o * t)`.
for f in [
        # index queries
        :inds, :commonind, :commoninds, :uniqueinds, :unioninds, :noncommonind,
        :noncommoninds, :hascommoninds, :dim, :plev, :tags, :isgraded, :same_space,
        # index/tensor transforms
        :dag, :prime, :noprime, :sim, :replaceind, :replaceinds,
        # construction
        :new_index, :from_array, :random_tensor, :onehot, :delta, :dense,
        :combiner, :combinedind, :directsum,
        # contraction / evaluation
        :contract, :scalar, :apply, :inner,
        # diagonal ops
        :map_diag,
        # factorizations (beyond the LinearAlgebra generics)
        :factorize_svd, :truncated_svd,
        # storage / type queries
        :index_type, :datatype, :array, :to_host, :host_matrix, :host_diagonal,
    ]
    @eval function $f end
end

@doc """
    index_type(T)

Index type for bonds on tensors of type `T`. It must accommodate all bonds the
backend can create, including the links returned by a factorization.
""" index_type

@doc """
    same_space(i, j)

Whether indices `i` and `j` have interchangeable spaces, including sector structure
and direction. Index identities, prime levels and tags may differ.
""" same_space

@doc """
    to_host(t[, T])

Return a tensor on the CPU with the same indices and scalar type `T`.
By default the scalar type is unchanged.
""" to_host

@doc """
    host_matrix(t, rows, cols)

Return a CPU matrix with axes ordered as `rows...` followed by `cols...`.
Within each group the first index varies fastest. Together the two groups must
contain every index exactly once. The returned matrix may share storage with `t`.
""" host_matrix

@doc """
    host_diagonal(t)

Return the diagonal of a two-index tensor as a vector on the CPU.
""" host_diagonal

@doc """
    factorize_svd(t, left; kwargs...)

Split `t` across `left` and its complement. Return `(L, R, S, error)` where
`L * R` is the approximation, `S` holds the retained singular values and `error`
is the local truncation error. With `ortho = "none"`, the two factors each
absorb a square root of `S`.
""" factorize_svd

@doc """
    truncated_svd(t, left; trunc)

Return `(U, S, V)` with `U * S * V` the approximation selected by `trunc`.
The diagonal singular-value tensor `S` is a separate factor.
""" truncated_svd

# These algorithms would lose sector information on conversion to a plain matrix.
function require_ungraded(operation, xs...)
    any(isgraded, xs) && throw(ArgumentError("$operation requires indices without symmetry sectors."))
    return nothing
end

# A seam-owned `truncate` would clash with Base's export, so backends extend `Base.truncate`.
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

# Hooks (rule 7)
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

export Algorithm, @Algorithm_str

end
