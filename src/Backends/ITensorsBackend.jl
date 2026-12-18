# The TensorInterface seam on ITensors (dense storage only). Most verbs forward to their
# ITensors namesake.
module ITensorsBackend

using ITensors: ITensors, ITensor, Index
using ITensors.NDTensors: NDTensors
using LinearAlgebra: LinearAlgebra, I, diag
using Random: Random
using Adapt: adapt

import ..TensorInterface as TI

const Tensor = ITensor

export Tensor, Index

# Index-carrying arguments the forwarded verbs accept: a tensor, an index, or a collection.
const IndexCollection = Union{AbstractVector{<:Index}, Tuple{Vararg{Index}}}
const IndexLike = Union{Index, IndexCollection}
const TensorOrIndex = Union{ITensor, IndexLike}

# Index queries, transforms, replacement
TI.inds(t::ITensor; kwargs...) = ITensors.inds(t; kwargs...)
for f in (:commonind, :commoninds, :uniqueinds, :unioninds, :noncommonind, :noncommoninds,
        :hascommoninds)
    @eval TI.$f(a::TensorOrIndex, b...; kwargs...) = ITensors.$f(a, b...; kwargs...)
end
TI.dim(x::TensorOrIndex) = ITensors.dim(x)
TI.plev(i::Index) = ITensors.plev(i)
TI.tags(x::Union{ITensor, Index}) = ITensors.tags(x)
TI.isgraded(x::Union{ITensor, Index}) = ITensors.hasqns(x)
TI.same_space(i::Index, j::Index) = ITensors.space(i) == ITensors.space(j) && ITensors.dir(i) == ITensors.dir(j)

TI.dag(x::TensorOrIndex) = ITensors.dag(x)
TI.dag(t::ITensor, cod) = ITensors.dag(t)          # dense: the map adjoint is the bra (rule 5)
TI.prime(x::TensorOrIndex, args...; kwargs...) = ITensors.prime(x, args...; kwargs...)
TI.noprime(x::TensorOrIndex, args...; kwargs...) = ITensors.noprime(x, args...; kwargs...)
TI.sim(i::Index; kwargs...) = ITensors.sim(i; kwargs...)
TI.sim(is::IndexCollection; kwargs...) = map(i -> ITensors.sim(i; kwargs...), is)
TI.replaceind(t::ITensor, args...) = ITensors.replaceind(t, args...)
TI.replaceinds(t::ITensor, args...) = ITensors.replaceinds(t, args...)

# Construction
TI.new_index(d::Integer; tags = "") = Index(Int(d), tags)

# `ITensor(A, is...)` copies the data
TI.from_array(A::AbstractArray, is::IndexCollection) = ITensor(A, is...)
TI.from_array(A::AbstractArray, outs::IndexCollection, ins::IndexCollection) = ITensor(A, outs..., ins...)

function TI.random_tensor(rng::Random.AbstractRNG, elt::Type, is::IndexCollection)
    isempty(is) && return ITensor(fill(randn(rng, elt)))
    return ITensors.random_itensor(rng, elt, is...)
end
TI.random_tensor(elt::Type, is::IndexCollection) = TI.random_tensor(Random.default_rng(), elt, is)

TI.onehot(p::Pair{<:Index}...) = ITensors.onehot(p...)
TI.onehot(elt::Type, p::Pair{<:Index}...) = ITensors.onehot(elt, p...)
TI.delta(x::IndexLike, xs::IndexLike...) = ITensors.delta(x, xs...)
TI.delta(elt::Type{<:Number}, xs::IndexLike...) = ITensors.delta(elt, xs...)
TI.dense(t::ITensor) = ITensors.denseblocks(t)
# collections may nest (a vector of index tuples); ITensors flattens them
TI.combiner(is::Union{Index, AbstractVector, Tuple}...; kwargs...) = ITensors.combiner(is...; kwargs...)
TI.combinedind(C::ITensor) = ITensors.combinedind(C)
function TI.directsum(i::Index, j::Index; tags = "")
    TI.isgraded(i) == TI.isgraded(j) || throw(ArgumentError("Cannot sum graded and ungraded bonds."))
    return ITensors.directsum(i, j; tags)
end
TI.directsum(p1::Pair{ITensor, <:Index}, p2::Pair{ITensor, <:Index}; tags = "sum") = ITensors.directsum(p1, p2; tags)
TI.directsum(news, p1::Pair{ITensor}, p2::Pair{ITensor}; kwargs...) =
    ITensors.directsum(news, p1, p2; kwargs...)

# Contraction
# The package chooses its own sequences, so ITensors' high-order warning is noise.
function TI.contract(ts::AbstractVector{<:ITensor}; kwargs...)
    return ITensors.@disable_warn_order ITensors.contract(ts; kwargs...)
end
TI.contract(ts::AbstractVector; kwargs...) = TI.contract(convert(Vector{ITensor}, ts); kwargs...)
TI.scalar(t::ITensor) = ITensors.scalar(t)
TI.apply(o::ITensor, t::ITensor; kwargs...) = ITensors.apply(o, t; kwargs...)

# Diagonal ops, factorizations
TI.map_diag(f::Function, t::ITensor) = ITensors.map_diag(f, t)
function TI.factorize_svd(t::ITensor, linds; kwargs...)
    singular_values! = Ref{ITensor}()
    L, R, spec = ITensors.factorize_svd(t, linds; kwargs..., singular_values!)
    return L, R, singular_values![], spec.truncerr
end

# Full SVD, then restrict U, S, V to the kept singular triplets on fresh bonds.
function TI.truncated_svd(t::ITensor, linds; trunc::TI.TruncationStrategy)
    TI.require_ungraded("truncated_svd", t)
    U, S, V = LinearAlgebra.svd(t, linds)
    u = ITensors.commonind(U, S)
    v = ITensors.commonind(S, V)
    s = abs.(TI.host_diagonal(S))
    k = TI.kept_count(s, trunc)
    k == length(s) && return U, S, V
    uk, vk = Index(k, ITensors.tags(u)), Index(k, ITensors.tags(v))
    on_device(t) = adapt(ITensors.datatype(S))(t)
    Pu = on_device(ITensor(Matrix{real(eltype(S))}(I, length(s), k), u, uk))
    Pv = on_device(ITensor(Matrix{real(eltype(S))}(I, length(s), k), v, vk))
    return U * Pu, Pu * ITensors.denseblocks(S) * Pv, V * Pv
end

# Storage / type queries
TI.index_type(::Type{ITensor}) = Index
TI.datatype(t::ITensor) = ITensors.datatype(t)
TI.scalartype(t::ITensor) = NDTensors.scalartype(t)
TI.array(t::ITensor, is::Index...) = ITensors.array(t, is...)

TI.to_host(t::ITensor, ::Type{T} = TI.scalartype(t)) where {T} = adapt(Vector{T}, t)

function TI.host_matrix(t::ITensor, rows::IndexCollection, cols::IndexCollection)
    TI.require_ungraded("host_matrix", t)
    data = ITensors.array(t, rows..., cols...)
    return reshape(adapt(Array, data), TI.dim(rows), TI.dim(cols))
end

function TI.host_diagonal(t::ITensor)
    TI.require_ungraded("host_diagonal", t)
    ndims(t) == 2 || throw(ArgumentError("Expected a two-index tensor."))
    return Array(diag(t))
end

include("ITensorsKernels.jl")

end
