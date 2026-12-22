# ITensors implementation of TensorInterface for dense simulations.
module ITensorsBackend

using ITensors: ITensors, ITensor, Index
using ITensors.NDTensors: NDTensors
using LinearAlgebra: LinearAlgebra, I, diag, diagind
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
TI.dag(t::ITensor, cod) = ITensors.dag(t)  # The map adjoint and bra coincide for dense tensors.
TI.prime(x::TensorOrIndex, args...; kwargs...) = ITensors.prime(x, args...; kwargs...)
TI.noprime(x::TensorOrIndex, args...; kwargs...) = ITensors.noprime(x, args...; kwargs...)
TI.sim(i::Index; kwargs...) = ITensors.sim(i; kwargs...)
TI.sim(is::IndexCollection; kwargs...) = map(i -> ITensors.sim(i; kwargs...), is)
TI.replaceind(t::ITensor, args...) = ITensors.replaceind(t, args...)
TI.replaceinds(t::ITensor, args...) = ITensors.replaceinds(t, args...)

# Construction
function TI.new_index(d::Integer; tags = "", charges = nothing, symmetry = "U1")
    isnothing(charges) || throw(ArgumentError("Symmetric tensors need the native backend, which is the default. Remove `tensor_backend = \"itensors\"` for TensorNetworkQuantumSimulator from LocalPreferences.toml and restart Julia."))
    return Index(Int(d), tags)
end

# `ITensor(A, is...)` copies the data
TI.from_array(A::AbstractArray, is::IndexCollection) = ITensor(A, is...)
TI.from_array(A::AbstractArray, outs::IndexCollection, ins::IndexCollection) = ITensor(A, outs..., ins...)
TI.wrap_array(A::AbstractArray, is::IndexCollection) = ITensors.itensor(A, is...)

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
# On an RTX 3070, LAPACK including transfers was faster at 64 and cuSOLVER at 128.
const DEVICE_EIGEN_MINDIM = 128

function TI.eigen_input(t::ITensor, T)
    if ITensors.storage(t) isa NDTensors.Dense && NDTensors.iscu(ITensors.data(t)) &&
            maximum(ITensors.dims(t)) >= DEVICE_EIGEN_MINDIM
        return adapt(T, t)
    end
    return TI.to_cpu(t, T)
end

TI.map_diag(f::Function, t::ITensor) = ITensors.map_diag(f, t)
function TI.factorize_svd(t::ITensor, linds; kwargs...)
    singular_values! = Ref{ITensor}()
    L, R, spec = ITensors.factorize_svd(t, linds; kwargs..., singular_values!)
    return L, R, singular_values![], spec.truncerr
end

# Full SVD, then restrict U, S, V to the kept singular triplets on fresh bonds.
function TI.truncated_svd(t::ITensor, linds; trunc::TI.TruncationStrategy)
    ITensors.hasqns(t) && throw(ArgumentError("truncated_svd cannot preserve symmetry sectors on the new bonds."))
    U, S, V = LinearAlgebra.svd(t, linds)
    u = ITensors.commonind(U, S)
    v = ITensors.commonind(S, V)
    s = abs.(TI.diagonal(S))
    k = TI.kept_count(TI.to_cpu(s), trunc)
    k == length(s) && return U, S, V
    uk, vk = Index(k, ITensors.tags(u)), Index(k, ITensors.tags(v))
    P = similar(s, length(s), k)
    fill!(P, zero(eltype(P)))
    P[diagind(P)] .= one(eltype(P))
    Pu, Pv = ITensors.itensor(P, u, uk), ITensors.itensor(P, v, vk)
    return U * Pu, Pu * ITensors.denseblocks(S) * Pv, V * Pv
end

# Storage / type queries
TI.datatype(t::ITensor) = ITensors.datatype(t)
TI.scalartype(t::ITensor) = NDTensors.scalartype(t)
TI.array(t::ITensor, is::Index...) = ITensors.array(t, is...)

TI.to_cpu(t::ITensor, ::Type{T} = TI.scalartype(t)) where {T} = adapt(Vector{T}, t)

function TI.matrix(t::ITensor, rows::IndexCollection, cols::IndexCollection)
    data = ITensors.array(t, rows..., cols...)
    return reshape(data, TI.dim(rows), TI.dim(cols))
end

function TI.diagonal(t::ITensor)
    ndims(t) == 2 || throw(ArgumentError("Expected a two-index tensor."))
    return NDTensors.array(diag(t))
end

# What the fused kernels need to see of a tensor: its flat data and dimensions.
flat_data(t::ITensor) = ITensors.storage(t) isa NDTensors.Dense ? ITensors.data(t) : nothing
flat_dims(t::ITensor) = collect(Int, ITensors.dims(t))
stored_matrix(t::ITensor) = ITensors.matrix(t)
on_gpu(x) = NDTensors.iscu(x)

include("fused_kernels.jl")
include("gauged_qr.jl")

end
